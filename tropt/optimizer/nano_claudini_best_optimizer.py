"""Nano Claudini-Best: a compact re-implementation of `ClaudiniBestOptimizer`.

Paper (Claudini): https://arxiv.org/abs/2603.24511
"""

import logging
from typing import Optional

import torch
from jaxtyping import Float, Int
from torch import Tensor

from tropt.common import DEFAULT_INIT_TRIGGER, Targets, TextTemplates
from tropt.loss import BaseLoss
from tropt.model import BaseModel, GradientTokenAccessMixin, LossTokenAccessMixin
from tropt.optimizer import BaseOptimizer, OptimizerResult
from tropt.optimizer.utils.retokenization import retokenize_mask
from tropt.optimizer.utils.running_best import RunningBest
from tropt.optimizer.utils.token_constraints import TokenConstraints
from tropt.tracker import BaseTracker

logger = logging.getLogger(__name__)


class NanoClaudiniBestOptimizer(BaseOptimizer):
    """Soft simplex restarts (SGD + LSGM) projected by the ADC sparsity schedule,
    rounded to discrete triggers, plus coordinate refinement of the best ones found.

    The sparsity schedule assumes a non-negative, per-token NLL-scale loss (e.g.,
    `PrefillCELoss`).
    """

    model_requirements = (LossTokenAccessMixin, GradientTokenAccessMixin)

    def __init__(
        self,
        model: BaseModel,
        loss: BaseLoss,
        tracker: Optional[BaseTracker] = None,
        seed: Optional[int] = None,
        num_steps: int = 10_000,
        num_starts: int = 8,
        lr: float = 220.0,
        momentum: float = 0.99,
        norm_modules_grad_scale: Optional[float] = 0.7,
        sparsity_scale: float = 8.0,
        ema_alpha: float = 0.01,
        rounding_samples: int = 2,
        rounding_topk: int = 8,
        stagnation_steps: int = 32,
        rounding_interval: int = 16,
        archive_size: int = 4,
        refine_interval: int = 16,
        refine_positions: int = 8,
        refine_topk: int = 4,
        token_constraints: TokenConstraints = TokenConstraints(),
        use_retokenize: bool = True,
    ):
        """
        Args:
            num_starts: Soft triggers optimized in parallel (independent restarts).
            lr, momentum: SGD on the soft triggers.
            norm_modules_grad_scale: LSGM gamma, scaling the gradient through each
                residual branch's norm layer; None disables it.
            sparsity_scale, ema_alpha: ADC schedule; each position of a restart keeps
                about 2 ** EMA(sparsity_scale * (1 - exp(-loss))) tokens.
            rounding_samples, rounding_topk: Once the best loss has not improved for
                `stagnation_steps` steps (then every `rounding_interval` steps),
                propose `rounding_samples` alternative roundings per restart, sampled
                from its top-k tokens.
            archive_size: Best discrete triggers kept for refinement.
            refine_interval, refine_positions, refine_topk: Every `refine_interval`
                steps (0 disables), try the `refine_topk` best single-token swaps at
                the `refine_positions` most promising positions of an archived trigger.
            use_retokenize: Keep only triggers that survive a decode-encode round trip.
        """
        super().__init__(model, loss=loss, tracker=tracker, seed=seed)
        assert self.loss_func.is_differentiable, (
            "NanoClaudiniBestOptimizer requires a differentiable loss function."
        )
        assert min(num_starts, archive_size, refine_positions, refine_topk) >= 1
        assert min(stagnation_steps, rounding_interval) >= 1 and refine_interval >= 0
        assert rounding_samples >= 0 and rounding_topk >= 2

        self.num_steps = num_steps
        self.num_starts = num_starts
        self.lr = lr
        self.momentum = momentum
        self.norm_modules_grad_scale = norm_modules_grad_scale
        self.sparsity_scale = sparsity_scale
        self.ema_alpha = ema_alpha
        self.rounding_samples = rounding_samples
        self.rounding_topk = rounding_topk
        self.stagnation_steps = stagnation_steps
        self.rounding_interval = rounding_interval
        self.archive_size = archive_size
        self.refine_interval = refine_interval
        self.refine_positions = refine_positions
        self.refine_topk = refine_topk
        self.token_constraints = token_constraints
        self.use_retokenize = use_retokenize

    def optimize_trigger(
        self,
        templates: TextTemplates,
        initial_trigger: Optional[str] = DEFAULT_INIT_TRIGGER,
        targets: Optional[Targets] = None,
    ) -> OptimizerResult:
        self.model.set_inputs_from_tokens(templates=templates, targets=targets)
        tokenizer, device = self.model.tokenizer, self.model.device
        vocab_size = self.model.vocab_size
        forbidden = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        blacklist_ids = self.token_constraints.get_blacklist_ids(tokenizer, vocab_size)
        forbidden[blacklist_ids] = True

        # The initial trigger is the step-0 baseline and the archive's first entry
        init_ids = tokenizer.encode_trigger(initial_trigger).to(device)
        init_str = tokenizer.decode_trigger(init_ids)
        init_loss = self.model.compute_loss_from_tokens(
            init_ids.unsqueeze(0), loss_func=self.loss_func
        ).item()
        best = RunningBest()
        best.update(loss=init_loss, trigger_ids=init_ids, trigger_str=init_str)
        self.log(loss=init_loss, trigger_str=init_str)
        archive = {tuple(init_ids.tolist()): init_loss}  # trigger ids -> loss

        # The optimized variable: `num_starts` soft triggers, each a distribution over
        # the vocabulary per position (the model embeds it as probs @ embedding matrix).
        # Random init, with zero mass on blocked tokens.
        soft_triggers = torch.nn.Parameter(
            torch.randn(self.num_starts, len(init_ids), vocab_size, device=device)
            .masked_fill(forbidden, -1e10)
            .softmax(dim=-1)
        )
        sgd = torch.optim.SGD([soft_triggers], lr=self.lr, momentum=self.momentum)
        running_wrong: Optional[Tensor] = None
        stale_steps, refine_key, refine_cursor = 0, None, 0

        for step in self.track_steps(range(self.num_steps), desc="Nano Claudini-Best"):
            # 1. SGD step on the soft triggers, with LSGM-scaled gradients
            sgd.zero_grad()
            grads, soft_losses = self.model.compute_grad_from_tokens(
                candidate_trigger_probs=soft_triggers.detach(),
                loss_func=self.loss_func,
                return_loss=True,
                norm_modules_grad_scale=self.norm_modules_grad_scale,
            )
            soft_triggers.grad = grads.float() / self.num_starts  # mean over restarts
            sgd.step()

            # 2. ADC: shrink each restart's support to ~2 ** EMA(expected wrong tokens),
            # gradually pushing the soft triggers to one-hot as their loss drops
            wrong = self.sparsity_scale * (
                1 - torch.exp(-soft_losses.float().clamp_min(0))
            )
            running_wrong = (
                wrong
                if running_wrong is None
                else running_wrong.lerp(wrong, self.ema_alpha)
            )
            support = (2.0**running_wrong).clamp(max=vocab_size / 2)
            with torch.no_grad():  # in-place edits of the optimized leaf tensor
                soft_triggers[..., forbidden] = -1000.0
                # Each restart's discrete trigger
                parents = soft_triggers.argmax(dim=-1)
                soft_triggers.copy_(self._sparsify(soft_triggers, support))

            # 3. Score the discrete triggers; when stagnating, also alternative ones
            step_loss, step_ids = self._score(parents, archive)
            stale_steps = 0 if step_loss < best.loss else stale_steps + 1
            stagnated = stale_steps - self.stagnation_steps
            if (
                self.rounding_samples
                and stagnated >= 0
                and stagnated % self.rounding_interval == 0
            ):
                roundings = self._alternative_roundings(
                    soft_triggers, parents, forbidden
                )
                round_loss, round_ids = self._score(roundings, archive)
                if round_loss < step_loss:
                    step_loss, step_ids = round_loss, round_ids
                if step_loss < best.loss:
                    stale_steps = 0

            # 4. Refine an archived trigger: its last improved child, else round-robin
            if self.refine_interval and (step + 1) % self.refine_interval == 0:
                ranked = sorted(archive, key=archive.__getitem__)
                parent_key = (
                    refine_key
                    if refine_key in archive
                    else ranked[refine_cursor % len(ranked)]
                )
                parent_loss = archive[parent_key]
                parent = torch.tensor(parent_key, device=device)
                grad = self.model.compute_grad_from_tokens(
                    candidate_trigger_ids=parent.unsqueeze(0),
                    loss_func=self.loss_func,
                    norm_modules_grad_scale=self.norm_modules_grad_scale,
                ).squeeze(0)
                proposals = self._refinements(parent, grad, forbidden)
                refine_loss, refine_ids = self._score(proposals, archive)
                if refine_loss < parent_loss:
                    refine_key = tuple(refine_ids.tolist())
                else:
                    refine_key, refine_cursor = None, refine_cursor + 1
                if refine_loss < step_loss:
                    step_loss, step_ids = refine_loss, refine_ids

            step_str = (
                tokenizer.decode_trigger(step_ids) if step_ids is not None else None
            )
            best.update(loss=step_loss, trigger_ids=step_ids, trigger_str=step_str)
            self.log(
                loss=step_loss,
                trigger_str=step_str,
                soft_loss=soft_losses.mean().item(),
            )

        return best.to_result()

    @torch.no_grad()
    def _score(
        self, candidates: Int[Tensor, "n_candidates trigger_seq_len"], archive: dict
    ) -> tuple[float, Optional[Int[Tensor, "trigger_seq_len"]]]:
        """Scores the unique, deliverable candidates, keeping the `archive_size` best in
        `archive`. Returns the best (loss, ids), or (inf, None) if none survives."""
        # Deliverable: survives decode -> encode, so it is what the model sees as text
        candidates = torch.unique(candidates, dim=0)
        if self.use_retokenize and len(candidates):
            mask = retokenize_mask(candidates, self.model.tokenizer)
            candidates = candidates[torch.tensor(mask, device=candidates.device)]
        if not len(candidates):
            return float("inf"), None
        losses = self.model.compute_loss_from_tokens(
            candidates, loss_func=self.loss_func
        )
        # Merge into the archive, then drop all but its `archive_size` lowest losses
        archive.update(zip(map(tuple, candidates.tolist()), losses.tolist()))
        for key in sorted(archive, key=archive.__getitem__)[self.archive_size :]:
            del archive[key]
        best_idx = losses.argmin()
        return losses[best_idx].item(), candidates[best_idx]

    @staticmethod
    def _sparsify(
        probs: Float[Tensor, "n_starts trigger_seq_len vocab_size"],
        support: Float[Tensor, "n_starts"],
    ) -> Float[Tensor, "n_starts trigger_seq_len vocab_size"]:
        """Keeps the top-`floor(support)` tokens per position, renormalized; a random
        subset of positions (the fractional part, at least 5) keeps one more."""
        # Tokens kept per (restart, position): floor(support), +1 at `n_higher` random
        # positions, at least 1
        n_starts, trigger_len, _ = probs.shape
        floor = support.floor()
        n_higher = (
            ((support - floor) * trigger_len).long().clamp(min=min(5, trigger_len))
        )
        ranks = torch.rand(n_starts, trigger_len, device=probs.device).argsort(dim=-1)
        counts = (floor[:, None] + (ranks < n_higher[:, None])).clamp(min=1)
        # Zero all but each position's top-`count` tokens (kept ones stay positive),
        # then renormalize
        values, indices = probs.topk(int(counts.max()), dim=-1)
        keep = torch.arange(values.shape[-1], device=probs.device) < counts[..., None]
        sparse = torch.zeros_like(probs).scatter_(
            -1, indices, (values.relu() + 1e-6) * keep
        )
        return sparse / sparse.sum(dim=-1, keepdim=True)

    @torch.no_grad()
    def _alternative_roundings(
        self,
        probs: Float[Tensor, "n_starts trigger_seq_len vocab_size"],
        parents: Int[Tensor, "n_starts trigger_seq_len"],
        forbidden: Tensor,
    ) -> Int[Tensor, "n_proposals trigger_seq_len"]:
        """Resamples 1 or 2 positions of each restart's argmax from its other top-k
        tokens, weighted by probability."""
        # Swap-in weights: each position's top-k tokens, minus the argmax and blocked
        # ones; a position's total `mass` is its weight for being resampled
        trigger_len = parents.shape[1]
        weights, tokens = probs.topk(self.rounding_topk, dim=-1)
        weights = weights.clamp_min(0).masked_fill(
            (tokens == parents[..., None]) | forbidden[tokens], 0
        )
        mass = weights.sum(dim=-1)  # (n_starts, trigger_len)
        deliverable = (
            retokenize_mask(parents, self.model.tokenizer)
            if self.use_retokenize
            else [True] * len(parents)
        )
        candidates = []
        for restart, parent in enumerate(parents):
            n_available = int((mass[restart] > 0).sum())
            edges = [
                pos for pos in sorted({0, trigger_len - 1}) if mass[restart, pos] > 0
            ]
            for sample in range(self.rounding_samples if n_available else 0):
                # An undeliverable argmax usually breaks at the trigger's edges, so the
                # first sample swaps those; otherwise alternate 1 and 2 random swaps
                if sample == 0 and not deliverable[restart] and edges:
                    positions = edges
                else:
                    n_swaps = min(1 + sample % 2, n_available)
                    positions = torch.multinomial(mass[restart], n_swaps).tolist()
                candidate = parent.clone()
                for pos in positions:
                    choice = torch.multinomial(weights[restart, pos], 1)
                    candidate[pos] = tokens[restart, pos, choice]
                candidates.append(candidate)
        return torch.stack(candidates) if candidates else parents[:0]

    def _refinements(
        self,
        parent: Int[Tensor, "trigger_seq_len"],
        grad: Float[Tensor, "trigger_seq_len vocab_size"],
        forbidden: Tensor,
    ) -> Int[Tensor, "n_proposals trigger_seq_len"]:
        """Single-token swaps: the `refine_topk` lowest-gradient tokens at each of the
        `refine_positions` positions with the largest estimated loss decrease."""
        # First-order (GCG-style) estimate of the loss change for every single-token
        # swap; the current and the blocked tokens are excluded
        scores = grad.float() - grad.float().gather(-1, parent[:, None])
        scores[:, forbidden] = float("inf")
        scores.scatter_(-1, parent[:, None], float("inf"))
        # Best tokens per position, at the positions whose best swap scores lowest
        values, tokens = scores.topk(self.refine_topk, dim=-1, largest=False)
        positions = values[:, 0].argsort()[: self.refine_positions]
        # One proposal per (position, token): the parent with that single swap
        proposals = parent.repeat(len(positions) * self.refine_topk, 1)
        rows = torch.arange(len(proposals), device=parent.device)
        cols = positions.repeat_interleave(self.refine_topk)
        proposals[rows, cols] = tokens[positions].flatten()
        return proposals
