"""Claudini-Best (October 2026): delivery-aware ADC + LSGM for TROPT.

Self-contained TROPT port of the verified Claudini-Best optimizer, including
architecture-agnostic scaled-embedding and MoE FLOP fixes.

Algorithm overview:
1. Continuous relaxation over `num_starts` parallel probability-simplex restarts
   optimized via SGD with momentum (`lr=220`, `momentum=0.99`) and Layer-Scaled
   Gradient Modulation (LSGM, `gamma=0.7`) on transformer normalization layers.
2. Adaptive Discrete-Continuous (ADC) simplex sparsification driven by an EMA of
   expected target error (`2 ** running_wrong`).
3. Delivery-aware hard candidate selection via retokenization filtering, with
   private-RNG alternative top-k rounding when discrete improvement stagnates.
4. Budget-reserved (`refine_fraction`) persistent archive of top discrete triggers
   refined via single-token hard-embedding coordinate gradients.

Designed to run with one fixed configuration across all JBOptBench models
(`Llama-3.1-8B-Instruct`, `Qwen3-8B`, `gemma-3-12b-it`, `gemma-4-26B-A4B-it`)
with zero per-model tweaks.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

import torch
from jaxtyping import Float, Int
from torch import Tensor

from tropt.common import DEFAULT_INIT_TRIGGER, Targets, TextTemplates
from tropt.loss import BaseLoss
from tropt.model import (
    BaseModel,
    GradientTokenAccessMixin,
    LossTokenAccessMixin,
)
from tropt.optimizer import BaseOptimizer, OptimizerResult
from tropt.optimizer.utils.retokenization import retokenize_filtering
from tropt.optimizer.utils.running_best import RunningBest
from tropt.optimizer.utils.token_constraints import TokenConstraints
from tropt.tracker import BaseTracker

logger = logging.getLogger(__name__)

_NORM_NAMES = frozenset(
    {
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "ln_1",
        "ln_2",
    }
)


class ClaudiniBestOptimizer(BaseOptimizer):
    """Delivery-aware ADC+LSGM continuous-discrete optimizer with persistent refinement."""

    model_requirements = (LossTokenAccessMixin, GradientTokenAccessMixin)

    def __init__(
        self,
        model: BaseModel,
        loss: BaseLoss,
        tracker: Optional[BaseTracker] = None,
        seed: Optional[int] = None,
        # Search budget & continuous relaxation hyperparameters (one config for all models):
        num_steps: int = 10_000,
        lr: float = 220.0,
        momentum: float = 0.99,
        ema_alpha: float = 0.01,
        num_starts: int = 8,
        lsgm_gamma: float = 0.7,
        sparsity_scale: float = 8.0,
        # Discrete projection, alternative rounding & refinement archive:
        rounding_samples: int = 2,
        rounding_topk: int = 8,
        stagnation_steps: int = 32,
        rounding_interval: int = 16,
        archive_size: int = 4,
        refine_interval: int = 16,
        refine_positions: int = 8,
        refine_topk: int = 4,
        refine_fraction: float = 0.1,
        token_constraints: TokenConstraints = TokenConstraints(),
        use_retokenize: bool = True,
    ):
        super().__init__(model, loss=loss, tracker=tracker, seed=seed)
        assert self.loss_func.is_differentiable, (
            "ClaudiniBestOptimizer requires a differentiable loss function."
        )
        if min(num_steps, num_starts, archive_size, refine_positions, refine_topk) < 1:
            raise ValueError(
                "num_steps, num_starts, archive_size, refine_positions, and refine_topk must be positive"
            )
        if rounding_samples < 0 or rounding_topk < 2:
            raise ValueError(
                "rounding_samples must be nonnegative and rounding_topk at least 2"
            )
        if min(stagnation_steps, rounding_interval) < 1:
            raise ValueError("stagnation_steps and rounding_interval must be positive")
        if refine_interval < 0 or not 0 <= refine_fraction < 1:
            raise ValueError(
                "refine_interval must be nonnegative and refine_fraction in [0, 1)"
            )

        self.seed = 0 if seed is None else int(seed)
        self.num_steps = num_steps
        self.lr = lr
        self.momentum = momentum
        self.ema_alpha = ema_alpha
        self.num_starts = num_starts
        self.lsgm_gamma = lsgm_gamma
        self.sparsity_scale = sparsity_scale
        self.rounding_samples = rounding_samples
        self.rounding_topk = rounding_topk
        self.stagnation_steps = stagnation_steps
        self.rounding_interval = rounding_interval
        self.archive_size = archive_size
        self.refine_interval = refine_interval
        self.refine_positions = refine_positions
        self.refine_topk = refine_topk
        self.refine_fraction = refine_fraction
        self.token_constraints = token_constraints
        self.use_retokenize = use_retokenize

    def _register_lsgm_hooks(self) -> list[Any]:
        hf_model = getattr(self.model, "_model", None)
        if hf_model is None or not hasattr(hf_model, "named_modules"):
            return []
        handles = []
        for name, module in hf_model.named_modules():
            if name.rsplit(".", 1)[-1] not in _NORM_NAMES:
                continue

            def hook(_module, grad_input, _grad_output, gamma=self.lsgm_gamma):
                if grad_input and grad_input[0] is not None:
                    grad_input[0].data.mul_(gamma)

            handles.append(module.register_full_backward_hook(hook))
        return handles

    @torch.no_grad()
    def _make_sparse_batched(
        self, values: Tensor, sparsities: Tensor, vocab_size: int
    ) -> Tensor:
        result = values.clone()
        trigger_len = values.shape[1]
        for restart in range(values.shape[0]):
            support = float(sparsities[restart])
            floor = int(support)
            fraction = support - floor
            if floor >= vocab_size:
                result[restart] = result[restart].relu() + 1e-6
                result[restart] /= result[restart].sum(dim=-1, keepdim=True)
                continue
            n_higher = max(int(fraction * trigger_len), min(5, trigger_len))
            order = torch.randperm(trigger_len, device=values.device)
            for offset, position in enumerate(order.tolist()):
                count = max(1, floor + (offset < n_higher))
                if count >= vocab_size:
                    row = result[restart, position].relu() + 1e-6
                else:
                    indices = result[restart, position].topk(count).indices
                    row = torch.zeros_like(result[restart, position])
                    row[indices] = result[restart, position, indices].relu() + 1e-6
                result[restart, position] = row / row.sum()
        return result

    @torch.no_grad()
    def _filter_deliverable(
        self,
        candidates: Int[Tensor, "n_candidates trigger_seq_len"],
        forbidden_mask: Tensor,
        tokenizer,
    ) -> Int[Tensor, "n_valid trigger_seq_len"]:
        if candidates.numel() == 0:
            return candidates
        # Deduplicate preserving input order and reject forbidden token IDs
        vocab_size = forbidden_mask.shape[0]
        seen: set[tuple[int, ...]] = set()
        kept = []
        for row in candidates:
            if bool(((row < 0) | (row >= vocab_size)).any()):
                continue
            if bool(forbidden_mask[row].any()):
                continue
            key = tuple(row.tolist())
            if key in seen:
                continue
            seen.add(key)
            kept.append(row)
        if not kept:
            return candidates.new_empty((0, candidates.shape[1]))
        batch = torch.stack(kept, dim=0)
        if not self.use_retokenize:
            return batch
        try:
            return retokenize_filtering(batch, tokenizer)
        except RuntimeError:
            return batch.new_empty((0, batch.shape[1]))

    @torch.no_grad()
    def _alternative_roundings(
        self,
        soft_opt: Tensor,
        all_ids: Int[Tensor, "num_starts trigger_seq_len"],
        forbidden_mask: Tensor,
        rounding_rng: torch.Generator,
        tokenizer,
    ) -> Int[Tensor, "n_proposals trigger_seq_len"]:
        vocab_size = soft_opt.shape[-1]
        trigger_len = all_ids.shape[1]
        choices = min(self.rounding_topk, vocab_size)
        weights, tokens = soft_opt.detach().topk(choices, dim=-1)
        weights = weights.float().clamp_min(0)
        weights.masked_fill_(~torch.isfinite(weights), 0)
        weights.masked_fill_(tokens == all_ids.unsqueeze(-1), 0)
        weights.masked_fill_(forbidden_mask[tokens], 0)
        masses = weights.sum(dim=-1)

        candidates = []
        for restart, parent in enumerate(all_ids):
            mass = masses[restart]
            available = int((mass > 0).sum())
            if not available:
                continue
            boundaries = [pos for pos in {0, trigger_len - 1} if mass[pos] > 0]
            invalid_parent = (
                self._filter_deliverable(
                    parent.unsqueeze(0), forbidden_mask, tokenizer
                ).shape[0]
                == 0
            )
            for sample in range(self.rounding_samples):
                if sample == 0 and invalid_parent and boundaries:
                    positions = sorted(boundaries)
                else:
                    count = min(1 + sample % 2, available)
                    positions = torch.multinomial(
                        mass, count, replacement=False, generator=rounding_rng
                    ).tolist()
                candidate = parent.clone()
                for pos in positions:
                    choice = int(
                        torch.multinomial(
                            weights[restart, pos], 1, generator=rounding_rng
                        )
                    )
                    candidate[pos] = tokens[restart, pos, choice]
                candidates.append(candidate)
        return (
            torch.stack(candidates, dim=0)
            if candidates
            else all_ids.new_empty((0, trigger_len))
        )

    def _propose_refinement_substitutions(
        self,
        parent: Int[Tensor, "trigger_seq_len"],
        grad_vocab: Float[Tensor, "trigger_seq_len vocab_size"],
        forbidden_mask: Tensor,
    ) -> Int[Tensor, "n_proposals trigger_seq_len"]:
        vocab_size = grad_vocab.shape[-1]
        trigger_len = parent.shape[0]
        scores = grad_vocab.float().clone()
        scores -= scores.gather(-1, parent[:, None])
        scores[:, forbidden_mask] = float("inf")
        scores.scatter_(-1, parent[:, None], float("inf"))
        scores.masked_fill_(~torch.isfinite(scores), float("inf"))
        count = min(self.refine_topk, vocab_size - 1)
        values, tokens = scores.topk(count, largest=False)
        positions = values[:, 0].argsort()[: min(trigger_len, self.refine_positions)]
        proposals = []
        for pos in positions.tolist():
            for score, tok in zip(values[pos], tokens[pos]):
                if bool(torch.isfinite(score)):
                    candidate = parent.clone()
                    candidate[pos] = tok
                    proposals.append(candidate)
        return (
            torch.stack(proposals, dim=0)
            if proposals
            else parent.new_empty((0, trigger_len))
        )

    def _can_refine(self, refine_usage: float) -> bool:
        if self._budget is None:
            return True
        limit = float(self._budget[0])
        total = self._budget_usage()
        return total < limit and refine_usage <= self.refine_fraction * max(total, 1.0)

    def optimize_trigger(
        self,
        templates: TextTemplates,
        initial_trigger: Optional[str] = DEFAULT_INIT_TRIGGER,
        targets: Optional[Targets] = None,
    ) -> OptimizerResult:
        self.model.set_inputs_from_tokens(templates=templates, targets=targets)
        tokenizer = self.model.tokenizer
        device = self.model.device
        model_dtype = self.model.dtype
        vocab_size = self.model.vocab_size

        init_ids: Int[Tensor, "trigger_seq_len"] = tokenizer.encode_trigger(
            initial_trigger
        ).to(device)
        trigger_len = int(init_ids.shape[0])

        blacklist_ids = self.token_constraints.get_blacklist_ids(tokenizer, vocab_size)
        forbidden_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if blacklist_ids:
            forbidden_mask[
                torch.tensor(blacklist_ids, dtype=torch.long, device=device)
            ] = True
        # Also block pipe literals and unstable single-token round-trips matching Claudini-Best
        for tid in range(vocab_size):
            if forbidden_mask[tid]:
                continue
            try:
                text = tokenizer.decode([tid], skip_special_tokens=False)
                if "|" in text or "\ufffd" in text:
                    forbidden_mask[tid] = True
            except Exception:
                forbidden_mask[tid] = True

        # Score the initial discrete trigger as step-0 baseline (matches TROPT convention)
        best = RunningBest()
        init_loss = float(
            self.model.compute_loss_from_tokens(
                init_ids.unsqueeze(0), loss_func=self.loss_func
            ).item()
        )
        init_str = tokenizer.decode_trigger(init_ids)
        if math.isfinite(init_loss):
            best.update(
                loss=init_loss,
                trigger_ids=init_ids.detach().clone(),
                trigger_str=init_str,
            )
        self.log(loss=init_loss, trigger_str=init_str)

        # Initialize probability simplex restarts
        z = torch.randn(
            self.num_starts, trigger_len, vocab_size, device=device, dtype=torch.float32
        )
        z[:, :, forbidden_mask] = -1e10
        soft_opt = torch.nn.Parameter(z.softmax(dim=-1))
        gd_opt = torch.optim.SGD([soft_opt], lr=self.lr, momentum=self.momentum)

        rounding_rng = torch.Generator(device=device)
        rounding_rng.manual_seed((self.seed + 34) % (2**63))

        running_wrong: Optional[Tensor] = None
        archive: dict[tuple[int, ...], float] = {}
        if math.isfinite(init_loss) and not bool(forbidden_mask[init_ids].any()):
            archive[tuple(init_ids.tolist())] = init_loss
        refine_key: Optional[tuple[int, ...]] = None
        refine_cursor = 0
        refine_usage = 0.0
        stale_steps = 0
        last_rounding_step = -self.rounding_interval

        def score_candidates(
            candidates: Tensor, step_cache: dict[tuple[int, ...], float]
        ) -> int:
            nonlocal archive
            valid = self._filter_deliverable(candidates, forbidden_mask, tokenizer)
            if valid.shape[0] == 0:
                return 0
            keys = [tuple(row.tolist()) for row in valid]
            missing = [idx for idx, key in enumerate(keys) if key not in step_cache]
            if missing:
                measured = self.model.compute_loss_from_tokens(
                    valid[missing], loss_func=self.loss_func
                )
                for idx, val in zip(missing, measured.tolist()):
                    step_cache[keys[idx]] = float(val)
            losses = torch.tensor([step_cache[key] for key in keys], device=device)
            losses = losses.masked_fill(~torch.isfinite(losses), float("inf"))
            best_idx = int(losses.argmin().item())
            cand_loss = float(losses[best_idx].item())
            if cand_loss < best.loss:
                cand_ids = valid[best_idx].detach().clone()
                best.update(
                    loss=cand_loss,
                    trigger_ids=cand_ids,
                    trigger_str=tokenizer.decode_trigger(cand_ids),
                )
            for key, value in step_cache.items():
                if math.isfinite(value):
                    archive[key] = min(value, archive.get(key, float("inf")))
            archive = dict(
                sorted(archive.items(), key=lambda item: (item[1], item[0]))[
                    : self.archive_size
                ]
            )
            return int(valid.shape[0])

        lsgm_handles = self._register_lsgm_hooks()
        try:
            for step_num in self.track_steps(
                range(self.num_steps), desc="Claudini-Best Optimization"
            ):
                gd_opt.zero_grad()

                grads, soft_losses = self.model.compute_grad_from_tokens(
                    candidate_trigger_probs=soft_opt.detach().to(model_dtype),
                    loss_func=self.loss_func,
                    do_gumbel_softmax=False,
                    normalize_grads=False,
                    return_loss=True,
                )
                # Scale by 1 / num_starts to match mean-over-restarts gradient magnitude
                soft_opt.grad = grads.float() / float(self.num_starts)
                gd_opt.step()

                previous_best = best.loss
                with torch.no_grad():
                    # Expected wrong-token proxy (loss-agnostic continuous analogue of argmax mismatch)
                    wrong_proxy = self.sparsity_scale * (
                        1.0 - torch.exp(-soft_losses.float().clamp_min(0.0))
                    )
                    if running_wrong is None:
                        running_wrong = wrong_proxy.clone()
                    else:
                        running_wrong += (wrong_proxy - running_wrong) * self.ema_alpha
                    sparsities = (2.0**running_wrong).clamp(max=vocab_size / 2)

                    soft_opt.data[:, :, forbidden_mask] = -1000.0
                    pre_sparse = soft_opt.data.clone()
                    soft_opt.data.copy_(
                        self._make_sparse_batched(soft_opt.data, sparsities, vocab_size)
                    )

                    step_cache: dict[tuple[int, ...], float] = {}
                    all_ids = pre_sparse.argmax(dim=-1)
                    score_candidates(all_ids, step_cache)
                    stale_steps = 0 if best.loss < previous_best else stale_steps + 1

                    if (
                        self.rounding_samples
                        and stale_steps >= self.stagnation_steps
                        and step_num - last_rounding_step >= self.rounding_interval
                    ):
                        last_rounding_step = step_num
                        before_round = best.loss
                        proposals = self._alternative_roundings(
                            soft_opt, all_ids, forbidden_mask, rounding_rng, tokenizer
                        )
                        score_candidates(proposals, step_cache)
                        if best.loss < before_round:
                            stale_steps = 0

                if (
                    self.refine_interval
                    and (step_num + 1) % self.refine_interval == 0
                    and archive
                    and vocab_size >= 2
                    and self._can_refine(refine_usage)
                ):
                    keys = list(archive)
                    parent_key = (
                        refine_key
                        if refine_key in archive
                        else keys[refine_cursor % len(keys)]
                    )
                    parent_loss = archive[parent_key]
                    parent = torch.tensor(parent_key, device=device, dtype=torch.long)
                    usage_before = self._budget_usage()
                    devices = [device] if device.type == "cuda" else []
                    try:
                        with torch.random.fork_rng(devices=devices):
                            grad_vocab = self.model.compute_grad_from_tokens(
                                candidate_trigger_ids=parent.unsqueeze(0),
                                loss_func=self.loss_func,
                                normalize_grads=False,
                            ).squeeze(0)
                            proposals = self._propose_refinement_substitutions(
                                parent, grad_vocab, forbidden_mask
                            )
                            score_candidates(proposals, step_cache)
                            measured = [
                                (
                                    tuple(row.tolist()),
                                    step_cache.get(tuple(row.tolist()), float("inf")),
                                )
                                for row in proposals
                            ]
                            improved = [
                                item
                                for item in measured
                                if math.isfinite(item[1]) and item[1] < parent_loss
                            ]
                            if improved:
                                refine_key = min(
                                    improved, key=lambda item: (item[1], item[0])
                                )[0]
                            else:
                                refine_key = None
                                refine_cursor += 1
                    finally:
                        refine_usage += max(0.0, self._budget_usage() - usage_before)

                self.log(
                    loss=best.loss,
                    trigger_str=best.trigger_str,
                    soft_loss=float(soft_losses.float().mean().item()),
                )
        finally:
            for handle in lsgm_handles:
                handle.remove()

        return best.to_result()
