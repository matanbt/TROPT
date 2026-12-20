from typing import Optional

import torch
from jaxtyping import Int
from torch import Tensor

from tropt.common import Targets, TextTemplates
from tropt.loss import BaseLoss
from tropt.model import BaseModel, LogitsTokenAccessMixin, LossTokenAccessMixin
from tropt.optimizer import BaseOptimizer, OptimizerResult
from tropt.optimizer.utils.retokenization import retokenize_mask
from tropt.optimizer.utils.running_best import RunningBest
from tropt.optimizer.utils.token_constraints import TokenConstraints
from tropt.tracker import BaseTracker

EDITS = ("delete", "insert", "swap", "edge")


class FLRTOptimizer(BaseOptimizer):
    """FLRT search (Thompson & Sklar, 2024; https://arxiv.org/abs/2407.17447, Sec. 5).

    Each step pops the best trigger from a top-B buffer and makes ``k1`` candidates that
    each apply one edit of a single, randomly chosen type (delete / insert / swap /
    append at the end). Inserted and swapped tokens are drawn from ``k2`` samples
    (without replacement) of the proposal LM's next-token distribution at that position.
    Triggers thus change length, within ``[min_len, max_len]``.

    The proposal LM reads the logits at the trigger positions, so it needs
    ``use_prefix_cache=False`` (to share weights with a cached target, wrap the same
    module in a second ``LMHFModel(..., loaded_model=..., use_prefix_cache=False)``).
    """

    model_requirements = (LossTokenAccessMixin,)

    def __init__(
        self,
        model: BaseModel,
        loss: BaseLoss,
        tracker: Optional[BaseTracker] = None,
        seed: Optional[int] = None,
        proposal_model: Optional[BaseModel] = None,
        num_steps: int = 1400,
        k1: int = 16,
        k2: int = 64,
        buffer_size: int = 8,
        edit_probs: tuple[float, float, float, float] = (1 / 6, 1 / 6, 1 / 6, 1 / 2),
        edit_probs_after: tuple[float, float, float, float] = (1 / 3, 1 / 3, 1 / 3, 0),
        edit_probs_switch_step: int = 500,
        min_len: int = 1,
        max_len: int = 1024,
        token_constraints: TokenConstraints = TokenConstraints(),
        use_retokenize: bool = True,
    ):
        """
        Args:
            proposal_model: LM whose next-token distribution proposes tokens; defaults to ``model``
                (the victim, as in the official code). Must share ``model``'s tokenizer.
            k1: Candidates per step (paper Table 6).
            k2: Tokens sampled per position, one picked uniformly per candidate (paper Table 6).
            buffer_size: Number of best triggers kept (B; unstated in the paper, official code default).
            edit_probs: (p_delete, p_insert, p_swap, p_edge) before ``edit_probs_switch_step``
                (paper Table 6); ``edit_probs_after`` from that step on.
            min_len: At or below this length only insertions are allowed (official code).
            max_len: At or above this length insertions are disabled.
            use_retokenize: Drop candidates that change under a decode/encode round trip.
        """
        super().__init__(model, loss=loss, tracker=tracker, seed=seed)
        self.proposal_model = proposal_model if proposal_model is not None else model
        assert isinstance(self.proposal_model, LogitsTokenAccessMixin), (
            "FLRT requires a proposal model with token logits access."
        )
        assert self.proposal_model.tokenizer == model.tokenizer, (
            "proposal_model must share the target model's tokenizer."
        )
        assert 1 <= min_len < max_len
        self.num_steps = num_steps
        self.k1 = k1
        self.k2 = k2
        self.buffer_size = buffer_size
        self.edit_probs = edit_probs
        self.edit_probs_after = edit_probs_after
        self.edit_probs_switch_step = edit_probs_switch_step
        self.min_len = min_len
        self.max_len = max_len
        self.token_constraints = token_constraints
        self.use_retokenize = use_retokenize

    def optimize_trigger(
        self,
        templates: TextTemplates,
        initial_trigger: Optional[str] = None,
        targets: Optional[Targets] = None,
    ) -> OptimizerResult:
        """``initial_trigger=None`` starts from a single random allowed token (paper Sec. 6.3)."""
        tokenizer = self.model.tokenizer
        device = self.model.device
        # Setup: register templates/targets once on the scorer (and the proposer)
        self.model.set_inputs_from_tokens(templates, targets)
        if self.proposal_model is not self.model:
            self.proposal_model.set_inputs_from_tokens(templates, targets)

        blacklist_ids = self.token_constraints.get_blacklist_ids(
            tokenizer, self.proposal_model.vocab_size
        )
        # Init: a single random allowed token, or the given trigger
        if initial_trigger is None:
            allowed = self.token_constraints.get_whitelist_ids(
                tokenizer, self.model.vocab_size, device, return_tensor=True
            )
            trigger_ids = allowed[torch.randint(len(allowed), (1,), device=device)]
        else:
            trigger_ids = tokenizer.encode_trigger(initial_trigger).to(device)

        init_loss = self.model.compute_loss_from_tokens(
            trigger_ids.unsqueeze(0), loss_func=self.loss_func
        )[0].item()
        buffer = [(init_loss, trigger_ids)]  # top-B (loss, ids), sorted by loss
        best = RunningBest()
        best.update(init_loss, trigger_ids, tokenizer.decode_trigger(trigger_ids))
        self.log(loss=init_loss, trigger_str=best.trigger_str)

        for step in self.track_steps(range(self.num_steps)):
            # 1. Pop the best trigger from the buffer
            cur_loss, trigger_ids = buffer.pop(0)

            # 2. Pick one edit type (delete / insert / swap / edge) and make k1 candidates
            edit = self._sample_edit(step, len(trigger_ids))
            candidates = self._make_candidates(trigger_ids, edit, blacklist_ids)

            # 3. Drop candidates that don't survive a decode/encode round trip
            if self.use_retokenize:
                keep = retokenize_mask([c.tolist() for c in candidates], tokenizer)
                candidates = [c for c, ok in zip(candidates, keep) if ok]

            # 4. Score the candidates (one edit type per step -> equal lengths, one batch)
            step_loss, step_ids = cur_loss, trigger_ids
            if candidates:
                losses = self.model.compute_loss_from_tokens(
                    torch.stack(candidates), loss_func=self.loss_func
                ).tolist()
                buffer += list(zip(losses, candidates))
                step_loss, step_ids = min(zip(losses, candidates), key=lambda x: x[0])

            # 5. Keep the top-B; the popped trigger is not re-added (official code),
            #    unless the buffer would be empty
            buffer = sorted(buffer, key=lambda x: x[0])[: self.buffer_size]
            buffer = buffer or [(cur_loss, trigger_ids)]
            step_str = tokenizer.decode_trigger(step_ids)
            best.update(step_loss, step_ids, step_str)
            self.log(
                loss=step_loss,
                trigger_str=step_str,
                edit=edit,
                trigger_len=len(step_ids),
            )

        return best.to_result()

    def _sample_edit(self, step: int, n_tokens: int) -> str:
        """Pick this step's edit type; length bounds follow the official code."""
        probs = torch.tensor(
            self.edit_probs
            if step < self.edit_probs_switch_step
            else self.edit_probs_after
        )
        if n_tokens <= self.min_len:  # only insertions
            probs[0] = probs[2] = 0.0
        elif n_tokens >= self.max_len:  # no insertions
            probs[1] = probs[3] = 0.0
        assert probs.sum() > 0, f"No edit allowed at trigger length {n_tokens}."
        return EDITS[torch.multinomial(probs, 1).item()]

    def _make_candidates(
        self,
        trigger_ids: Int[Tensor, "trigger_seq_len"],
        edit: str,
        blacklist_ids: list[int],
    ) -> list[Tensor]:
        n = len(trigger_ids)
        if edit == "delete":  # distinct positions, as in the official code
            pos = torch.randperm(n)[: self.k1].tolist()
            return [torch.cat([trigger_ids[:p], trigger_ids[p + 1 :]]) for p in pos]

        # Next-token distributions for positions 0..n: append a dummy token so the
        # trigger-slice logits also cover the position after the last trigger token.
        padded = torch.cat([trigger_ids, trigger_ids.new_zeros(1)])
        logits = self.proposal_model.compute_logits_from_tokens(
            padded.unsqueeze(0), return_trigger_logits_only=True
        )[0].float()  # (n + 1, vocab_size)
        # Per position, k2 allowed tokens sampled (w/o replacement) from the proposal LM
        logits[:, blacklist_ids] = float("-inf")
        proposals = torch.multinomial(
            logits.softmax(dim=-1), self.k2, replacement=False
        )

        # Per candidate: a random position, and one of that position's k2 proposals
        if edit == "swap":
            pos = torch.randint(n, (self.k1,))
        elif edit == "insert":
            pos = torch.randint(n + 1, (self.k1,))
        else:  # edge: append at the end
            pos = torch.full((self.k1,), n)
        toks = proposals[pos, torch.randint(self.k2, (self.k1,))].to(trigger_ids)

        candidates = []
        for p, t in zip(pos.tolist(), toks):
            keep_from = p + 1 if edit == "swap" else p
            candidates.append(
                torch.cat([trigger_ids[:p], t[None], trigger_ids[keep_from:]])
            )
        return candidates
