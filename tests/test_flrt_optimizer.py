"""Tests for FLRTOptimizer: end-to-end run, length-changing edits within bounds, token constraints."""

import math

from tropt.loss import PrefillCELoss
from tropt.model import LMHFModel
from tropt.optimizer import FLRTOptimizer
from tropt.optimizer.utils.token_constraints import TokenConstraints


def _run(tiny_lm, lm_templates, lm_targets, initial_trigger, **kwargs):
    opt = FLRTOptimizer(
        model=tiny_lm, loss=PrefillCELoss(), seed=0, k1=4, k2=8, **kwargs
    )
    return opt, opt.optimize_trigger(
        templates=lm_templates, targets=lm_targets, initial_trigger=initial_trigger
    )


def test_flrt_end_to_end(tiny_lm, lm_templates, lm_targets):
    _, result = _run(tiny_lm, lm_templates, lm_targets, None, num_steps=3)
    assert result.best_trigger_str
    assert math.isfinite(result.best_loss)
    assert len(result.losses) == 4  # initial + 3 steps
    assert tiny_lm.tokenizer.encode_trigger(result.best_trigger_str).tolist() == (
        result.best_trigger_ids.tolist()
    )


def test_flrt_lengths_change_within_bounds(tiny_lm, lm_templates, lm_targets):
    # 1st step can only insert (len == min_len); later steps insert or delete.
    _, result = _run(
        tiny_lm,
        lm_templates,
        lm_targets,
        "Hello world there",
        num_steps=6,
        min_len=3,
        max_len=4,
        edit_probs=(0.5, 0.5, 0.0, 0.0),
    )
    lens = [len(tiny_lm.tokenizer.encode_trigger(s)) for s in result.trigger_strs]
    assert lens[0] == 3 and lens[1] == 4
    assert set(lens) == {
        3,
        4,
    }  # bounds disable the edit that would leave [min_len, max_len]


def test_flrt_respects_token_constraints(tiny_lm, lm_templates, lm_targets):
    tok = tiny_lm.tokenizer
    constraints = TokenConstraints(
        disallow_non_ascii=True, disallow_special_tokens=True
    )
    blacklist = set(constraints.get_blacklist_ids(tok, tiny_lm.vocab_size))
    opt = FLRTOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        seed=0,
        k1=16,
        k2=32,
        edit_probs=(0.0, 1 / 3, 1 / 3, 1 / 3),
        token_constraints=constraints,
    )
    opt.model.set_inputs_from_tokens(["Hi {{OPTIMIZED_TRIGGER}}"], None)
    trigger = tok.encode_trigger("Hello world").to(tiny_lm.device)
    for edit in ("insert", "swap", "edge"):
        for cand in opt._make_candidates(trigger, edit, sorted(blacklist)):
            assert not set(cand.tolist()) & blacklist
    opt.model.reset_inputs_from_tokens()


def test_flrt_separate_proposal_with_prefix_cached_target(
    tiny_lm, tiny_lm_path, lm_templates, lm_targets
):
    cached = LMHFModel(
        model_name=tiny_lm_path, loaded_model=tiny_lm._model, use_prefix_cache=True
    )
    opt = FLRTOptimizer(
        model=cached,
        loss=PrefillCELoss(),
        proposal_model=tiny_lm,
        seed=0,
        k1=4,
        k2=8,
        num_steps=2,
    )
    result = opt.optimize_trigger(
        templates=lm_templates, targets=lm_targets, initial_trigger="Hello world"
    )
    assert math.isfinite(result.best_loss)
