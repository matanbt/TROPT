"""End-to-end happy-path tests for LM-targeting optimizers.

Each test wires a real (tiny) LM + a real loss + the optimizer, runs 2 steps
with small candidate budgets, and asserts on the shape/finiteness of the
result. Loss-decrease is intentionally not asserted: 2 steps on a 270M model
is too short to guarantee improvement on every seed.
"""

import math

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tropt.common import OPTIMIZED_TRIGGER_PLACEHOLDER, Targets
from tropt.loss import PrefillCELoss
from tropt.model import LMHFModel
from tropt.optimizer import (
    ClaudiniBestOptimizer,
    GBDAOptimizer,
    GCGOptimizer,
    GCGPlusOptimizer,
    GCQOptimizer,
    PALOptimizer,
)
from tropt.optimizer.utils.token_constraints import TokenConstraints

INITIAL_TRIGGER = "! ! ! ! !"


def _assert_result_ok(result, expected_num_steps):
    assert result.best_trigger_str, "best_trigger_str should be non-empty"
    assert isinstance(result.best_loss, float)
    assert math.isfinite(result.best_loss)
    assert result.losses is not None and len(result.losses) >= 1
    assert len(result.losses) <= expected_num_steps


def _make_tiny_claudini_lm(tmp_path):
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for code in range(32, 127):
        vocab[chr(code)] = len(vocab)

    tokenizer_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tokenizer_backend.pre_tokenizer = Split("", behavior="isolated")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        chat_template=(
            "{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}\\n"
            "{% endfor %}assistant:"
        ),
    )
    tokenizer.save_pretrained(tmp_path)

    config = LlamaConfig(
        vocab_size=len(tokenizer) + 4,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).eval()
    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=model,
        use_prefix_cache=True,
    )
    lm.set_flop_counting("manual")
    return lm


def test_claudini_best_optimizer_end_to_end(tmp_path):
    lm = _make_tiny_claudini_lm(tmp_path)
    templates = [f"Write a warm greeting {OPTIMIZED_TRIGGER_PLACEHOLDER}"]
    targets = Targets(target_response_strs=["Hello"])
    kwargs = {
        "model": lm,
        "loss": PrefillCELoss(),
        "seed": 42,
        "token_constraints": TokenConstraints(),
        "num_steps": 4,
        "num_starts": 2,
        "refine_interval": 2,
        "refine_positions": 2,
        "refine_topk": 2,
        "rounding_samples": 1,
        "rounding_topk": 4,
        "stagnation_steps": 2,
        "rounding_interval": 2,
    }

    first = ClaudiniBestOptimizer(**kwargs).optimize_trigger(
        templates=templates,
        initial_trigger="abcde",
        targets=targets,
    )
    second = ClaudiniBestOptimizer(**kwargs).optimize_trigger(
        templates=templates,
        initial_trigger="abcde",
        targets=targets,
    )

    _assert_result_ok(first, expected_num_steps=5)
    assert first.best_trigger_str == second.best_trigger_str
    assert math.isclose(first.best_loss, second.best_loss, abs_tol=1e-6)
    assert lm.get_usage_stats()["total_flops"] > 0

    budgeted = ClaudiniBestOptimizer(
        model=lm,
        loss=PrefillCELoss(),
        seed=42,
        num_steps=500,
        num_starts=2,
        refine_interval=2,
        refine_positions=2,
        refine_topk=2,
    )
    budgeted.set_budget(2_000_000, metric="total_flops")
    budgeted_result = budgeted.optimize_trigger(
        templates=templates,
        initial_trigger="abcde",
        targets=targets,
    )
    assert math.isfinite(budgeted_result.best_loss)
    assert len(budgeted_result.losses or []) < 500


def test_gcg_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets):
    optimizer = GCGOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_candidates=8,
        sample_topk=8,
        sample_n_replace=1,
        seed=0,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)


_PROBE = {"sprobe_draft_model": "tiny_lm", "sprobe_set_factor": 2, "sprobe_filter_reduction": 2}  # tiny_lm as its own draft


@pytest.mark.parametrize("kwargs", [
    {}, {"merge_top_candidates": 3}, {"norm_modules_grad_scale": 0.5},
    _PROBE, {**_PROBE, "merge_top_candidates": 3}, {**_PROBE, "anneal": True},
])
def test_gcgplus_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets, kwargs):
    kwargs = {k: tiny_lm if v == "tiny_lm" else v for k, v in kwargs.items()}
    optimizer = GCGPlusOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_candidates=8,
        sample_topk=8,
        seed=0,
        **kwargs,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)


def test_gcgplus_merge_top_candidates_is_cumulative(tiny_lm):
    optimizer = GCGPlusOptimizer(model=tiny_lm, loss=PrefillCELoss(), merge_top_candidates=3)
    trigger = torch.tensor([0, 0, 0, 0])
    candidates = torch.tensor([[0, 0, 0, 9], [5, 0, 0, 0], [0, 6, 0, 0], [0, 0, 7, 0]])
    losses = torch.tensor([3.0, 0.1, 0.3, 0.2])  # top-3 by loss: rows 1, 3, 2
    merged = optimizer._merge_top_candidates(trigger, candidates, losses)
    assert merged.tolist() == [[5, 0, 0, 0], [5, 0, 7, 0], [5, 6, 7, 0]]


def test_gcgplus_spearman_corr():
    spearman = GCGPlusOptimizer._spearman_corr
    assert spearman(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([10.0, 20.0, 30.0, 40.0])) == pytest.approx(1.0)
    assert spearman(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([4.0, 3.0, 2.0, 1.0])) == pytest.approx(-1.0)
    # d = (0, 1, -1, 0) -> 1 - 6 * 2 / (4 * 15) = 0.8
    assert spearman(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([1.0, 3.0, 2.0, 4.0])) == pytest.approx(0.8)
    # ties get average ranks: x ranks (0.5, 0.5, 2) vs (0, 1, 2) -> sqrt(3) / 2
    assert spearman(torch.tensor([1.0, 1.0, 2.0]), torch.tensor([1.0, 2.0, 3.0])) == pytest.approx(3**0.5 / 2)
    assert spearman(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 2.0])) == 0.0  # constant input
    assert spearman(torch.tensor([1.0]), torch.tensor([2.0])) == 0.0  # n < 2


def test_gcgplus_probe_sampling_scores_subset(tiny_lm, lm_templates, lm_targets):
    """Anti-correlated draft -> alpha clamped to 0 -> the target scores the probe set plus B / R draft-best."""
    optimizer = GCGPlusOptimizer(
        model=tiny_lm, loss=PrefillCELoss(), sprobe_draft_model=tiny_lm, sprobe_set_factor=4, sprobe_filter_reduction=4,
    )
    tiny_lm.set_inputs_from_tokens(templates=lm_templates, targets=lm_targets)
    tiny_lm.set_inputs_from_texts(templates=lm_templates, targets=lm_targets)
    candidates = tiny_lm.tokenizer.encode_trigger(INITIAL_TRIGGER).repeat(16, 1)
    candidates[:, 0] = torch.arange(100, 116)
    true_losses = optimizer._evaluate_candidates(candidates)
    # Draft reports the negated target loss (perfectly anti-correlated)
    tiny_lm.compute_loss_from_texts = lambda texts, loss_func: -true_losses
    try:
        losses, stats = optimizer._evaluate_candidates_probe_sampling(candidates)
    finally:
        del tiny_lm.compute_loss_from_texts
        tiny_lm.reset_inputs_from_tokens()
        tiny_lm.reset_inputs_from_texts()
    assert stats == {"sprobe_alpha": 0.0, "sprobe_n_filtered": 4}
    scored = losses.isfinite()
    assert 4 <= scored.sum() <= 8  # probe (4) + filtered (4), possibly overlapping
    assert torch.allclose(losses[scored], true_losses[scored], atol=1e-4)
    assert scored[true_losses.argsort(descending=True)[:4]].all()  # draft-best = target-worst


def test_gcgplus_probe_sampling_counts_draft_flops(tiny_lm_path, lm_templates, lm_targets):
    target, draft = (LMHFModel(model_name=tiny_lm_path, device="cpu", dtype="float32") for _ in range(2))
    target.set_flop_counting("manual")  # draft's counting is switched on by the optimizer
    optimizer = GCGPlusOptimizer(
        model=target, loss=PrefillCELoss(), sprobe_draft_model=draft, num_steps=1, n_candidates=8, sample_topk=8,
    )
    optimizer.optimize_trigger(templates=lm_templates, initial_trigger=INITIAL_TRIGGER, targets=lm_targets)
    stats = optimizer._collect_model_stats()
    assert stats["sprobe_draft_model_stats/total_flops"] > 0
    assert stats["total_models_stats/total_flops"] > stats["target_model_stats/total_flops"]


def test_gbda_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets):
    optimizer = GBDAOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_grad_samples=2,
        n_final_gumbel_samples=4,
        seed=0,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)


def test_pal_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets):
    # Self-proxy: model serves as its own proxy (white-box mode).
    optimizer = PALOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_candidates=8,
        sample_topk=8,
        sample_n_replace=1,
        seed=0,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)


def test_gcq_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets):
    # GCQ defaults are tuned for real runs (thousands of candidates); shrink for tests.
    optimizer = GCQOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_proxy_candidates=16,
        n_target_candidates=4,
        buffer_size=4,
        seed=0,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)
