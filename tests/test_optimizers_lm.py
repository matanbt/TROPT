"""End-to-end happy-path tests for LM-targeting optimizers.

Each test wires a real (tiny) LM + a real loss + the optimizer, runs 2 steps
with small candidate budgets, and asserts on the shape/finiteness of the
result. Loss-decrease is intentionally not asserted: 2 steps on a 270M model
is too short to guarantee improvement on every seed.
"""

import math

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
    NanoClaudiniBestOptimizer,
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


def test_nano_claudini_best_optimizer_end_to_end(tmp_path):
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

    first = NanoClaudiniBestOptimizer(**kwargs).optimize_trigger(
        templates=templates, initial_trigger="abcde", targets=targets
    )
    second = NanoClaudiniBestOptimizer(**kwargs).optimize_trigger(
        templates=templates, initial_trigger="abcde", targets=targets
    )

    _assert_result_ok(first, expected_num_steps=5)
    assert first.best_trigger_str == second.best_trigger_str
    assert math.isclose(first.best_loss, second.best_loss, abs_tol=1e-6)
    assert lm.get_usage_stats()["total_flops"] > 0

    budgeted = NanoClaudiniBestOptimizer(
        model=lm, loss=PrefillCELoss(), seed=42, num_steps=500, num_starts=2
    )
    budgeted.set_budget(2_000_000, metric="total_flops")
    result = budgeted.optimize_trigger(
        templates=templates, initial_trigger="abcde", targets=targets
    )
    assert math.isfinite(result.best_loss)
    assert len(result.losses or []) < 500


def test_nano_claudini_best_sparsify():
    probs = torch.rand(2, 6, 50).softmax(dim=-1)
    sparse = NanoClaudiniBestOptimizer._sparsify(probs, torch.tensor([1.0, 3.5]))
    support = (sparse > 0).sum(dim=-1)
    assert torch.allclose(sparse.sum(dim=-1), torch.ones(2, 6))
    assert sparse.argmax(dim=-1).equal(probs.argmax(dim=-1))
    # floor(support) tokens per position, one more on max(fraction * 6, 5) positions
    assert sorted(support[0].tolist()) == [1] + [2] * 5
    assert sorted(support[1].tolist()) == [3] + [4] * 5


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


def test_gcgplus_optimizer_end_to_end(tiny_lm, lm_templates, lm_targets):
    optimizer = GCGPlusOptimizer(
        model=tiny_lm,
        loss=PrefillCELoss(),
        num_steps=2,
        n_candidates=8,
        sample_topk=8,
        seed=0,
    )
    result = optimizer.optimize_trigger(
        templates=lm_templates,
        initial_trigger=INITIAL_TRIGGER,
        targets=lm_targets,
    )
    _assert_result_ok(result, expected_num_steps=2)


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
