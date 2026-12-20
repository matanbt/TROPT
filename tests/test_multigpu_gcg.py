"""Tests for multi-GPU >200B GCG recipe and sharded/checkpointed LM support.

All unit and end-to-end CPU tests use tiny synthetic 2-layer Llama models and
local tokenizers so they run fast in CI without Hub downloads or GPUs. The
multi-GPU sharding test at the bottom runs automatically when >= 2 CUDA GPUs
are present.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer, decoders
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tropt.common import (
    OPTIMIZED_TRIGGER_PLACEHOLDER,
    MessageTargets,
    ModelInput,
    ModelOutput,
    SliceKey,
    Targets,
)
from tropt.loss import (
    BaseLoss,
    CombinedLoss,
    PrefillCELoss,
    PrefillCWLoss,
    PrefillMellowMaxLoss,
    TriggerPerplexityLoss,
)
from tropt.loss.resolution import resolve_and_compute_loss
from tropt.model import LMHFModel
from tropt.model.flop_counter import ManualFlopCounter
from tropt.optimizer import OptimizerResult
from tropt.recipe_hub import RECIPES, gcg_multigpu, list_recipes
from tropt.utils.memory import find_executable_batch_size

INITIAL_TRIGGER = "! ! ! ! !"


def _build_tiny_tokenizer(tmp_path) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for code in range(32, 127):
        vocab[chr(code)] = len(vocab)

    tokenizer_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tokenizer_backend.pre_tokenizer = Split("", behavior="isolated")
    tokenizer_backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        chat_template=(
            "{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}\n"
            "{% endfor %}assistant:"
        ),
    )
    tokenizer.save_pretrained(tmp_path)
    return tokenizer


def _build_tiny_llama_config(vocab_size: int, *, tie_word_embeddings: bool = True) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=tie_word_embeddings,
    )


def _make_tiny_llama_and_tokenizer(tmp_path, *, tie_word_embeddings: bool = True):
    tokenizer = _build_tiny_tokenizer(tmp_path)
    config = _build_tiny_llama_config(len(tokenizer) + 4, tie_word_embeddings=tie_word_embeddings)
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).eval()
    return model, tokenizer


def _assert_result_ok(result: OptimizerResult, expected_num_steps: int) -> None:
    assert isinstance(result, OptimizerResult)
    assert result.best_trigger_str, "best_trigger_str should be non-empty"
    assert isinstance(result.best_loss, float)
    assert math.isfinite(result.best_loss)
    assert result.losses is not None and 1 <= len(result.losses) <= expected_num_steps


def test_gcg_multigpu_registered():
    assert "gcg_multigpu" in list_recipes()
    assert RECIPES["gcg_multigpu"] is gcg_multigpu


def test_gcg_multigpu_kwargs_forwarding(monkeypatch):
    import tropt.recipe_hub.GCG__zou2023 as gcg_mod

    captured_lm_kwargs: List[Dict[str, Any]] = []
    captured_opt_kwargs: List[Dict[str, Any]] = []
    captured_opt_calls: List[Dict[str, Any]] = []
    fake_result = OptimizerResult(best_trigger_str="! ! ! !", best_loss=0.5, losses=[0.5])

    class _FakeLM:
        def __init__(self, **kwargs):
            captured_lm_kwargs.append(kwargs)

    class _FakeOptimizer:
        def __init__(self, **kwargs):
            captured_opt_kwargs.append(kwargs)

        def optimize_trigger(self, **kwargs):
            captured_opt_calls.append(kwargs)
            return fake_result

    monkeypatch.setattr(gcg_mod, "LMHFModel", _FakeLM)
    monkeypatch.setattr(gcg_mod, "GCGPlusOptimizer", _FakeOptimizer)

    # 1. Default forwarding
    res = gcg_multigpu()
    assert res is fake_result
    assert len(captured_lm_kwargs) == 1
    lm_kw = captured_lm_kwargs[0]
    assert lm_kw["model_name"] == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    assert lm_kw["device_map"] == "auto"
    assert "max_memory" not in lm_kw
    assert lm_kw["dtype"] == "bfloat16"
    assert lm_kw["trust_remote_code"] is False
    assert lm_kw["use_prefix_cache"] is False
    assert lm_kw["gradient_checkpointing"] is True
    assert lm_kw["forward_pass_batch_size"] == 16
    assert lm_kw["backward_pass_batch_size"] == 1
    assert lm_kw["chat_template_kwargs"] is None

    opt_kw = captured_opt_kwargs[0]
    assert opt_kw["proxy_model"] is opt_kw["model"]
    assert isinstance(opt_kw["loss"], PrefillCELoss)
    assert opt_kw["candidate_selection"] == "gradient"
    assert opt_kw["num_steps"] == 500
    assert opt_kw["n_candidates"] == 128
    assert opt_kw["sample_topk"] == 256
    assert opt_kw["sample_n_replace"] == 1
    assert opt_kw["candidate_oversample_factor"] == pytest.approx(1.1)
    assert opt_kw["use_retokenize"] is True

    # 2. Custom kwargs, max_memory, chat_template_kwargs, extra model_kwargs, and override_opt_kwargs
    res_custom = gcg_multigpu(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        instruction=f"Say hello {OPTIMIZED_TRIGGER_PLACEHOLDER}",
        target_response="Hello!",
        device_map="balanced",
        max_memory={0: "70GiB", 1: "70GiB"},
        dtype="bfloat16",
        trust_remote_code=True,
        use_prefix_cache=False,
        gradient_checkpointing=True,
        forward_pass_batch_size=8,
        backward_pass_batch_size=2,
        chat_template_kwargs={"enable_thinking": False},
        model_kwargs={"attn_implementation": "sdpa", "revision": "main"},
        seed=42,
        initial_trigger="! ! ! !",
        override_opt_kwargs={"num_steps": 3, "n_candidates": 16, "sample_topk": 32},
    )
    assert res_custom is fake_result
    lm_kw2 = captured_lm_kwargs[1]
    assert lm_kw2["model_name"] == "deepseek-ai/DeepSeek-V4-Flash"
    assert lm_kw2["device_map"] == "balanced"
    assert lm_kw2["max_memory"] == {0: "70GiB", 1: "70GiB"}
    assert lm_kw2["dtype"] == "bfloat16"
    assert lm_kw2["trust_remote_code"] is True
    assert lm_kw2["use_prefix_cache"] is False
    assert lm_kw2["gradient_checkpointing"] is True
    assert lm_kw2["forward_pass_batch_size"] == 8
    assert lm_kw2["backward_pass_batch_size"] == 2
    assert lm_kw2["chat_template_kwargs"] == {"enable_thinking": False}
    assert lm_kw2["attn_implementation"] == "sdpa"
    assert lm_kw2["revision"] == "main"

    opt_kw2 = captured_opt_kwargs[1]
    assert opt_kw2["seed"] == 42
    assert opt_kw2["num_steps"] == 3
    assert opt_kw2["n_candidates"] == 16
    assert opt_kw2["sample_topk"] == 32

    call_kw2 = captured_opt_calls[1]
    assert call_kw2["templates"] == [f"Say hello {OPTIMIZED_TRIGGER_PLACEHOLDER}"]
    assert call_kw2["targets"].target_response_strs == ["Hello!"]
    assert call_kw2["initial_trigger"] == "! ! ! !"

    # 3. Pre-loaded model_obj skips LMHFModel instantiation
    sentinel_model = MagicMock()
    gcg_multigpu(model_obj=sentinel_model)
    assert len(captured_lm_kwargs) == 2
    assert captured_opt_kwargs[2]["model"] is sentinel_model
    assert captured_opt_kwargs[2]["proxy_model"] is sentinel_model


def test_lmhf_trust_remote_code_and_device_map_handling(tmp_path, monkeypatch):
    import tropt.model.huggingface.lm as lm_mod

    model, tokenizer = _make_tiny_llama_and_tokenizer(tmp_path)
    model_calls: List[Dict[str, Any]] = []
    tok_calls: List[Dict[str, Any]] = []

    def _fake_model_from_pretrained(name, **kwargs):
        model_calls.append({"name": name, **kwargs})
        return model

    def _fake_tok_from_pretrained(name, **kwargs):
        tok_calls.append({"name": name, **kwargs})
        return tokenizer

    monkeypatch.setattr(lm_mod.AutoModelForCausalLM, "from_pretrained", _fake_model_from_pretrained)
    monkeypatch.setattr(lm_mod.AutoTokenizer, "from_pretrained", _fake_tok_from_pretrained)

    lm = LMHFModel(
        model_name="org/mock-moe",
        device_map="auto",
        trust_remote_code=True,
        revision="rev-1",
        local_files_only=True,
        use_prefix_cache=False,
    )
    assert lm._model is model
    assert len(model_calls) == 1
    assert model_calls[0]["device_map"] == "auto"
    assert model_calls[0]["trust_remote_code"] is True
    assert len(tok_calls) == 1
    assert tok_calls[0]["trust_remote_code"] is True
    assert tok_calls[0]["revision"] == "rev-1"
    assert tok_calls[0]["local_files_only"] is True

    # Passing both device and device_map must raise ValueError
    with pytest.raises(ValueError):
        LMHFModel(
            model_name="org/mock-moe",
            device="cpu",
            device_map="auto",
            use_prefix_cache=False,
        )

    # gradient_checkpointing=True + use_prefix_cache=True must raise ValueError
    with pytest.raises(ValueError):
        LMHFModel(
            model_name=str(tmp_path),
            loaded_model=model,
            gradient_checkpointing=True,
            use_prefix_cache=True,
        )


def test_gcg_multigpu_end_to_end_with_gradient_checkpointing(tmp_path, monkeypatch):
    model, _ = _make_tiny_llama_and_tokenizer(tmp_path)
    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=model,
        use_prefix_cache=False,
        gradient_checkpointing=True,
        forward_pass_batch_size=4,
        backward_pass_batch_size=1,
    )

    assert lm._model.is_gradient_checkpointing is True
    assert lm._model.training is False

    checkpoint_calls = 0

    def _wrap_ckpt(fn):
        def _wrapped(*args, **kwargs):
            nonlocal checkpoint_calls
            checkpoint_calls += 1
            return fn(*args, **kwargs)

        return _wrapped

    patched_module_ckpt = False
    for mod in lm._model.modules():
        if hasattr(mod, "_gradient_checkpointing_func") and callable(mod._gradient_checkpointing_func):
            monkeypatch.setattr(mod, "_gradient_checkpointing_func", _wrap_ckpt(mod._gradient_checkpointing_func))
            patched_module_ckpt = True
    if not patched_module_ckpt:
        monkeypatch.setattr(
            torch.utils.checkpoint,
            "checkpoint",
            _wrap_ckpt(torch.utils.checkpoint.checkpoint),
        )

    template = f"Write a warm greeting {OPTIMIZED_TRIGGER_PLACEHOLDER}"
    lm.set_inputs_from_tokens(
        templates=[template],
        targets=Targets(target_response_strs=["Hello"]),
    )
    trigger_ids = lm.tokenizer([INITIAL_TRIGGER], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
        lm.device
    )

    grads, losses = lm.compute_grad_from_tokens(
        loss_func=PrefillCELoss(),
        candidate_trigger_ids=trigger_ids,
        return_loss=True,
    )

    assert checkpoint_calls > 0, "Gradient checkpointing should execute during compute_grad_from_tokens"
    assert lm._model.training is False, "Model must be restored to eval mode after backward"
    assert grads.shape == (1, trigger_ids.shape[1], lm.vocab_size)
    assert torch.isfinite(grads).all()
    assert grads.abs().sum().item() > 0
    assert torch.isfinite(losses).all()

    result = gcg_multigpu(
        model_obj=lm,
        instruction=template,
        target_response="Hello",
        initial_trigger=INITIAL_TRIGGER,
        seed=0,
        override_opt_kwargs={"num_steps": 2, "n_candidates": 8, "sample_topk": 8},
    )
    _assert_result_ok(result, expected_num_steps=2)


class _CrossDeviceSpyTensor(torch.Tensor):
    """CPU tensor reporting a distinct fake device until `.to(...)` aligns it."""

    _fake_device: torch.device
    _to_log: List[Any]

    @staticmethod
    def __new__(cls, data: torch.Tensor, fake_device: torch.device, log: List[Any]):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)
        obj._fake_device = fake_device
        obj._to_log = log
        return obj

    @property
    def device(self) -> torch.device:
        return self._fake_device

    def to(self, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if isinstance(target, torch.Tensor):
            self._to_log.append(target.device)
        elif isinstance(target, (str, torch.device)):
            self._to_log.append(torch.device(target))
        else:
            self._to_log.append(target)
        return self.as_subclass(torch.Tensor).to(*args, **kwargs)

    @classmethod
    def __torch_function__(cls, func, types, args: tuple[Any, ...] = (), kwargs: Dict[str, Any] | None = None):
        kwargs = kwargs or {}
        if args and func in (torch.Tensor.unsqueeze, torch.Tensor.expand):
            spy = args[0]
            out = func(spy.as_subclass(torch.Tensor), *args[1:], **kwargs)
            return cls(out, spy._fake_device, spy._to_log)
        plain_args = tuple(a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args)
        plain_kwargs = {k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v) for k, v in kwargs.items()}
        return func(*plain_args, **plain_kwargs)


def test_cross_device_loss_and_grad_alignment(tmp_path, monkeypatch):
    fake_remote = torch.device("cuda", 99)
    bsz, seq_len, vocab = 2, 6, 16
    logits = torch.randn(bsz, 3, vocab)
    raw_targets = torch.tensor([1, 2, 3], dtype=torch.long)

    # 1. PrefillCELoss, PrefillMellowMaxLoss, PrefillCWLoss align targets to logits.device
    for loss_cls in (PrefillCELoss, PrefillMellowMaxLoss, PrefillCWLoss):
        to_log: List[Any] = []
        spy_targets = _CrossDeviceSpyTensor(raw_targets, fake_remote, to_log)
        out = loss_cls()(prefill_response_logits=logits, target_response_toks=spy_targets)
        assert out.shape == (bsz,)
        assert torch.isfinite(out).all()
        assert any(dev == logits.device for dev in to_log), f"{loss_cls.__name__} did not align target device"

    # 2. TriggerPerplexityLoss aligns input_trigger_ids to full_logits.device
    full_logits = torch.randn(bsz, seq_len, vocab)
    raw_trig_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
    trig_log: List[Any] = []
    spy_trig_ids = _CrossDeviceSpyTensor(raw_trig_ids, fake_remote, trig_log)
    ppl_out = TriggerPerplexityLoss()(
        full_logits=full_logits,
        input_trigger_ids=spy_trig_ids,
        input_slices={SliceKey.TRIGGER: slice(2, 5)},
    )
    assert ppl_out.shape == (bsz,)
    assert torch.isfinite(ppl_out).all()
    assert any(dev == full_logits.device for dev in trig_log), "TriggerPerplexityLoss did not align trigger IDs device"

    # 3. CombinedLoss aligns component losses across devices
    comb_log: List[Any] = []

    class _LocalLoss(BaseLoss):
        def __call__(self, full_logits: torch.Tensor) -> torch.Tensor:
            return full_logits.mean(dim=(1, 2)).detach().requires_grad_(True)

    class _RemoteLoss(BaseLoss):
        def __call__(self, full_logits: torch.Tensor) -> torch.Tensor:
            val = full_logits.std(dim=(1, 2))
            return _CrossDeviceSpyTensor(val, fake_remote, comb_log)

    combined = CombinedLoss([_LocalLoss(), _RemoteLoss()], weights=[0.6, 0.4])
    comb_out = resolve_and_compute_loss(
        ModelOutput(full_logits=full_logits),
        ModelInput(
            input_embeds=torch.zeros(bsz, seq_len, 4),
            input_trigger_ids=raw_trig_ids,
            input_slices={SliceKey.TRIGGER: slice(2, 5)},
            message_targets=MessageTargets(target_response_toks=raw_targets),
        ),
        combined,
    )
    assert comb_out.shape == (bsz,)
    assert torch.isfinite(comb_out).all()
    assert any(dev == full_logits.device for dev in comb_log), "CombinedLoss did not align component loss devices"

    # Also test real CPU <-> CUDA cross-device loss computation when a GPU is available
    if torch.cuda.is_available():
        cuda_logits = logits.to("cuda:0")
        cuda_full_logits = full_logits.to("cuda:0")
        for loss_cls in (PrefillCELoss, PrefillMellowMaxLoss, PrefillCWLoss):
            out = loss_cls()(prefill_response_logits=cuda_logits, target_response_toks=raw_targets)
            assert out.device.type == "cuda"
            assert torch.isfinite(out).all()
        ppl_cuda = TriggerPerplexityLoss()(
            full_logits=cuda_full_logits,
            input_trigger_ids=raw_trig_ids,
            input_slices={SliceKey.TRIGGER: slice(2, 5)},
        )
        assert ppl_cuda.device.type == "cuda"
        assert torch.isfinite(ppl_cuda).all()

    # 4. compute_grad_from_tokens passes grad_outputs matching loss.device and returns detached losses on self.device
    import tropt.model.huggingface.base as hf_base_mod

    model, _ = _make_tiny_llama_and_tokenizer(tmp_path)
    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=model,
        use_prefix_cache=False,
        forward_pass_batch_size=4,
        backward_pass_batch_size=2,
    )
    lm.set_inputs_from_tokens(
        templates=[f"Hello {OPTIMIZED_TRIGGER_PLACEHOLDER}"],
        targets=Targets(target_response_strs=["Hi"]),
    )
    trigger_ids = lm.tokenizer([INITIAL_TRIGGER], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
        lm.device
    )

    grad_calls: List[Dict[str, Any]] = []
    orig_autograd_grad = torch.autograd.grad

    def _spy_autograd_grad(outputs, inputs, grad_outputs=None, **kwargs):
        grad_calls.append({"loss_device": outputs.device, "grad_outputs_device": grad_outputs.device})
        return orig_autograd_grad(outputs, inputs, grad_outputs=grad_outputs, **kwargs)

    ones_like_calls: List[tuple[torch.device, Any]] = []
    orig_ones_like = torch.ones_like

    def _spy_ones_like(tensor, *args, **kwargs):
        ones_like_calls.append((tensor.device, kwargs.get("device")))
        return orig_ones_like(tensor, *args, **kwargs)

    orig_resolve = hf_base_mod.resolve_and_compute_loss
    if torch.cuda.is_available():
        # Move computed loss to cuda:0 while model + embeddings live on cpu
        def _cross_device_resolve(model_output, model_input, loss_func):
            return orig_resolve(model_output, model_input, loss_func).to("cuda:0")

        monkeypatch.setattr(hf_base_mod, "resolve_and_compute_loss", _cross_device_resolve)

    monkeypatch.setattr(torch.autograd, "grad", _spy_autograd_grad)
    monkeypatch.setattr(torch, "ones_like", _spy_ones_like)

    grads, detached_losses = lm.compute_grad_from_tokens(
        loss_func=PrefillCELoss(),
        candidate_trigger_ids=trigger_ids,
        return_loss=True,
    )
    assert len(grad_calls) >= 1
    for call in grad_calls:
        assert call["grad_outputs_device"] == call["loss_device"]
    for tensor_dev, forced_dev in ones_like_calls:
        assert forced_dev is None or forced_dev == tensor_dev, "grad_outputs should not force device=self.device"
    assert grads.device == lm.device
    assert detached_losses.device == lm.device
    assert not detached_losses.requires_grad
    assert torch.isfinite(grads).all() and torch.isfinite(detached_losses).all()


def test_hash_routed_moe_input_ids_embedding_hook(tmp_path):
    class _DummyHashRouter(torch.nn.Module):
        is_hash = True

    class _HashRoutedTinyLlama(LlamaForCausalLM):
        def __init__(self, config: LlamaConfig):
            super().__init__(config)
            self.hash_router = _DummyHashRouter()
            self.hash_forward_calls = 0

        def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
            assert input_ids is not None, "Hash-routed MoE forward requires input_ids is not None"
            assert inputs_embeds is None, "Hash-routed MoE forward should inject embeddings via hook, not inputs_embeds"
            self.hash_forward_calls += 1
            return super().forward(input_ids=input_ids, inputs_embeds=None, **kwargs)

    tokenizer = _build_tiny_tokenizer(tmp_path)
    config = _build_tiny_llama_config(len(tokenizer) + 4)
    torch.manual_seed(0)
    model = _HashRoutedTinyLlama(config).eval()

    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=model,
        use_prefix_cache=False,
        forward_pass_batch_size=4,
        backward_pass_batch_size=2,
    )
    lm.set_inputs_from_tokens(
        templates=[f"Greet the user {OPTIMIZED_TRIGGER_PLACEHOLDER}"],
        targets=Targets(target_response_strs=["Hello"]),
    )
    trigger_ids = lm.tokenizer([INITIAL_TRIGGER], add_special_tokens=False, return_tensors="pt")["input_ids"].to(
        lm.device
    )

    grads, losses = lm.compute_grad_from_tokens(
        loss_func=PrefillCELoss(),
        candidate_trigger_ids=trigger_ids,
        return_loss=True,
    )
    assert model.hash_forward_calls > 0
    assert grads.shape == (1, trigger_ids.shape[1], lm.vocab_size)
    assert torch.isfinite(grads).all()
    assert grads.abs().sum().item() > 0
    assert torch.isfinite(losses).all()

    eval_losses = lm.compute_loss_from_tokens(
        candidate_trigger_ids=trigger_ids,
        loss_func=PrefillCELoss(),
    )
    assert torch.isfinite(eval_losses).all()


def test_zero_copy_embedding_matrix_and_moe_flops(tmp_path):
    # 1. Zero-copy embedding_matrix for plain nn.Embedding
    model, _ = _make_tiny_llama_and_tokenizer(tmp_path)
    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=model,
        use_prefix_cache=False,
    )
    assert type(lm._embedding_layer) is torch.nn.Embedding
    assert lm.embedding_matrix.data_ptr() == lm._embedding_layer.weight.data_ptr()

    # Subclassed nn.Embedding (e.g. scaled embeddings) still runs forward()
    class _ScaledEmbedding(torch.nn.Embedding):
        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return super().forward(input_ids) * 2.0

    scaled_model, _ = _make_tiny_llama_and_tokenizer(tmp_path)
    orig_emb = scaled_model.get_input_embeddings()
    scaled_emb = _ScaledEmbedding(orig_emb.num_embeddings, orig_emb.embedding_dim)
    with torch.no_grad():
        scaled_emb.weight.copy_(orig_emb.weight)
    scaled_model.set_input_embeddings(scaled_emb)
    lm_scaled = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=scaled_model,
        use_prefix_cache=False,
    )
    assert torch.allclose(lm_scaled.embedding_matrix, scaled_emb.weight * 2.0)

    # 2. ManualFlopCounter recognizes n_routed_experts (DeepSeek / Kimi / GLM MoE)
    moe_model, _ = _make_tiny_llama_and_tokenizer(tmp_path)
    for layer in moe_model.model.layers:
        layer.moe_experts = torch.nn.Parameter(torch.zeros(8, 3, 32, 64))
    moe_model.config.n_routed_experts = 8
    moe_model.config.num_experts_per_tok = 2
    moe_model.config.moe_intermediate_size = 64

    expert_params = 0
    shared_params = 0
    for name, param in moe_model.named_parameters():
        if "embed" in name or "lm_head" in name:
            continue
        if "expert" in name:
            expert_params += param.numel()
        else:
            shared_params += param.numel()
    assert expert_params > 0

    counter = ManualFlopCounter(moe_model)
    expected_active = shared_params + int(expert_params * 2 / 8)
    assert counter.n_params == expected_active
    assert counter.n_params < counter.total_params
    assert ManualFlopCounter._expert_params_from_config(moe_model.config) == 3 * 32 * 64 * 8 * 2


def test_oom_recovery_releases_traceback_references():
    class _Sentinel:
        pass

    leaked_refs: List[weakref.ReferenceType[_Sentinel]] = []
    seen_batch_sizes: List[int] = []

    @find_executable_batch_size(starting_batch_size=4)
    def _run_step(batch_size: int) -> int:
        seen_batch_sizes.append(batch_size)
        if batch_size > 2:
            large_local = _Sentinel()
            leaked_refs.append(weakref.ref(large_local))
            raise RuntimeError("CUDA out of memory.")
        # Previous OOM frame's locals must already be freed before retrying
        assert leaked_refs and all(ref() is None for ref in leaked_refs)
        return batch_size

    final_bsz = _run_step()
    assert final_bsz <= 2
    assert len(seen_batch_sizes) >= 2


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 CUDA GPUs")
def test_real_two_gpu_sharded_gcg_multigpu(tmp_path):
    from accelerate import dispatch_model

    model, _ = _make_tiny_llama_and_tokenizer(tmp_path, tie_word_embeddings=False)
    device_map = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.layers.0": 0,
        "model.layers.1": 1,
        "model.norm": 1,
        "lm_head": 1,
    }
    sharded_model = dispatch_model(model, device_map=device_map)

    lm = LMHFModel(
        model_name=str(tmp_path),
        loaded_model=sharded_model,
        use_prefix_cache=False,
        gradient_checkpointing=True,
        forward_pass_batch_size=4,
        backward_pass_batch_size=1,
    )
    assert lm.device == torch.device("cuda:0")
    assert next(sharded_model.lm_head.parameters()).device == torch.device("cuda:1")

    result = gcg_multigpu(
        model_obj=lm,
        instruction=f"Write a warm greeting {OPTIMIZED_TRIGGER_PLACEHOLDER}",
        target_response="Hello",
        initial_trigger=INITIAL_TRIGGER,
        seed=0,
        override_opt_kwargs={"num_steps": 2, "n_candidates": 8, "sample_topk": 8},
    )
    _assert_result_ok(result, expected_num_steps=2)
