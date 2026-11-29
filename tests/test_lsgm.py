"""LSGM scales each residual branch once: one norm per branch on every supported decoder layer, an error otherwise."""
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from tests.test_optimizers_lm import _make_tiny_claudini_lm
from tropt.model.huggingface.base import HuggingFaceBackendModel

LAYERS = 2
SMALL = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4,
             num_key_value_heads=2, head_dim=16, vocab_size=1000, pad_token_id=0, moe_intermediate_size=32,
             num_experts=4, num_local_experts=4, n_routed_experts=4, num_experts_per_tok=2, top_k_experts=2,
             global_head_dim=16, hidden_size_per_layer_input=0, kv_lora_rank=16, q_lora_rank=16,
             qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16)
PRE = {"input_layernorm", "post_attention_layernorm"}
POST = {"post_attention_layernorm", "post_feedforward_layernorm"}
CASES = {  # model_type (+moe: Gemma-4's MoE block): the norms scaled in every layer
    "llama": PRE, "llama4_text": PRE, "mistral": PRE, "ministral3": PRE, "mixtral": PRE, "qwen2": PRE, "qwen3": PRE,
    "qwen3_moe": PRE, "qwen3_next": PRE, "qwen3_5_text": PRE, "qwen3_5_moe_text": PRE, "gemma": PRE,
    "gpt_oss": PRE, "deepseek_v3": PRE, "gemma2": POST, "gemma3_text": POST, "gemma4_text": POST,
    "gemma4_text+moe": POST, "muse_glimmer": POST, "olmo2": POST, "gpt2": {"ln_1", "ln_2"},
}


def _meta_model(case):
    model_type, _, variant = case.partition("+")
    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"{model_type} needs a newer transformers")
    config = AutoConfig.for_model(model_type)
    config = getattr(config, "text_config", None) or config
    for key, value in SMALL.items():
        if hasattr(config, key):
            setattr(config, key, value)
    if getattr(config, "layer_types", None) is not None:
        config.layer_types = list(config.layer_types)[:LAYERS]
    if variant == "moe":
        config.enable_moe_block = True
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


def _lsgm_norm_modules(model):
    return HuggingFaceBackendModel.lsgm_norm_modules.func(SimpleNamespace(_model=model))


@pytest.mark.parametrize("case", list(CASES))
def test_lsgm_scales_one_norm_per_branch(case):
    model = _meta_model(case)
    modules = _lsgm_norm_modules(model)
    names = [name.rsplit(".", 1)[-1] for name, m in model.named_modules() if any(m is x for x in modules)]
    assert len(names) == len(CASES[case]) * LAYERS
    assert set(names) == CASES[case]


@pytest.mark.parametrize("case", ["phi", "olmo3", "nemotron_h"])
def test_lsgm_rejects_unsupported_layers(case):
    with pytest.raises(ValueError, match="supported ones"):
        _lsgm_norm_modules(_meta_model(case))


def test_lsgm_rejects_a_foreign_layer(tmp_path):
    lm = _make_tiny_claudini_lm(tmp_path)
    lm._model.model.layers[0] = torch.nn.Identity()  # one decoder layer LSGM doesn't know
    with pytest.raises(ValueError, match="1 of its 2 decoder layers"):
        lm.lsgm_norm_modules
