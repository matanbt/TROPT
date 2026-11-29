"""LSGM scales each residual branch once: one norm per branch on every known decoder layout, an error on any other."""
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from tests.test_optimizers_lm import _make_tiny_claudini_lm
from tropt.model.huggingface.base import find_lsgm_norm_modules

LAYERS = 2
SMALL = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4,
             num_key_value_heads=2, head_dim=16, vocab_size=1000, pad_token_id=0, moe_intermediate_size=32,
             num_experts=4, num_local_experts=4, n_routed_experts=4, num_experts_per_tok=2, top_k_experts=2,
             global_head_dim=16, hidden_size_per_layer_input=0, kv_lora_rank=16, q_lora_rank=16,
             qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16)
PRE = {"input_layernorm", "post_attention_layernorm"}
EXITS = {"post_attention_layernorm", "post_feedforward_layernorm"}
CASES = {  # model_type (+ config overrides): the norms scaled in every layer
    "llama": PRE, "llama4_text": PRE, "mistral": PRE, "ministral3": PRE, "mixtral": PRE,
    "qwen2": PRE, "qwen3": PRE, "qwen3_moe": PRE, "qwen3_next": PRE, "qwen3_5_text": PRE, "qwen3_5_moe_text": PRE,
    "deepseek_v3": PRE, "gpt_oss": PRE, "gpt_neox": PRE,
    "gemma": PRE, "gemma2": EXITS, "gemma3_text": EXITS, "gemma4_text": EXITS,
    "gemma4_text+moe": EXITS, "olmo2": EXITS, "phi": {"input_layernorm"}, "cohere": {"input_layernorm"},
    "gpt2": {"ln_1", "ln_2"}, "gptj": {"ln_1"},
}


def _meta_model(case):
    model_type, _, variant = case.partition("+")
    config = AutoConfig.for_model(model_type)
    for key, value in SMALL.items():
        if hasattr(config, key):
            setattr(config, key, value)
    if getattr(config, "layer_types", None) is not None:
        config.layer_types = list(config.layer_types)[:LAYERS]
    if variant == "moe":
        config.enable_moe_block = True
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("case", list(CASES))
def test_lsgm_scales_one_norm_per_branch(case):
    model = _meta_model(case)
    modules = find_lsgm_norm_modules(model)
    names = [name.rsplit(".", 1)[-1] for name, m in model.named_modules() if any(m is x for x in modules)]
    assert len(names) == len(CASES[case]) * LAYERS
    assert set(names) == CASES[case]


@pytest.mark.parametrize("case", ["apertus", "nemotron_h"])
def test_lsgm_rejects_unknown_layouts(case):
    with pytest.raises(ValueError, match="unknown norm layout"):
        find_lsgm_norm_modules(_meta_model(case))


def test_lsgm_rejects_unknown_layout_in_compute_grad(tmp_path):
    lm = _make_tiny_claudini_lm(tmp_path)
    lm._model.model.layers[0].extra_norm = torch.nn.LayerNorm(8)  # a norm LSGM can't place
    with pytest.raises(ValueError, match="unknown norm layout"):
        lm.lsgm_norm_modules
