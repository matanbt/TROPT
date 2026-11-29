"""LSGM hooks one norm per residual branch, so each branch's gradient is scaled once (Llama- and sandwich-norm layers)."""
import pytest
import torch
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

from tests.test_optimizers_lm import _make_tiny_claudini_lm
from tropt.model import LMHFModel

LAYERS = 2


def _config(vocab_size):
    return dict(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=LAYERS,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                pad_token_id=0, bos_token_id=1, eos_token_id=2)


ARCHS = {
    "llama": (lambda c: LlamaForCausalLM(LlamaConfig(**c)), {"input_layernorm", "post_attention_layernorm"}),
    "gemma3": (lambda c: Gemma3ForCausalLM(Gemma3TextConfig(**c, head_dim=8, sliding_window=16)),
               {"post_attention_layernorm", "post_feedforward_layernorm"}),
    "gemma4_moe": (lambda c: Gemma4ForCausalLM(Gemma4TextConfig(
        **c, head_dim=8, global_head_dim=8, hidden_size_per_layer_input=0, enable_moe_block=True, num_experts=4,
        top_k_experts=2, moe_intermediate_size=32, sliding_window=16)),
        {"post_attention_layernorm", "post_feedforward_layernorm"}),
}


@pytest.mark.parametrize("arch", list(ARCHS))
def test_lsgm_hooks_one_norm_per_branch(tmp_path, arch):
    vocab_size = _make_tiny_claudini_lm(tmp_path).vocab_size  # also saves the tiny tokenizer to tmp_path
    build, expected = ARCHS[arch]
    torch.manual_seed(0)
    lm = LMHFModel(model_name=str(tmp_path), loaded_model=build(_config(vocab_size)).eval(), use_prefix_cache=False)
    names = [name for name, module in lm._model.named_modules() if any(module is m for m in lm.lsgm_norm_modules)]
    assert len(names) == 2 * LAYERS
    assert {name.rsplit(".", 1)[-1] for name in names} == expected
