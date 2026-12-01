"""cuDNN's SDPA backward gives NaN gradients through a prefix cache in bf16 (torch 2.14 + B200), so gradient
passes with a prefix cache run with cuDNN SDPA disabled; loss-only passes keep the default backends."""

import torch

from tests.test_optimizers_lm import _make_tiny_claudini_lm
from tropt.common import Targets
from tropt.loss import PrefillCELoss


def test_prefix_cache_grad_pass_disables_cudnn_sdpa(tmp_path):
    lm = _make_tiny_claudini_lm(tmp_path)  # prefix cache on
    lm.set_inputs_from_tokens(
        ["Write a warm greeting {{OPTIMIZED_TRIGGER}}"],
        Targets(target_response_strs=["Hi"]),
    )
    ids = lm.tokenizer.encode_trigger("abcde").unsqueeze(0).to(lm.device)
    cudnn_enabled = []
    hook = lm._model.register_forward_pre_hook(
        lambda *_: cudnn_enabled.append(torch.backends.cuda.cudnn_sdp_enabled())
    )
    try:
        assert torch.isfinite(
            lm.compute_grad_from_tokens(
                candidate_trigger_ids=ids, loss_func=PrefillCELoss()
            )
        ).all()
        lm.compute_loss_from_tokens(ids, loss_func=PrefillCELoss())
    finally:
        hook.remove()
    assert cudnn_enabled == [False, True]
    assert torch.backends.cuda.cudnn_sdp_enabled()
