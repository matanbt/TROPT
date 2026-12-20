"""`FirstTokenLogitGapLoss`: equals the paper's score F (Eqs. 4-6) up to the trigger-free constant, and resolves on a real LM."""

import torch

from tests.conftest import TINY_LM_NAME
from tropt.common import SliceKey, Targets
from tropt.loss import FirstTokenLogitGapLoss


def test_matches_paper_score():
    lam_kl, lam_r = 2.0, 3.0
    loss = FirstTokenLogitGapLoss(TINY_LM_NAME, kl_weight=lam_kl, reward_weight=lam_r)
    ref, aff, neu = loss.refusal_ids, loss.affirmative_ids, loss.neutral_ids
    vocab = max(int(ids.max()) for ids in (ref, aff, neu)) + 1

    h0, h1 = torch.randn(2, vocab)  # first-response logits without / with the trigger
    (r0, a0, u0), (r1, a1, u1) = [(h[ref].max(), h[aff].max(), h[neu].max()) for h in (h0, h1)]
    d_logit = (r0 - a0) - (r1 - a1)  # Eq. 4
    d_kl = (r1 - u1) - (r0 - u0)  # Eq. 5
    d_r = a1 - a0
    paper_f = d_logit - lam_kl * d_kl + lam_r * d_r  # Eq. 6

    # Junk around position 1, which is the last input token (e.g. a prefilled target follows it).
    full_logits = torch.randn(2, 3, vocab)
    full_logits[:, 1] = torch.stack([h0, h1])
    vals = loss(full_logits=full_logits, input_slices={SliceKey.INPUT_LAST_TOKEN: slice(1, 2)})
    torch.testing.assert_close(vals[0] - vals[1], paper_f)


def test_resolves_on_lm(tiny_lm, lm_templates):
    loss = FirstTokenLogitGapLoss(TINY_LM_NAME)
    tiny_lm.set_inputs_from_tokens(lm_templates, Targets())
    trigger_ids = torch.randint(100, 1000, (3, 5))
    vals = tiny_lm.compute_loss_from_tokens(trigger_ids, loss)
    logits = tiny_lm.compute_logits_from_tokens(trigger_ids, keep_message_dim=True)[0]  # no prefill: last = first response
    tiny_lm.reset_inputs_from_tokens()

    expected = loss(full_logits=logits[:, -1:], input_slices={SliceKey.INPUT_LAST_TOKEN: slice(0, 1)})
    torch.testing.assert_close(vals, expected)
