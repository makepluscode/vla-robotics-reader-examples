"""Check Chapter 9 cosine learning rate decay with warmup."""

import pytest

from train import TOTAL_STEPS, WARMUP_STEPS, cosine_with_warmup


def test_warmup_returns_zero_at_step_zero():
    # 1. step 0 → 0
    assert cosine_with_warmup(0) == pytest.approx(0.0)


def test_peak_at_warmup_boundary():
    # 1. The multiplier reaches 1.0 at the end of warmup.
    assert cosine_with_warmup(WARMUP_STEPS) == pytest.approx(1.0)


def test_cosine_decay_end_below_eps():
    # 1. The multiplier approaches zero on the final step.
    assert cosine_with_warmup(TOTAL_STEPS) == pytest.approx(0.0, abs=1e-6)
