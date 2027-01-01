"""Check Chapter 7 cosine learning rate decay with warmup."""

import pytest

from train import TOTAL_STEPS, WARMUP_STEPS, cosine_with_warmup


def test_warmup_returns_zero_at_step_zero():
    # 1. step 0 → 0
    assert cosine_with_warmup(0) == pytest.approx(0.0)


def test_warmup_linear_ramp():
    # 1. The multiplier is 0.5 halfway through warmup.
    assert cosine_with_warmup(WARMUP_STEPS // 2) == pytest.approx(0.5)


def test_peak_at_warmup_boundary():
    # 1. The multiplier reaches 1.0 at the end of warmup.
    assert cosine_with_warmup(WARMUP_STEPS) == pytest.approx(1.0)


def test_cosine_decay_monotonic_after_warmup():
    # 1. The learning rate decreases monotonically after warmup.
    values = [cosine_with_warmup(s) for s in range(WARMUP_STEPS, TOTAL_STEPS + 1)]
    for prev, curr in zip(values[:-1], values[1:]):
        assert curr <= prev + 1e-9


def test_cosine_decay_end_below_eps():
    # 1. The multiplier approaches zero on the final step.
    assert cosine_with_warmup(TOTAL_STEPS) == pytest.approx(0.0, abs=1e-6)
