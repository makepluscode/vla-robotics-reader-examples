"""Check the Chapter 4 FK and PD functions without calling main()."""

import math

import pytest

from main import BASE_HEIGHT, KD, KP, L1, L2, forward_kinematics, pd_torque


def test_fk_zero_pose():
    # 1. Forward kinematics at the zero pose
    x, z = forward_kinematics(0.0, 0.0)
    assert x == pytest.approx(0.0)
    assert z == pytest.approx(L1 + L2 + BASE_HEIGHT)


def test_fk_known_angles():
    # 1. Known position for q1=π/2 and q2=0
    x, z = forward_kinematics(math.pi / 2, 0.0)
    assert x == pytest.approx(-(L1 + L2))
    assert z == pytest.approx(BASE_HEIGHT)


def test_fk_smooth_continuity():
    # 1. A small angle change produces a small position change.
    q1, q2 = 0.1, 0.2
    x0, z0 = forward_kinematics(q1, q2)
    eps = 1e-6
    x1, z1 = forward_kinematics(q1 + eps, q2)
    x2, z2 = forward_kinematics(q1, q2 + eps)
    assert abs(x1 - x0) < 1e-3
    assert abs(z1 - z0) < 1e-3
    assert abs(x2 - x0) < 1e-3
    assert abs(z2 - z0) < 1e-3


def test_pd_torque_sign():
    # 1. Positive position error produces positive torque.
    # 2. Positive velocity contributes a negative damping term.
    tau_pos = pd_torque(1.0, 0.0, 0.0)
    assert tau_pos > 0.0
    assert tau_pos == pytest.approx(KP * 1.0)
    tau_vel = pd_torque(0.0, 0.0, 0.5)
    assert tau_vel < 0.0
    assert tau_vel == pytest.approx(-KD * 0.5)
