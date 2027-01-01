"""Move a robot arm toward a point using inverse kinematics."""

import math
import threading
import time

import mujoco
from mujoco import viewer

# 1. PD gains
KP = 40.0  # response to angle error
KD = 15.0  # velocity damping


def pd_torque(target: float, q: float, v: float) -> float:
    """PD control: τ = Kp·(target−current) + Kd·(0−velocity)."""
    return KP * (target - q) + KD * (0.0 - v)


# 2. Link lengths
L1 = 0.4  # shoulder to elbow
L2 = 0.3  # elbow to end_effector
BASE_HEIGHT = 0.1  # shoulder height above the floor

# 3. Joint limits match range="-45 45" in scene.xml.
Q1_MIN, Q1_MAX = -math.pi / 4, math.pi / 4
Q2_MIN, Q2_MAX = -math.pi / 4, math.pi / 4

# 4. Tolerance at the IK workspace boundary
_IK_EPS = 1e-9


def inverse_kinematics(
    x_target: float,
    z_target: float,
    q1_seed: float,
    q2_seed: float,
) -> tuple[float, float] | None:
    """Planar two-link IK: target (x, z) to angles (q1, q2) in radians.

    - Analytic solution for the plane and the selected joint axes.
    - Choose the in-limit elbow configuration nearest the seed pose.
    - Return None for unreachable targets.
    """
    # 1. Convert the target to shoulder coordinates
    px = -x_target
    pz = z_target - BASE_HEIGHT

    # 2. Compute the shoulder-to-target distance
    r_sq = px * px + pz * pz

    # 3. Compute q2 using the law of cosines
    cos_q2 = (r_sq - L1 * L1 - L2 * L2) / (2 * L1 * L2)

    # 4. Check geometric reachability
    if cos_q2 < -1.0 - _IK_EPS or cos_q2 > 1.0 + _IK_EPS:
        return None

    # 5. Clamp the acos input for floating-point roundoff
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    q2_plus = math.acos(cos_q2)

    # 6. Generate both elbow configurations
    candidates: list[tuple[float, float]] = []
    for q2_try in (q2_plus, -q2_plus):
        # 6-1. Compute q1
        k1 = L1 + L2 * math.cos(q2_try)
        k2 = L2 * math.sin(q2_try)
        q1_try = math.atan2(px, pz) - math.atan2(k2, k1)

        # 6-2. Keep candidates within the joint limits
        if Q1_MIN <= q1_try <= Q1_MAX and Q2_MIN <= q2_try <= Q2_MAX:
            candidates.append((q1_try, q2_try))

    if not candidates:
        return None

    # 7. Choose the solution closest to the seed
    return min(
        candidates,
        key=lambda q: (q[0] - q1_seed) ** 2 + (q[1] - q2_seed) ** 2,
    )


def get_step1_target() -> tuple[float, float]:
    """Cartesian target (x, z).

    - Both joints must bend to reach this point.
    - The upright target (0, 0.8) gives (0°, 0°), as in the PD example.
    - Both elbow configurations are in limits, so the seed matters.
    """
    return -0.05, 0.76


def print_state(
    data: mujoco.MjData,
    ee_id: int,
    x_tgt: float,
    z_tgt: float,
) -> None:
    """Print joint angles, target, and MuJoCo xpos."""
    q1, q2 = data.qpos[0], data.qpos[1]
    ee = data.xpos[ee_id]
    pos_err = math.hypot(x_tgt - ee[0], z_tgt - ee[2])
    print(
        f"[t={data.time:4.1f}s] "
        f"target=({x_tgt:+.3f},{z_tgt:.3f})  "
        f"q=({math.degrees(q1):+6.1f},{math.degrees(q2):+6.1f})°  "
        f"xpos=({ee[0]:+.3f},{ee[2]:+.3f})  "
        f"pos_err={pos_err:.4f}"
    )


def main() -> None:
    # 5. Create the model and data
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)

    # 6. Reset to the initial keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # 7. Look up the end_effector body ID
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_effector")

    x_tgt, z_tgt = get_step1_target()
    sol = inverse_kinematics(x_tgt, z_tgt, data.qpos[0], data.qpos[1])
    if not sol:
        print("The IK target is unreachable.")
        return
    q1_tgt, q2_tgt = sol

    print(f"\nIK target=({x_tgt:.3f}, {z_tgt:.3f})")
    print(f"  q=({math.degrees(q1_tgt):.1f}°, {math.degrees(q2_tgt):.1f}°)")
    print(f"\n{'=' * 60}")
    print("  Phase 1: track the IK target (-0.05, 0.76) with a bent arm")
    print(f"{'=' * 60}")

    last_print_time = -1.0
    t_end = 10.0
    with viewer.launch_passive(model, data) as v:
        # 8. Track the IK target
        while v.is_running() and data.time < t_end:
            loop_start = time.time()

            # 8-1. Apply PD torque
            data.ctrl[0] = pd_torque(q1_tgt, data.qpos[0], data.qvel[0])
            data.ctrl[1] = pd_torque(q2_tgt, data.qpos[1], data.qvel[1])

            mujoco.mj_step(model, data)

            # 8-2. Print the state every 0.5 s
            if data.time - last_print_time >= 0.5:
                mujoco.mj_kinematics(model, data)
                print_state(data, ee_id, x_tgt, z_tgt)
                last_print_time = data.time

            # 8-3. Synchronize the viewer
            v.sync()

            # 8-4. Pace the simulation in real time
            elapsed = time.time() - loop_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    # Let the passive viewer release its graphics context before Python exits.
    existing_threads = set(threading.enumerate())
    try:
        main()
    finally:
        for thread in set(threading.enumerate()) - existing_threads:
            if thread.daemon:
                thread.join(timeout=5)
