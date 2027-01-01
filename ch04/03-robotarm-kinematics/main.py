"""Compare robot arm forward kinematics with MuJoCo."""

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


def forward_kinematics(q1: float, q2: float) -> tuple[float, float]:
    """Forward kinematics: joint angles in radians to end-effector (x, z).

    With axis="0 -1 0", positive angles turn the arm toward negative x.
    Add the shoulder height (0.1 m) to z for world coordinates.
    """
    x = -(L1 * math.sin(q1) + L2 * math.sin(q1 + q2))
    z = L1 * math.cos(q1) + L2 * math.cos(q1 + q2) + BASE_HEIGHT
    return x, z


def print_state(data: mujoco.MjData, ee_id: int) -> None:
    """Print joint angles and compare FK with MuJoCo xpos."""
    q1, q2 = data.qpos[0], data.qpos[1]
    fk_x, fk_z = forward_kinematics(q1, q2)
    ee = data.xpos[ee_id]
    err = math.hypot(fk_x - ee[0], fk_z - ee[2])
    print(
        f"  [t={data.time:5.1f}s] "
        f"q=({math.degrees(q1):+6.1f},{math.degrees(q2):+6.1f})°  "
        f"FK=({fk_x:+.3f},{fk_z:+.3f})  "
        f"xpos=({ee[0]:+.3f},{ee[2]:+.3f})  "
        f"err={err:.4f}"
    )


def main() -> None:
    # 3. Create the model and data
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)

    # 4. Reset to the initial keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # 5. Look up the end_effector body ID
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_effector")

    # 6. Initial FK check
    q1, q2 = data.qpos[0], data.qpos[1]
    fk_x, fk_z = forward_kinematics(q1, q2)
    ee = data.xpos[ee_id]
    err = math.hypot(fk_x - ee[0], fk_z - ee[2])
    print(
        f"Initial FK check: q=({math.degrees(q1):.1f}°, {math.degrees(q2):.1f}°) → FK=({fk_x:.3f}, {fk_z:.3f})"
    )
    print(f"  xpos: ({ee[0]:.3f}, {ee[2]:.3f})  err={err:.4f}")

    with viewer.launch_passive(model, data) as v:
        last_print_time = -1.0
        current_phase = 0

        # 7. Control loop by phase
        while v.is_running() and data.time < 11.0:
            loop_start = time.time()

            # 7-1. Compute torque for phase 1
            if data.time < 4.0:
                phase = 1
                data.ctrl[0] = pd_torque(0.0, data.qpos[0], data.qvel[0])
                data.ctrl[1] = pd_torque(0.0, data.qpos[1], data.qvel[1])

            # 7-2. Compute torque for phase 2
            elif data.time < 8.0:
                phase = 2
                tgt1 = 0.35 * math.sin(1.5 * data.time)  # ≈ ±20°
                tgt2 = 0.17 * math.sin(1.5 * data.time)  # ≈ ±10°
                data.ctrl[0] = pd_torque(tgt1, data.qpos[0], data.qvel[0])
                data.ctrl[1] = pd_torque(tgt2, data.qpos[1], data.qvel[1])

            # 7-3. Remove torque in phase 3
            else:
                phase = 3
                data.ctrl[0] = 0.0
                data.ctrl[1] = 0.0

            # 7-4. Print the phase transition
            if phase != current_phase:
                labels = {
                    1: "PD control: raise to vertical and check FK",
                    2: "Sine tracking: oscillate and check FK",
                    3: "Release torque: fall under gravity and check FK",
                }
                print(f"\n{'=' * 60}")
                print(f"  Phase {phase}: {labels[phase]}")
                print(f"{'=' * 60}")
                current_phase = phase

            mujoco.mj_step(model, data)

            # 7-5. Print the state every 0.5 s
            if data.time - last_print_time >= 0.5:
                mujoco.mj_kinematics(model, data)
                print_state(data, ee_id)
                last_print_time = data.time

            # 7-6. Synchronize the viewer
            v.sync()

            # 7-7. Pace the simulation in real time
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
