"""Control a robot arm with PD torque."""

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


def print_state(data: mujoco.MjData, ee_id: int) -> None:
    """Print angles, velocities, torques, and end-effector position on one line."""
    q1 = math.degrees(data.qpos[0])
    q2 = math.degrees(data.qpos[1])
    v1 = math.degrees(data.qvel[0])
    v2 = math.degrees(data.qvel[1])
    ee = data.xpos[ee_id]
    print(
        f"[t={data.time:4.1f}s] "
        f"q=({q1:+5.1f},{q2:+5.1f})° "
        f"v=({v1:+6.1f},{v2:+6.1f})°/s  "
        f"ctrl=({data.ctrl[0]:+6.2f},{data.ctrl[1]:+6.2f}) N·m  "
        f"ee=({ee[0]:+.2f},{ee[2]:+.2f})"
    )


def main() -> None:
    # 2. Create the model and data
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)

    # 3. Reset to the initial keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # 4. Look up the end_effector body ID
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_effector")

    with viewer.launch_passive(model, data) as v:
        last_print_time = -1.0
        current_phase = 0

        # 5. Control loop by phase
        while v.is_running() and data.time < 11.0:
            loop_start = time.time()

            # 5-1. Compute torque for phase 1
            if data.time < 4.0:
                phase = 1
                data.ctrl[0] = pd_torque(0.0, data.qpos[0], data.qvel[0])
                data.ctrl[1] = pd_torque(0.0, data.qpos[1], data.qvel[1])

            # 5-2. Compute torque for phase 2
            elif data.time < 8.0:
                phase = 2
                tgt1 = 0.35 * math.sin(1.5 * data.time)  # ≈ ±20°
                tgt2 = 0.17 * math.sin(1.5 * data.time)  # ≈ ±10°
                data.ctrl[0] = pd_torque(tgt1, data.qpos[0], data.qvel[0])
                data.ctrl[1] = pd_torque(tgt2, data.qpos[1], data.qvel[1])

            # 5-3. Remove torque in phase 3
            else:
                phase = 3
                data.ctrl[0] = 0.0
                data.ctrl[1] = 0.0

            # 5-4. Print the phase transition
            if phase != current_phase:
                labels = {
                    1: "PD control: raise the bent arm to vertical",
                    2: "Sine tracking: oscillate around 0°",
                    3: "Release torque: fall to the opposite side",
                }
                print(f"\n{'=' * 60}")
                print(f"  Phase {phase}: {labels[phase]}")
                print(f"{'=' * 60}")
                current_phase = phase

            mujoco.mj_step(model, data)

            # 5-5. Print the state every 0.5 s
            if data.time - last_print_time >= 0.5:
                mujoco.mj_kinematics(model, data)
                print_state(data, ee_id)
                last_print_time = data.time

            # 5-6. Synchronize the viewer
            v.sync()

            # 5-7. Pace the simulation in real time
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
