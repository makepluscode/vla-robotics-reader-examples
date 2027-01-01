"""Print the state of a MuJoCo robot arm."""

import threading
import time

import mujoco
from mujoco import viewer


def print_state(data: mujoco.MjData, ee_id: int) -> None:
    # 1. Format the end-effector position and joint state
    ee_pos = data.xpos[ee_id]
    qpos_str = "[" + ", ".join(f"{x:.3f}" for x in data.qpos) + "]"
    qvel_str = "[" + ", ".join(f"{x:.3f}" for x in data.qvel) + "]"
    print(
        f"[t={data.time:5.1f}] "
        f"qpos={qpos_str} "
        f"qvel={qvel_str} "
        f"ee=({ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f})"
    )


def main() -> None:
    # 1. Create the model and data
    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)

    # 2. Reset to the initial keyframe
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # 3. Look up the end_effector body ID
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_effector")

    with viewer.launch_passive(model, data) as v:
        # 4. Keep track of the previous print time
        last_print_time = -1.0

        # 5. Run the simulation for 5 s
        while v.is_running() and data.time < 5.0:
            loop_start = time.time()
            mujoco.mj_step(model, data)

            # 5-1. Print the state every 1 s
            if data.time - last_print_time >= 1.0:
                mujoco.mj_kinematics(model, data)
                print_state(data, ee_id)
                last_print_time = data.time

            # 5-2. Synchronize the viewer
            v.sync()

            # 5-3. Pace the simulation in real time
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
