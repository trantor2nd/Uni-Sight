"""Generate a small sample dataset in the real-world Uni-Sight / MarsMind directory layout.

This allows verifying `UniSightDataset`, offline VLIE/LFA feature extraction, and training
scripts end-to-end without requiring the full real-world robot dataset.
"""

import argparse
import json
import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image


PROMPTS = [
    "Place the wood into the cyan container, then leave a mark.",
    "Move to the target spot while avoiding obstacles on the sandy terrain.",
]


def write_log(path: str, step: int, rng: np.random.Generator):
    lin_v = float(0.15 * np.sin(step * 0.2))
    ang_v = float(0.10 * np.cos(step * 0.2))
    qpos = (0.2 * np.sin(step * 0.15 + np.arange(7) * 0.3)).tolist()
    qvel = (0.05 * np.cos(step * 0.15 + np.arange(6) * 0.3)).tolist()
    act_qpos = (0.2 * np.sin((step + 1) * 0.15 + np.arange(7) * 0.3)).tolist()
    act_qvel = (0.05 * np.cos((step + 1) * 0.15 + np.arange(6) * 0.3)).tolist()
    text = (
        f"bunker_status_msg:\n"
        f"  linear_velocity: {lin_v:.6f}\n"
        f"  angular_velocity: {ang_v:.6f}\n"
        f"cmd_vel_msg:\n"
        f"  Linear: x={lin_v:.6f}, y=0.0, z=0.0\n"
        f"  Angular: x=0.0, y=0.0, z={ang_v:.6f}\n"
        f"joint_states_single_msg:\n"
        f"  position: {qpos}\n"
        f"  velocity: {qvel}\n"
        f"end_pose_msg:\n"
        f"  pose: [0.0, 0.0, 0.0]\n"
        f"joint_states_msg:\n"
        f"  position: {act_qpos}\n"
        f"  velocity: {act_qvel}\n"
        f"  effort: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def generate_demo_dataset(output_dir: str, num_episodes: int = 2, num_steps: int = 12, img_size: int = 224):
    rng = np.random.default_rng(42)
    for ep in range(num_episodes):
        meta_dir = os.path.join(output_dir, "Grasp", f"ep_{ep:02d}", f"grasp_{ep:02d}")
        for sub in ("p0/rgb", "p0/depth", "p1/rgb", "p1/depth", "pc", "logs"):
            os.makedirs(os.path.join(meta_dir, sub), exist_ok=True)

        with open(os.path.join(meta_dir, "instruction.json"), "w", encoding="utf-8") as f:
            json.dump({"instruction": PROMPTS[ep % len(PROMPTS)]}, f, indent=2)

        for step in range(num_steps):
            stem = f"{step:04d}"
            # Dual RGB views
            rgb_base = rng.integers(80, 200, size=(img_size, img_size, 3), dtype=np.uint8)
            rgb_arm = rng.integers(80, 200, size=(img_size, img_size, 3), dtype=np.uint8)
            Image.fromarray(rgb_base).save(os.path.join(meta_dir, "p0", "rgb", f"{stem}.png"))
            Image.fromarray(rgb_arm).save(os.path.join(meta_dir, "p1", "rgb", f"{stem}.png"))

            # Dual 16-bit depth maps (mm)
            depth_base = rng.integers(300, 750, size=(64, 64), dtype=np.uint16)
            depth_arm = rng.integers(150, 450, size=(64, 64), dtype=np.uint16)
            cv2.imwrite(os.path.join(meta_dir, "p0", "depth", f"{stem}.png"), depth_base)
            cv2.imwrite(os.path.join(meta_dir, "p1", "depth", f"{stem}.png"), depth_arm)

            # 3D LiDAR CSV scan
            pts = rng.uniform(-1.2, 1.2, size=(1500, 3)).astype(np.float32)
            pts[:, 0] = np.abs(pts[:, 0]) + 0.1  # keep points outside ego robot box
            pd.DataFrame(pts, columns=["x", "y", "z"]).to_csv(
                os.path.join(meta_dir, "pc", f"{stem}.csv"), index=False
            )

            # Robot state & action log
            write_log(os.path.join(meta_dir, "logs", f"{stem}.log"), step, rng)

    print(f"Generated demo Uni-Sight dataset at: {output_dir} ({num_episodes} episodes x {num_steps} steps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate demo Uni-Sight MarsMind-format dataset.")
    parser.add_argument("--output_dir", type=str, default="./data/demo_unisight")
    parser.add_argument("--num_episodes", type=int, default=2)
    parser.add_argument("--num_steps", type=int, default=12)
    args = parser.parse_args()
    generate_demo_dataset(args.output_dir, args.num_episodes, args.num_steps)
