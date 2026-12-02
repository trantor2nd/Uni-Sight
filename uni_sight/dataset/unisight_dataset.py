"""Real-world Uni-Sight mobile manipulation dataset (compatible with MarsMind data layout).

Expected episode directory layout (matching MindExplore / MarsMind_data):
    <data_path>/<task_dir>/<episode_dir>/<meta_action_dir>/
        ├── p0/rgb/*.png          # Base-mounted RGB camera (I_rgb,b)
        ├── p0/depth/*.png        # Base-mounted Depth map (D_b, 16-bit mm)
        ├── p1/rgb/*.png          # Arm-mounted RGB camera (I_rgb,a)
        ├── p1/depth/*.png        # Arm-mounted Depth map (D_a, 16-bit mm)
        ├── pc/*.csv              # 3D LiDAR point clouds (x, y, z)
        ├── logs/*.log            # Robot proprioceptive states & control commands
        ├── instruction.json      # Natural language prompt {"instruction": "..."}
        └── cache/                # Optional precomputed VLIE (vlie.pt) & LFA (lfa.pt) features
"""

import json
import os
import re
from typing import Dict, List, Optional
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from termcolor import cprint

from uni_sight.common.pytorch_util import dict_apply
from uni_sight.dataset.base_dataset import BaseDataset
from uni_sight.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
import uni_sight.model.vision_3d.point_process as point_process


class UniSightDataset(BaseDataset):
    def __init__(
        self,
        data_path: str,
        task_name: str = "",
        control_mode: str = "unified",  # 'unified' (15D: 2 base + 13 arm) | 'arm' (13D) | 'base' (2D)
        pad_before: int = 1,
        pad_after: int = 14,
        num_depth_points: int = 1024,
        num_lidar_points: int = 2048,
        img_size: int = 224,
        radius_depth_base: float = 0.8,
        radius_depth_arm: float = 0.5,
        radius_lidar: float = 1.5,
        use_precomputed_vlie: bool = False,
        use_precomputed_lfa: bool = False,
        vlie_embed_dim: int = 2048,
        vlie_top_k: int = 8,
    ):
        super().__init__()
        self.data_path = data_path
        self.task_name = task_name.lower()
        self.control_mode = control_mode
        self.num_depth_points = num_depth_points
        self.num_lidar_points = num_lidar_points
        self.img_size = img_size
        self.radius_depth_base = radius_depth_base
        self.radius_depth_arm = radius_depth_arm
        self.radius_lidar = radius_lidar
        self.use_precomputed_vlie = use_precomputed_vlie
        self.use_precomputed_lfa = use_precomputed_lfa
        self.vlie_embed_dim = vlie_embed_dim
        self.vlie_top_k = vlie_top_k

        cprint(
            f"[UniSightDataset] Scanning {data_path} (task='{task_name}', mode='{control_mode}')",
            "green",
        )

        self.episodes: List[Dict] = []
        self.episode_len: List[int] = []

        for dir_task in sorted(os.listdir(data_path)):
            task_full = os.path.join(data_path, dir_task)
            if not os.path.isdir(task_full) or "txt" in dir_task:
                continue
            for dir_episode in sorted(os.listdir(task_full)):
                ep_full = os.path.join(task_full, dir_episode)
                if not os.path.isdir(ep_full):
                    continue
                for dir_meta in sorted(os.listdir(ep_full)):
                    meta_full = os.path.join(ep_full, dir_meta)
                    if not os.path.isdir(meta_full):
                        continue
                    if self.task_name and self.task_name not in dir_meta.lower():
                        continue
                    if not os.path.isdir(os.path.join(meta_full, "logs")):
                        continue
                    ep = self.parse_metaaction(meta_full)
                    if len(ep["state"]) > 0:
                        self.episodes.append(ep)
                        self.episode_len.append(len(ep["state"]))

        if len(self.episodes) == 0:
            raise RuntimeError(
                f"No valid Uni-Sight meta-action episodes found under {data_path} "
                f"(task_name='{task_name}')."
            )

        self.cumulative_len = np.cumsum(self.episode_len)
        self.train_idx = np.arange(-pad_before, pad_after + 1)
        self.obs_len = pad_before + 1
        cprint(
            f"[UniSightDataset] Loaded {len(self.episodes)} episodes, "
            f"{int(self.cumulative_len[-1])} total steps.",
            "green",
        )

    def get_normalizer(self, mode: str = "limits", **kwargs) -> LinearNormalizer:
        all_actions = np.concatenate([ep["action"] for ep in self.episodes], axis=0)
        normalizer = LinearNormalizer()
        normalizer.fit(data={"action": all_actions}, last_n_dims=1, mode=mode, **kwargs)

        for key in ("image_base", "image_arm", "depth_base", "depth_arm", "lidar", "agent_pos"):
            normalizer[key] = SingleFieldLinearNormalizer.create_identity()
        return normalizer

    def __len__(self) -> int:
        return int(self.cumulative_len[-1])

    def _load_rgb(self, path: str) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        if self.img_size is not None:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return np.transpose(arr, (2, 0, 1))  # (3, H, W)

    def _load_depth_pc(self, path: str, radius: float) -> np.ndarray:
        depth_img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            return np.zeros((self.num_depth_points, 3), dtype=np.float32)
        pts = point_process.depth_to_pointcloud(depth_img)
        dists = np.sqrt(pts[:, 0] ** 2 + pts[:, 2] ** 2)
        valid = pts[dists <= radius]
        if len(valid) == 0:
            valid = pts
        return point_process.uniform_sampling_numpy(valid[None, :], self.num_depth_points)[0].astype(
            np.float32
        )

    def _load_lidar_pc(self, path: str) -> np.ndarray:
        if not os.path.isfile(path):
            return np.zeros((self.num_lidar_points, 3), dtype=np.float32)
        df = pd.read_csv(path)
        pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
        dists = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        pts = pts[dists <= self.radius_lidar]
        # Filter ego-robot body box as in MindExplore
        body_mask = ~(
            (pts[:, 0] > -0.5) & (pts[:, 0] < 0.0) & (pts[:, 1] > -0.5) & (pts[:, 1] < 0.5)
        )
        pts = pts[body_mask]
        if len(pts) == 0:
            return np.zeros((self.num_lidar_points, 3), dtype=np.float32)
        return point_process.uniform_sampling_numpy(pts[None, :], self.num_lidar_points)[0].astype(
            np.float32
        )

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx = int(np.argmax(self.cumulative_len > idx))
        ep_start = int(self.cumulative_len[ep_idx] - self.episode_len[ep_idx])
        step = idx - ep_start
        ep = self.episodes[ep_idx]
        ep_len = self.episode_len[ep_idx]

        seq_idx = np.clip(self.train_idx + step, 0, ep_len - 1)
        obs_idx = seq_idx[: self.obs_len]

        img_base = np.stack([self._load_rgb(ep["img_base_paths"][i]) for i in obs_idx], axis=0)
        img_arm = np.stack([self._load_rgb(ep["img_arm_paths"][i]) for i in obs_idx], axis=0)
        depth_base = np.stack(
            [self._load_depth_pc(ep["depth_base_paths"][i], self.radius_depth_base) for i in obs_idx],
            axis=0,
        )
        depth_arm = np.stack(
            [self._load_depth_pc(ep["depth_arm_paths"][i], self.radius_depth_arm) for i in obs_idx],
            axis=0,
        )
        lidar = np.stack([self._load_lidar_pc(ep["lidar_paths"][i]) for i in obs_idx], axis=0)

        obs: Dict = {
            "image_base": torch.from_numpy(img_base),
            "image_arm": torch.from_numpy(img_arm),
            "depth_base": torch.from_numpy(depth_base),
            "depth_arm": torch.from_numpy(depth_arm),
            "lidar": torch.from_numpy(lidar),
            "agent_pos": torch.from_numpy(ep["state"][obs_idx].astype(np.float32)),
            "prompt": ep["prompt"],
        }

        if self.use_precomputed_vlie and ep.get("vlie_cache") is not None:
            obs["logic_embed"] = ep["vlie_cache"][obs_idx[-1]].float()
        if self.use_precomputed_lfa and ep.get("lfa_cache") is not None:
            lfa_entry = ep["lfa_cache"]
            obs["lfa_z_base"] = lfa_entry["z_base"][obs_idx[-1]].float()
            obs["lfa_z_arm"] = lfa_entry["z_arm"][obs_idx[-1]].float()

        return {
            "obs": obs,
            "action": torch.from_numpy(ep["action"][seq_idx].astype(np.float32)),
        }

    def parse_metaaction(self, file_path: str) -> Dict:
        log_files = sorted(f for f in os.listdir(os.path.join(file_path, "logs")) if f.endswith(".log"))
        states, actions = [], []
        img_base_paths, img_arm_paths = [], []
        depth_base_paths, depth_arm_paths = [], []
        lidar_paths = []

        for lf in log_files:
            log_data = self.parse_log_file(os.path.join(file_path, "logs", lf))
            qpos = log_data["joint_states_single_msg"]["position"]
            qvel = log_data["joint_states_single_msg"]["velocity"]
            base_v = log_data["bunker_status_msg"]["linear_velocity"]
            base_w = log_data["bunker_status_msg"]["angular_velocity"]

            act_qpos = log_data["joint_states_msg"]["position"]
            act_qvel = log_data["joint_states_msg"]["velocity"]
            act_v = log_data["cmd_vel_msg"]["linear_x"]
            act_w = log_data["cmd_vel_msg"]["angular_z"]

            if self.control_mode == "unified":
                s_vec = [base_v, base_w] + qpos.tolist() + qvel[:6].tolist()
                a_vec = [act_v, act_w] + act_qpos.tolist() + act_qvel[:6].tolist()
            elif self.control_mode == "arm":
                s_vec = qpos.tolist() + qvel[:6].tolist()
                a_vec = act_qpos.tolist() + act_qvel[:6].tolist()
            elif self.control_mode == "base":
                s_vec = [base_v, base_w]
                a_vec = [act_v, act_w]
            else:
                raise ValueError(f"Unknown control_mode: {self.control_mode}")

            states.append(s_vec)
            actions.append(a_vec)

            stem = lf.replace(".log", "")
            img_base_paths.append(os.path.join(file_path, "p0", "rgb", f"{stem}.png"))
            img_arm_paths.append(os.path.join(file_path, "p1", "rgb", f"{stem}.png"))
            depth_base_paths.append(os.path.join(file_path, "p0", "depth", f"{stem}.png"))
            depth_arm_paths.append(os.path.join(file_path, "p1", "depth", f"{stem}.png"))
            lidar_paths.append(os.path.join(file_path, "pc", f"{stem}.csv"))

        instr_path = os.path.join(file_path, "instruction.json")
        prompt = "perform mobile manipulation task."
        if os.path.isfile(instr_path):
            with open(instr_path, "r", encoding="utf-8") as f:
                instr_raw = json.load(f).get("instruction", prompt)
            instr_clean = re.sub(r"(?i)\b(being careful|be careful|taking care|and stay)\b.*", "", instr_raw)
            instr_clean = re.sub(r"(?i)\b(while)\b.*", "", instr_clean).strip()
            if instr_clean:
                prompt = re.sub(r"[,.;]$", ".", instr_clean)

        vlie_cache = None
        lfa_cache = None
        vlie_cache_path = os.path.join(file_path, "cache", "vlie.pt")
        lfa_cache_path = os.path.join(file_path, "cache", "lfa.pt")
        if self.use_precomputed_vlie and os.path.isfile(vlie_cache_path):
            vlie_cache = torch.load(vlie_cache_path, map_location="cpu")
        if self.use_precomputed_lfa and os.path.isfile(lfa_cache_path):
            lfa_cache = torch.load(lfa_cache_path, map_location="cpu")

        return {
            "state": np.asarray(states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.float32),
            "img_base_paths": img_base_paths,
            "img_arm_paths": img_arm_paths,
            "depth_base_paths": depth_base_paths,
            "depth_arm_paths": depth_arm_paths,
            "lidar_paths": lidar_paths,
            "prompt": prompt,
            "vlie_cache": vlie_cache,
            "lfa_cache": lfa_cache,
        }

    @staticmethod
    def parse_log_file(file_path: str) -> Dict:
        with open(file_path, "r", encoding="utf-8") as f:
            log_content = f.read()

        result = {}
        bunker_block = log_content[log_content.find("bunker_status_msg:") :].split("cmd_vel_msg:")[0]
        result["bunker_status_msg"] = {
            "linear_velocity": float(bunker_block.split("linear_velocity:")[1].split("\n")[0].strip()),
            "angular_velocity": float(bunker_block.split("angular_velocity:")[1].split("\n")[0].strip()),
        }

        cmd_block = log_content[log_content.find("cmd_vel_msg:") :].split("joint_states_single_msg:")[0]
        result["cmd_vel_msg"] = {
            "linear_x": float(cmd_block.split("Linear: x=")[1].split(",")[0].strip()),
            "angular_z": float(cmd_block.split("Angular: x=0.0, y=0.0, z=")[1].split("\n")[0].strip()),
        }

        js_single = log_content[log_content.find("joint_states_single_msg:") :].split("end_pose_msg:")[0]
        result["joint_states_single_msg"] = {
            "position": np.array(json.loads(js_single.split("position:")[1].split("\n")[0].strip().replace("(", "[").replace(")", "]")), dtype=np.float32),
            "velocity": np.array(json.loads(js_single.split("velocity:")[1].split("\n")[0].strip().replace("(", "[").replace(")", "]")), dtype=np.float32),
        }

        js_act = log_content[log_content.find("joint_states_msg:") :].split("effort:")[0]
        result["joint_states_msg"] = {
            "position": np.array(json.loads(js_act.split("position:")[1].split("\n")[0].strip().replace("(", "[").replace(")", "]")), dtype=np.float32),
            "velocity": np.array(json.loads(js_act.split("velocity:")[1].split("\n")[0].strip().replace("(", "[").replace(")", "]")), dtype=np.float32),
        }
        return result
