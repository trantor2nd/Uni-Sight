"""Synthetic multi-view RGB-D + LiDAR mobile manipulation dataset for smoke testing & quickstart."""

from typing import Dict, List
import numpy as np
import torch

from uni_sight.dataset.base_dataset import BaseDataset
from uni_sight.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


DEMO_PROMPTS: List[str] = [
    "Place the wood into the cyan container, then leave a mark.",
    "Move to the target spot while avoiding sandy terrain obstacles.",
    "Pick up the target rock from the ridge and place it in the basket.",
    "Navigate around the obstacles and draw a mark on the sand.",
]


class SyntheticUniSightDataset(BaseDataset):
    """Deterministic synthetic dataset with coherent smooth action trajectories,
    dual-view RGB images, depth point clouds, 3D LiDAR scans, robot states, and prompts.
    """

    def __init__(
        self,
        num_episodes: int = 8,
        episode_length: int = 24,
        n_obs_steps: int = 2,
        horizon: int = 16,
        img_size: int = 224,
        num_depth_points: int = 512,
        num_lidar_points: int = 1024,
        state_dim: int = 15,
        action_dim: int = 15,
        include_precomputed_vlie: bool = False,
        vlie_top_k: int = 8,
        vlie_embed_dim: int = 256,
        seed: int = 42,
    ):
        super().__init__()
        self.num_episodes = num_episodes
        self.episode_length = episode_length
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        self.img_size = img_size
        self.num_depth_points = num_depth_points
        self.num_lidar_points = num_lidar_points
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.include_precomputed_vlie = include_precomputed_vlie
        self.vlie_top_k = vlie_top_k
        self.vlie_embed_dim = vlie_embed_dim

        rng = np.random.default_rng(seed)
        self.states = []
        self.actions = []
        self.prompts = []
        self.ep_phases = []

        t_grid = np.linspace(0.0, 2.0 * np.pi, episode_length, dtype=np.float32)[:, None]
        for ep in range(num_episodes):
            phase = rng.uniform(-np.pi, np.pi, size=(1, state_dim)).astype(np.float32)
            freq = rng.uniform(0.5, 1.5, size=(1, state_dim)).astype(np.float32)
            amp = rng.uniform(0.2, 0.8, size=(1, state_dim)).astype(np.float32)
            traj = amp * np.sin(freq * t_grid + phase)
            action = np.concatenate([traj[1:], traj[-1:]], axis=0)[:, :action_dim]
            self.states.append(traj.astype(np.float32))
            self.actions.append(action.astype(np.float32))
            self.prompts.append(DEMO_PROMPTS[ep % len(DEMO_PROMPTS)])
            self.ep_phases.append(float(phase[0, 0]))

        self.total_steps = num_episodes * episode_length

    def get_normalizer(self, mode: str = "limits", **kwargs) -> LinearNormalizer:
        all_actions = np.concatenate(self.actions, axis=0)
        normalizer = LinearNormalizer()
        normalizer.fit(data={"action": all_actions}, last_n_dims=1, mode=mode, **kwargs)
        for key in ("image_base", "image_arm", "depth_base", "depth_arm", "lidar", "agent_pos"):
            normalizer[key] = SingleFieldLinearNormalizer.create_identity()
        return normalizer

    def __len__(self) -> int:
        return self.total_steps

    def _make_dual_views(self, ep_idx: int, step_idx: int) -> tuple:
        """Create correlated base-view and arm-view synthetic RGB frames (3, H, W)."""
        H = W = self.img_size
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, H, dtype=np.float32),
            np.linspace(0.0, 1.0, W, dtype=np.float32),
            indexing="ij",
        )
        shift = 0.05 * np.sin(self.ep_phases[ep_idx] + step_idx * 0.2)
        base_r = np.clip(0.65 + 0.2 * np.sin(4.0 * xx + shift), 0.0, 1.0)
        base_g = np.clip(0.55 + 0.2 * np.cos(4.0 * yy - shift), 0.0, 1.0)
        base_b = np.clip(0.40 + 0.15 * xx * yy, 0.0, 1.0)
        img_base = np.stack([base_r, base_g, base_b], axis=0)

        # Arm-view sees a shifted/zoomed perspective of the same sandy scene + target patch
        arm_r = np.clip(0.60 + 0.25 * np.sin(5.0 * (xx + 0.1) + shift), 0.0, 1.0)
        arm_g = np.clip(0.50 + 0.25 * np.cos(5.0 * (yy - 0.1) - shift), 0.0, 1.0)
        arm_b = np.clip(0.45 + 0.15 * (1.0 - xx) * yy, 0.0, 1.0)
        img_arm = np.stack([arm_r, arm_g, arm_b], axis=0)
        return img_base, img_arm

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx = idx // self.episode_length
        step = idx % self.episode_length

        obs_indices = np.clip(
            np.arange(step - self.n_obs_steps + 1, step + 1), 0, self.episode_length - 1
        )
        act_indices = np.clip(
            np.arange(step - self.n_obs_steps + 1, step - self.n_obs_steps + 1 + self.horizon),
            0,
            self.episode_length - 1,
        )

        rng = np.random.default_rng(10000 * ep_idx + step)
        img_base_list, img_arm_list = [], []
        for s in obs_indices:
            ib, ia = self._make_dual_views(ep_idx, int(s))
            img_base_list.append(ib)
            img_arm_list.append(ia)

        depth_base = rng.uniform(-0.8, 0.8, size=(self.n_obs_steps, self.num_depth_points, 3)).astype(np.float32)
        depth_arm = rng.uniform(-0.5, 0.5, size=(self.n_obs_steps, self.num_depth_points, 3)).astype(np.float32)
        lidar = rng.uniform(-1.5, 1.5, size=(self.n_obs_steps, self.num_lidar_points, 3)).astype(np.float32)
        # Place a synthetic obstacle cluster correlated with episode phase
        lidar[..., 0] += 0.3 * np.cos(self.ep_phases[ep_idx])
        lidar[..., 1] += 0.3 * np.sin(self.ep_phases[ep_idx])

        obs: Dict = {
            "image_base": torch.from_numpy(np.stack(img_base_list, axis=0)),
            "image_arm": torch.from_numpy(np.stack(img_arm_list, axis=0)),
            "depth_base": torch.from_numpy(depth_base),
            "depth_arm": torch.from_numpy(depth_arm),
            "lidar": torch.from_numpy(lidar),
            "agent_pos": torch.from_numpy(self.states[ep_idx][obs_indices]),
            "prompt": self.prompts[ep_idx],
        }
        if self.include_precomputed_vlie:
            obs["logic_embed"] = torch.from_numpy(
                rng.normal(0.0, 0.5, size=(self.vlie_top_k, self.vlie_embed_dim)).astype(np.float32)
            )

        return {
            "obs": obs,
            "action": torch.from_numpy(self.actions[ep_idx][act_indices]),
        }
