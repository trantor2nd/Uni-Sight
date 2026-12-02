"""Point cloud processing utilities (adapted from MindExplore / iDP3)."""

import numpy as np
import torch

__all__ = [
    "shuffle_point_numpy",
    "pad_point_numpy",
    "uniform_sampling_numpy",
    "shuffle_point_torch",
    "pad_point_torch",
    "uniform_sampling_torch",
    "depth_to_pointcloud",
]


def shuffle_point_numpy(point_cloud: np.ndarray) -> np.ndarray:
    _, N, _ = point_cloud.shape
    indices = np.random.permutation(N)
    return point_cloud[:, indices]


def pad_point_numpy(point_cloud: np.ndarray, num_points: int) -> np.ndarray:
    B, N, C = point_cloud.shape
    if num_points > N:
        num_pad = num_points - N
        pad_points = np.zeros((B, num_pad, C), dtype=point_cloud.dtype)
        point_cloud = np.concatenate([point_cloud, pad_points], axis=1)
        point_cloud = shuffle_point_numpy(point_cloud)
    return point_cloud


def uniform_sampling_numpy(point_cloud: np.ndarray, num_points: int) -> np.ndarray:
    _, N, _ = point_cloud.shape
    if N == 0:
        return np.zeros((point_cloud.shape[0], num_points, point_cloud.shape[2]), dtype=np.float32)
    if num_points > N:
        return pad_point_numpy(point_cloud, num_points)
    indices = np.random.permutation(N)[:num_points]
    return point_cloud[:, indices]


def shuffle_point_torch(point_cloud: torch.Tensor) -> torch.Tensor:
    _, N, _ = point_cloud.shape
    indices = torch.randperm(N, device=point_cloud.device)
    return point_cloud[:, indices]


def pad_point_torch(point_cloud: torch.Tensor, num_points: int) -> torch.Tensor:
    B, N, C = point_cloud.shape
    if num_points > N:
        num_pad = num_points - N
        pad_points = torch.zeros(B, num_pad, C, device=point_cloud.device, dtype=point_cloud.dtype)
        point_cloud = torch.cat([point_cloud, pad_points], dim=1)
        point_cloud = shuffle_point_torch(point_cloud)
    return point_cloud


def uniform_sampling_torch(point_cloud: torch.Tensor, num_points: int) -> torch.Tensor:
    _, N, _ = point_cloud.shape
    if num_points == N:
        return point_cloud
    if num_points > N:
        return pad_point_torch(point_cloud, num_points)
    indices = torch.randperm(N, device=point_cloud.device)[:num_points]
    return point_cloud[:, indices]


def depth_to_pointcloud(
    depth_image: np.ndarray,
    fx: float = 388.81756591796875,
    fy: float = 388.81756591796875,
    cx: float = 319.6447448730469,
    cy: float = 237.4071502685547,
    depth_scale: float = 1000.0,
) -> np.ndarray:
    """Convert a 2D depth map (in mm by default) into an (N, 3) 3D point cloud."""
    height, width = depth_image.shape
    depth_m = depth_image.astype(np.float32) / depth_scale
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    valid_mask = depth_m > 0
    if not np.any(valid_mask):
        return np.zeros((1, 3), dtype=np.float32)
    z = depth_m[valid_mask]
    x = (u[valid_mask] - cx) * z / fx
    y = (v[valid_mask] - cy) * z / fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)
