"""Multi-Domain Encoders for Uni-Sight DTP (Section 4.3.1, Eq. 11 & Section 4.3.2).

- E_rgb: R3M ResNet visual encoder for dual RGB views (base-view & arm-view).
- E_depth: PyramidCNN (MultiStagePointNet) for depth-derived 3D point clouds.
- E_state: MLP for proprioceptive robot state (base + 6-DOF arm).
- E_lidar: PyramidCNN (MultiStagePointNet) for 3D LiDAR point clouds X_L.
"""

from typing import List, Optional, Tuple, Type
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from termcolor import cprint

from uni_sight.model.vision_3d.multi_stage_pointnet import MultiStagePointNetEncoder
import uni_sight.model.vision_3d.point_process as point_process


def create_mlp(
    input_dim: int,
    output_dim: int,
    net_arch: List[int],
    activation_fn: Type[nn.Module] = nn.ReLU,
    squash_output: bool = False,
) -> List[nn.Module]:
    if len(net_arch) > 0:
        modules: List[nn.Module] = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []
    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())
    if output_dim > 0:
        last_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules


def _build_resnet_backbone(arch: str = "resnet18", pretrained: bool = False) -> Tuple[nn.Module, int]:
    """Build an R3M-compatible ResNet visual backbone."""
    if pretrained:
        try:
            from r3m import load_r3m

            model = load_r3m(arch)
            if isinstance(model, nn.DataParallel):
                model = model.module
            feat_dim = 2048 if arch == "resnet50" else 512
            cprint(f"[R3MRGBEncoder] Loaded pretrained R3M ({arch}).", "green")
            return model, feat_dim
        except Exception as exc:
            cprint(
                f"[R3MRGBEncoder] R3M checkpoint unavailable ({exc}); "
                f"falling back to torchvision {arch} (pretrained=False).",
                "yellow",
            )

    if arch == "resnet18":
        backbone = torchvision.models.resnet18(weights=None)
        feat_dim = 512
    elif arch == "resnet34":
        backbone = torchvision.models.resnet34(weights=None)
        feat_dim = 512
    elif arch == "resnet50":
        backbone = torchvision.models.resnet50(weights=None)
        feat_dim = 2048
    else:
        raise ValueError(f"Unsupported R3M ResNet architecture: {arch}")

    backbone.fc = nn.Identity()
    return backbone, feat_dim


class R3MRGBEncoder(nn.Module):
    """Dual-view R3M RGB encoder (E_rgb in Eq. 11) for base-view and arm-view cameras."""

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = False,
        frozen: bool = False,
        share_weights: bool = False,
        out_dim: int = 256,
        img_size: Tuple[int, int] = (224, 224),
    ):
        super().__init__()
        self.img_size = tuple(img_size)
        base_backbone, feat_dim = _build_resnet_backbone(arch=arch, pretrained=pretrained)
        if frozen:
            for p in base_backbone.parameters():
                p.requires_grad_(False)

        self.base_encoder = base_backbone
        self.arm_encoder = base_backbone if share_weights else copy.deepcopy(base_backbone)
        self.feat_dim = feat_dim
        self.out_dim = out_dim

        self.proj_base = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.proj_arm = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def _preprocess(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim == 4 and img.shape[-1] == 3 and img.shape[1] != 3:
            img = img.permute(0, 3, 1, 2)
        if img.max() > 1.0 + 1e-4:
            img = img / 255.0
        if img.shape[-2:] != self.img_size:
            img = F.interpolate(img, size=self.img_size, mode="bilinear", align_corners=False)
        return img

    def forward(
        self, img_base: torch.Tensor, img_arm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            img_base: (B, 3, H, W)
            img_arm: (B, 3, H, W)
        Returns:
            f_rgb_base: (B, out_dim)
            f_rgb_arm: (B, out_dim)
        """
        ib = self._preprocess(img_base)
        ia = self._preprocess(img_arm)
        fb = self.proj_base(self.base_encoder(ib))
        fa = self.proj_arm(self.arm_encoder(ia))
        return fb, fa


class DepthPyramidEncoder(nn.Module):
    """Dual-view Depth-to-PointCloud PyramidCNN encoder (E_depth in Eq. 11)."""

    def __init__(
        self,
        in_channels: int = 3,
        h_dim: int = 128,
        out_dim: int = 256,
        num_layers: int = 4,
        num_points: int = 1024,
        point_downsample: bool = True,
        share_weights: bool = False,
    ):
        super().__init__()
        self.num_points = num_points
        self.point_downsample = point_downsample
        self.out_dim = out_dim

        self.base_depth_net = MultiStagePointNetEncoder(
            in_channels=in_channels, h_dim=h_dim, out_channels=out_dim, num_layers=num_layers
        )
        self.arm_depth_net = (
            self.base_depth_net
            if share_weights
            else MultiStagePointNetEncoder(
                in_channels=in_channels, h_dim=h_dim, out_channels=out_dim, num_layers=num_layers
            )
        )

    def forward(
        self, depth_base: torch.Tensor, depth_arm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.point_downsample:
            depth_base = point_process.uniform_sampling_torch(depth_base, self.num_points)
            depth_arm = point_process.uniform_sampling_torch(depth_arm, self.num_points)
        fb = self.base_depth_net(depth_base)
        fa = self.arm_depth_net(depth_arm)
        return fb, fa


class StateMLPEncoder(nn.Module):
    """Proprioceptive robot state MLP encoder (E_state in Eq. 11)."""

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Tuple[int, ...] = (128, 256),
        out_dim: int = 256,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.out_dim = out_dim
        self.mlp = nn.Sequential(
            *create_mlp(state_dim, out_dim, list(hidden_dims), activation_fn=nn.GELU)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.mlp(state)


class LiDARPyramidEncoder(nn.Module):
    """PyramidCNN encoder for 3D LiDAR point cloud X_L (Algorithm 1 line 8 & Section 4.3.2)."""

    def __init__(
        self,
        in_channels: int = 3,
        h_dim: int = 128,
        out_dim: int = 256,
        num_layers: int = 4,
        num_points: int = 2048,
        point_downsample: bool = True,
    ):
        super().__init__()
        self.num_points = num_points
        self.point_downsample = point_downsample
        self.out_dim = out_dim
        self.net = MultiStagePointNetEncoder(
            in_channels=in_channels, h_dim=h_dim, out_channels=out_dim, num_layers=num_layers
        )
        self.stage_proj = nn.Linear(h_dim, out_dim)

    def forward(
        self, lidar_pc: torch.Tensor, return_tokens: bool = True
    ):
        """
        Args:
            lidar_pc: (B, N, 3) LiDAR point cloud.
        Returns:
            f_L_global: (B, out_dim)
            f_L_tokens (optional): (B, num_layers + 1, out_dim) multi-scale LiDAR tokens.
        """
        if self.point_downsample:
            lidar_pc = point_process.uniform_sampling_torch(lidar_pc, self.num_points)
        f_global, stage_tokens = self.net(lidar_pc, return_multi_scale=True)
        if not return_tokens:
            return f_global
        tokens = torch.cat([f_global.unsqueeze(1), self.stage_proj(stage_tokens)], dim=1)
        return f_global, tokens
