"""Multi-stage Pyramid CNN / PointNet encoder for Depth and LiDAR point clouds."""

import torch
import torch.nn as nn


class MultiStagePointNetEncoder(nn.Module):
    """Multi-scale pyramid 1D CNN encoder for 3D point clouds (Depth and LiDAR).

    Follows the multi-stage local-global pyramid feature aggregation from MindExplore/iDP3,
    serving as the PyramidCNN backbone in Uni-Sight (Section 4.3.1 & 4.3.2).
    """

    def __init__(
        self,
        in_channels: int = 3,
        h_dim: int = 128,
        out_channels: int = 128,
        num_layers: int = 4,
        use_layernorm: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.h_dim = h_dim
        self.out_channels = out_channels
        self.num_layers = num_layers

        self.act = nn.LeakyReLU(negative_slope=0.0, inplace=False)
        self.conv_in = nn.Conv1d(in_channels, h_dim, kernel_size=1)
        self.layers = nn.ModuleList()
        self.global_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.layers.append(nn.Conv1d(h_dim, h_dim, kernel_size=1))
            self.global_layers.append(nn.Conv1d(h_dim * 2, h_dim, kernel_size=1))
        self.conv_out = nn.Conv1d(h_dim * self.num_layers, out_channels, kernel_size=1)
        self.final_norm = nn.LayerNorm(out_channels) if use_layernorm else nn.Identity()

    def forward(self, x: torch.Tensor, return_multi_scale: bool = False):
        """
        Args:
            x: Point cloud tensor of shape (B, N, C).
            return_multi_scale: If True, also returns per-stage pooled pyramid tokens (B, num_layers, h_dim).
        Returns:
            x_global: Global spatial feature of shape (B, out_channels).
            Optional pyramid_tokens: (B, num_layers, h_dim).
        """
        x = x.transpose(1, 2)  # (B, C, N)
        y = self.act(self.conv_in(x))
        feat_list = []
        stage_globals = []
        for i in range(self.num_layers):
            y = self.act(self.layers[i](y))
            y_global = y.max(-1, keepdim=True).values
            y = torch.cat([y, y_global.expand_as(y)], dim=1)
            y = self.act(self.global_layers[i](y))
            feat_list.append(y)
            if return_multi_scale:
                stage_globals.append(y.max(-1).values)

        fused = torch.cat(feat_list, dim=1)
        fused = self.conv_out(fused)
        x_global = self.final_norm(fused.max(-1).values)

        if return_multi_scale:
            pyramid_tokens = torch.stack(stage_globals, dim=1)  # (B, num_layers, h_dim)
            return x_global, pyramid_tokens
        return x_global


# Alias matching the paper terminology (PyramidCNN in Algorithm 1 & Eq. 11)
PyramidPointCloudEncoder = MultiStagePointNetEncoder
