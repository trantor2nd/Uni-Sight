"""LiDAR-Guided Constraint Transformer Decoder g(f_L, f_u, t) — Uni-Sight Section 4.3.2, Eq. (14)-(16).

Combines the PyramidCNN LiDAR spatial feature f_L, the diffusion timestep embedding t,
and the intermediate U-Net bottleneck feature f_u inside a Transformer Decoder to predict
the LiDAR-guided residual action correction:
    a_hat^0 = u_theta(n_t, f_m, t) + g(f_L, f_u, t)   (Eq. 14)
During inference, g(f_L, f_u, t) compensates at every denoising timestep t (Eq. 16).
"""

from typing import Union
import torch
import torch.nn as nn

from uni_sight.model.dtp.positional_embedding import SinusoidalPosEmb


class LiDARConstraintDecoder(nn.Module):
    """Transformer decoder g(f_L, f_u, t) enforcing 3D LiDAR spatial constraints during denoising."""

    def __init__(
        self,
        action_dim: int,
        horizon: int,
        lidar_dim: int = 256,
        unet_mid_dim: int = 1024,
        d_model: int = 256,
        nhead: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
        zero_init_output: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.d_model = d_model

        # Timestep encoding t
        self.time_encoder = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.Mish(),
            nn.Linear(d_model * 2, d_model),
        )

        # Project LiDAR spatial features f_L and intermediate U-Net features f_u into d_model
        self.lidar_proj = nn.Sequential(
            nn.Linear(lidar_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.unet_feat_proj = nn.Sequential(
            nn.Linear(unet_mid_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Learnable horizon queries representing the action sequence steps
        self.horizon_queries = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.memory_type_embed = nn.Parameter(torch.randn(3, 1, d_model) * 0.02)  # [LiDAR, U-Net, Time]

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, action_dim)

        if zero_init_output:
            # Start as zero residual so Stage 2 fine-tuning preserves frozen U-Net initialization
            nn.init.zeros_(self.action_head.weight)
            nn.init.zeros_(self.action_head.bias)

    def forward(
        self,
        f_lidar: torch.Tensor,
        f_unet: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
    ) -> torch.Tensor:
        """
        Args:
            f_lidar: LiDAR spatial features of shape (B, lidar_dim) or (B, N_L, lidar_dim).
            f_unet: Intermediate U-Net features f_u of shape (B, H_mid, unet_mid_dim).
            timestep: Diffusion timestep (B,) or scalar int.
        Returns:
            delta_action: LiDAR-guided action compensation of shape (B, horizon, action_dim).
        """
        B = f_unet.shape[0]
        device = f_unet.device

        if f_lidar.ndim == 2:
            f_lidar = f_lidar.unsqueeze(1)
        if f_unet.ndim == 2:
            f_unet = f_unet.unsqueeze(1)

        if not torch.is_tensor(timestep):
            timesteps = torch.tensor([timestep], dtype=torch.long, device=device)
        elif timestep.ndim == 0:
            timesteps = timestep[None].to(device)
        else:
            timesteps = timestep.to(device)
        timesteps = timesteps.expand(B)

        t_emb = self.time_encoder(timesteps).unsqueeze(1)  # (B, 1, d_model)
        lidar_tok = self.lidar_proj(f_lidar) + self.memory_type_embed[0]
        unet_tok = self.unet_feat_proj(f_unet) + self.memory_type_embed[1]
        time_tok = t_emb + self.memory_type_embed[2]

        memory = torch.cat([lidar_tok, unet_tok, time_tok], dim=1)  # (B, N_L + H_mid + 1, d_model)
        tgt = self.horizon_queries.expand(B, -1, -1) + t_emb  # (B, horizon, d_model)

        decoded = self.transformer_decoder(tgt=tgt, memory=memory)
        delta_action = self.action_head(self.out_norm(decoded))
        return delta_action
