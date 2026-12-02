"""Latent Feature Aligner (LFA) — Uni-Sight Section 4.2, Fig. 2, Fig. 4, Eq. (6)-(10).

Uses DiFT (Emergent Correspondence from Image Diffusion, NeurIPS 2023) to extract
spatial-semantic latent features (z_b, z_a) from base-view and arm-view RGB images,
computes cross-view cosine correspondence (Eq. 9), and fuses both views through the
Refactor MLP (Eq. 10) into a unified view-aligned representation z_align.
"""

from typing import Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from termcolor import cprint

from uni_sight.model.lfa.dift_sd import SDFeaturizer


class LightweightDiffusionLatentExtractor(nn.Module):
    """Lightweight latent-diffusion feature extractor mirroring Eq. (7)-(8) for fast tests.

    Applies explicit DDPM forward noise q(z^k | z^0) = N(sqrt(alpha_bar_k) z^0, (1 - alpha_bar_k) I)
    in a compact latent space and extracts spatial features via a U-Net style residual encoder-decoder.
    """

    def __init__(self, latent_dim: int = 128, num_timesteps: int = 1000):
        super().__init__()
        self.latent_dim = latent_dim
        betas = torch.linspace(0.00085, 0.012, num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

        self.vae_enc = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=4),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, latent_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.SiLU(),
        )
        self.unet_down = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.SiLU(),
        )
        self.unet_up = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, latent_dim, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(latent_dim * 2, latent_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, latent_dim),
            nn.SiLU(),
        )

    def forward(self, img_tensor: torch.Tensor, t: int = 261) -> torch.Tensor:
        z0 = self.vae_enc(img_tensor)
        alpha_bar = self.alphas_cumprod[min(t, len(self.alphas_cumprod) - 1)]
        noise = torch.randn_like(z0)
        zk = torch.sqrt(alpha_bar) * z0 + torch.sqrt(1.0 - alpha_bar) * noise
        down = self.unet_down(zk)
        up = self.unet_up(down)
        if up.shape[-2:] != zk.shape[-2:]:
            up = F.interpolate(up, size=zk.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([up, zk], dim=1))


class LatentFeatureAligner(nn.Module):
    """Latent Feature Aligner (LFA) powered by DiFT (Stable Diffusion).

    Modes:
        - 'dift': Runs frozen pretrained Stable Diffusion via `SDFeaturizer` (DiFT) online.
        - 'precomputed': Consumes pre-extracted DiFT feature maps `(z_b, z_a)` from disk/dataset
          (generated via `scripts/extract_lfa_features.py`) and passes them through the Refactor MLP.
        - 'lightweight': Uses a compact latent-diffusion extractor for fast smoke tests without
          downloading multi-GB Stable Diffusion weights.
    """

    def __init__(
        self,
        mode: str = "dift",
        sd_model_id: str = "stabilityai/stable-diffusion-2-1",
        sd_timestep: int = 261,
        up_ft_index: int = 1,
        ensemble_size: int = 1,
        dift_channels: int = 1280,
        out_dim: int = 256,
        pool_grid_size: int = 2,
        use_correspondence_refine: bool = True,
        dift_img_size: int = 256,
        torch_dtype: str = "float16",
    ):
        super().__init__()
        self.mode = mode
        self.sd_model_id = sd_model_id
        self.sd_timestep = sd_timestep
        self.up_ft_index = up_ft_index
        self.ensemble_size = ensemble_size
        self.out_dim = out_dim
        self.pool_grid_size = pool_grid_size
        self.use_correspondence_refine = use_correspondence_refine
        self.dift_img_size = dift_img_size
        self._dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype

        self.sd_featurizer: Optional[SDFeaturizer] = None
        self.lightweight_extractor: Optional[LightweightDiffusionLatentExtractor] = None

        if self.mode == "dift":
            self.feat_channels = dift_channels
            # Lazily initialized on first forward or explicitly via init_sd_featurizer()
            # so DDP/device placement works cleanly.
        elif self.mode == "precomputed":
            self.feat_channels = dift_channels
        elif self.mode == "lightweight":
            self.feat_channels = 128
            self.lightweight_extractor = LightweightDiffusionLatentExtractor(
                latent_dim=self.feat_channels
            )
        else:
            raise ValueError(f"Unsupported LFA mode: {self.mode}")

        self.spatial_pool = nn.AdaptiveAvgPool2d((pool_grid_size, pool_grid_size))

        # Refactor MLP (Fig. 2 & Eq. 10): z_align = MLP([z_b, z_a])
        # When correspondence refinement is enabled, z_a_warped is also concatenated or added.
        in_channels = self.feat_channels * 2
        self.refactor_mlp = nn.Sequential(
            nn.Linear(in_channels, out_dim * 2),
            nn.LayerNorm(out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def init_sd_featurizer(self, device: Optional[torch.device] = None):
        if self.sd_featurizer is None and self.mode == "dift":
            dev = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
            cprint(f"[LFA] Initializing DiFT SDFeaturizer ({self.sd_model_id}) on {dev}", "green")
            self.sd_featurizer = SDFeaturizer(
                sd_id=self.sd_model_id,
                device=dev,
                torch_dtype=self._dtype,
            )

    @staticmethod
    def compute_cosine_similarity(
        z_b: torch.Tensor, z_a: torch.Tensor
    ) -> torch.Tensor:
        """Compute point-wise cross-view cosine similarity matrix s_ij(z_b, z_a) (Eq. 9).

        Args:
            z_b: Base-view latent feature map (B, C, H, W).
            z_a: Arm-view latent feature map (B, C, H, W).
        Returns:
            sim: Cosine similarity matrix of shape (B, H*W, H*W).
        """
        B, C, H, W = z_b.shape
        zb_flat = F.normalize(z_b.flatten(2).transpose(1, 2), dim=-1)  # (B, HW, C)
        za_flat = F.normalize(z_a.flatten(2).transpose(1, 2), dim=-1)  # (B, HW, C)
        return torch.bmm(zb_flat, za_flat.transpose(1, 2))  # (B, HW, HW)

    def _extract_view_latents(
        self,
        img_base: torch.Tensor,
        img_arm: torch.Tensor,
        prompts: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "dift":
            self.init_sd_featurizer(device=img_base.device)
            # Resize & normalize to [-1, 1] as expected by Stable Diffusion VAE
            ib = img_base
            ia = img_arm
            if ib.max() > 1.0 + 1e-4:
                ib = ib / 255.0
                ia = ia / 255.0
            ib = F.interpolate(
                ib, size=(self.dift_img_size, self.dift_img_size), mode="bilinear", align_corners=False
            )
            ia = F.interpolate(
                ia, size=(self.dift_img_size, self.dift_img_size), mode="bilinear", align_corners=False
            )
            ib = ib * 2.0 - 1.0
            ia = ia * 2.0 - 1.0
            prompt_arg = list(prompts) if prompts is not None else ""
            z_b = self.sd_featurizer.forward(
                ib,
                prompt=prompt_arg,
                t=self.sd_timestep,
                up_ft_index=self.up_ft_index,
                ensemble_size=self.ensemble_size,
            )
            z_a = self.sd_featurizer.forward(
                ia,
                prompt=prompt_arg,
                t=self.sd_timestep,
                up_ft_index=self.up_ft_index,
                ensemble_size=self.ensemble_size,
            )
            return z_b.to(img_base.device, dtype=img_base.dtype), z_a.to(
                img_arm.device, dtype=img_arm.dtype
            )

        if self.mode == "lightweight":
            ib = img_base / 255.0 if img_base.max() > 1.0 + 1e-4 else img_base
            ia = img_arm / 255.0 if img_arm.max() > 1.0 + 1e-4 else img_arm
            z_b = self.lightweight_extractor(ib * 2.0 - 1.0, t=self.sd_timestep)
            z_a = self.lightweight_extractor(ia * 2.0 - 1.0, t=self.sd_timestep)
            return z_b, z_a

        raise RuntimeError(f"_extract_view_latents called in mode={self.mode}")

    def forward(
        self,
        img_base: Optional[torch.Tensor] = None,
        img_arm: Optional[torch.Tensor] = None,
        prompts: Optional[Sequence[str]] = None,
        z_b_precomputed: Optional[torch.Tensor] = None,
        z_a_precomputed: Optional[torch.Tensor] = None,
        return_similarity: bool = False,
    ):
        """Produce view-aligned tokens z_align of shape (B, N_align, out_dim).

        Matches Eq. (9) & Eq. (10): computes cross-view cosine similarity in Stable Diffusion
        latent space and refines concatenated multi-view features via Refactor MLP.
        """
        if self.mode == "precomputed":
            assert z_b_precomputed is not None and z_a_precomputed is not None, (
                "LFA in 'precomputed' mode requires `z_b_precomputed` and `z_a_precomputed`."
            )
            z_b, z_a = z_b_precomputed, z_a_precomputed
        else:
            assert img_base is not None and img_arm is not None
            z_b, z_a = self._extract_view_latents(img_base, img_arm, prompts=prompts)

        # Pool spatial maps to fixed grid tokens (B, C, G, G)
        zb_grid = self.spatial_pool(z_b)
        za_grid = self.spatial_pool(z_a)
        sim = self.compute_cosine_similarity(zb_grid, za_grid)  # (B, G*G, G*G)

        zb_tok = zb_grid.flatten(2).transpose(1, 2)  # (B, G*G, C)
        za_tok = za_grid.flatten(2).transpose(1, 2)  # (B, G*G, C)

        if self.use_correspondence_refine:
            # Soft correspondence alignment: warp arm-view features into base-view spatial grid
            attn_weights = F.softmax(sim * 10.0, dim=-1)
            za_aligned = torch.bmm(attn_weights, za_tok)  # (B, G*G, C)
            za_combined = 0.5 * (za_tok + za_aligned)
        else:
            za_combined = za_tok

        # Eq. (10): z_align = MLP([z_b, z_a])
        z_concat = torch.cat([zb_tok, za_combined], dim=-1)  # (B, G*G, 2*C)
        z_align = self.refactor_mlp(z_concat)  # (B, G*G, out_dim)

        if return_similarity:
            return z_align, sim
        return z_align
