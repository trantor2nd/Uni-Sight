"""Uni-Sight Policy — End-to-End VLA Policy Unifying VLIE, DiFT-LFA, and LiDAR-Conditioned DTP.

Implements Algorithm 1 and Equations (3)-(16) from:
  "Uni-Sight: An E2E Vision-Language-Action System Unifying Multi-View Alignment
   and Multi-Modal Fusion" (ACM MM 2025).
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from termcolor import cprint

from uni_sight.common.model_util import print_params
from uni_sight.model.common.normalizer import LinearNormalizer
from uni_sight.policy.base_policy import BasePolicy
from uni_sight.model.vlie.qwen_vlie import VisionLanguageInsightEngine
from uni_sight.model.lfa.latent_aligner import LatentFeatureAligner
from uni_sight.model.dtp.encoders import (
    R3MRGBEncoder,
    DepthPyramidEncoder,
    StateMLPEncoder,
    LiDARPyramidEncoder,
)
from uni_sight.model.dtp.fusion import AttentionFusionAdapter
from uni_sight.model.dtp.conditional_unet1d import ConditionalUnet1D
from uni_sight.model.dtp.mask_generator import LowdimMaskGenerator


class UniSightPolicy(BasePolicy):
    """Unified Vision-Language-Action Policy combining VLIE, LFA (DiFT), and DTP (LiDAR-guided)."""

    def __init__(
        self,
        shape_meta: dict,
        noise_scheduler: DDIMScheduler,
        horizon: int = 16,
        n_action_steps: int = 15,
        n_obs_steps: int = 2,
        num_inference_steps: int = 10,
        # Feature & Fusion dimensions
        embed_dim: int = 256,
        fusion_dim: int = 256,
        fusion_num_heads: int = 4,
        fusion_type: str = "dtp",  # 'dtp' | 'concat' | 'add'
        # Module toggles (for full system & Table 2/3 ablations)
        use_vlie: bool = True,
        use_lfa: bool = True,
        use_depth: bool = True,
        use_lidar_cond: bool = True,
        fuse_lidar_in_adapter: bool = False,
        # Training stage control:
        #   'joint': end-to-end joint training (Section 5.2)
        #   'base': stage 1 — train encoders + fusion + base U-Net without LiDAR decoder
        #   'lidar_refine': stage 2 — freeze base diffusion U-Net theta, train LiDAR constraint g (Section 4.3.2)
        training_stage: str = "joint",
        # Submodule configs
        vlie_cfg: Optional[dict] = None,
        lfa_cfg: Optional[dict] = None,
        rgb_encoder_cfg: Optional[dict] = None,
        depth_encoder_cfg: Optional[dict] = None,
        lidar_encoder_cfg: Optional[dict] = None,
        state_encoder_cfg: Optional[dict] = None,
        lidar_decoder_cfg: Optional[dict] = None,
        # Diffusion 1D U-Net config (adapted from MindExplore / iDP3)
        diffusion_step_embed_dim: int = 128,
        down_dims: Tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        condition_type: str = "film",
        use_down_condition: bool = True,
        use_mid_condition: bool = True,
        use_up_condition: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.shape_meta = shape_meta
        self.horizon = horizon
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.num_inference_steps = num_inference_steps or noise_scheduler.config.num_train_timesteps
        self.embed_dim = embed_dim
        self.fusion_dim = fusion_dim
        self.fusion_type = fusion_type
        self.condition_type = condition_type
        self.training_stage = training_stage
        self.kwargs = kwargs

        self.use_vlie = use_vlie
        self.use_lfa = use_lfa
        self.use_depth = use_depth
        self.use_lidar_cond = use_lidar_cond and (training_stage != "base")
        self.fuse_lidar_in_adapter = fuse_lidar_in_adapter

        # Parse action & state dimensions from shape_meta
        action_shape = shape_meta["action"]["shape"]
        self.action_dim = action_shape[0] if len(action_shape) == 1 else action_shape[0] * action_shape[1]
        state_dim = shape_meta["obs"]["agent_pos"]["shape"][0]

        # 1. Vision-Language Insight Engine (VLIE — Qwen2.5-VL)
        self.vlie = None
        if self.use_vlie:
            v_cfg = dict(vlie_cfg or {})
            v_cfg.setdefault("out_dim", embed_dim)
            self.vlie = VisionLanguageInsightEngine(**v_cfg)

        # 2. Latent Feature Aligner (LFA — DiFT / Stable Diffusion)
        self.lfa = None
        if self.use_lfa:
            l_cfg = dict(lfa_cfg or {})
            l_cfg.setdefault("out_dim", embed_dim)
            self.lfa = LatentFeatureAligner(**l_cfg)

        # 3. Multi-Domain Encoders (DTP Section 4.3.1, Eq. 11)
        r_cfg = dict(rgb_encoder_cfg or {})
        r_cfg.setdefault("out_dim", embed_dim)
        self.rgb_encoder = R3MRGBEncoder(**r_cfg)

        self.depth_encoder = None
        if self.use_depth:
            d_cfg = dict(depth_encoder_cfg or {})
            d_cfg.setdefault("out_dim", embed_dim)
            self.depth_encoder = DepthPyramidEncoder(**d_cfg)

        s_cfg = dict(state_encoder_cfg or {})
        s_cfg.setdefault("out_dim", embed_dim)
        self.state_encoder = StateMLPEncoder(state_dim=state_dim, **s_cfg)

        # LiDAR PyramidCNN Encoder (Algorithm 1 line 8 & Section 4.3.2)
        self.lidar_encoder = None
        if self.use_lidar_cond or self.fuse_lidar_in_adapter:
            lp_cfg = dict(lidar_encoder_cfg or {})
            lp_cfg.setdefault("out_dim", embed_dim)
            self.lidar_encoder = LiDARPyramidEncoder(**lp_cfg)

        # 4. Attention-Based Fusion Adapter (DTP Section 4.3.1, Eq. 12-13)
        modality_dims: Dict[str, int] = {"rgb": embed_dim, "state": embed_dim}
        if self.use_depth:
            modality_dims["depth"] = embed_dim
        if self.use_vlie:
            modality_dims["logic"] = embed_dim
        if self.use_lfa:
            modality_dims["align"] = embed_dim
        if self.fuse_lidar_in_adapter:
            modality_dims["lidar"] = embed_dim

        self.fusion_adapter = AttentionFusionAdapter(
            modality_dims=modality_dims,
            fusion_dim=fusion_dim,
            out_dim=fusion_dim,
            num_heads=fusion_num_heads,
            fusion_type=fusion_type,
        )

        # 5. Base Conditional 1D Diffusion U-Net u_theta(n_t, f_m, t)
        self.unet = ConditionalUnet1D(
            input_dim=self.action_dim,
            local_cond_dim=None,
            global_cond_dim=fusion_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=list(down_dims),
            kernel_size=kernel_size,
            n_groups=n_groups,
            condition_type=condition_type,
            use_down_condition=use_down_condition,
            use_mid_condition=use_mid_condition,
            use_up_condition=use_up_condition,
        )

        # 6. LiDAR-Guided Constraint Transformer Decoder g(f_L, f_u, t) (Eq. 14-16)
        self.lidar_decoder = None
        if self.use_lidar_cond:
            from uni_sight.model.dtp.lidar_constraint import LiDARConstraintDecoder

            ld_cfg = dict(lidar_decoder_cfg or {})
            ld_cfg.setdefault("d_model", fusion_dim)
            self.lidar_decoder = LiDARConstraintDecoder(
                action_dim=self.action_dim,
                horizon=self.horizon,
                lidar_dim=embed_dim,
                unet_mid_dim=self.unet.mid_dim,
                **ld_cfg,
            )

        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=self.action_dim,
            obs_dim=0,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False,
        )
        self.normalizer = LinearNormalizer()

        # Apply Stage 2 freezing if requested (Section 4.3.2)
        if self.training_stage == "lidar_refine":
            self.freeze_base_diffusion()

        print_params(self)

    def freeze_base_diffusion(self):
        """Freeze base perception/fusion/U-Net parameters theta for Stage 2 LiDAR training (Section 4.3.2)."""
        cprint("[UniSightPolicy] Freezing base U-Net & encoders for Stage 2 LiDAR-guided training.", "yellow")
        for module in [self.rgb_encoder, self.depth_encoder, self.state_encoder, self.fusion_adapter, self.unet]:
            if module is not None:
                module.eval()
                for p in module.parameters():
                    p.requires_grad_(False)
        if self.vlie is not None:
            for p in self.vlie.parameters():
                p.requires_grad_(False)
        if self.lfa is not None:
            for p in self.lfa.parameters():
                p.requires_grad_(False)
        # Keep LiDAR encoder & LiDAR constraint decoder trainable
        for module in [self.lidar_encoder, self.lidar_decoder]:
            if module is not None:
                module.train()
                for p in module.parameters():
                    p.requires_grad_(True)

    def set_normalizer(self, normalizer: LinearNormalizer):
        device = self.device
        self.normalizer.load_state_dict(normalizer.state_dict())
        self.normalizer.to(device)

    @staticmethod
    def _ensure_nchw(img: torch.Tensor) -> torch.Tensor:
        """Convert (..., H, W, 3) to (..., 3, H, W) and normalize to [0, 1] if in [0, 255]."""
        if img.shape[-1] == 3 and img.shape[-3] != 3:
            if img.ndim == 5:
                img = img.permute(0, 1, 4, 2, 3)
            elif img.ndim == 4:
                img = img.permute(0, 3, 1, 2)
        if img.max() > 1.0 + 1e-4:
            img = img / 255.0
        return img

    def encode_observations(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run VLIE, LFA, Multi-Domain Encoders, Fusion Adapter, and LiDAR PyramidCNN.

        Returns:
            f_m: Global fused multi-sensor condition (B, fusion_dim) (or token seq for cross_attention).
            f_lidar_tokens: Multi-scale LiDAR spatial tokens (B, N_L, embed_dim) or None.
        """
        nobs = self.normalizer.normalize(obs_dict)

        img_base = self._ensure_nchw(nobs["image_base"])  # (B, To, 3, H, W)
        img_arm = self._ensure_nchw(nobs["image_arm"])    # (B, To, 3, H, W)
        state = nobs["agent_pos"]                         # (B, To, D_s)

        B = img_base.shape[0]
        To = min(img_base.shape[1], self.n_obs_steps)

        img_base = img_base[:, :To]
        img_arm = img_arm[:, :To]
        state = state[:, :To]

        # 1. RGB features (R3M) across observation steps
        fb_rgb, fa_rgb = self.rgb_encoder(
            img_base.reshape(B * To, *img_base.shape[2:]),
            img_arm.reshape(B * To, *img_arm.shape[2:]),
        )
        rgb_tokens = torch.cat(
            [fb_rgb.reshape(B, To, -1), fa_rgb.reshape(B, To, -1)], dim=1
        )  # (B, 2*To, D)

        # 2. State features (MLP)
        state_tokens = self.state_encoder(state.reshape(B * To, -1)).reshape(B, To, -1)

        modality_features: Dict[str, torch.Tensor] = {
            "rgb": rgb_tokens,
            "state": state_tokens,
        }

        # 3. Depth point cloud features (PyramidCNN)
        if self.use_depth and self.depth_encoder is not None:
            depth_base = nobs["depth_base"][:, :To, :, :3]
            depth_arm = nobs["depth_arm"][:, :To, :, :3]
            fb_d, fa_d = self.depth_encoder(
                depth_base.reshape(B * To, *depth_base.shape[2:]),
                depth_arm.reshape(B * To, *depth_arm.shape[2:]),
            )
            modality_features["depth"] = torch.cat(
                [fb_d.reshape(B, To, -1), fa_d.reshape(B, To, -1)], dim=1
            )

        # Latest RGB views & text prompt for VLIE and LFA
        img_base_latest = img_base[:, -1]
        img_arm_latest = img_arm[:, -1]
        prompts = obs_dict.get("prompt", None)
        if isinstance(prompts, str):
            prompts = [prompts] * B

        # 4. VLIE (Qwen2.5-VL Top-K logic representation)
        if self.use_vlie and self.vlie is not None:
            z_logic = self.vlie(
                img_base=img_base_latest,
                img_arm=img_arm_latest,
                prompts=prompts,
                logic_tokens=obs_dict.get("logic_tokens", None),
                logic_embed=obs_dict.get("logic_embed", None),
            )
            modality_features["logic"] = z_logic

        # 5. LFA (DiFT / Stable Diffusion multi-view alignment)
        if self.use_lfa and self.lfa is not None:
            z_align = self.lfa(
                img_base=img_base_latest,
                img_arm=img_arm_latest,
                prompts=prompts,
                z_b_precomputed=obs_dict.get("lfa_z_base", None),
                z_a_precomputed=obs_dict.get("lfa_z_arm", None),
            )
            modality_features["align"] = z_align

        # 6. LiDAR PyramidCNN spatial feature f_L
        f_lidar_tokens = None
        if self.lidar_encoder is not None and "lidar" in nobs:
            lidar_latest = nobs["lidar"][:, :To][:, -1, :, :3]  # (B, N_l, 3)
            f_lidar_global, f_lidar_tokens = self.lidar_encoder(lidar_latest, return_tokens=True)
            if self.fuse_lidar_in_adapter:
                modality_features["lidar"] = f_lidar_tokens

        # 7. Attention-Based Multi-Modal Fusion (Eq. 12-13)
        if "cross_attention" in self.condition_type:
            _, f_m = self.fusion_adapter(modality_features, return_tokens=True)
        else:
            f_m = self.fusion_adapter(modality_features, return_tokens=False)

        return f_m, f_lidar_tokens

    def _predict_step(
        self,
        noisy_trajectory: torch.Tensor,
        timesteps: torch.Tensor,
        f_m: torch.Tensor,
        f_lidar_tokens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Single denoising prediction: u_theta(n_t, f_m, t) + g(f_L, f_u, t) (Eq. 14 & 16)."""
        if self.training_stage == "lidar_refine":
            with torch.no_grad():
                u_out, f_u = self.unet(
                    sample=noisy_trajectory,
                    timestep=timesteps,
                    global_cond=f_m,
                    return_mid_feature=True,
                )
        else:
            u_out, f_u = self.unet(
                sample=noisy_trajectory,
                timestep=timesteps,
                global_cond=f_m,
                return_mid_feature=True,
            )

        if self.use_lidar_cond and self.lidar_decoder is not None and f_lidar_tokens is not None:
            lidar_delta = self.lidar_decoder(f_lidar_tokens, f_u, timesteps)
            return u_out + lidar_delta
        return u_out

    # ========= Inference (Eq. 16) ============
    def conditional_sample(
        self,
        condition_data: torch.Tensor,
        condition_mask: torch.Tensor,
        f_m: torch.Tensor,
        f_lidar_tokens: Optional[torch.Tensor] = None,
        generator=None,
    ) -> torch.Tensor:
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )
        scheduler.set_timesteps(self.num_inference_steps, device=condition_data.device)

        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            # Eq. (16): Apply LiDAR-guided compensation g(f_L, f_u, t) at every denoising step t
            model_output = self._predict_step(
                noisy_trajectory=trajectory,
                timesteps=t,
                f_m=f_m,
                f_lidar_tokens=f_lidar_tokens,
            )
            trajectory = scheduler.step(model_output, t, trajectory).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        f_m, f_lidar_tokens = self.encode_observations(obs_dict)
        B = f_m.shape[0]
        device = f_m.device
        dtype = f_m.dtype

        cond_data = torch.zeros((B, self.horizon, self.action_dim), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        nsample = self.conditional_sample(
            condition_data=cond_data,
            condition_mask=cond_mask,
            f_m=f_m,
            f_lidar_tokens=f_lidar_tokens,
        )

        naction_pred = nsample[..., : self.action_dim]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        return {
            "action": action,
            "action_pred": action_pred,
        }

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.predict_action(obs_dict)["action"]

    # ========= Training (Algorithm 1 & Eq. 14-15) ============
    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        assert "valid_mask" not in batch
        nactions = self.normalizer["action"].normalize(batch["action"])
        bsz = nactions.shape[0]

        f_m, f_lidar_tokens = self.encode_observations(batch["obs"])

        trajectory = nactions
        cond_data = trajectory
        condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device, dtype=trajectory.dtype)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=trajectory.device,
        ).long()

        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Eq. (14): a_hat^0 = u_theta(n_t, f_m, t) + g(f_L, f_u, t)
        pred = self._predict_step(
            noisy_trajectory=noisy_trajectory,
            timesteps=timesteps,
            f_m=f_m,
            f_lidar_tokens=f_lidar_tokens,
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "sample":
            target = trajectory
        elif pred_type == "epsilon":
            target = noise
        elif pred_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(trajectory, noise, timesteps)
        else:
            raise ValueError(f"Unsupported prediction_type: {pred_type}")

        # Eq. (15): L = E[||a - a_hat^0||^2]
        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean").mean()

        loss_dict = {
            "bc_loss": float(loss.item()),
        }
        return loss, loss_dict
