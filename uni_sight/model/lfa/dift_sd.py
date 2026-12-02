"""DiFT (Diffusion Features) backbone for Uni-Sight Latent Feature Aligner.

Adapted from Tang et al., "Emergent Correspondence from Image Diffusion" (NeurIPS 2023),
https://github.com/Tsingularity/dift, updated for modern PyTorch & Diffusers (SDPA-ready,
batched extraction, no mandatory xformers dependency).
"""

import gc
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel


class MyUNet2DConditionModel(UNet2DConditionModel):
    """UNet2DConditionModel subclass that returns intermediate upsampling block features."""

    def forward(
        self,
        sample: torch.FloatTensor,
        timestep: Union[torch.Tensor, float, int],
        up_ft_indices: Sequence[int],
        encoder_hidden_states: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        timestep_cond: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        default_overall_up_factor = 2 ** self.num_upsamplers
        forward_upsample_size = any(
            s % default_overall_up_factor != 0 for s in sample.shape[-2:]
        )
        upsample_size = None

        if attention_mask is not None:
            attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        if self.config.center_input_sample:
            sample = 2 * sample - 1.0

        timesteps = timestep
        if not torch.is_tensor(timesteps):
            is_mps = sample.device.type == "mps"
            dtype = (
                (torch.float32 if is_mps else torch.float64)
                if isinstance(timestep, float)
                else (torch.int32 if is_mps else torch.int64)
            )
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])

        t_emb = self.time_proj(timesteps).to(dtype=self.dtype)
        emb = self.time_embedding(t_emb, timestep_cond)

        if self.class_embedding is not None:
            if class_labels is None:
                raise ValueError("class_labels must be provided when num_class_embeds > 0")
            if self.config.class_embed_type == "timestep":
                class_labels = self.time_proj(class_labels)
            emb = emb + self.class_embedding(class_labels).to(dtype=self.dtype)

        sample = self.conv_in(sample)

        down_block_res_samples = (sample,)
        for downsample_block in self.down_blocks:
            if (
                hasattr(downsample_block, "has_cross_attention")
                and downsample_block.has_cross_attention
            ):
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample, res_samples = downsample_block(hidden_states=sample, temb=emb)
            down_block_res_samples += res_samples

        if self.mid_block is not None:
            if (
                hasattr(self.mid_block, "has_cross_attention")
                and self.mid_block.has_cross_attention
            ):
                sample = self.mid_block(
                    sample,
                    emb,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample = self.mid_block(sample, emb)

        up_ft: Dict[int, torch.Tensor] = {}
        max_up_idx = int(np.max(up_ft_indices))
        for i, upsample_block in enumerate(self.up_blocks):
            if i > max_up_idx:
                break
            is_final_block = i == len(self.up_blocks) - 1
            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]

            if not is_final_block and forward_upsample_size:
                upsample_size = down_block_res_samples[-1].shape[2:]

            if (
                hasattr(upsample_block, "has_cross_attention")
                and upsample_block.has_cross_attention
            ):
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    encoder_hidden_states=encoder_hidden_states,
                    cross_attention_kwargs=cross_attention_kwargs,
                    upsample_size=upsample_size,
                    attention_mask=attention_mask,
                )
            else:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    upsample_size=upsample_size,
                )

            if i in up_ft_indices:
                up_ft[i] = sample.detach()

        return {"up_ft": up_ft}


class OneStepSDPipeline(StableDiffusionPipeline):
    """Single-step forward-noise + UNet feature extraction pipeline (DiFT)."""

    @torch.no_grad()
    def __call__(
        self,
        img_tensor: torch.Tensor,
        t: int,
        up_ft_indices: Sequence[int],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: int = 1,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        device = self._execution_device
        dtype = self.unet.dtype
        img_tensor = img_tensor.to(device=device, dtype=dtype)
        latents = (
            self.vae.encode(img_tensor).latent_dist.sample(generator=generator)
            * self.vae.config.scaling_factor
        )
        t_tensor = torch.tensor(t, dtype=torch.long, device=device)
        noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
        latents_noisy = self.scheduler.add_noise(latents, noise, t_tensor)
        unet_output = self.unet(
            latents_noisy,
            t_tensor,
            up_ft_indices,
            encoder_hidden_states=prompt_embeds.to(device=device, dtype=dtype),
            cross_attention_kwargs=cross_attention_kwargs,
        )
        return unet_output


class SDFeaturizer:
    """Stable Diffusion DiFT feature extractor (supports batched inputs & modern diffusers)."""

    def __init__(
        self,
        sd_id: str = "stabilityai/stable-diffusion-2-1",
        null_prompt: str = "",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        self.sd_id = sd_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch.float32 if self.device.type == "cpu" else torch_dtype

        unet = MyUNet2DConditionModel.from_pretrained(
            sd_id, subfolder="unet", torch_dtype=self.torch_dtype
        )
        onestep_pipe = OneStepSDPipeline.from_pretrained(
            sd_id,
            unet=unet,
            safety_checker=None,
            requires_safety_checker=False,
            torch_dtype=self.torch_dtype,
        )
        onestep_pipe.vae.decoder = None
        onestep_pipe.scheduler = DDIMScheduler.from_pretrained(sd_id, subfolder="scheduler")
        gc.collect()
        onestep_pipe = onestep_pipe.to(self.device)
        onestep_pipe.enable_attention_slicing()

        self.pipe = onestep_pipe
        self.null_prompt = null_prompt
        self.null_prompt_embeds = self._encode_prompts([null_prompt])

    @torch.no_grad()
    def _encode_prompts(self, prompts: Sequence[str]) -> torch.Tensor:
        if hasattr(self.pipe, "encode_prompt"):
            out = self.pipe.encode_prompt(
                prompt=list(prompts),
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            return out[0] if isinstance(out, tuple) else out
        return self.pipe._encode_prompt(
            prompt=list(prompts),
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )

    @torch.no_grad()
    def forward(
        self,
        img_tensor: torch.Tensor,
        prompt: Union[str, Sequence[str]] = "",
        t: int = 261,
        up_ft_index: int = 1,
        ensemble_size: int = 1,
    ) -> torch.Tensor:
        """Extract DiFT spatial feature map(s) from Stable Diffusion U-Net.

        Args:
            img_tensor: Tensor in [-1, 1] of shape (C, H, W) or (B, C, H, W).
            prompt: Single prompt string or list of B prompt strings.
            t: Forward diffusion noise step in [0, 1000] (Eq. 7-8).
            up_ft_index: U-Net upsampling block index in {0, 1, 2, 3}.
            ensemble_size: Number of noisy draws averaged per image.
        Returns:
            unet_ft: Feature map of shape (B, C_sd, H_f, W_f).
        """
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
        B, C, H, W = img_tensor.shape

        if isinstance(prompt, str):
            if prompt == self.null_prompt:
                prompt_embeds = self.null_prompt_embeds.expand(B, -1, -1)
            else:
                prompt_embeds = self._encode_prompts([prompt]).expand(B, -1, -1)
        else:
            prompts_list = list(prompt)
            assert len(prompts_list) == B
            if all(p == self.null_prompt for p in prompts_list):
                prompt_embeds = self.null_prompt_embeds.expand(B, -1, -1)
            else:
                prompt_embeds = self._encode_prompts(prompts_list)

        img_rep = img_tensor.to(device=self.device, dtype=self.torch_dtype).repeat_interleave(
            ensemble_size, dim=0
        )
        emb_rep = prompt_embeds.repeat_interleave(ensemble_size, dim=0)

        unet_ft_all = self.pipe(
            img_tensor=img_rep,
            t=t,
            up_ft_indices=[up_ft_index],
            prompt_embeds=emb_rep,
        )
        unet_ft = unet_ft_all["up_ft"][up_ft_index]  # (B * ensemble_size, C_sd, h, w)
        unet_ft = unet_ft.view(B, ensemble_size, *unet_ft.shape[1:]).mean(dim=1)
        return unet_ft.float()
