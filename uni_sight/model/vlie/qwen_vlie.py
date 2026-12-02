"""Vision-Language Insight Engine (VLIE) — Uni-Sight Section 4.1, Fig. 3, Eq. (3)-(5).

Extracts compact logic representations from multi-view RGB observations (base-view and
arm-view) and natural language instructions by taking the Top-K most probable token
candidates at the final causally-attended position of Qwen2.5-VL and embedding them
for downstream policy conditioning.
"""

from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from termcolor import cprint


def _tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    """Convert a single (C, H, W) or (H, W, C) tensor in [0, 1] or [0, 255] to PIL RGB."""
    x = img_tensor.detach().cpu()
    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)
    arr = x.float().numpy()
    if arr.max() <= 1.0 + 1e-4:
        arr = np.clip(arr * 255.0, 0, 255)
    else:
        arr = np.clip(arr, 0, 255)
    return Image.fromarray(arr.astype(np.uint8)).convert("RGB")


class CausalSelfAttentionBlock(nn.Module):
    """Causal attention layer matching Eq. (4): softmax((QK^T / sqrt(d_k)) + I_c) V."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        causal_mask = torch.full(
            (seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype
        )
        causal_mask = torch.triu(causal_mask, diagonal=1)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class LightweightCausalVLM(nn.Module):
    """Compact causal multi-modal Transformer mirroring Eq. (3)-(5) for fast smoke tests."""

    def __init__(
        self,
        vocab_size: int = 1024,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        num_visual_tokens: int = 4,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_visual_tokens = num_visual_tokens

        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.text_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.view_embed = nn.Parameter(torch.randn(2, 1, hidden_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [CausalSelfAttentionBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def _tokenize_prompts(
        self, prompts: Sequence[str], device: torch.device, max_len: int = 16
    ) -> torch.Tensor:
        token_rows = []
        for p in prompts:
            words = (p or "execute mobile manipulation task").lower().split()[:max_len]
            ids = [1 + (abs(hash(w)) % (self.vocab_size - 1)) for w in words]
            if len(ids) < max_len:
                ids = ids + [0] * (max_len - len(ids))
            token_rows.append(ids)
        return torch.tensor(token_rows, dtype=torch.long, device=device)

    def forward(
        self,
        img_base: torch.Tensor,
        img_arm: torch.Tensor,
        prompts: Sequence[str],
        top_k: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = img_base.shape[0]
        v_base = self.vision_encoder(img_base).flatten(2).transpose(1, 2) + self.view_embed[0]
        v_arm = self.vision_encoder(img_arm).flatten(2).transpose(1, 2) + self.view_embed[1]
        text_ids = self._tokenize_prompts(prompts, device=img_base.device)
        t_tok = self.text_embedding(text_ids)

        seq = torch.cat([v_base, v_arm, t_tok], dim=1)  # (B, N_vis + N_txt, D)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.final_norm(seq)

        final_logits = self.lm_head(seq[:, -1, :])  # (B, vocab_size)
        probs = F.softmax(final_logits, dim=-1)
        topk_probs, topk_ids = torch.topk(probs, k=top_k, dim=-1)  # (B, K)
        topk_embeds = self.text_embedding(topk_ids)  # (B, K, D)
        return topk_embeds, topk_ids, topk_probs


class VisionLanguageInsightEngine(nn.Module):
    """Vision-Language Insight Engine (VLIE) built on Qwen2.5-VL.

    Modes:
        - 'online': Runs frozen pretrained Qwen2.5-VL (Eq. 3-5) to extract Top-K final-token
          logic candidates and projects their embeddings to `out_dim`.
        - 'precomputed': Consumes pre-extracted logic features/embeddings from the dataset
          (generated offline with `scripts/extract_vlie_features.py`).
        - 'lightweight': Runs a compact causal multimodal Transformer (same Eq. 3-5 Top-K
          logic formulation) for rapid local/CI verification without downloading 7B weights.
    """

    def __init__(
        self,
        mode: str = "precomputed",
        model_name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        top_k: int = 8,
        out_dim: int = 256,
        precomputed_dim: int = 2048,
        vocab_size: int = 152064,
        freeze_vlm: bool = True,
        torch_dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        system_prompt: str = (
            "You are an embodied mobile manipulation reasoning engine. "
            "Given the base-view and arm-view observations and the instruction, "
            "infer the next logical manipulation intent."
        ),
    ):
        super().__init__()
        self.mode = mode
        self.model_name_or_path = model_name_or_path
        self.top_k = top_k
        self.out_dim = out_dim
        self.precomputed_dim = precomputed_dim
        self.freeze_vlm = freeze_vlm
        self.system_prompt = system_prompt
        self._dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
        self.attn_implementation = attn_implementation

        self.vlm = None
        self.processor = None
        self.lightweight_vlm = None

        if self.mode == "online":
            self._init_qwen_vlm()
            vlm_hidden_dim = self.vlm.config.hidden_size
            self.logic_proj = nn.Sequential(
                nn.Linear(vlm_hidden_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
            self.prob_gate = nn.Linear(1, out_dim)
        elif self.mode == "precomputed":
            # Accepts either precomputed dense logic embeddings (B, [K,] precomputed_dim)
            # or discrete Top-K token IDs (B, K) via token_embedding.
            self.token_embedding = nn.Embedding(vocab_size, out_dim)
            self.logic_proj = nn.Sequential(
                nn.Linear(precomputed_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
        elif self.mode == "lightweight":
            self.lightweight_vlm = LightweightCausalVLM(
                vocab_size=1024, hidden_dim=out_dim, num_layers=2, num_heads=4
            )
            self.logic_proj = nn.Sequential(
                nn.Linear(out_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )
            self.prob_gate = nn.Linear(1, out_dim)
        else:
            raise ValueError(f"Unsupported VLIE mode: {self.mode}")

    def _init_qwen_vlm(self):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        cprint(f"[VLIE] Loading Qwen2.5-VL from {self.model_name_or_path} ...", "green")
        self.processor = AutoProcessor.from_pretrained(self.model_name_or_path)
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self._dtype,
            attn_implementation=self.attn_implementation,
        )
        if self.freeze_vlm:
            self.vlm.eval()
            for p in self.vlm.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def extract_qwen_topk(
        self,
        img_base: torch.Tensor,
        img_arm: torch.Tensor,
        prompts: Sequence[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Qwen2.5-VL causal forward pass and return Top-K token embeddings, IDs, probs."""
        assert self.vlm is not None and self.processor is not None
        device = next(self.vlm.parameters()).device
        B = img_base.shape[0]

        topk_embeds_list = []
        topk_ids_list = []
        topk_probs_list = []
        embed_weight = self.vlm.get_input_embeddings()

        for b in range(B):
            pil_base = _tensor_to_pil(img_base[b])
            pil_arm = _tensor_to_pil(img_arm[b])
            prompt_text = prompts[b] if b < len(prompts) else "perform manipulation task"

            messages = [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_base},
                        {"type": "image", "image": pil_arm},
                        {"type": "text", "text": f"Instruction: {prompt_text}"},
                    ],
                },
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text],
                images=[pil_base, pil_arm],
                padding=True,
                return_tensors="pt",
            ).to(device)

            outputs = self.vlm(**inputs, use_cache=False)
            # Final causally-attended token logits summarize full visual-linguistic history
            final_logits = outputs.logits[:, -1, :].float()  # (1, V)
            probs = F.softmax(final_logits, dim=-1)
            k_probs, k_ids = torch.topk(probs, k=self.top_k, dim=-1)  # (1, K)
            k_embeds = embed_weight(k_ids).float()  # (1, K, H)

            topk_embeds_list.append(k_embeds)
            topk_ids_list.append(k_ids)
            topk_probs_list.append(k_probs)

        return (
            torch.cat(topk_embeds_list, dim=0),
            torch.cat(topk_ids_list, dim=0),
            torch.cat(topk_probs_list, dim=0),
        )

    def forward(
        self,
        img_base: Optional[torch.Tensor] = None,
        img_arm: Optional[torch.Tensor] = None,
        prompts: Optional[Sequence[str]] = None,
        logic_tokens: Optional[torch.Tensor] = None,
        logic_embed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Returns:
            z_logic: Compact logic representation tensor of shape (B, K, out_dim) or (B, 1, out_dim).
        """
        if self.mode == "precomputed":
            if logic_embed is not None:
                x = logic_embed
                if x.ndim == 2:
                    x = x.unsqueeze(1)  # (B, 1, D_in)
                return self.logic_proj(x)
            if logic_tokens is not None:
                if logic_tokens.ndim == 1:
                    logic_tokens = logic_tokens.unsqueeze(1)
                return self.token_embedding(logic_tokens.long())
            raise ValueError(
                "VLIE in 'precomputed' mode requires either `logic_embed` or `logic_tokens`."
            )

        assert img_base is not None and img_arm is not None, (
            "VLIE online/lightweight modes require `img_base` and `img_arm`."
        )
        B = img_base.shape[0]
        if prompts is None:
            prompts = ["perform mobile manipulation"] * B

        if self.mode == "online":
            topk_embeds, _, topk_probs = self.extract_qwen_topk(img_base, img_arm, prompts)
            proj_dtype = self.logic_proj[0].weight.dtype
            proj_device = self.logic_proj[0].weight.device
            topk_embeds = topk_embeds.to(device=proj_device, dtype=proj_dtype)
            topk_probs = topk_probs.to(device=proj_device, dtype=proj_dtype).unsqueeze(-1)
            z_logic = self.logic_proj(topk_embeds) + self.prob_gate(topk_probs)
            return z_logic

        # Lightweight causal VLM mode
        topk_embeds, _, topk_probs = self.lightweight_vlm(
            img_base, img_arm, prompts, top_k=self.top_k
        )
        z_logic = self.logic_proj(topk_embeds) + self.prob_gate(topk_probs.unsqueeze(-1))
        return z_logic
