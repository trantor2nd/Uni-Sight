"""Attention-Based Multi-Modal Fusion Adapter — Uni-Sight Section 4.3.1, Eq. (12)-(13).

Aggregates intra-domain context per modality (RGB, Depth, Logic, Align, State) via
modality-specific MHSA + FFN + LN (Eq. 12), followed by inter-domain MHSA + FFN + LN
over concatenated modality representations (Eq. 13) to produce unified condition f_m.
Also supports 'concat' and 'add' fusion modes for Table 3 ablation studies.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn


class IntraDomainAttentionBlock(nn.Module):
    """Eq. (12):
        Z_tilde = LN(MHSA(f_alpha)) + f_alpha
        Z_alpha = LN(FFN(Z_tilde)) + Z_tilde
    """

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.mhsa = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.ln1 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, f_alpha: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.mhsa(f_alpha, f_alpha, f_alpha, need_weights=False)
        z_tilde = self.ln1(attn_out) + f_alpha
        z_alpha = self.ln2(self.ffn(z_tilde)) + z_tilde
        return z_alpha


class AttentionFusionAdapter(nn.Module):
    """Fusion Adapter for Uni-Sight Domain Transfer Policy (Fig. 2, Eq. 12-13)."""

    MODALITIES = ("rgb", "depth", "logic", "align", "state")

    def __init__(
        self,
        modality_dims: Dict[str, int],
        fusion_dim: int = 256,
        out_dim: int = 256,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        fusion_type: str = "dtp",
    ):
        """
        Args:
            modality_dims: Dict mapping active modality names (subset of MODALITIES + optional 'lidar')
                           to their input feature dimension.
            fusion_dim: Unified dimension after linear projection.
            out_dim: Output dimension of fused global multi-sensor feature f_m.
            fusion_type: 'dtp' (intra + inter MHSA, default), 'concat', or 'add'.
        """
        super().__init__()
        self.active_modalities: List[str] = list(modality_dims.keys())
        self.fusion_dim = fusion_dim
        self.out_dim = out_dim
        self.fusion_type = fusion_type

        # Step 1: Map each modality to unified dimension via linear projection
        self.input_projs = nn.ModuleDict(
            {m: nn.Linear(dim, fusion_dim) for m, dim in modality_dims.items()}
        )
        self.modality_embeddings = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, 1, fusion_dim) * 0.02) for m in self.active_modalities}
        )

        if fusion_type == "dtp":
            # Eq. (12): Intra-domain MHSA per modality
            self.intra_blocks = nn.ModuleDict(
                {
                    m: IntraDomainAttentionBlock(
                        dim=fusion_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout
                    )
                    for m in self.active_modalities
                }
            )
            # Eq. (13): Inter-domain MHSA + FFN + LN over concatenated modalities
            self.inter_mhsa = nn.MultiheadAttention(
                embed_dim=fusion_dim, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            hidden_dim = int(fusion_dim * mlp_ratio)
            self.inter_ffn = nn.Sequential(
                nn.Linear(fusion_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, fusion_dim),
            )
            self.inter_ln = nn.LayerNorm(fusion_dim)
            self.out_proj = nn.Sequential(
                nn.Linear(fusion_dim, out_dim),
                nn.LayerNorm(out_dim),
            )
        elif fusion_type == "concat":
            self.concat_proj = nn.Sequential(
                nn.Linear(fusion_dim * len(self.active_modalities), out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
        elif fusion_type == "add":
            self.add_proj = nn.Sequential(
                nn.Linear(fusion_dim, out_dim),
                nn.LayerNorm(out_dim),
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

    def forward(
        self,
        modality_features: Dict[str, torch.Tensor],
        return_tokens: bool = False,
    ):
        """
        Args:
            modality_features: Dict[modality_name, Tensor] where each tensor has shape
                               (B, D_m) or (B, N_m, D_m).
        Returns:
            f_m: Pooled global multi-sensor condition of shape (B, out_dim).
            Optional tokens: (B, sum(N_m), fusion_dim) before global pooling.
        """
        projected: Dict[str, torch.Tensor] = {}
        for m in self.active_modalities:
            if m not in modality_features or modality_features[m] is None:
                continue
            feat = modality_features[m]
            if feat.ndim == 2:
                feat = feat.unsqueeze(1)  # (B, 1, D_m)
            projected[m] = self.input_projs[m](feat) + self.modality_embeddings[m]

        assert len(projected) > 0, "At least one modality feature must be provided to FusionAdapter."

        if self.fusion_type == "dtp":
            # Eq. (12): Intra-domain MHSA
            intra_tokens = [self.intra_blocks[m](projected[m]) for m in projected]
            # Eq. (13): Concatenate & apply inter-domain MHSA -> FFN -> LN
            cat_tokens = torch.cat(intra_tokens, dim=1)  # (B, sum N_m, fusion_dim)
            attn_out, _ = self.inter_mhsa(cat_tokens, cat_tokens, cat_tokens, need_weights=False)
            fused_tokens = self.inter_ln(self.inter_ffn(attn_out + cat_tokens) + attn_out + cat_tokens)
            f_m = self.out_proj(fused_tokens.mean(dim=1))
            if return_tokens:
                return f_m, fused_tokens
            return f_m

        if self.fusion_type == "concat":
            pooled = []
            for m in self.active_modalities:
                if m in projected:
                    pooled.append(projected[m].mean(dim=1))
                else:
                    ref = next(iter(projected.values()))
                    pooled.append(torch.zeros(ref.shape[0], self.fusion_dim, device=ref.device, dtype=ref.dtype))
            f_m = self.concat_proj(torch.cat(pooled, dim=-1))
            if return_tokens:
                return f_m, torch.stack(pooled, dim=1)
            return f_m

        # 'add' ablation
        pooled_list = [projected[m].mean(dim=1) for m in projected]
        summed = torch.stack(pooled_list, dim=0).mean(dim=0)
        f_m = self.add_proj(summed)
        if return_tokens:
            return f_m, torch.stack(pooled_list, dim=1)
        return f_m
