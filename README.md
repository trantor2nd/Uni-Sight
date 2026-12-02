<div align="center">

# Uni-Sight: An E2E Vision-Language-Action System Unifying Multi-View Alignment and Multi-Modal Fusion

**ACM Multimedia (MM) 2025**

Daixun Li\*, Sibo He\*, Jiayun Tian\*, Yusi Zhang\*, Weiying Xie†, Mingxiang Cao, Donglai Liu, Zirui Li, Tianlin Hui, Rui Huang, Yunsong Li

*Xidian University*

[![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-blue)](https://doi.org/10.1145/3746027.3754495)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

</div>

## Overview

**Uni-Sight** is an end-to-end Vision-Language-Action (VLA) system for mobile manipulation in unstructured environments. Built upon the multi-modal 3D diffusion policy framework of [MindExplore](https://github.com/trantor2nd/MindExplore) (iDP3) and incorporating [DiFT](https://github.com/Tsingularity/dift) (NeurIPS 2023) for cross-view latent alignment, Uni-Sight unifies semantic reasoning, multi-view alignment, multi-sensor fusion, and LiDAR-constrained action generation into three tightly coupled modules:

1. **Vision-Language Insight Engine (VLIE)** (`uni_sight/model/vlie/qwen_vlie.py`):
   Powered by `Qwen2.5-VL`, VLIE processes dual-view RGB observations ($I_{\text{RGB},b}, I_{\text{RGB},a}$) and natural language instructions through causal attention and extracts the Top-$K$ final-token logic candidates $L = \{t_N^1, \dots, t_N^K\}$ as compact logic embeddings $Z_{\text{logic}}$.
2. **Latent Feature Aligner (LFA)** (`uni_sight/model/lfa/dift_sd.py`, `uni_sight/model/lfa/latent_aligner.py`):
   Uses **DiFT** (*Emergent Correspondence from Image Diffusion*, NeurIPS 2023) on pretrained Stable Diffusion U-Net latent features to compute cross-view spatial-semantic correspondences $s_{ij}(z_b, z_a)$ and refine concatenated dual-view features via a Refactor MLP: $z_{\text{align}} = \text{MLP}([z_b, z_a])$.
3. **Domain Transfer Policy (DTP)** (`uni_sight/model/dtp/`):
   - **Multi-Domain Encoders** (`encoders.py`): R3M visual encoder for dual RGB views, PyramidCNN (`MultiStagePointNetEncoder`) for depth-derived point clouds and 3D LiDAR scans $X_L$, and an MLP encoder for proprioceptive robot states.
   - **Attention-Based Multi-Modal Fusion** (`fusion.py`): Applies intra-domain MHSA + FFN + LN per modality ($\alpha \in \{\text{rgb}, \text{depth}, \text{logic}, \text{align}, \text{state}\}$) followed by inter-domain MHSA + FFN + LN to obtain the unified feature $f_m$.
   - **LiDAR-Guided Conditional Action Generation** (`conditional_unet1d.py`, `lidar_constraint.py`): Couples a 1D conditional diffusion U-Net $u_\theta(n_t, f_m, t)$ with a LiDAR-guided Transformer decoder $g(f_L, f_u, t)$ that injects 3D LiDAR spatial constraints during both training and every DDIM denoising step:
     $$\hat{a}^0 = u_\theta(n_t, f_m, t) + g(f_L, f_u, t)$$

## Repository Structure

```text
Uni-Sight/
├── configs/
│   ├── unisight.yaml                 # Full Uni-Sight end-to-end config (500 train steps, 10 DDIM steps)
│   ├── unisight_stage1_base.yaml     # Stage 1: train base diffusion U-Net u_theta
│   ├── unisight_stage2_lidar.yaml    # Stage 2: freeze u_theta and train LiDAR constraint g(f_L, f_u, t)
│   ├── unisight_smoke.yaml           # Self-contained quickstart / smoke-test config
│   └── task/
│       ├── mobile_manip.yaml         # Real-world dual RGB-D + LiDAR mobile manipulation task
│       └── synthetic_demo.yaml       # Built-in synthetic dataset for verification
├── scripts/
│   ├── train_unisight.sh             # End-to-end training script
│   ├── train_two_stage.sh            # Two-stage (base -> LiDAR constraint) training script
│   ├── eval_unisight.sh              # LiDAR-guided DDIM inference & FPS evaluation script
│   ├── extract_vlie_features.py      # Offline Qwen2.5-VL Top-K logic feature extractor
│   ├── extract_lfa_features.py       # Offline DiFT (Stable Diffusion) dual-view feature extractor
│   └── generate_demo_data.py         # Sample MarsMind/Uni-Sight-format dataset generator
├── uni_sight/
│   ├── common/                       # Logging, checkpointing, tensor utilities
│   ├── dataset/                      # Real-world UniSightDataset & SyntheticUniSightDataset
│   ├── model/
│   │   ├── vlie/                     # Qwen2.5-VL Vision-Language Insight Engine
│   │   ├── lfa/                      # DiFT Stable Diffusion Latent Feature Aligner
│   │   ├── dtp/                      # Encoders, Attention Fusion, 1D U-Net, LiDAR Constraint Decoder
│   │   └── vision_3d/                # PyramidCNN / MultiStagePointNet & point cloud utilities
│   ├── policy/                       # UniSightPolicy (joint, two-stage, LiDAR-guided training & inference)
│   └── workspace/                    # Hydra training & evaluation workspace
├── tests/
│   └── test_unisight_modules.py      # Module and end-to-end unit tests
├── train.py                          # Main Hydra training entrypoint
└── eval.py                           # Main Hydra evaluation entrypoint
```

## Installation

```bash
conda create -n unisight python=3.10 -y
conda activate unisight

# Install PyTorch (adjust CUDA index URL to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install dependencies and editable package
pip install -r requirements.txt
pip install -e .
```

## Acknowledgements

This repository builds upon:
- [MindExplore](https://github.com/trantor2nd/MindExplore) and [iDP3 (Improved 3D Diffusion Policy)](https://github.com/YanjieZe/Improved-3D-Diffusion-Policy)
- [DiFT: Emergent Correspondence from Image Diffusion](https://github.com/Tsingularity/dift) (NeurIPS 2023)
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [R3M](https://github.com/facebookresearch/r3m)

