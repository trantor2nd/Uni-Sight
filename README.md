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

## Quick Start (Smoke Test)

Verify the full pipeline (VLIE + LFA + Attention Fusion + LiDAR-conditioned Diffusion training & DDIM inference) without external data:

```bash
# Run unit tests
pytest -q tests/test_unisight_modules.py

# Run 3-epoch smoke training on GPU 0
bash scripts/train_unisight.sh unisight_smoke 0

# Run LiDAR-guided DDIM inference on the saved checkpoint
bash scripts/eval_unisight.sh unisight_smoke outputs/unisight_smoke/checkpoints/latest.ckpt 0
```

## Real-World Dataset Layout & Training

### 1. Dataset Structure

`UniSightDataset` supports the dual-camera RGB-D + 3D LiDAR + robot state layout inherited from MindExplore:

```text
<DATA_PATH>/<Task>/<Episode>/<MetaAction>/
├── p0/rgb/*.png          # Base-view RGB images
├── p0/depth/*.png        # Base-view 16-bit depth maps (mm)
├── p1/rgb/*.png          # Arm-view RGB images
├── p1/depth/*.png        # Arm-view 16-bit depth maps (mm)
├── pc/*.csv              # 3D LiDAR scans (columns: x, y, z)
├── logs/*.log            # Base velocity + 6-DOF arm joint state & action logs
└── instruction.json      # {"instruction": "Place the wood into the cyan container, ..."}
```

To generate a tiny sample dataset in this exact directory format for local testing:

```bash
python scripts/generate_demo_data.py --output_dir ./data/demo_unisight
```

### 2. Optional Offline Feature Extraction (Qwen2.5-VL & DiFT)

For faster multi-epoch training, you can pre-extract VLIE logic embeddings (Qwen2.5-VL) and LFA latent alignment maps (DiFT / Stable Diffusion):

```bash
python scripts/extract_vlie_features.py \
  --data_path ./data/UniSight_data \
  --model_name Qwen/Qwen2.5-VL-3B-Instruct \
  --top_k 8

python scripts/extract_lfa_features.py \
  --data_path ./data/UniSight_data \
  --sd_id stabilityai/stable-diffusion-2-1 \
  --t 261 \
  --up_ft_index 1
```

Then enable precomputed features via Hydra overrides:
`policy.vlie_cfg.mode=precomputed task.dataset.use_precomputed_vlie=true policy.lfa_cfg.mode=precomputed task.dataset.use_precomputed_lfa=true`.

### 3. Training Modes

- **End-to-End Joint Training** (Section 5.2):
  ```bash
  bash scripts/train_unisight.sh unisight 0 ./data/UniSight_data
  ```
- **Two-Stage Training** (Section 4.3.2 — train base diffusion U-Net $u_\theta$, then freeze $\theta$ and train the LiDAR constraint decoder $g(f_L, f_u, t)$):
  ```bash
  bash scripts/train_two_stage.sh mobile_manip 0 ./data/UniSight_data
  ```

### 4. Ablation Flags

All ablations reported in Tables 2–4 of the paper are configurable via Hydra CLI overrides:
- Fusion type: `policy.fusion_type=dtp` (`dtp` | `concat` | `add`)
- Module toggles: `policy.use_vlie=true/false`, `policy.use_lfa=true/false`, `policy.use_depth=true/false`, `policy.use_lidar_cond=true/false`
- Diffusion steps: `policy.noise_scheduler.num_train_timesteps=500`, `policy.num_inference_steps=10`

## Acknowledgements

This repository builds upon:
- [MindExplore](https://github.com/trantor2nd/MindExplore) and [iDP3 (Improved 3D Diffusion Policy)](https://github.com/YanjieZe/Improved-3D-Diffusion-Policy)
- [DiFT: Emergent Correspondence from Image Diffusion](https://github.com/Tsingularity/dift) (NeurIPS 2023)
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [R3M](https://github.com/facebookresearch/r3m)

## Citation

If you find Uni-Sight useful in your research, please cite:

```bibtex
@inproceedings{li2025unisight,
  title={Uni-Sight: An E2E Vision-Language-Action System Unifying Multi-View Alignment and Multi-Modal Fusion},
  author={Li, Daixun and He, Sibo and Tian, Jiayun and Zhang, Yusi and Xie, Weiying and Cao, Mingxiang and Liu, Donglai and Li, Zirui and Hui, Tianlin and Huang, Rui and Li, Yunsong},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia (MM '25)},
  pages={1--10},
  year={2025},
  doi={10.1145/3746027.3754495}
}
```

## License

This project is released under the [MIT License](./LICENSE).
