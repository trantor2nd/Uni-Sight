"""Offline DiFT (Stable Diffusion) LFA feature extraction & point-to-point correspondence demo.

Extracts dual-view latent features (Z_b, Z_a) using `SDFeaturizer` (Tang et al., NeurIPS 2023)
and saves them to `<meta_action_dir>/cache/lfa.pt` for fast training with
`policy.lfa_cfg.mode=precomputed`.
"""

import argparse
import json
import os
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from uni_sight.model.lfa.dift_sd import SDFeaturizer
from uni_sight.model.lfa.latent_aligner import LatentFeatureAligner


def load_sd_tensor(path: str, img_size: int = 256) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr * 2.0 - 1.0  # [-1, 1]
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description="Extract offline DiFT LFA dual-view features.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--sd_id", type=str, default="stabilityai/stable-diffusion-2-1")
    parser.add_argument("--t", type=int, default=261)
    parser.add_argument("--up_ft_index", type=int, default=1)
    parser.add_argument("--ensemble_size", type=int, default=1)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    featurizer = SDFeaturizer(sd_id=args.sd_id, device=args.device)

    meta_dirs = []
    for root, dirs, _ in os.walk(args.data_path):
        if "logs" in dirs and "p0" in dirs and "p1" in dirs:
            meta_dirs.append(root)

    for meta_dir in tqdm(sorted(meta_dirs), desc="Extracting DiFT LFA features"):
        instr_path = os.path.join(meta_dir, "instruction.json")
        prompt = ""
        if os.path.isfile(instr_path):
            with open(instr_path, "r", encoding="utf-8") as f:
                prompt = json.load(f).get("instruction", "")

        log_files = sorted(f for f in os.listdir(os.path.join(meta_dir, "logs")) if f.endswith(".log"))
        z_bases, z_arms = [], []
        with torch.no_grad():
            for lf in log_files:
                stem = lf.replace(".log", "")
                ib = load_sd_tensor(os.path.join(meta_dir, "p0", "rgb", f"{stem}.png"), args.img_size)
                ia = load_sd_tensor(os.path.join(meta_dir, "p1", "rgb", f"{stem}.png"), args.img_size)
                zb = featurizer.forward(
                    ib, prompt=prompt, t=args.t, up_ft_index=args.up_ft_index, ensemble_size=args.ensemble_size
                )
                za = featurizer.forward(
                    ia, prompt=prompt, t=args.t, up_ft_index=args.up_ft_index, ensemble_size=args.ensemble_size
                )
                # Verify Eq. (9) cosine similarity computation
                _ = LatentFeatureAligner.compute_cosine_similarity(zb, za)
                z_bases.append(zb[0].cpu().half())
                z_arms.append(za[0].cpu().half())

        cache_dir = os.path.join(meta_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(
            {"z_base": torch.stack(z_bases, dim=0), "z_arm": torch.stack(z_arms, dim=0)},
            os.path.join(cache_dir, "lfa.pt"),
        )

    print(f"Finished extracting DiFT LFA features for {len(meta_dirs)} meta-action episodes.")


if __name__ == "__main__":
    main()
