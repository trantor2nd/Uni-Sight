"""Offline VLIE feature extraction using Qwen2.5-VL (Section 4.1, Eq. 3-5).

Extracts Top-K final-token logic embeddings for every timestep in a Uni-Sight dataset
and saves them to `<meta_action_dir>/cache/vlie.pt` for fast training with
`policy.vlie_cfg.mode=precomputed`.
"""

import argparse
import json
import os
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from uni_sight.model.vlie.qwen_vlie import VisionLanguageInsightEngine


def load_rgb_tensor(path: str, img_size: int = 224) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description="Extract offline Qwen2.5-VL VLIE logic features.")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vlie = VisionLanguageInsightEngine(
        mode="online",
        model_name_or_path=args.model_name,
        top_k=args.top_k,
        out_dim=256,
        freeze_vlm=True,
    ).to(device)
    vlie.eval()

    meta_dirs = []
    for root, dirs, _ in os.walk(args.data_path):
        if "logs" in dirs and "p0" in dirs and "p1" in dirs:
            meta_dirs.append(root)

    for meta_dir in tqdm(sorted(meta_dirs), desc="Extracting VLIE features"):
        instr_path = os.path.join(meta_dir, "instruction.json")
        prompt = "perform mobile manipulation."
        if os.path.isfile(instr_path):
            with open(instr_path, "r", encoding="utf-8") as f:
                prompt = json.load(f).get("instruction", prompt)

        log_files = sorted(f for f in os.listdir(os.path.join(meta_dir, "logs")) if f.endswith(".log"))
        embeds = []
        with torch.no_grad():
            for lf in log_files:
                stem = lf.replace(".log", "")
                ib = load_rgb_tensor(os.path.join(meta_dir, "p0", "rgb", f"{stem}.png"), args.img_size)
                ia = load_rgb_tensor(os.path.join(meta_dir, "p1", "rgb", f"{stem}.png"), args.img_size)
                topk_embeds, _, _ = vlie.extract_qwen_topk(ib, ia, [prompt])
                embeds.append(topk_embeds[0].cpu().half())

        cache_dir = os.path.join(meta_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(torch.stack(embeds, dim=0), os.path.join(cache_dir, "vlie.pt"))

    print(f"Finished extracting VLIE features for {len(meta_dirs)} meta-action episodes.")


if __name__ == "__main__":
    main()
