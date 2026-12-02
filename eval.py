"""Evaluation & Inference Benchmark Entrypoint for Uni-Sight.

Loads a trained Uni-Sight checkpoint (or initializes a policy for latency profiling),
runs LiDAR-guided DDIM denoising inference (Eq. 16), and reports action MSE and FPS.

Example:
    python eval.py --config-name=unisight_smoke checkpoint_path=runs/smoke/checkpoints/latest.ckpt
"""

import pathlib
import time
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader

from uni_sight.common.pytorch_util import dict_apply
from uni_sight.workspace.unisight_workspace import UniSightWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("configs")),
    config_name="unisight_smoke",
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    workspace = UniSightWorkspace(cfg)
    ckpt_path = cfg.get("checkpoint_path", None)
    if ckpt_path is not None and pathlib.Path(ckpt_path).is_file():
        cprint(f"[Eval] Loading checkpoint from {ckpt_path}", "green")
        workspace.load_checkpoint(path=ckpt_path)

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    if ckpt_path is None or not pathlib.Path(ckpt_path).is_file():
        normalizer = dataset.get_normalizer()
        workspace.model.set_normalizer(normalizer)
        if workspace.ema_model is not None:
            workspace.ema_model.set_normalizer(normalizer)

    policy = (
        workspace.ema_model
        if (cfg.training.use_ema and workspace.ema_model is not None)
        else workspace.model
    )
    policy.to(device)
    policy.eval()

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    max_eval_batches = int(cfg.get("max_eval_batches", 10))

    mses = []
    latencies = []
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= max_eval_batches:
                break
            batch = dict_apply(
                batch,
                lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = policy.predict_action(batch["obs"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if idx > 0:  # skip warmup step for FPS measurement
                latencies.append(dt)
            mse = torch.nn.functional.mse_loss(out["action_pred"], batch["action"]).item()
            mses.append(mse)
            cprint(
                f"  [Sample {idx:02d}] action_shape={tuple(out['action'].shape)} | "
                f"mse={mse:.6f} | latency={dt * 1000:.1f} ms",
                "cyan",
            )

    mean_mse = float(np.mean(mses))
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    fps = (1.0 / mean_lat) if mean_lat > 0 else 0.0
    cprint(
        f"[Eval Summary] samples={len(mses)} | mean_action_mse={mean_mse:.6f} | "
        f"mean_latency={mean_lat * 1000:.1f} ms | FPS={fps:.2f}",
        "green",
    )


if __name__ == "__main__":
    main()
