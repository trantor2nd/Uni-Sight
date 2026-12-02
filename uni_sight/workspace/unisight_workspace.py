"""Uni-Sight Training & Evaluation Workspace (adapted from MindExplore iDP3ArmWorkspace).

Supports:
  1. End-to-end joint training (`policy.training_stage=joint`).
  2. Two-stage training (Section 4.3.2):
     - Stage 1 (`policy.training_stage=base`): train encoders + fusion + base U-Net.
     - Stage 2 (`policy.training_stage=lidar_refine`, `training.pretrained_base_ckpt=...`):
       load Stage 1 weights, freeze base diffusion U-Net theta, and train LiDAR PyramidCNN
       + LiDARConstraintDecoder g(f_L, f_u, t).
"""

import copy
import os
import pathlib
import random
import time
import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import tqdm

from uni_sight.common.checkpoint_util import TopKCheckpointManager
from uni_sight.common.json_logger import JsonLogger
from uni_sight.common.pytorch_util import dict_apply, optimizer_to
from uni_sight.model.common.lr_scheduler import get_scheduler
from uni_sight.model.dtp.ema_model import EMAModel
from uni_sight.policy.unisight_policy import UniSightPolicy
from uni_sight.workspace.base_workspace import BaseWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)


class UniSightWorkspace(BaseWorkspace):
    include_keys = ("global_step", "epoch")

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = int(cfg.training.seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # Configure UniSightPolicy
        self.model: UniSightPolicy = hydra.utils.instantiate(cfg.policy)

        # Optional Stage 2 initialization from Stage 1 base diffusion checkpoint
        pretrained_base_ckpt = cfg.training.get("pretrained_base_ckpt", None)
        if pretrained_base_ckpt is not None and os.path.isfile(pretrained_base_ckpt):
            cprint(f"[Workspace] Loading Stage 1 base checkpoint from {pretrained_base_ckpt}", "green")
            with open(pretrained_base_ckpt, "rb") as f:
                payload = torch.load(f, pickle_module=dill, map_location="cpu", weights_only=False)
            src_sd = payload["state_dicts"].get("ema_model") or payload["state_dicts"]["model"]
            missing, unexpected = self.model.load_state_dict(src_sd, strict=False)
            cprint(
                f"[Workspace] Loaded base weights (missing={len(missing)}, unexpected={len(unexpected)})",
                "yellow",
            )
            if cfg.policy.get("training_stage", "joint") == "lidar_refine":
                self.model.freeze_base_diffusion()

        self.ema_model: UniSightPolicy = None
        if cfg.training.use_ema:
            # Share frozen heavy VLM/SD backbones instead of duplicating them in memory
            saved_vlm = getattr(self.model.vlie, "vlm", None) if self.model.vlie is not None else None
            saved_proc = getattr(self.model.vlie, "processor", None) if self.model.vlie is not None else None
            saved_sd = getattr(self.model.lfa, "sd_featurizer", None) if self.model.lfa is not None else None
            if saved_vlm is not None:
                self.model.vlie.vlm = None
                self.model.vlie.processor = None
            if saved_sd is not None:
                self.model.lfa.sd_featurizer = None

            self.ema_model = copy.deepcopy(self.model)

            if saved_vlm is not None:
                self.model.vlie.vlm = saved_vlm
                self.model.vlie.processor = saved_proc
                self.ema_model.vlie.vlm = saved_vlm
                self.ema_model.vlie.processor = saved_proc
            if saved_sd is not None:
                self.model.lfa.sd_featurizer = saved_sd
                self.ema_model.lfa.sd_featurizer = saved_sd

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        assert len(trainable_params) > 0, "No trainable parameters found in UniSightPolicy!"
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=trainable_params)

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        if cfg.training.debug:
            cfg.training.num_epochs = min(int(cfg.training.num_epochs), 3)
            cfg.training.max_train_steps = cfg.training.max_train_steps or 5
            cfg.training.max_val_steps = cfg.training.max_val_steps or 2
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1

        if cfg.training.resume:
            latest_ckpt = self.get_checkpoint_path()
            if latest_ckpt.is_file():
                cprint(f"[Workspace] Resuming from checkpoint {latest_ckpt}", "magenta")
                self.load_checkpoint(path=latest_ckpt)

        dataset = hydra.utils.instantiate(cfg.task.dataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema and self.ema_model is not None:
            self.ema_model.set_normalizer(normalizer)

        steps_per_epoch = max(1, len(train_dataloader))
        if cfg.training.max_train_steps is not None:
            steps_per_epoch = min(steps_per_epoch, int(cfg.training.max_train_steps))
        total_train_steps = max(
            1, (steps_per_epoch * int(cfg.training.num_epochs)) // int(cfg.training.gradient_accumulate_every)
        )

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=min(int(cfg.training.lr_warmup_steps), max(1, total_train_steps // 5)),
            num_training_steps=total_train_steps,
            last_epoch=self.global_step - 1,
        )

        ema: EMAModel = None
        if cfg.training.use_ema and self.ema_model is not None:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)

        os.makedirs(self.output_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=str(self.output_dir))
        writer.add_text("config/output_dir", str(self.output_dir))

        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"),
            **cfg.checkpoint.topk,
        )

        device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
        cprint(f"[Workspace] Running on device: {device} | output_dir: {self.output_dir}", "green")
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # Share lazily-initialized DiFT SDFeaturizer between model and EMA model
        if self.model.lfa is not None and self.model.lfa.mode == "dift":
            self.model.lfa.init_sd_featurizer(device=device)
            if self.ema_model is not None and self.ema_model.lfa is not None:
                self.ema_model.lfa.sd_featurizer = self.model.lfa.sd_featurizer

        grad_clip = cfg.training.get("max_grad_norm", 1.0)
        log_path = os.path.join(self.output_dir, "logs.json.txt")

        with JsonLogger(log_path) as json_logger:
            for _ in tqdm.tqdm(range(int(cfg.training.num_epochs)), desc="Training Uni-Sight"):
                self.model.train()
                if cfg.policy.get("training_stage", "joint") == "lidar_refine":
                    self.model.freeze_base_diffusion()

                step_log = dict()
                train_losses = []

                for batch_idx, batch in enumerate(train_dataloader):
                    batch = dict_apply(
                        batch,
                        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
                    )

                    raw_loss, loss_dict = self.model.compute_loss(batch)
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    loss.backward()

                    if (batch_idx + 1) % cfg.training.gradient_accumulate_every == 0:
                        if grad_clip is not None and grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in self.model.parameters() if p.requires_grad], grad_clip
                            )
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        lr_scheduler.step()

                    if ema is not None:
                        ema.step(self.model)

                    raw_loss_cpu = float(raw_loss.item())
                    train_losses.append(raw_loss_cpu)
                    step_log = {
                        "train_loss": raw_loss_cpu,
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "lr": float(lr_scheduler.get_last_lr()[0]),
                    }
                    step_log.update(loss_dict)

                    writer.add_scalar("Loss/train", step_log["train_loss"], self.global_step)
                    writer.add_scalar("Learning_Rate", step_log["lr"], self.global_step)
                    json_logger.log(step_log)
                    self.global_step += 1

                    if (
                        cfg.training.max_train_steps is not None
                        and batch_idx >= int(cfg.training.max_train_steps) - 1
                    ):
                        break

                epoch_loss = float(np.mean(train_losses)) if train_losses else 0.0
                step_log["train_loss"] = epoch_loss
                cprint(
                    f"[Epoch {self.epoch:03d}] train_loss={epoch_loss:.6f} | step={self.global_step}",
                    "green",
                )

                # Validation / denoising inference check
                policy = self.ema_model if (cfg.training.use_ema and self.ema_model is not None) else self.model
                policy.eval()

                if (self.epoch % int(cfg.training.val_every)) == 0:
                    with torch.no_grad():
                        val_mses = []
                        t_start = time.time()
                        n_samples = 0
                        for batch_idx, batch in enumerate(train_dataloader):
                            batch = dict_apply(
                                batch,
                                lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
                            )
                            result = policy.predict_action(batch["obs"])
                            pred_action = result["action_pred"]
                            mse = torch.nn.functional.mse_loss(pred_action, batch["action"])
                            val_mses.append(float(mse.item()))
                            n_samples += batch["action"].shape[0]
                            if (
                                cfg.training.max_val_steps is not None
                                and batch_idx >= int(cfg.training.max_val_steps) - 1
                            ):
                                break
                        elapsed = max(1e-6, time.time() - t_start)
                        val_mse = float(np.mean(val_mses)) if val_mses else 0.0
                        step_log["val_action_mse"] = val_mse
                        step_log["test_mean_score"] = -val_mse
                        step_log["inference_fps"] = n_samples / elapsed
                        writer.add_scalar("Loss/val_action_mse", val_mse, self.global_step)
                        writer.add_scalar("Score/test_mean_score", -val_mse, self.global_step)
                        cprint(
                            f"[Epoch {self.epoch:03d}] val_action_mse={val_mse:.6f} | "
                            f"throughput={n_samples / elapsed:.2f} samples/s",
                            "cyan",
                        )

                # Save checkpoints
                if (self.epoch % int(cfg.training.checkpoint_every)) == 0 and cfg.checkpoint.save_ckpt:
                    if cfg.checkpoint.save_last_ckpt:
                        ckpt_path = self.save_checkpoint()
                        cprint(f"[Workspace] Saved checkpoint: {ckpt_path}", "green")
                    metric_dict = {k.replace("/", "_"): v for k, v in step_log.items()}
                    topk_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_path is not None:
                        self.save_checkpoint(path=topk_path)

                json_logger.log(step_log)
                self.epoch += 1

        writer.close()

    def get_model(self, tag: str = "latest") -> UniSightPolicy:
        ckpt_path = self.get_checkpoint_path(tag=tag)
        if ckpt_path.is_file():
            cprint(f"[Workspace] Loading checkpoint {ckpt_path}", "magenta")
            self.load_checkpoint(path=ckpt_path)
        policy = self.ema_model if (self.cfg.training.use_ema and self.ema_model is not None) else self.model
        policy.eval()
        return policy
