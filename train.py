"""Main Hydra training entrypoint for Uni-Sight.

Examples:
    # Fast smoke test with synthetic data:
    python train.py --config-name=unisight_smoke

    # Full end-to-end joint training on real mobile manipulation dataset:
    python train.py --config-name=unisight task=mobile_manip task.dataset.data_path=/path/to/MarsMind_data

    # Two-stage training (Stage 1 base U-Net -> Stage 2 frozen U-Net + LiDAR constraint g):
    python train.py --config-name=unisight_stage1_base task=mobile_manip
    python train.py --config-name=unisight_stage2_lidar task=mobile_manip training.pretrained_base_ckpt=/path/to/stage1/latest.ckpt
"""

import os
import pathlib
import sys
import hydra
from omegaconf import OmegaConf

from uni_sight.workspace.base_workspace import BaseWorkspace

sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)
os.environ["WANDB_SILENT"] = "True"

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("configs")),
    config_name="unisight",
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
