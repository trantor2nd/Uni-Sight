"""Unit and integration tests for Uni-Sight (VLIE, DiFT-LFA, AttentionFusion, LiDAR-DTP)."""

import pathlib
import sys
import tempfile
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from uni_sight.model.vlie.qwen_vlie import VisionLanguageInsightEngine
from uni_sight.model.lfa.latent_aligner import LatentFeatureAligner
from uni_sight.model.dtp.fusion import AttentionFusionAdapter
from uni_sight.model.dtp.lidar_constraint import LiDARConstraintDecoder
from uni_sight.policy.unisight_policy import UniSightPolicy
from uni_sight.dataset.synthetic_dataset import SyntheticUniSightDataset
from uni_sight.dataset.unisight_dataset import UniSightDataset
from scripts.generate_demo_data import generate_demo_dataset


def _make_shape_meta(action_dim: int = 15, state_dim: int = 15, horizon: int = 16):
    return {
        "obs": {
            "image_base": {"shape": [3, 64, 64], "type": "rgb", "horizon": 2},
            "image_arm": {"shape": [3, 64, 64], "type": "rgb", "horizon": 2},
            "depth_base": {"shape": [128, 3], "type": "point_cloud", "horizon": 2},
            "depth_arm": {"shape": [128, 3], "type": "point_cloud", "horizon": 2},
            "lidar": {"shape": [256, 3], "type": "point_cloud", "horizon": 2},
            "agent_pos": {"shape": [state_dim], "type": "low_dim", "horizon": 2},
        },
        "action": {"shape": [action_dim], "horizon": horizon},
    }


def test_vlie_lightweight_and_precomputed():
    vlie_lw = VisionLanguageInsightEngine(mode="lightweight", top_k=6, out_dim=64)
    ib = torch.rand(2, 3, 64, 64)
    ia = torch.rand(2, 3, 64, 64)
    z_logic = vlie_lw(img_base=ib, img_arm=ia, prompts=["grasp wood", "place rock"])
    assert z_logic.shape == (2, 6, 64)

    vlie_pre = VisionLanguageInsightEngine(mode="precomputed", precomputed_dim=128, out_dim=64)
    z_pre = vlie_pre(logic_embed=torch.randn(2, 6, 128))
    assert z_pre.shape == (2, 6, 64)


def test_lfa_alignment_and_similarity():
    lfa = LatentFeatureAligner(mode="lightweight", out_dim=64, pool_grid_size=2)
    ib = torch.rand(2, 3, 64, 64)
    ia = torch.rand(2, 3, 64, 64)
    z_align, sim = lfa(img_base=ib, img_arm=ia, return_similarity=True)
    assert z_align.shape == (2, 4, 64)
    assert sim.shape == (2, 4, 4)
    assert torch.all(sim <= 1.0001) and torch.all(sim >= -1.0001)


def test_fusion_adapter_modes():
    dims = {"rgb": 64, "depth": 64, "logic": 64, "align": 64, "state": 64}
    feats = {
        "rgb": torch.randn(2, 4, 64),
        "depth": torch.randn(2, 4, 64),
        "logic": torch.randn(2, 6, 64),
        "align": torch.randn(2, 4, 64),
        "state": torch.randn(2, 2, 64),
    }
    for mode in ("dtp", "concat", "add"):
        adapter = AttentionFusionAdapter(dims, fusion_dim=64, out_dim=64, num_heads=4, fusion_type=mode)
        f_m = adapter(feats)
        assert f_m.shape == (2, 64)


def test_lidar_constraint_decoder():
    decoder = LiDARConstraintDecoder(
        action_dim=15, horizon=16, lidar_dim=64, unet_mid_dim=128, d_model=64, nhead=4
    )
    f_l = torch.randn(2, 5, 64)
    f_u = torch.randn(2, 4, 128)
    t = torch.tensor([10, 250])
    delta = decoder(f_l, f_u, t)
    assert delta.shape == (2, 16, 15)


def test_unisight_policy_joint_and_stage2_freeze():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SyntheticUniSightDataset(
        num_episodes=2, episode_length=16, img_size=64, num_depth_points=128, num_lidar_points=256
    )
    scheduler = DDIMScheduler(
        num_train_timesteps=50,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="sample",
        clip_sample=True,
    )
    policy = UniSightPolicy(
        shape_meta=_make_shape_meta(),
        noise_scheduler=scheduler,
        horizon=16,
        n_action_steps=15,
        n_obs_steps=2,
        num_inference_steps=4,
        embed_dim=64,
        fusion_dim=64,
        down_dims=(64, 128),
        vlie_cfg={"mode": "lightweight", "top_k": 4},
        lfa_cfg={"mode": "lightweight", "pool_grid_size": 2},
        rgb_encoder_cfg={"arch": "resnet18", "pretrained": False, "img_size": (64, 64)},
        depth_encoder_cfg={"h_dim": 32, "num_layers": 2, "num_points": 128},
        lidar_encoder_cfg={"h_dim": 32, "num_layers": 2, "num_points": 256},
        state_encoder_cfg={"hidden_dims": (32,)},
        lidar_decoder_cfg={"d_model": 64, "nhead": 4, "num_decoder_layers": 1, "dim_feedforward": 128, "zero_init_output": False},
    ).to(device)
    policy.set_normalizer(ds.get_normalizer())

    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    batch["action"] = batch["action"].to(device)
    for k, v in batch["obs"].items():
        if isinstance(v, torch.Tensor):
            batch["obs"][k] = v.to(device)

    # 1. Joint training forward + backward
    loss, loss_dict = policy.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.lidar_decoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.unet.parameters())

    # 2. Inference with LiDAR-guided DDIM denoising (Eq. 16)
    policy.eval()
    with torch.no_grad():
        out = policy.predict_action(batch["obs"])
    assert out["action"].shape == (2, 15, 15)
    assert out["action_pred"].shape == (2, 16, 15)
    assert torch.isfinite(out["action"]).all()

    # 3. Stage 2 frozen U-Net gradient isolation check (Section 4.3.2)
    policy.zero_grad()
    policy.training_stage = "lidar_refine"
    policy.freeze_base_diffusion()
    loss2, _ = policy.compute_loss(batch)
    loss2.backward()
    assert all(not p.requires_grad for p in policy.unet.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.lidar_decoder.parameters())


def test_real_dataset_parser_on_generated_demo():
    with tempfile.TemporaryDirectory() as tmpdir:
        generate_demo_dataset(tmpdir, num_episodes=1, num_steps=8, img_size=64)
        ds = UniSightDataset(
            data_path=tmpdir,
            task_name="grasp",
            control_mode="unified",
            pad_before=1,
            pad_after=14,
            num_depth_points=128,
            num_lidar_points=256,
            img_size=64,
        )
        assert len(ds) == 8
        sample = ds[0]
        assert sample["obs"]["image_base"].shape == (2, 3, 64, 64)
        assert sample["obs"]["image_arm"].shape == (2, 3, 64, 64)
        assert sample["obs"]["depth_base"].shape == (2, 128, 3)
        assert sample["obs"]["depth_arm"].shape == (2, 128, 3)
        assert sample["obs"]["lidar"].shape == (2, 256, 3)
        assert sample["obs"]["agent_pos"].shape == (2, 15)
        assert sample["action"].shape == (16, 15)
