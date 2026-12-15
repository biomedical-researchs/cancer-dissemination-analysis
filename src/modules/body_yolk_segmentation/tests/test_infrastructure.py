"""Infrastructure checks on synthetic tensors (skipped when PyTorch / MONAI are not installed).

These tests only exercise code paths on tiny random data; they do not train or
evaluate Model 1 and produce no performance numbers.
"""

import dataclasses

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
np = pytest.importorskip("numpy")

from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig  # noqa: E402
from src.modules.body_yolk_segmentation.application.use_cases.segment_body_yolk import (  # noqa: E402
    SegmentBodyYolkUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (  # noqa: E402
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.domain.entities.early_stopping_state import (  # noqa: E402
    EarlyStoppingState,
)
from src.modules.body_yolk_segmentation.infrastructure.body_yolk_trainer import BodyYolkTrainer  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.checkpoint_manager import CheckpointManager  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.monai_body_yolk_segmenter import (  # noqa: E402
    MonaiBodyYolkSegmenter,
)
from src.modules.body_yolk_segmentation.infrastructure.monai_unet_factory import MonaiUNetFactory  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.segmentation_metrics_calculator import (  # noqa: E402
    SegmentationMetricsCalculator,
)
from src.modules.body_yolk_segmentation.infrastructure.segmentation_transform_factory import (  # noqa: E402
    SegmentationTransformFactory,
)

H, W = 190, 1024


def _tiny(**kw) -> TrainingConfig:
    base = dict(dataset_version="synthetic", split_version="synthetic", norm_mean=193.6598, norm_std=53.7949,
                unet_channels=(4, 8, 16), unet_strides=(2, 2), unet_num_res_units=1, use_amp=False)
    base.update(kw)
    return TrainingConfig(**base)


def _sample(stem="s0", h=H, w=W, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    label = np.zeros((h, w), np.uint8)
    label[h // 4: 3 * h // 4, w // 8: 7 * w // 8] = 1
    label[h // 2: 3 * h // 4, w // 4: w // 2] = 2
    image = (200 - 60 * (label > 0) - 40 * (label == 2) + rng.integers(0, 10, (h, w))).astype(np.uint8)
    return {"stem": stem, "image": image[None], "label": label[None], "height": h, "width": w}


def test_eval_transform_pads_190_to_192_and_matches_segmenter_preprocessing() -> None:
    cfg = _tiny()
    out = SegmentationTransformFactory(cfg).build_eval()(_sample())
    assert tuple(out["image"].shape) == (1, 192, W) and tuple(out["label"].shape) == (1, 192, W)
    assert out["image"].dtype == torch.float32
    seg = MonaiBodyYolkSegmenter(MonaiUNetFactory().build_model(cfg), cfg, torch.device("cpu"))
    pre = seg.preprocess(_sample()["image"][0])
    assert torch.allclose(pre[0], out["image"], atol=1e-6)
    assert torch.equal(out["label"][0, 1:191].to(torch.uint8), torch.from_numpy(_sample()["label"][0]))
    assert out["label"][0, 0].sum() == 0 and out["label"][0, 191].sum() == 0


def test_train_transform_keeps_label_values_and_alignment() -> None:
    cfg = _tiny(flip_prob=1.0, affine_prob=1.0, intensity_prob=0.0, noise_prob=0.0)
    tf = SegmentationTransformFactory(cfg).build_train()
    tf.set_random_state(seed=1)
    s = _sample()
    for _ in range(5):
        out = tf(dict(s))
        lab, img = out["label"][0], out["image"][0]
        assert tuple(lab.shape) == (192, W)
        assert set(torch.unique(lab).tolist()) <= {0.0, 1.0, 2.0}
        # image intensity is a function of the label: augmented pairs must stay aligned
        yolk, bg = img[lab == 2].mean(), img[(lab == 0) & (img != 0)].mean()
        assert yolk < bg


def test_unet_output_shape_and_loss() -> None:
    cfg = _tiny()
    f = MonaiUNetFactory()
    model, loss_fn = f.build_model(cfg), f.build_loss(cfg)
    x, y = torch.randn(2, 1, 192, W), torch.randint(0, 3, (2, 1, 192, W)).float()
    logits = model(x)
    assert tuple(logits.shape) == (2, 3, 192, W)
    assert torch.isfinite(loss_fn(logits, y))


def test_full_size_default_unet_shape() -> None:
    cfg = dataclasses.replace(_tiny(), unet_channels=(16, 32, 64, 128, 256), unet_strides=(2, 2, 2, 2),
                              unet_num_res_units=2)
    with torch.no_grad():
        assert tuple(MonaiUNetFactory().build_model(cfg)(torch.zeros(1, 1, 192, W)).shape) == (1, 3, 192, W)


def test_metrics_crop_padding_and_regions() -> None:
    calc = SegmentationMetricsCalculator(16)
    target = torch.zeros(1, 192, W, dtype=torch.long)
    target[0, 50:100, 100:300] = 1
    target[0, 60:80, 150:200] = 2
    pred = target.clone()
    pred[0, 0, :] = 2  # padding row: must be ignored
    rows = calc.per_image(pred, target, [H], [W], ["s0"])
    assert rows[0]["dice_body"] == 1.0 and rows[0]["dice_yolk"] == 1.0 and rows[0]["dice_whole_body"] == 1.0
    pred2 = target.clone()
    pred2[pred2 == 2] = 1  # yolk predicted as body: whole body still perfect
    r2 = calc.per_image(pred2, target, [H], [W], ["s0"])[0]
    assert r2["dice_whole_body"] == 1.0 and r2["dice_yolk"] == 0.0 and r2["dice_body"] < 1.0
    summary = calc.summarize(rows + [r2])
    assert summary["val_fg_dice"] == pytest.approx((summary["val_dice_body"] + summary["val_dice_yolk"]) / 2)


def test_segmenter_from_checkpoint_returns_original_resolution(tmp_path) -> None:
    cfg = _tiny()
    model = MonaiUNetFactory().build_model(cfg)
    path = CheckpointManager(str(tmp_path)).save_best({"epoch": 0, "model": model.state_dict(), "config": cfg.to_dict(),
                                                        "config_fingerprint": cfg.fingerprint(),
                                                        "run_id": "synthetic"})
    seg = MonaiBodyYolkSegmenter.from_checkpoint(path, torch.device("cpu"))
    img = _sample()["image"][0]
    res = SegmentBodyYolkUseCase(seg).execute(img, return_probabilities=True)
    assert res.label_map.shape == (H, W) and res.label_map.dtype == np.uint8
    assert res.whole_body_mask.shape == (H, W) and res.yolk_mask.shape == (H, W)
    assert np.array_equal(res.whole_body_mask, res.label_map > 0) and np.array_equal(res.yolk_mask, res.label_map == 2)
    assert not (res.yolk_mask & ~res.whole_body_mask).any()
    assert res.probabilities.shape == (3, H, W)
    rgb = np.repeat(img[:, :, None], 3, axis=2)
    assert np.array_equal(seg.segment(rgb).label_map, res.label_map)  # gray RGB -> identical luma
    odd = seg.segment(np.full((37, 101), 128, np.uint8))
    assert odd.label_map.shape == (37, 101)
    with pytest.raises(BodyYolkSegmentationError):
        seg.segment(img.astype(np.float32))
    assert res.metadata["run_id"] == "synthetic"


def test_trainer_resume_cycle_code_path(tmp_path) -> None:
    """Two epochs on four synthetic 48x64 images: checks checkpoint / resume wiring only."""
    from monai.data import DataLoader, Dataset

    cfg = _tiny(max_epochs=2, early_stopping_patience=5, batch_size=2)
    tf = SegmentationTransformFactory(cfg)
    data = [_sample(f"s{i}", 48, 64, i) for i in range(4)]
    train = DataLoader(Dataset(data, tf.build_train()), batch_size=2, shuffle=True, num_workers=0)
    val = DataLoader(Dataset(data[:2], tf.build_eval()), batch_size=2, num_workers=0)

    def make():
        torch.manual_seed(0)
        f = MonaiUNetFactory()
        m = f.build_model(cfg)
        return BodyYolkTrainer(m, f.build_loss(cfg), f.build_optimizer(m, cfg), cfg, torch.device("cpu"))

    ck = CheckpointManager(str(tmp_path / "run"))
    t1 = make()
    cfg1 = dataclasses.replace(cfg, max_epochs=1)
    t1.config = cfg1
    foreign = {**t1.state_dict(0, EarlyStoppingState(3), [], {}), "config_fingerprint": "other"}
    with pytest.raises(BodyYolkSegmentationError):
        t1.load_state_dict(foreign)  # a run directory cannot be resumed with another configuration
    hist = t1.fit(train, val, ck, extra={"run_id": "synthetic"})
    assert len(hist) == 1 and (tmp_path / "run" / "latest.pt").exists() and (tmp_path / "run" / "best.pt").exists()
    latest = ck.load_latest()
    assert latest["finished"] and latest["epoch"] == 1

    t2 = make()
    t2.config = cfg1
    epoch, early, history = t2.load_state_dict(latest)
    t2.config = cfg  # continue the same run to max_epochs=2 (fingerprint already verified)
    hist2 = t2.fit(train, val, ck, start_epoch=epoch, early=early, history=history, extra={"run_id": "synthetic"})
    assert [r["epoch"] for r in hist2] == [1, 2]
    for k in ("train_loss", "val_loss", "val_dice_body", "val_dice_whole_body", "val_dice_yolk",
              "val_iou_body", "val_iou_whole_body", "val_iou_yolk", "val_fg_dice"):
        assert k in hist2[-1]
    assert ck.load_best()["config"]["dataset_version"] == "synthetic"
