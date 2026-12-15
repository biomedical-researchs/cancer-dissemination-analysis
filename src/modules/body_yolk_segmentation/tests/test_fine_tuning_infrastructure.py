"""Fine-tuning code paths on tiny synthetic data (skipped when PyTorch / MONAI are not installed).

No real training: these tests only check initialisation from a base checkpoint, the LR
scheduler and its resume, writable dataset arrays and the protected base-run directory.
"""

import csv
import dataclasses
import hashlib
import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from src.modules.body_yolk_segmentation.application.dtos.fine_tuning_config import FineTuningConfig  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig  # noqa: E402
from src.modules.body_yolk_segmentation.application.use_cases.verify_fine_tuning_compatibility import (  # noqa: E402
    VerifyFineTuningCompatibilityUseCase,
)
from src.modules.body_yolk_segmentation.domain.entities.body_yolk_segmentation_error import (  # noqa: E402
    BodyYolkSegmentationError,
)
from src.modules.body_yolk_segmentation.infrastructure.body_yolk_trainer import BodyYolkTrainer  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.checkpoint_manager import CheckpointManager  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.monai_unet_factory import MonaiUNetFactory  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.prepared_dataset_reader import (  # noqa: E402
    PreparedDatasetReader,
)
from src.modules.body_yolk_segmentation.infrastructure.segmentation_transform_factory import (  # noqa: E402
    SegmentationTransformFactory,
)


def _tiny(**kw) -> TrainingConfig:
    base = dict(dataset_version="synthetic", split_version="synthetic", norm_mean=193.6598, norm_std=53.7949,
                unet_channels=(4, 8, 16), unet_strides=(2, 2), unet_num_res_units=1, use_amp=False)
    base.update(kw)
    return TrainingConfig(**base)


def _ft(**kw) -> FineTuningConfig:
    base = dict(base_run_id="synthetic_v1", base_checkpoint_sha256="0" * 64, base_epoch=1)
    base.update(kw)
    return FineTuningConfig(**base)


def _sample(stem="s0", h=48, w=64, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    label = np.zeros((h, w), np.uint8)
    label[h // 4: 3 * h // 4, w // 8: 7 * w // 8] = 1
    label[h // 2: 3 * h // 4, w // 4: w // 2] = 2
    image = (200 - 60 * (label > 0) - 40 * (label == 2) + rng.integers(0, 10, (h, w))).astype(np.uint8)
    return {"stem": stem, "image": image[None], "label": label[None], "height": h, "width": w}


def _loaders(cfg):
    from monai.data import DataLoader, Dataset

    tf = SegmentationTransformFactory(cfg)
    data = [_sample(f"s{i}", seed=i) for i in range(4)]
    train = DataLoader(Dataset(data, tf.build_train()), batch_size=2, shuffle=True, num_workers=0)
    val = DataLoader(Dataset(data[:2], tf.build_eval()), batch_size=2, num_workers=0)
    return train, val


def test_reader_returns_writable_arrays_without_numpy_warning(tmp_path) -> None:
    s = _sample()
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(s["image"][0]).save(tmp_path / "images" / "s0.png")
    Image.fromarray(s["label"][0]).save(tmp_path / "masks" / "s0.png")
    sha = {k: hashlib.sha256((tmp_path / k / "s0.png").read_bytes()).hexdigest() for k in ("images", "masks")}
    row = {"stem": "s0", "image": "images/s0.png", "mask": "masks/s0.png", "height": "48", "width": "64",
           "image_sha256": sha["images"], "mask_sha256": sha["masks"]}
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    rec = PreparedDatasetReader(str(tmp_path)).load_samples([row])[0]
    assert rec["image"].flags.writeable and rec["label"].flags.writeable
    assert np.array_equal(rec["image"], s["image"]) and np.array_equal(rec["label"], s["label"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # "The given NumPy array is not writable" is a UserWarning
        SegmentationTransformFactory(_tiny()).build_eval()(dict(rec))


def test_load_weights_file_never_creates_directories(tmp_path) -> None:
    missing = tmp_path / "protected_run" / "best.pt"
    with pytest.raises(FileNotFoundError):
        CheckpointManager.load_weights_file(str(missing))
    assert not (tmp_path / "protected_run").exists()


def test_initialisation_from_base_checkpoint_reproduces_base_outputs(tmp_path) -> None:
    cfg = _tiny()
    f = MonaiUNetFactory()
    torch.manual_seed(1)
    base = f.build_model(cfg).eval()
    path = CheckpointManager(str(tmp_path / "v1")).save_best({"epoch": 1, "model": base.state_dict(),
                                                              "config": cfg.to_dict(),
                                                              "config_fingerprint": cfg.fingerprint()})
    state = CheckpointManager.load_weights_file(path)
    ft_cfg = VerifyFineTuningCompatibilityUseCase.derive_training_config(
        VerifyFineTuningCompatibilityUseCase.base_config(state), _ft())
    torch.manual_seed(999)  # different init: every weight must come from the checkpoint
    model = f.build_model(ft_cfg)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    x = torch.randn(1, 1, 48, 64)
    with torch.no_grad():
        assert torch.equal(model(x), base(x))
    opt = f.build_optimizer(model, ft_cfg)
    assert opt.param_groups[0]["lr"] == 3e-5 and not opt.state  # fresh AdamW, no moments


def test_scheduler_halves_lr_on_plateau_and_respects_floor() -> None:
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    sched = MonaiUNetFactory().build_scheduler(opt, _ft(scheduler_patience=1, min_learning_rate=1e-6))
    sched.step(0.9)            # best
    sched.step(0.9)            # 1 bad epoch (threshold 0, abs): not yet
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)
    sched.step(0.9)            # 2 bad epochs > patience 1 -> halve
    assert opt.param_groups[0]["lr"] == pytest.approx(1.5e-5)
    for _ in range(40):
        sched.step(0.5)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_trainer_with_scheduler_resumes_scheduler_and_optimizer_state(tmp_path) -> None:
    cfg = VerifyFineTuningCompatibilityUseCase.derive_training_config(
        _tiny(), _ft(max_additional_epochs=3, early_stopping_patience=5))
    ft = _ft(scheduler_patience=0, max_additional_epochs=3, early_stopping_patience=5)
    train, val = _loaders(cfg)
    f = MonaiUNetFactory()

    def make(c):
        torch.manual_seed(0)
        m = f.build_model(c)
        o = f.build_optimizer(m, c)
        return BodyYolkTrainer(m, f.build_loss(c), o, c, torch.device("cpu"), scheduler=f.build_scheduler(o, ft))

    ck = CheckpointManager(str(tmp_path / "v2"))
    cfg2 = dataclasses.replace(cfg, max_epochs=2)
    t1 = make(cfg2)
    hist = t1.fit(train, val, ck, extra={"run_id": "synthetic_v2"})
    assert [r["epoch"] for r in hist] == [1, 2] and all("lr_next" in r for r in hist)
    latest = ck.load_latest()
    assert "scheduler" in latest and latest["optimizer"]["state"]

    t2 = make(cfg2)
    epoch, early, history = t2.load_state_dict(latest)
    assert epoch == 2 and t2.scheduler.state_dict() == latest["scheduler"]
    assert t2.current_lr() == pytest.approx(hist[-1]["lr_next"])
    t2.config = cfg                       # continue the same run (fingerprint already verified)
    hist2 = t2.fit(train, val, ck, start_epoch=epoch, early=early, history=history, extra={"run_id": "synthetic_v2"})
    assert [r["epoch"] for r in hist2] == [1, 2, 3]
    assert hist2[2]["lr"] == pytest.approx(hist2[1]["lr_next"])

    plain = BodyYolkTrainer(f.build_model(cfg2), f.build_loss(cfg2),
                            f.build_optimizer(f.build_model(cfg2), cfg2), cfg2, torch.device("cpu"))
    with pytest.raises(BodyYolkSegmentationError):
        plain.load_state_dict(latest)     # a scheduler state must not be silently dropped
