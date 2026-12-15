"""Model 1 integration adapters on synthetic data (skipped without NumPy / PyTorch / MONAI / SciPy).

A tiny synthetic checkpoint is created in a temporary directory; these tests do
not evaluate Model 1 and produce no performance numbers. Tests marked
``real_checkpoint`` use models/body_yolk_segmentation/v2/best.pt when it is present.
"""

import hashlib
import json
import os

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("monai")
pytest.importorskip("scipy")
from PIL import Image  # noqa: E402

import config  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.model_artifact_spec import ModelArtifactSpec  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.parity_tolerances import ParityTolerances  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.segmentation_result import SegmentationResult  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig  # noqa: E402
from src.modules.body_yolk_segmentation.domain.entities.image_input_policy import ImageInputPolicy  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.anatomical_mask_writer import AnatomicalMaskWriter  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.anatomy_provider_factory import (  # noqa: E402
    AnatomyProviderFactory,
)
from src.modules.body_yolk_segmentation.infrastructure.inference_parity_checker import (  # noqa: E402
    InferenceParityChecker,
)
from src.modules.body_yolk_segmentation.infrastructure.monai_body_yolk_segmenter import (  # noqa: E402
    MonaiBodyYolkSegmenter,
)
from src.modules.body_yolk_segmentation.infrastructure.monai_unet_factory import MonaiUNetFactory  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.numpy_mask_quality_inspector import (  # noqa: E402
    NumpyMaskQualityInspector,
)
from src.modules.body_yolk_segmentation.infrastructure.pillow_brightfield_image_loader import (  # noqa: E402
    PillowBrightfieldImageLoader,
)
from src.modules.body_yolk_segmentation.infrastructure.verified_checkpoint_loader import (  # noqa: E402
    VerifiedCheckpointLoader,
)
from src.shared.exceptions import InvalidImageError, ModelArtifactError  # noqa: E402

H, W = 190, 1024


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def larva_image(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W), 200, np.float64)
    img[60:130, 150:900] = 120
    img[80:125, 250:420] = 90
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


# ---------------- synthetic model directory ----------------

def make_model_dir(directory, *, evaluation=True, mutate_config=None):
    torch.manual_seed(0)
    cfg = TrainingConfig(dataset_version="model1_lateral_v1", split_version="v1.1-uncertain-pairs", norm_mean=193.6598,
                         norm_std=53.7949, unet_channels=(4, 8, 16, 32, 64))
    model = MonaiUNetFactory().build_model(cfg)
    cfg_dict = cfg.to_dict()
    if mutate_config:
        cfg_dict.update(mutate_config)
    state = {"epoch": 7, "model": model.state_dict(), "config": cfg_dict, "config_fingerprint": cfg.fingerprint(),
             "selection_metric": "val_fg_dice", "run_id": "synthetic_ft-v2", "model_version": "v2",
             "test_split_used": False, "source_revision": "0" * 40, "split_version": "v1.1-uncertain-pairs"}
    os.makedirs(directory, exist_ok=True)
    ckpt = os.path.join(directory, "best.pt")
    torch.save(state, ckpt)
    sha = sha256(ckpt)
    json.dump({"preferred_model": "V2", "preferred_checkpoint_sha256": sha},
              open(os.path.join(directory, "preferred_checkpoint.json"), "w"))
    if evaluation:
        json.dump({"pipeline_test": False, "model": {"checkpoint_sha256": sha, "preferred_model": "V2"}},
                  open(os.path.join(directory, "evaluation_summary.json"), "w"))
    spec = ModelArtifactSpec(checkpoint_sha256=sha, run_id="synthetic_ft-v2", model_version="v2", preferred_model="V2",
                             epoch=7, config_fingerprint=cfg.fingerprint(), norm_mean=193.6598, norm_std=53.7949)
    return spec


def dir_digest(directory):
    return {f: sha256(os.path.join(directory, f)) for f in sorted(os.listdir(directory))}


@pytest.fixture()
def model_dir(tmp_path):
    d = str(tmp_path / "v2")
    return d, make_model_dir(d)


# ---------------- verified checkpoint loader ----------------

def test_loader_verifies_and_never_writes(model_dir):
    d, spec = model_dir
    before = dir_digest(d)
    segmenter, prov, report = VerifiedCheckpointLoader(spec).load(d, "cpu")
    assert report.is_compatible and "evaluation_sha256" in report.checked
    assert prov.checkpoint_sha256 == spec.checkpoint_sha256 and prov.device == "cpu"
    assert prov.details["evaluation_summary_verified"] == "yes"
    assert segmenter.device.type == "cpu" and not segmenter.model.training
    assert dir_digest(d) == before


def test_loader_matches_the_original_from_checkpoint_path(model_dir):
    d, spec = model_dir
    segmenter, _, _ = VerifiedCheckpointLoader(spec).load(d, "cpu")
    reference = MonaiBodyYolkSegmenter.from_checkpoint(os.path.join(d, "best.pt"), torch.device("cpu"))
    img = larva_image()
    a, b = segmenter.segment(img, True), reference.segment(img, True)
    assert np.array_equal(a.label_map, b.label_map) and np.array_equal(a.probabilities, b.probabilities)
    for k, v in reference.model.state_dict().items():
        assert torch.equal(v, segmenter.model.state_dict()[k])


def test_missing_evaluation_summary_is_tolerated_but_reported(tmp_path, caplog):
    d = str(tmp_path / "v2")
    spec = make_model_dir(d, evaluation=False)
    _, prov, report = VerifiedCheckpointLoader(spec).load(d, "cpu")
    assert prov.details["evaluation_summary_verified"] == "missing" and "evaluation_sha256" not in report.checked
    assert "evaluation_summary.json not found" in caplog.text


def test_wrong_hash_is_refused_before_deserialising(model_dir):
    d, spec = model_dir
    with open(os.path.join(d, "best.pt"), "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ModelArtifactError, match="not the validated"):
        VerifiedCheckpointLoader(spec).load(d, "cpu")


def test_changed_preprocessing_in_checkpoint_is_refused(tmp_path):
    d = str(tmp_path / "v2")
    spec = make_model_dir(d, mutate_config={"norm_mean": 150.0})
    with pytest.raises(ModelArtifactError, match="preprocessing changed"):
        VerifiedCheckpointLoader(spec).load(d, "cpu")


def test_missing_files_and_inconsistent_selection_are_refused(model_dir):
    d, spec = model_dir
    json.dump({"preferred_model": "V1", "preferred_checkpoint_sha256": spec.checkpoint_sha256},
              open(os.path.join(d, "preferred_checkpoint.json"), "w"))
    with pytest.raises(ModelArtifactError, match="names 'V1'"):
        VerifiedCheckpointLoader(spec).load(d, "cpu")
    os.remove(os.path.join(d, "preferred_checkpoint.json"))
    with pytest.raises(ModelArtifactError, match="required model file missing"):
        VerifiedCheckpointLoader(spec).load(d, "cpu")


def test_evaluation_summary_of_another_checkpoint_is_refused(model_dir):
    d, spec = model_dir
    json.dump({"pipeline_test": False, "model": {"checkpoint_sha256": "b" * 64, "preferred_model": "V2"}},
              open(os.path.join(d, "evaluation_summary.json"), "w"))
    with pytest.raises(ModelArtifactError, match="evaluated another checkpoint"):
        VerifiedCheckpointLoader(spec).load(d, "cpu")


def test_unvalidated_devices_are_refused(model_dir):
    d, spec = model_dir
    with pytest.raises(ModelArtifactError, match="not supported"):
        VerifiedCheckpointLoader(spec).load(d, "mps")
    if not torch.cuda.is_available():
        with pytest.raises(ModelArtifactError, match="no CUDA GPU"):
            VerifiedCheckpointLoader(spec).load(d, "cuda")


# ---------------- image loader ----------------

def save(tmp_path, name, image, **kw):
    path = str(tmp_path / name)
    image.save(path, **kw)
    return path


def test_loader_accepts_8bit_gray_rgb_and_gray_palette(tmp_path):
    img = larva_image()
    loader = PillowBrightfieldImageLoader()
    gray = loader.load(save(tmp_path, "g.png", Image.fromarray(img)))
    assert gray.dtype == np.uint8 and np.array_equal(gray, img) and gray.flags.writeable
    rgb = loader.load(save(tmp_path, "c.bmp", Image.fromarray(np.stack([img] * 3, -1))))
    assert rgb.shape == (H, W, 3) and np.array_equal(rgb[..., 0], img)
    pal = Image.fromarray(255 - img, mode="L").convert("P")
    pal.putpalette([v for i in range(256) for v in (255 - i,) * 3])          # inverted gray palette
    path = save(tmp_path, "p.png", pal)
    assert Image.open(path).mode == "P"
    out = loader.load(path)
    assert out.shape == (H, W, 3)
    assert np.array_equal(np.asarray(Image.fromarray(out).convert("L")), img)   # palette applied, as notebook 03


@pytest.mark.parametrize("name, make, fragment", [
    ("s16.png", lambda img: Image.fromarray(img.astype(np.uint16) * 256), "16-bit"),
    ("f.tif", lambda img: Image.fromarray(img.astype(np.float32)), "float"),
    ("i32.tif", lambda img: Image.fromarray(img.astype(np.int32)), "32-bit integer"),
    ("rgba.png", lambda img: Image.fromarray(np.dstack([img] * 3 + [np.full_like(img, 255)])), "alpha"),
    ("la.png", lambda img: Image.fromarray(img).convert("LA"), "alpha"),
    ("bin.png", lambda img: Image.fromarray(img).convert("1"), "1-bit"),
    ("cmyk.tif", lambda img: Image.fromarray(img).convert("CMYK"), "not supported"),
])
def test_loader_refuses_unsupported_modes(tmp_path, name, make, fragment):
    path = save(tmp_path, name, make(larva_image()))
    with pytest.raises(InvalidImageError, match=fragment):
        PillowBrightfieldImageLoader().load(path)


def test_loader_refuses_transparent_palette_multipage_missing_and_corrupt(tmp_path):
    img = larva_image()
    loader = PillowBrightfieldImageLoader()
    path = save(tmp_path, "pt.png", Image.fromarray(img).convert("P"), transparency=0)
    with pytest.raises(InvalidImageError, match="transparency"):
        loader.load(path)
    frames = [Image.fromarray(img), Image.fromarray(img)]
    path = str(tmp_path / "stack.tif")
    frames[0].save(path, save_all=True, append_images=frames[1:])
    with pytest.raises(InvalidImageError, match="multi-page"):
        loader.load(path)
    with pytest.raises(InvalidImageError, match="not found"):
        loader.load(str(tmp_path / "missing.bmp"))
    bad = tmp_path / "corrupt.bmp"
    bad.write_bytes(b"BM not really an image")
    with pytest.raises(InvalidImageError, match="cannot read"):
        loader.load(str(bad))


# ---------------- quality inspector ----------------

def result_from(label, probs=None):
    label = label.astype(np.uint8)
    return SegmentationResult(label_map=label, whole_body_mask=label > 0, yolk_mask=label == 2,
                              height=label.shape[0], width=label.shape[1], probabilities=probs)


def clean_label():
    label = np.zeros((H, W), np.uint8)
    label[60:130, 150:900] = 1
    label[80:125, 250:420] = 2
    return label


def codes(warnings):
    return {w.code for w in warnings}


def test_inspector_clean_mask_has_no_warnings_and_is_not_modified():
    label = clean_label()
    res = result_from(label)
    before = (res.label_map.copy(), res.whole_body_mask.copy(), res.yolk_mask.copy())
    assert NumpyMaskQualityInspector().inspect(larva_image(), res) == []
    assert all(np.array_equal(a, b) for a, b in zip(before, (res.label_map, res.whole_body_mask, res.yolk_mask)))


def test_inspector_flags_gross_failures():
    insp = NumpyMaskQualityInspector()
    empty = insp.inspect(larva_image(), result_from(np.zeros((H, W))))
    assert codes(empty) == {"WHOLE_BODY_EMPTY"} and empty[0].severity == "critical"
    two = clean_label()
    two[10:40, 950:1010] = 1
    assert "WHOLE_BODY_MULTIPLE_COMPONENTS" in codes(insp.inspect(larva_image(), result_from(two)))
    no_yolk = clean_label()
    no_yolk[no_yolk == 2] = 1
    assert "YOLK_EMPTY" in codes(insp.inspect(larva_image(), result_from(no_yolk)))
    big_yolk = clean_label()
    big_yolk[60:130, 150:700] = 2
    assert "YOLK_FRACTION_ATYPICAL" in codes(insp.inspect(larva_image(), result_from(big_yolk)))
    split_yolk = clean_label()
    split_yolk[60:130, 600:700] = 2
    assert "YOLK_MULTIPLE_COMPONENTS" in codes(insp.inspect(larva_image(), result_from(split_yolk)))
    frag = clean_label()
    frag[5, 5] = 1
    found = insp.inspect(larva_image(), result_from(frag))
    assert "SMALL_FRAGMENTS" in codes(found) and "WHOLE_BODY_MULTIPLE_COMPONENTS" not in codes(found)
    edge = clean_label()
    edge[0:130, 150:160] = 1
    assert "WHOLE_BODY_TOUCHES_BORDER" in codes(insp.inspect(larva_image(), result_from(edge)))
    tiny = np.zeros((H, W), np.uint8)
    tiny[90:100, 500:520] = 1
    assert "WHOLE_BODY_AREA_ATYPICAL" in codes(insp.inspect(larva_image(), result_from(tiny)))


def test_inspector_flags_low_confidence_and_colour_input():
    label = clean_label()
    probs = np.zeros((3, H, W), np.float32)
    probs[0] = 1.0
    probs[:, label > 0] = np.array([0.3, 0.4, 0.3], np.float32)[:, None]
    assert "LOW_CONFIDENCE" in codes(NumpyMaskQualityInspector().inspect(larva_image(), result_from(label, probs)))
    rgb = np.stack([larva_image()] * 3, -1)
    assert codes(NumpyMaskQualityInspector().inspect(rgb, result_from(label))) == set()
    rgb[..., 0] = np.clip(rgb[..., 0].astype(int) + 20, 0, 255)
    assert "RGB_INPUT_NOT_GRAY" in codes(NumpyMaskQualityInspector().inspect(rgb, result_from(label)))


# ---------------- provider end to end (synthetic checkpoint) ----------------

def test_provider_end_to_end_keeps_validated_inference(model_dir, tmp_path):
    d, spec = model_dir
    provider = AnatomyProviderFactory.create(d, spec, "cpu")
    img = larva_image()
    path = save(tmp_path, "larva.bmp", Image.fromarray(np.stack([img] * 3, -1)))
    seg = provider.segment_file(path)
    direct = MonaiBodyYolkSegmenter.from_checkpoint(os.path.join(d, "best.pt"), torch.device("cpu")).segment(img)
    assert np.array_equal(seg.label_map, direct.label_map)                 # unchanged inference, no post-processing
    assert (seg.height, seg.width) == (H, W) and seg.label_map.shape == (H, W)
    assert np.array_equal(seg.whole_body_mask, seg.body_excluding_yolk_mask | seg.yolk_mask)
    assert not np.any(seg.body_excluding_yolk_mask & seg.yolk_mask)
    assert seg.provenance.checkpoint_sha256 == spec.checkpoint_sha256
    again = provider.segment_array(img, source="mem")
    assert np.array_equal(again.label_map, seg.label_map)                  # deterministic on CPU
    for shape in ((H, 512), (W, H), (380, 2048)):
        with pytest.raises(InvalidImageError):
            provider.segment_array(np.zeros(shape, np.uint8))
    with pytest.raises(InvalidImageError):
        provider.segment_array(np.zeros((H, W), np.uint16))


def test_writer_outputs_masks_and_qc(model_dir, tmp_path):
    d, spec = model_dir
    seg = AnatomyProviderFactory.create(d, spec, "cpu").segment_array(larva_image(), source="/x/larva_01.bmp")
    paths = AnatomicalMaskWriter().write(seg, str(tmp_path / "out"))
    assert sorted(paths) == ["body_excluding_yolk", "label", "qc", "whole_body", "yolk"]
    assert np.array_equal(np.asarray(Image.open(paths["label"])), seg.label_map)
    assert set(np.unique(np.asarray(Image.open(paths["yolk"])))) <= {0, 255}
    qc = json.load(open(paths["qc"]))
    assert qc["post_processing"] == "none" and qc["provenance"]["checkpoint_sha256"] == spec.checkpoint_sha256
    assert qc["area_px"]["whole_body"] == qc["area_px"]["yolk"] + qc["area_px"]["body_excluding_yolk"]
    assert not any(f.endswith(".tmp") for f in os.listdir(tmp_path / "out"))
    assert os.path.basename(paths["qc"]) == "larva_01_qc.json"


# ---------------- parity checker ----------------

def test_parity_checker_tolerances():
    rng = np.random.default_rng(1)
    label = clean_label()
    probs = rng.dirichlet([1, 1, 1], size=(H, W)).transpose(2, 0, 1).astype(np.float32)
    checker = InferenceParityChecker(ParityTolerances())
    row = checker.compare_image(label, probs, label.copy(), probs.copy(), annotation=label)
    assert checker.violations(row) == [] and row["label_disagreement"] == 0.0
    flipped = label.copy()
    flipped[60:70, 150:400] = 0
    row = checker.compare_image(label, probs, flipped, probs + 0.05, annotation=label)
    found = " ".join(checker.violations(row))
    assert "max |dp|" in found and "label disagreement" in found and "Dice vs reference" in found
    assert "vs annotation" in found


# ---------------- the real deployed checkpoint (skipped if absent) ----------------

REAL_CKPT = os.path.join(str(config.MODEL1_DIR), "best.pt")
real_checkpoint = pytest.mark.skipif(not os.path.isfile(REAL_CKPT), reason="deployed best.pt not present locally")


@real_checkpoint
def test_real_checkpoint_loads_on_cpu_and_matches_validated_adapter():
    from src.modules.body_yolk_segmentation.__main__ import build_provider

    before = sha256(REAL_CKPT)
    assert before == config.MODEL1_CHECKPOINT_SHA256
    provider = build_provider(device="cpu")
    reference = MonaiBodyYolkSegmenter.from_checkpoint(REAL_CKPT, torch.device("cpu"))
    assert MonaiUNetFactory.count_parameters(reference.model) == 1_625_496
    img = larva_image(3)
    seg = provider.segment_array(img)
    assert np.array_equal(seg.label_map, reference.segment(img).label_map)
    assert np.array_equal(provider.segment_array(img).label_map, seg.label_map)
    assert sha256(REAL_CKPT) == before                                      # weights untouched


@real_checkpoint
def test_main_composition_root_with_real_checkpoint(tmp_path):
    import main

    path = save(tmp_path, "larva.png", Image.fromarray(larva_image()))
    bad = save(tmp_path, "small.png", Image.fromarray(larva_image()[:, :500]))
    out = tmp_path / "out"
    assert main.main(["--image", path, "--output-dir", str(out), "--device", "cpu"]) == 0
    assert (out / "larva_qc.json").is_file() and (out / "larva_body_excluding_yolk.png").is_file()
    assert main.main(["--image", bad, "--output-dir", str(out)]) == 1
    assert not (out / "small_qc.json").exists()
