"""CPU inference on this machine vs the GPU reference recorded on Colab (validation images only).

The fixture is written by notebooks/model1/07_model1_cpu_gpu_parity.ipynb from a few
VALIDATION images (never test images). Copy ``parity_fixture.npz`` and
``parity_fixture.json`` into ``models/body_yolk_segmentation/v2/parity/`` (or point
``MODEL1_PARITY_DIR`` at them). Skipped when the fixture, the deployed checkpoint
or PyTorch / MONAI are not available. Tolerances are fixed in ``ParityTolerances``.
"""

import hashlib
import json
import os

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("monai")
pytest.importorskip("scipy")

import config  # noqa: E402
from src.modules.body_yolk_segmentation.application.dtos.parity_tolerances import ParityTolerances  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.inference_parity_checker import (  # noqa: E402
    InferenceParityChecker,
)

PARITY_DIR = os.environ.get("MODEL1_PARITY_DIR", os.path.join(str(config.MODEL1_DIR), "parity"))
NPZ = os.path.join(PARITY_DIR, "parity_fixture.npz")
META = os.path.join(PARITY_DIR, "parity_fixture.json")
CKPT = os.path.join(str(config.MODEL1_DIR), "best.pt")

pytestmark = pytest.mark.skipif(not (os.path.isfile(NPZ) and os.path.isfile(META) and os.path.isfile(CKPT)),
                                reason="CPU-GPU parity fixture or deployed checkpoint not present locally")


@pytest.fixture(scope="module")
def fixture():
    meta = json.load(open(META))
    with open(NPZ, "rb") as fh:
        data = fh.read()
    assert hashlib.sha256(data).hexdigest() == meta["npz_sha256"], "parity_fixture.npz does not match its JSON"
    arrays = dict(np.load(NPZ, allow_pickle=False))
    return meta, arrays


def test_fixture_is_validation_only_and_for_the_deployed_checkpoint(fixture):
    meta, arrays = fixture
    assert meta["checkpoint_sha256"] == config.MODEL1_CHECKPOINT_SHA256
    assert meta["split"] == "val" and meta["test_split_used"] is False
    assert meta["pipeline_test"] is False, "fixture comes from a pipeline test, not from a GPU run"
    assert ParityTolerances(**meta["tolerances"]) == ParityTolerances(), "fixture was made with other tolerances"
    n = len(arrays["stems"])
    assert n >= 1 and arrays["images"].shape == (n, config.MODEL1_INPUT_HEIGHT, config.MODEL1_INPUT_WIDTH)
    assert arrays["gpu_probabilities"].shape == (n, 3, config.MODEL1_INPUT_HEIGHT, config.MODEL1_INPUT_WIDTH)


def test_local_cpu_matches_gpu_reference_within_fixed_tolerances(fixture):
    from src.modules.body_yolk_segmentation.__main__ import build_artifact_spec
    from src.modules.body_yolk_segmentation.infrastructure.verified_checkpoint_loader import VerifiedCheckpointLoader

    meta, arrays = fixture
    segmenter, _, _ = VerifiedCheckpointLoader(build_artifact_spec()).load(str(config.MODEL1_DIR), "cpu")
    checker = InferenceParityChecker(ParityTolerances())
    failures, rows = [], []
    for i, stem in enumerate(arrays["stems"]):
        out = segmenter.segment(arrays["images"][i], return_probabilities=True)
        row = checker.compare_image(arrays["gpu_labels"][i], arrays["gpu_probabilities"][i], out.label_map,
                                    out.probabilities, annotation=arrays["annotations"][i])
        rows.append(row)
        failures += [f"{stem}: {v}" for v in checker.violations(row)]
    worst = {k: max(r[k] for r in rows) for k in ("max_abs_probability_diff", "label_disagreement")}
    print(f"\nCPU vs GPU on {len(rows)} validation images: worst {worst}")
    assert not failures, "\n".join(failures)
