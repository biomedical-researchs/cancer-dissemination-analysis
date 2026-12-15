"""The composition roots start without third-party packages and without a model."""

import subprocess
import sys
from pathlib import Path

import config

ROOT = Path(__file__).resolve().parents[1]


def run(code: str) -> str:
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_main_without_arguments_does_not_import_torch():
    out = run("import sys, main; rc = main.main([]); print(rc, 'torch' in sys.modules, 'numpy' in sys.modules)")
    assert out.split() == ["0", "False", "False"]


def test_module_entry_point_without_arguments_does_not_import_torch():
    out = run("import sys; from src.modules.body_yolk_segmentation import __main__ as m; "
              "print(m.main([]), 'torch' in sys.modules)")
    assert out.split() == ["0", "False"]


def test_model1_configuration_is_pinned():
    assert len(config.MODEL1_CHECKPOINT_SHA256) == 64
    assert config.MODEL1_CHECKPOINT_SHA256 == "6ee00f337b5732053162206e860027526a8ff9cffd5b8520885a85bc58fb27c8"
    assert (config.MODEL1_INPUT_HEIGHT, config.MODEL1_INPUT_WIDTH) == (190, 1024)
    assert config.MODEL1_DIR.name == "v2"


def test_artifact_spec_built_from_config():
    from src.modules.body_yolk_segmentation.__main__ import build_artifact_spec, build_input_policy

    spec = build_artifact_spec()
    assert spec.checkpoint_sha256 == config.MODEL1_CHECKPOINT_SHA256 and spec.epoch == 7
    assert (spec.norm_mean, spec.norm_std, spec.pad_divisor) == (193.6598, 53.7949, 16)
    assert (build_input_policy().height, build_input_policy().width) == (190, 1024)
