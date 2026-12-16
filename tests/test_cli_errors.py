"""CLIs report input errors per fish, keep going, and exit with clear codes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import main as unified
from src.modules.angiogenesis.presentation import cli as angio_cli
from src.modules.dissemination.presentation import cli as dissem_cli


class FailingForBad:
    """Fake use case: fails for fish IDs containing 'bad', succeeds otherwise."""

    def __init__(self, response_factory):
        self.calls = []
        self._make = response_factory

    def execute(self, request):
        self.calls.append(request.fish_id)
        if "bad" in request.fish_id:
            raise FileNotFoundError(f"Image file not found: {request.fish_id}.tif")
        return self._make(request.fish_id)


def _dissem_response(fish_id):
    m = SimpleNamespace(dissemination_status="disseminated", disseminated_cell_count=12,
                        disseminated_area_px=48, primary_tumor_area_px=100,
                        disseminated_to_primary_ratio=0.48, mean_dissemination_distance_px=10.0,
                        max_dissemination_distance_px=20.0)
    return SimpleNamespace(fish_id=fish_id, metrics=m, warnings=(),
                           artifacts=SimpleNamespace(overlay_png_path=None, csv_path=None))


def _angio_response(fish_id):
    m = SimpleNamespace(vessel_density=0.1, total_vessel_length_px=10.0, branch_point_count=1,
                        sprout_endpoint_count=2, tumor_directed_sprout_count=1,
                        tumor_vessel_contact_ratio=0.5)
    return SimpleNamespace(fish_id=fish_id, has_tumor_channel=True, metrics=m, warnings=(),
                           artifacts=SimpleNamespace(overlay_png_path=None, csv_path=None))


@pytest.mark.parametrize("cli, factory", [(dissem_cli, _dissem_response), (angio_cli, _angio_response)])
def test_module_cli_skips_a_bad_fish_and_continues(cli, factory, capsys):
    uc = FailingForBad(factory)
    failures = []
    responses = cli.run_cli(uc, ["--stack", "good_a.tif", "bad_b.tif", "good_c.tif"], failures=failures)
    out = capsys.readouterr().out
    assert uc.calls == ["good_a", "bad_b", "good_c"]
    assert [r.fish_id for r in responses] == ["good_a", "good_c"]
    assert failures == [("bad_b", "Image file not found: bad_b.tif")]
    assert "[ERROR] bad_b" in out and "Traceback" not in out


@pytest.mark.parametrize("cli", [dissem_cli, angio_cli])
def test_module_cli_argument_errors_exit_with_code_2(cli, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.run_cli(FailingForBad(_dissem_response), ["--input-dir", "/no/such/folder"])
    assert exc.value.code == 2
    assert "Input directory does not exist" in capsys.readouterr().err


def test_unified_main_reports_failures_and_returns_1(monkeypatch, capsys):
    class FakeSpecimen:
        def __init__(self):
            self.calls = []

        def execute(self, request):
            self.calls.append(request.fish_id)
            if request.fish_id == "bad":
                raise ValueError("Mode 'angiogenesis' needs a vessel channel.")
            return SimpleNamespace(fish_id=request.fish_id, modules_run=("dissemination",),
                                   angiogenesis=None, dissemination=None, notes=(), summary_csv_path=None)

    fake = FakeSpecimen()
    monkeypatch.setattr(unified, "build_analyze_specimen_use_case", lambda device=None: fake)
    code = unified.main(["--stack", "good.tif", "bad.tif", "other.tif"])
    out = capsys.readouterr().out
    assert code == 1
    assert fake.calls == ["good", "bad", "other"]
    assert "[ERROR] bad: Mode 'angiogenesis' needs a vessel channel." in out
    assert "1 fish skipped" in out


def test_unified_main_bad_arguments_exit_2(capsys):
    with pytest.raises(SystemExit) as exc:
        unified.main(["--input-dir", "/no/such/folder"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        unified.main(["--stack", "a.tif", "--pixel-size-um", "-1"])
    assert exc.value.code == 2
