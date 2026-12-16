"""Writes `specimen_summary.csv`: one row per fish with both modules side by side."""

from __future__ import annotations

import csv
from pathlib import Path

from src.application.dtos import AnalyzeSpecimenResponse
from src.application.interfaces.summary_exporter import SpecimenSummaryExporterInterface

COLUMNS = (
    "fish_id", "modules_run", "has_vasculature", "has_tumor",
    # angiogenesis
    "vessel_density", "total_vessel_length_px", "total_vessel_length_um",
    "branch_point_count", "sprout_endpoint_count", "tumor_directed_sprout_count",
    "tumor_vessel_contact_ratio",
    # dissemination
    "disseminated_cell_count", "dissemination_status", "disseminated_area_px",
    "primary_tumor_area_px", "disseminated_to_primary_ratio",
    "mean_dissemination_distance_px", "max_dissemination_distance_px",
    "mean_dissemination_distance_um", "max_dissemination_distance_um",
    "notes",
)


def _v(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


class SpecimenSummaryCsvExporter(SpecimenSummaryExporterInterface):
    """Upsert one row per `fish_id` in `<output_dir>/specimen_summary.csv`."""

    def __init__(self, filename: str = "specimen_summary.csv") -> None:
        self._filename = filename

    def export(self, response: AnalyzeSpecimenResponse, output_dir: Path | str | None) -> Path | None:
        if output_dir is None:
            return None
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / self._filename

        a = response.angiogenesis.metrics if response.angiogenesis else None
        d = response.dissemination.metrics if response.dissemination else None
        row = {
            "fish_id": response.fish_id,
            "modules_run": "+".join(response.modules_run),
            "has_vasculature": str(response.has_vasculature),
            "has_tumor": str(response.has_tumor),
            "notes": " | ".join(response.notes),
        }
        for name in COLUMNS[4:11]:
            row[name] = _v(getattr(a, name)) if a else ""
        for name in COLUMNS[11:20]:
            row[name] = _v(getattr(d, name)) if d else ""

        rows: list[dict[str, str]] = []
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as fh:
                rows = [dict(r) for r in csv.DictReader(fh)]
        for i, existing in enumerate(rows):
            if existing.get("fish_id") == row["fish_id"]:
                rows[i] = row
                break
        else:
            rows.append(row)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
            writer.writeheader()
            for r in rows:
                writer.writerow({c: r.get(c, "") for c in COLUMNS})
        return path
