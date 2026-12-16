"""Unified orchestration: `AnalyzeSpecimenUseCase`.

Why this exists:
    Loading the image and running Model 1 are the slow, shared steps. This use
    case does them once per fish (`PreparedSpecimen`) and hands the same
    specimen to each feature module through `execute_prepared(...)`.

Which modules run:
    - mode "both":          angiogenesis if a vessel channel exists,
                            dissemination if a tumor channel exists.
                            (healthy control without tumor -> angiogenesis only;
                             no vessel channel -> dissemination only)
    - mode "angiogenesis":  needs a vessel channel.
    - mode "dissemination": needs a tumor channel.
"""

from __future__ import annotations

import dataclasses

from src.application.dtos import (
    MODE_ANGIOGENESIS,
    MODE_BOTH,
    MODE_DISSEMINATION,
    AnalyzeSpecimenRequest,
    AnalyzeSpecimenResponse,
)
from src.application.interfaces.summary_exporter import SpecimenSummaryExporterInterface
from src.modules.angiogenesis.application.dtos import AnalyzeAngiogenesisRequest
from src.modules.angiogenesis.application.use_cases.analyze_angiogenesis import (
    AnalyzeAngiogenesisUseCase,
)
from src.modules.dissemination.application.dtos import AnalyzeDisseminationRequest
from src.modules.dissemination.application.use_cases.analyze_dissemination import (
    AnalyzeDisseminationUseCase,
)
from src.shared.domain.models import PreparedSpecimen
from src.shared.interfaces.anatomy_segmenter import AnatomySegmenterInterface
from src.shared.interfaces.image_loader import ImageLoaderInterface


class AnalyzeSpecimenUseCase:
    """Load once, segment once, then run angiogenesis and/or dissemination."""

    def __init__(
        self,
        image_loader: ImageLoaderInterface,
        anatomy_segmenter: AnatomySegmenterInterface,
        angiogenesis_use_case: AnalyzeAngiogenesisUseCase,
        dissemination_use_case: AnalyzeDisseminationUseCase,
        summary_exporter: SpecimenSummaryExporterInterface | None = None,
    ) -> None:
        self._image_loader = image_loader
        self._anatomy_segmenter = anatomy_segmenter
        self._angiogenesis = angiogenesis_use_case
        self._dissemination = dissemination_use_case
        self._summary_exporter = summary_exporter

    @staticmethod
    def _plan(mode: str, has_vessels: bool, has_tumor: bool) -> tuple[bool, bool, list[str]]:
        notes: list[str] = []
        if mode == MODE_ANGIOGENESIS:
            if not has_vessels:
                raise ValueError("Mode 'angiogenesis' needs a vessel channel.")
            return True, False, notes
        if mode == MODE_DISSEMINATION:
            if not has_tumor:
                raise ValueError("Mode 'dissemination' needs a tumor channel.")
            return False, True, notes
        # MODE_BOTH: run what the channels allow.
        if not has_tumor:
            notes.append("No tumor channel (healthy control): dissemination skipped.")
        if not has_vessels:
            notes.append("No vessel channel: angiogenesis skipped.")
        return has_vessels, has_tumor, notes

    def execute(self, request: AnalyzeSpecimenRequest) -> AnalyzeSpecimenResponse:
        fish_image = self._image_loader.load(request.image_source, pixel_size_um=request.pixel_size_um)
        anatomy = self._anatomy_segmenter.segment(fish_image.brightfield)
        specimen = PreparedSpecimen(fish_image=fish_image, anatomy=anatomy)

        run_angio, run_dissem, notes = self._plan(
            request.mode, fish_image.has_vasculature, fish_image.has_tumor
        )

        angio = None
        if run_angio:
            cfg = request.angiogenesis_config
            if request.pixel_size_um is not None:
                cfg = dataclasses.replace(cfg, pixel_size_um=request.pixel_size_um)
            angio = self._angiogenesis.execute_prepared(
                AnalyzeAngiogenesisRequest(
                    fish_id=request.fish_id, image_source=request.image_source,
                    config=cfg, output_dir=request.output_dir,
                ),
                specimen,
            )

        dissem = None
        if run_dissem:
            cfg_d = request.dissemination_config
            if request.pixel_size_um is not None:
                cfg_d = dataclasses.replace(cfg_d, pixel_size_um=request.pixel_size_um)
            dissem = self._dissemination.execute_prepared(
                AnalyzeDisseminationRequest(
                    fish_id=request.fish_id, image_source=request.image_source,
                    config=cfg_d, output_dir=request.output_dir,
                ),
                specimen,
            )

        modules = tuple(name for name, ran in (("angiogenesis", angio), ("dissemination", dissem)) if ran)
        response = AnalyzeSpecimenResponse(
            fish_id=request.fish_id,
            image_shape=fish_image.shape,
            has_vasculature=fish_image.has_vasculature,
            has_tumor=fish_image.has_tumor,
            modules_run=modules,
            angiogenesis=angio,
            dissemination=dissem,
            notes=tuple(notes),
        )
        if self._summary_exporter is not None:
            path = self._summary_exporter.export(response, request.output_dir)
            response = dataclasses.replace(response, summary_csv_path=path)
        return response
