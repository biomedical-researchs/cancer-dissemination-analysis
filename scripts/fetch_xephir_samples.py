"""Download four real zebrafish samples from XePhIR and save 3-channel TIFF stacks.

Why this script exists:
    XePhIR publishes brightfield and fluorescence images as separate JPEG files.
    Our angiogenesis pipeline expects a clean 3-channel TIFF stack where every
    fish follows the exact same channel order:
        - Channel 0: Brightfield (body and yolk shape)
        - Channel 1: Vasculature (blood vessels)
        - Channel 2: Tumor (injected cancer cells)

    For the B6BmSc2 sample, vessels are red (mCherry) and cancer cells are green
    (eGFP). This script maps red to Channel 1 and green to Channel 2 so all four
    saved stacks share the exact [Brightfield, Vasculature, Tumor] layout.
"""

from __future__ import annotations

import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image


@dataclass(frozen=True)
class XephirSampleSpec:
    """Download URLs and RGB channel mapping for one XePhIR fish sample."""

    output_name: str
    brightfield_url: str
    fluorescence_url: str
    vessel_rgb_index: int
    tumor_rgb_index: int
    description: str


XEPHIR_SAMPLES: tuple[XephirSampleSpec, ...] = (
    XephirSampleSpec(
        output_name="xephir_mdamb231_1dpi.tif",
        brightfield_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231TGL-1dpi-10x-stitch-scale-BF.jpg"
        ),
        fluorescence_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231TGL-1dpi-10x-stitch-scale-RG-1.jpg"
        ),
        vessel_rgb_index=1,  # Green = Tg(fli1:EGFP) blood vessels
        tumor_rgb_index=0,  # Red   = dsRED MDA-MB-231 tumor cells
        description="MDA-MB231-B1 at 1 dpi (green vessels, red tumor)",
    ),
    XephirSampleSpec(
        output_name="xephir_mdamb231_2dpi.tif",
        brightfield_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231TGL-2dpi-Bf-scale.jpg"
        ),
        fluorescence_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231TGL-2dpi-GR-scale.jpg"
        ),
        vessel_rgb_index=1,  # Green = Tg(fli1:EGFP) blood vessels
        tumor_rgb_index=0,  # Red   = dsRED MDA-MB-231 tumor cells
        description="MDA-MB231-B1 at 2 dpi (green vessels, red tumor)",
    ),
    XephirSampleSpec(
        output_name="xephir_mdamb231_4dpi.tif",
        brightfield_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231-TGL-4dpi-BF.jpg"
        ),
        fluorescence_url=(
            "https://xephir.org/wp-content/uploads/2019/03/"
            "171020-MDAmb231-TGL-4dpi-RG.jpg"
        ),
        vessel_rgb_index=1,  # Green = Tg(fli1:EGFP) blood vessels
        tumor_rgb_index=0,  # Red   = dsRED MDA-MB-231 tumor cells
        description="MDA-MB231-B1 at 4 dpi (green vessels, red tumor)",
    ),
    XephirSampleSpec(
        output_name="xephir_b6bmsc2_4dpi.tif",
        brightfield_url=(
            "https://xephir.org/wp-content/uploads/2021/05/b6bmsc2-4dpi-BF.jpg"
        ),
        fluorescence_url=(
            "https://xephir.org/wp-content/uploads/2021/05/b6bmsc2-4dpi-Green.jpg"
        ),
        vessel_rgb_index=0,  # Red   = Tg(kdrl:mCherry) blood vessels
        tumor_rgb_index=1,  # Green = eGFP B6BmSc2 tumor cells
        description="B6BmSc2 at 4 dpi (color-swapped: red vessels, green tumor)",
    ),
)


def _download_image(url: str) -> Image.Image:
    """Fetch an image from a URL into memory using a standard browser header."""
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (XePhIR Local Reproducibility Fetcher)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw_bytes = response.read()
    image = Image.open(io.BytesIO(raw_bytes))
    image.load()
    return image


def build_three_channel_stack(spec: XephirSampleSpec) -> np.ndarray:
    """Download one XePhIR fish pair and return a (3, H, W) uint8 array."""
    bf_pil = _download_image(spec.brightfield_url).convert("L")
    fluor_pil = _download_image(spec.fluorescence_url).convert("RGB")

    # Ensure both images have the exact same width and height before stacking.
    if fluor_pil.size != bf_pil.size:
        fluor_pil = fluor_pil.resize(bf_pil.size, resample=Image.Resampling.BILINEAR)

    bf_gray = np.asarray(bf_pil, dtype=np.uint8)
    fluor_rgb = np.asarray(fluor_pil, dtype=np.uint8)

    vasculature = fluor_rgb[:, :, spec.vessel_rgb_index]
    tumor = fluor_rgb[:, :, spec.tumor_rgb_index]

    stack = np.stack([bf_gray, vasculature, tumor], axis=0).astype(np.uint8)
    return stack


def fetch_all_xephir_samples(output_dir: Path | None = None) -> list[Path]:
    """Download, build, save, and verify all four XePhIR test stacks locally."""
    repo_root = Path(__file__).resolve().parents[1]
    target_dir = output_dir if output_dir is not None else repo_root / "shared" / "data" / "xephir"
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for spec in XEPHIR_SAMPLES:
        print(f"Downloading {spec.output_name} ({spec.description})...")
        stack = build_three_channel_stack(spec)
        out_path = target_dir / spec.output_name

        # Save as an ImageJ-compatible CYX multi-channel uint8 TIFF stack.
        tifffile.imwrite(
            str(out_path),
            stack,
            imagej=True,
            metadata={"axes": "CYX"},
        )

        # Read the saved file back from disk to verify its shape and data type.
        reloaded = tifffile.imread(str(out_path))
        if reloaded.ndim != 3 or reloaded.shape[0] != 3:
            raise RuntimeError(
                f"Expected saved stack shape (3, H, W), got {reloaded.shape} for {out_path}"
            )
        if reloaded.dtype != np.uint8:
            raise RuntimeError(
                f"Expected uint8 stack, got {reloaded.dtype} for {out_path}"
            )

        print(
            f"  Verified {out_path.name}: shape={reloaded.shape}, dtype={reloaded.dtype}, "
            f"channel_max={[int(reloaded[c].max()) for c in range(3)]}"
        )
        saved_paths.append(out_path)

    return saved_paths


if __name__ == "__main__":
    paths = fetch_all_xephir_samples()
    print(f"\nSuccessfully prepared {len(paths)} XePhIR stacks in {paths[0].parent}")
