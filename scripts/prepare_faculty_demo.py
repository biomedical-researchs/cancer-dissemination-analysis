"""Faculty-meeting demonstration: one REAL S-BIAD954 validation brightfield image + Model 1 V2,
then the dissemination pipeline on that image with a clearly labelled SYNTHETIC red channel.

    python scripts/prepare_faculty_demo.py --dataset-tar ~/Downloads/dataset.tar

Nothing is trained or tuned. The image comes from the validation split that was used for model
selection, so its Dice is illustrative, not a held-out test result. No real fluorescence of the
same fish is available, so the red channel is drawn and every output says so.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tarfile

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import main  # noqa: E402
from src.modules.body_yolk_segmentation.infrastructure.anatomical_mask_writer import AnatomicalMaskWriter  # noqa: E402

DATASET_TAR_SHA256 = "b83f47395dac8614aa11d24609cd21296c450e351f262907be61a9dd2bde3aff"   # recorded in best.pt
VAL_CSV_SHA256 = "764a1219f04b6a84f620bb84397cf2ab8891745f40b75d1deae5e1c8f3a87477"       # v1.1 val split, in best.pt
DATASET_VERSION = "model1_lateral_v1"
DEMO_LABEL = ("REAL brightfield (S-BIAD954 validation image) + SYNTHETIC red fluorescence - "
              "software demonstration only, not a biological result")
WHOLE, YOLK, TEXT = "#e76624", "#00a888", "#191919"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def pick_stem(rows):
    """Deterministic, independent of any prediction: middle of the sorted, manually annotated,
    warning-free validation stems."""
    ok = sorted(r["stem"] for r in rows if r["split"] == "val" and r["label_source"] == "manual" and not r["warnings"])
    return ok[len(ok) // 2]


def extract(tar_path: str, row: dict, out_dir: str):
    with tarfile.open(tar_path) as t:
        data = {k: t.extractfile(f"{DATASET_VERSION}/{row[k]}").read() for k in ("image", "mask")}
    for k, col in (("image", "image_sha256"), ("mask", "mask_sha256")):
        if hashlib.sha256(data[k]).hexdigest() != row[col]:
            raise SystemExit(f"{k} of {row['stem']} does not match its recorded sha256")
    img = np.array(Image.open(io.BytesIO(data["image"])))
    ref = np.array(Image.open(io.BytesIO(data["mask"])))
    path = os.path.join(out_dir, f"REAL_{row['stem']}_brightfield.png")
    with open(path, "wb") as fh:
        fh.write(data["image"])                                     # byte-identical copy of the archive file
    return path, img, ref


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def anatomy_figure(img, seg, ref, scores, path, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    gray = img if img.ndim == 2 else np.asarray(Image.fromarray(img).convert("L"))
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.4), layout="constrained")
    fig.suptitle(f"Model 1 V2 anatomical segmentation - REAL S-BIAD954 validation image {stem}\n"
                 "validation split (used for model selection): illustrative, not a held-out test result",
                 color=TEXT, fontsize=11)
    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original brightfield (190 x 1024 px, unchanged)", loc="left", fontsize=10, color=TEXT)
    rgb = np.repeat(gray[..., None].astype(float), 3, 2)
    for mask, col, alpha in ((seg.body_excluding_yolk_mask, (231, 102, 36), 0.35), (seg.yolk_mask, (0, 168, 136), 0.5)):
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(col)
    axes[1].imshow(rgb.astype(np.uint8))
    axes[1].set_title("Model 1 prediction: body excluding yolk (orange) and yolk sac (aqua), no post-processing",
                      loc="left", fontsize=10, color=TEXT)
    axes[2].imshow(gray, cmap="gray", vmin=0, vmax=255)
    for m, col, ls in ((seg.whole_body_mask, WHOLE, "-"), (seg.yolk_mask, YOLK, "-"),
                       (ref > 0, WHOLE, "--"), (ref == 2, YOLK, "--")):
        axes[2].contour(m.astype(float), levels=[0.5], colors=[col], linewidths=0.9, linestyles=ls)
    axes[2].set_title(f"Prediction (solid) vs manual annotation (dashed) | Dice: whole body {scores['whole_body']:.3f}, "
                      f"body {scores['body']:.3f}, yolk {scores['yolk']:.3f}", loc="left", fontsize=10, color=TEXT)
    axes[2].legend(handles=[Line2D([], [], color=WHOLE, label="whole body"), Line2D([], [], color=YOLK, label="yolk sac"),
                            Line2D([], [], color=TEXT, ls="-", label="prediction"),
                            Line2D([], [], color=TEXT, ls="--", label="manual annotation")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=4, frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def synthetic_red(ref: np.ndarray, seed: int = 20261216):
    """Red channel drawn on the MANUAL annotation (not on the prediction): a mass in the yolk sac,
    3-px-radius spots in the trunk at set distances from the yolk sac, one spot outside the larva."""
    rng = np.random.default_rng(seed)
    h, w = ref.shape
    whole, yolk = ref > 0, ref == 2
    body = whole & ~yolk
    yy, xx = np.mgrid[:h, :w]
    red = np.full((h, w), 12.0)
    red[whole] += 6.0
    planted = {"yolk_mass": None, "trunk_spots": [], "outside_spot": None}
    depth = ndimage.distance_transform_edt(yolk)
    cy, cx = np.unravel_index(np.argmax(depth), depth.shape)
    r = int(max(3, min(14, depth.max() - 3)))
    disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    red[disk] += 150
    planted["yolk_mass"] = {"center_yx": [int(cy), int(cx)], "radius_px": r, "area_px": int(disk.sum())}
    to_yolk = ndimage.distance_transform_edt(~yolk)
    inside = ndimage.distance_transform_edt(body)
    for target in (20, 60, 120, 250, 450):
        cand = body & (np.abs(to_yolk - target) < 2) & (inside >= 5)
        if not cand.any():
            continue
        score = np.where(cand, inside, -1)
        sy, sx = np.unravel_index(np.argmax(score), score.shape)
        spot = (yy - sy) ** 2 + (xx - sx) ** 2 <= 9
        red[spot] += 110
        planted["trunk_spots"].append({"target_distance_to_yolk_px": target, "center_yx": [int(sy), int(sx)],
                                       "radius_px": 3, "area_px": int(spot.sum())})
    out = ndimage.distance_transform_edt(~whole)
    oy, ox = np.unravel_index(np.argmax(out), out.shape)
    spot = (yy - oy) ** 2 + (xx - ox) ** 2 <= 9
    red[spot] += 110
    planted["outside_spot"] = {"center_yx": [int(oy), int(ox)], "area_px": int(spot.sum())}
    return np.clip(red + rng.normal(0, 2.0, red.shape), 0, 255).astype(np.uint8), planted


def main_cli() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-tar", required=True, help="dataset.tar downloaded from Drive (prepared/model1_lateral_v1)")
    ap.add_argument("--val-csv", default=os.path.join(ROOT, "demo_output/faculty_meeting/inputs/val_v1.1-uncertain-pairs.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "demo_output/faculty_meeting"))
    ap.add_argument("--stem", help="override the deterministic choice (must be a validation stem)")
    a = ap.parse_args()

    if sha256_file(a.val_csv) != VAL_CSV_SHA256:
        raise SystemExit("val.csv is not the v1.1 validation split recorded in the checkpoint")
    print("verifying dataset.tar sha256 ...")
    if sha256_file(os.path.expanduser(a.dataset_tar)) != DATASET_TAR_SHA256:
        raise SystemExit("dataset.tar does not match the archive the model was trained on")
    rows = list(csv.DictReader(open(a.val_csv, encoding="utf-8")))
    stem = a.stem or pick_stem(rows)
    row = next((r for r in rows if r["stem"] == stem), None)
    if row is None or row["split"] != "val":
        raise SystemExit(f"{stem} is not in the validation split")

    inputs = os.path.join(a.out, "inputs")
    anat_dir, diss_dir = os.path.join(a.out, "1_anatomy"), os.path.join(a.out, "2_dissemination_SYNTHETIC_fluorescence")
    os.makedirs(inputs, exist_ok=True)
    bf_path, img, ref = extract(os.path.expanduser(a.dataset_tar), row, inputs)
    print(f"validation image {stem}: {img.shape} {img.dtype}")

    provider = main.build_anatomy_provider(str(config.MODEL1_DIR), "cpu")
    seg = provider.segment_file(bf_path)
    AnatomicalMaskWriter().write(seg, anat_dir, stem=f"REAL_{stem}")
    scores = {"whole_body": dice(seg.whole_body_mask, ref > 0), "body": dice(seg.body_excluding_yolk_mask, ref == 1),
              "yolk": dice(seg.yolk_mask, ref == 2)}
    Image.fromarray((ref > 0).astype(np.uint8) * 255).save(os.path.join(anat_dir, f"REAL_{stem}_annotation_whole_body.png"))
    Image.fromarray((ref == 2).astype(np.uint8) * 255).save(os.path.join(anat_dir, f"REAL_{stem}_annotation_yolk.png"))
    anatomy_figure(img, seg, ref, scores, os.path.join(anat_dir, f"REAL_{stem}_anatomy_figure.png"), stem)
    json.dump({"stem": stem, "split": "val (v1.1-uncertain-pairs; used for model selection)", "selection_rule":
               "middle of sorted manually annotated, warning-free validation stems (independent of predictions)",
               "dice_vs_manual_annotation": scores, "qc_warnings": [w.code for w in seg.warnings],
               "image_sha256": row["image_sha256"], "checkpoint_sha256": seg.provenance.checkpoint_sha256},
              open(os.path.join(anat_dir, f"REAL_{stem}_anatomy_summary.json"), "w"), indent=2)
    print("anatomy Dice vs manual annotation:", {k: round(v, 4) for k, v in scores.items()})

    red, planted = synthetic_red(ref)
    red_path = os.path.join(inputs, f"SYNTHETIC_red_for_{stem}.png")
    Image.fromarray(red).save(red_path)
    json.dump({"label": "SYNTHETIC red fluorescence drawn on the manual annotation of a real brightfield image; "
               "not biological data", "brightfield": os.path.basename(bf_path), **planted},
              open(os.path.join(inputs, f"SYNTHETIC_red_for_{stem}_planted.json"), "w"), indent=2)
    rc = main.main(["--image", bf_path, "--fluorescence", red_path, "--output-dir", diss_dir, "--label", DEMO_LABEL,
                    "--device", "cpu"])
    print(f"\ndemo folder: {a.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main_cli())
