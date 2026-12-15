# Dissemination analysis (MVP)

Brightfield + aligned red-fluorescence image pair → Model 1 V2 anatomy → fluorescence detection → dissemination measurements, figures and tables.

## Run

```bash
source .venv/bin/activate          # pip install -r requirements.txt -r requirements-model1.txt

# real data: one fluorescence image per brightfield image, same order, same size (190 x 1024)
python main.py --image BF_01.png BF_02.png --fluorescence RED_01.png RED_02.png \
               --output-dir results/dissemination --label "experiment X"

# labelled synthetic demonstration (drawn images, not biological data)
python main.py --synthetic-demo results/synthetic_demo
```

Detection options are listed by `python main.py --help`: `--background`, `--threshold`, `--threshold-k`, `--min-object-px`, `--opening-radius`, `--channel`, `--pixel-size-um` and others.

## Method

1. **Anatomy.** Model 1 V2 runs through the existing verified provider and produces whole body, yolk sac and body excluding yolk. Only 8-bit 190 × 1024 brightfield images are accepted.
2. **Alignment.** The fluorescence image must have exactly the brightfield size. It is never resized or shifted. Pixel-for-pixel registration is assumed, and the program cannot verify it.
3. **Detection.** Three steps, each configurable:
   - background subtraction. The default subtracts the median intensity outside the larva; tophat, gaussian and none are also available.
   - thresholding. The default is the median + 5 × MAD of the larva's pixels; otsu and fixed are also available.
   - morphological filtering: an optional square opening, then removal of 8-connected objects smaller than 5 px.
4. **Measurement.** Only fluorescence inside the whole-body mask is counted:
   - fluorescence inside the yolk sac is "yolk";
   - fluorescence in the rest of the body is "disseminated";
   - dissemination % = 100 × disseminated / total;
   - distances are Euclidean, from each disseminated pixel to the nearest yolk-sac pixel (mean, median, max);
   - clusters are 8-connected fluorescent regions.

## Outputs (per image `<stem>`)

| File | Content |
|---|---|
| `_summary.png` | figure: anatomy + classified fluorescence, background-subtracted red channel with the detection, heatmap, numbers |
| `_overlay.png` / `_heatmap.png` | the same overlays at the input resolution |
| `_fluorescence_mask.png` / `_disseminated_mask.png` | binary masks (0/255) |
| `_dissemination.json` | measurements, warnings, settings, model provenance, interpretation notes |
| `dissemination_results.csv` | one row per image |

## Interpretation limits

- Areas and distances are in **pixels**. Micrometres are reported only when `--pixel-size-um` is given from a verified calibration.
- **Clusters are not cells.** A connected fluorescent region can be part of a cell, one cell or many cells.
- **Detection parameters are not validated.** The defaults have not been compared with manual annotation or with real xenograft fluorescence data, so results are not biologically validated.
- **Model 1's validation domain.** It was validated on 190 × 1024 lateral VAST brightfield images. On other images, including drawn synthetic ones, its masks can be wrong; check the QC warnings.
