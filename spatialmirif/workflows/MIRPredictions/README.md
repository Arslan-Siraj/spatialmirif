# MIR prediction workflows

MIR-only deployment and analysis of new tissue sections, independent of IF images,
IF annotations, training patches, and evaluation reports. Training is outside
this workflow family. Existing IF-based workflows remain available separately.

| Workflow | Purpose | Status |
| --- | --- | --- |
| W1 | MIR tissue preparation | Implemented |
| W2 | Whole-tissue pretrained model inference and reusable probability reconstruction | Implemented |
| W3 | Whole-section and tile-level predicted plaque spectral analysis | Implemented |
| W4 | LMD extraction mask preparation | Planned |

## W1 — MIR tissue preparation

Input: one scalar MIR 1650 cm⁻¹ image in NRRD format, with native 2D or singleton-z
geometry, physical spacing in millimetres. No hyperspectral Zarr, INFO file, IF
image, model or GPU is needed. The output is a spatial eligibility mask, not a
guarantee that every retained spectrum is measured or valid. W2 must perform
spectral validity checks.

Processing order:

1. Otsu (or configurable normalized intensity threshold) on the MIR image,
   physical Gaussian smoothing, component-area removal, closing and hole filling.
2. Optional manual additions.
3. Physical border exclusion (default 30 µm; adjustable), including image edges.
4. OpenCV manual exclusion on the remaining tissue. Dark red is locked exterior;
   bright red is manual exclusion, green is the eligible boundary. Undo/reset
   cannot modify the fixed border. Shapes crossing it are clipped.
5. Reject nonfinite image pixels and save the final mask with the original geometry.

Copy the [configuration template](../configs/config_MIR_tissue_preparation.jsonc)
and supply actual paths. Relative paths resolve relative to the config file.
Use a fresh output directory; the workflow refuses to overwrite an existing
directory. Cancelling annotation does not publish an output.

From the repository root, with the package installed:

    python -m spatialmirif.workflows.MIRPredictions.MIRTissuePreparation --config-json spatialmirif/workflows/configs/config_MIR_tissue_preparation.jsonc --check-inputs

    python -m spatialmirif.workflows.MIRPredictions.MIRTissuePreparation --config-json spatialmirif/workflows/configs/config_MIR_tissue_preparation.jsonc

Python API:

    from spatialmirif.workflows.MIRPredictions.MIRTissuePreparation import MIRTissuePreparation
    result = MIRTissuePreparation.RunFromConfig("config_MIR_tissue_preparation.jsonc")

### Manual editing

Install the optional GUI dependency with `pip install -e ".[segmentation]"`
from the repository root. OpenCV needs a local desktop display, not a
headless Jupyter server. F freehand, B box, P polygon, H pan, wheel/+/- zoom,
middle-drag pan, 0 fit, right-click/Enter close polygon, U undo, R reset,
S save, Q/Esc cancel. S with no drawing continues without manual exclusions.

Use `manual_mode: "load"` with explicit binary, native-grid NRRDs for the
enabled additions/exclusions in noninteractive runs; use `"none"` to skip
manual editing completely. Optional pre-existing masks can also seed the
OpenCV editor.

### Outputs

| File | Meaning |
| --- | --- |
| MIR_final_eligible_tissue.nrrd | Binary 0/1 mask on input physical grid |
| MIR_final_eligible_tissue.png | Native-resolution binary 0/255 preview |
| MIR_tissue_QC.png | Six-panel image-processing QC |
| tissue_preparation.json | Source/mask hashes, geometry, settings, annotation shapes, counts and area |

The optional intermediate-mask flag also saves automatic tissue, additions,
manual exclusions, and excluded border NRRDs. By default only the four files
above are produced. W2 should consume the final NRRD and JSON along with the
original raw acquisition and pretrained model. No further border exclusion
should be applied by W2 or W3.

## W2 — MIR whole-tissue prediction

W2 consumes the W1 binary NRRD and JSON, raw MIR Zarr/INFO and 1650 NRRD,
trusted pretrained Python model definition, model wavenumber array and model
checkpoint files. No IF, training patches, labels or evaluation reports are
required. It also consumes the **original training W5 preprocessing_parameters.json**:
the recipe is part of the model input contract. Do not select settings based on
the sample being predicted. The checkpoint mean/std is applied after spectral
processing, separately for each model.

The current implementation supports AsLS or None, followed by SavitzkyGolay or
None, with float32 intermediate representation. Unknown recipes are rejected.
For the existing Capsule run the original W5 parameters are AsLS lam=100000,
p=0.01, niter=20; SG window=7, polyorder=2, mode=interp. W2 reads these from
the metadata rather than hard-coding them. A metadata hash is recorded; if
the checkpoint has a preprocessing_metadata_sha256 field, it must match.
Legacy checkpoints may not bind a metadata hash, so the operator must supply
the verified original training recipe. For new model exports, record this hash
and package the recipe, wavenumbers, architecture and checkpoint together.
Only trusted Python model code and checkpoint files may be loaded.

Copy [config_MIR_whole_tissue_prediction.jsonc](../configs/config_MIR_whole_tissue_prediction.jsonc).
Install PyTorch for the actual CPU/CUDA environment and joblib/tqdm (for example
`python -m pip install joblib tqdm`). W1 does not require PyTorch.
Set trusted_model_files=true only for verified files you control.

    python -m spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction --config-json config.jsonc --check-inputs
    python -m spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction --config-json config.jsonc

Python API:

    from spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction import MIRWholeTissuePrediction
    result = MIRWholeTissuePrediction.RunFromConfig("config.jsonc")

Use the same SpatialMIRIF lazy GetCube API, only occupied Dask chunks,
parallel independent CPU preprocessing, and GPU patch inference as the tested
30g notebook. Missing measured patch context is standardized zero; excluded
pixels never become eligible predicted output. Mean/Hann/Max use the same
saved unthresholded per-fold patch probabilities. No old cache is reused.

The fresh archive stores model/recipe provenance, patch scores and coordinates,
native reference, valid context and eligible mask, wavenumber array, optional
full-grid preprocessed cache, full measured-field ratio and ROI ratio maps.
Only a finalized archive with matching manifest is reconstructed. The ratio
uses the previous raw-offset formula (mean(1626,1630,1634) - offset) /
(A1466 - offset), not the simple absorbance ratio. The full-field display is
not an expansion of the prediction domain; all outlines remain in W1 eligible
measured tissue. Contrast is fixed across all three strategies.

### Reconstruction outputs

Each settings-named reconstruction directory contains the separate standalone
MIR ratio PDF/PNG, individual Mean, Hann and Max ratio PDFs/PNGs with cyan
filtered plaque outlines and retained area/count, a combined probability/ratio
comparison PDF/PNG, native-grid ratio/probability/threshold/filtered NRRDs,
summary CSV and settings/status JSON. Equivalent-radius filtering defaults
to 5 µm at P >= 0.80; change these in the reconstruction configuration.

### Reconstruct an existing archive (no model, GPU or preprocessing)

    python -m spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction --config-json config.jsonc --reconstruct-archive /path/to/complete_archive

    result = MIRWholeTissuePrediction.ReconstructFromConfig("/path/to/complete_archive", "config.jsonc")

Older 30g archives contain only the eligible-domain ratio. W2 can recover a
full measured-field display by lazily reading only four source bands and
checking equality with the archived ROI ratio. If the original raw paths are
unavailable, it displays the existing ROI ratio with a clear fallback message.
New archives include the measured-field ratio for the full-section figures. To avoid
changing existing results, each reconstruction creates a new directory.

## W3 — MIR plaque tile analysis

W3 accepts individual files from W1 and completed W2, not a model or training
directory. Use the unthresholded `hann_probability.nrrd`, `mean_probability.nrrd`,
or `max_probability.nrrd` and the matching reconstruction settings/status and
`MIR_ratio_display.nrrd` from the same reconstruction. The W1 final mask and
metadata, W2 manifest/status, native reference, eligible and context masks,
wavenumbers and AsLS+SG cache are explicit inputs. The cache is memory-mapped;
keep it during W2. W3 needs no IF, raw Zarr, patch probabilities, GPU or model.
It verifies the W1/W2 status, manifest chain, native grid, masks and available
archive checksums. W2 does not currently checksum the reconstructed NRRD images
in its reconstruction settings: supply the matching files from that run.
W3 records their checksums in its own settings.

Copy [the W3 configuration template](../configs/config_MIR_plaque_tile_analysis.jsonc)
and supply the individual paths. Relative paths resolve from the config file.

    python -m spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis --config-json config_W3.jsonc --check-inputs

    python -m spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis --config-json config_W3.jsonc

Python API:

    from spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis import MIRPlaqueTileAnalysis
    result = MIRPlaqueTileAnalysis.RunFromConfig("config_W3.jsonc")
    print(result["output_dir"])

### Analysis settings

- Default method Hann, threshold 0.80, equivalent radius cutoff 5 µm.
  Threshold the saved probability map **before** 8-connected whole-section
  component labeling and radius filtering. Objects crossing tiles retain their
  original global ID and radius. This permits changing the threshold without W2.
- Default report tiles: 160 × 160 MIR pixels, at least 5% eligible tissue.
  `tile_selection` is `random`, `all` or `ids` (see `tiles_to_run`).
  Random sampling selects one qualifying tile per horizontal left/center/right
  region, preferring tiles with predictions when available. It does not invent
  a tile in an empty region. Random seed 42 provides reproducible selection.
- Ratio image and contrast are inherited from the exact W2 reconstruction.
  Identical full-section RGB crops are used in each report, with no tile-wise
  contrast adjustment. The ratio may show the full measured field, but
  predictions and spectra are confined to the eligible mask.
- Normalized negative second derivative: negative mean SG second derivative at
  the nearest measured bands to 1626, 1630 and 1634 cm⁻¹, divided by the positive
  integrated AsLS+SG absorbance from 1600 to 1700 cm⁻¹. SG derivative window 11,
  polynomial order 3. No new baseline correction. Nonpositive/invalid
  denominator gives NaN; pixels outside eligible tissue also remain NaN.
  The symmetric global display scale is then reused for every tile.
- Low-score reference disks use the model score, distance and spacing constraints.
  They are illustrative reference spectra, not experimentally verified negatives.

### Optimized processing and lean outputs

The spectral cache is memory-mapped. Only eligible pixels are gathered for the
whole-section derivative, in bounded row blocks. For the requested interior
bands, evaluate the exact Savitzky–Golay derivative coefficients only at those
channels instead of filtering all spectral channels per pixel. For optional
edge bands, fall back to SciPy's interpolation-mode filter to preserve edge
behavior. Full-spectrum derivatives are still calculated for selected tile
spectra. The Amide I integration, full-object radii, masks, and tile selection
remain unchanged. A synthetic 100,000-spectrum derivative-kernel benchmark
tested this interior-band optimization, not end-to-end tissue runtime.

Default output controls:
    "save_pdf": true,
    "save_png": false,
    "save_auxiliary_files": false,
    "save_tile_spectra": true

PDF-only reports avoid duplicated rendering and image files. Keep the two
retained/small binary NRRDs and the normalized negative derivative NRRD.
The raw threshold mask can be recovered as their union. The original MIR
ratio NRRD already exists in W2, so W3 does not duplicate it by default.
Native RGB display PNGs, duplicate tile-coordinate and tile-summary CSVs,
and per-tile background-center CSVs are auxiliary; enable
`save_auxiliary_files` to restore them. Background coordinates are always
retained in a consolidated CSV with tile IDs. The main tile metrics include
native bounds, region, selection and background counts. Per-tile spectral
NPZ arrays are useful for later analysis; turn off `save_tile_spectra` only if
plots alone are sufficient. Original input files, including the W2 spectral
cache, are never removed or modified.

### Outputs

W3 creates a new settings-named and timestamped output folder. Whole-section
ratio and normalized derivative images carry cyan outlines for retained and
small predictions. It saves retained/small binary NRRDs, the normalized derivative NRRD, global
object CSV, tile overview and metrics, and a per-tile folder:

1. Figure 1: retained vs small predicted objects, ratio and derivative maps,
   group and individual spectra.
2. Figure 2: individual retained object IDs, maps and full MIR/Amide I spectra.
3. Figure 3: corresponding individual small objects (omitted if no such object).
   Figure 2 is likewise omitted if the retained category is empty.

PDF is saved by default; PNG and per-tile spectral NPZ are configurable. Metrics CSVs are saved.
A settings JSON records provenance, and run_status.json is success only after
all reports have completed. W3 results are descriptive predictions, not
biological plaque validation; do not sum tile object counts as unique plaques.

To change Hann alpha or reconstruction method not already saved, return to W2
reconstruction only. LMD extraction will be W4.
