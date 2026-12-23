# MIR prediction workflows

A reproducible, MIR-only workflow for applying pretrained segmentation models to tissue sections, inspecting predicted plaque spectra, and generating candidate regions for laser microdissection (LMD).

No immunofluorescence (IF) image, IF annotation, training dataset or evaluation report is required. Model training is performed separately. The [IF-guided dataset preparation workflows](../MIRIFDatasetPreparation/README.md) remain available for constructing training datasets.

## Workflow overview

| No. | Workflow | Purpose | Annotated configuration |
| --- | --- | --- | --- |
| 1 | [MIRTissuePreparation](#w1--mir-tissue-preparation) | Detect and curate eligible tissue on the native MIR grid | [JSONC](configs/config_MIR_tissue_preparation.jsonc) |
| 2 | [MIRWholeTissuePrediction](#w2--mir-whole-tissue-prediction) | Apply a pretrained model and reconstruct whole-section probabilities | [JSONC](configs/config_MIR_whole_tissue_prediction.jsonc) |
| 3 (optional) | [MIRPlaqueTileAnalysis](#w3--mir-plaque-tile-analysis-optional) | Inspect predicted objects and their spectral properties | [JSONC](configs/config_MIR_plaque_tile_analysis.jsonc) |
| 4 | [MIRLMDExtractionMask](#w4--mir-lmd-extraction-mask) | Generate native-grid candidate masks for LMD | [JSONC](configs/config_MIR_LMD_extraction_mask.jsonc) |

```mermaid
flowchart TD
    A["Native MIR reference image (1650 cm⁻¹, NRRD)"] --> W1["1. MIR tissue preparation"]
    W1 --> T["Final eligible tissue mask + metadata"]
    R["Original MIR Zarr + acquisition INFO"] --> W2["2. MIR whole-tissue prediction"]
    M["Pretrained model + checkpoints + training spectral metadata"] --> W2
    T --> W2
    W2 --> P["Reusable patch probabilities + coordinates + spectral cache"]
    P --> C["Whole-section reconstruction: Mean / Hann / Max"]
    C --> O["Probability maps + MIR ratio image + metadata"]
    T --> W4["4. MIR LMD extraction mask"]
    P -->|Spectral cache and valid-pixel masks| W4
    O -->|Hann probability map| W4
    T -.-> W3["3. MIR plaque tile analysis (optional)"]
    P -. Spectral cache and valid-pixel masks .-> W3
    O -. Selected probability map .-> W3
    W3 --> S["Whole-section and tile spectral reports"]
    W4 --> L["Filtered plaque mask + final LMD mask + QC figures"]
    classDef optional stroke-dasharray: 6 4
    class W3,S optional
```

**W3 is optional.** For LMD mask generation, the required sequence is **W1 → W2 → W4**. W3 and W4 independently consume the completed W1/W2 files; neither requires the other to run.

[Getting started](#getting-started) · [Run the workflows](#run-the-workflows) · [Reconstruction and reruns](#reconstruction-and-reruns) · [Interpretation and limitations](#interpretation-and-limitations)

## Getting started

Install SpatialMIRIF from the repository root:

```bash
python -m pip install -e .
```

- W1 manual OpenCV annotation requires a desktop display and the optional segmentation dependencies: `python -m pip install -e ".[segmentation]"`. Use loaded masks or automatic-only mode on a headless server.
- W2 inference requires PyTorch compatible with the selected CPU/CUDA environment and the preprocessing dependencies, including joblib and tqdm. Choose `device: "cpu"` if CUDA is unavailable. W2 reconstruction of a completed archive does not require PyTorch.
- W3 and W4 use the saved probability images and memory-mapped spectral cache; neither loads the neural network.

Copy the annotated JSONC templates to a private configuration directory and replace the example paths. Use the same `sample_name` throughout. All relative paths resolve from the configuration file's directory. Standard JSON is supported as well; metadata and status files written by the workflows are standard JSON.

Supply individual input files from the same section/run. No workflow automatically chooses the most recent reconstruction. Each execution creates new outputs rather than overwriting completed results. W1 requires a fresh `output_dir`; W2–W4 create settings-named and timestamped subdirectories.

## W1 — MIR tissue preparation

[Python implementation](MIRTissuePreparation.py) · [Annotated configuration](configs/config_MIR_tissue_preparation.jsonc)

### Description

Creates a spatial mask of tissue eligible for subsequent inference:

1. Normalize the MIR reference image, smooth in physical units, apply Otsu or a manual normalized threshold, remove small components, close gaps and fill small holes.
2. Apply optional manual tissue additions.
3. Exclude the tissue border (default 30 µm), including image edges.
4. Apply manual exclusions inside the remaining allowed tissue; the outside/border is locked against changes. Drawing may start outside the tissue and cross the boundary, but only eligible pixels are changed.
5. Reject nonfinite reference-image pixels and preserve native image geometry.

### Input and output files

| Input configuration key | Source and role |
| --- | --- |
| `mir_reference_nrrd` | Scalar native MIR image, typically 1650 cm⁻¹; 2D or singleton-z, spatial spacing in mm |
| `manual_additions_nrrd`, `manual_exclusions_nrrd` | Optional native-grid binary masks for loading or initializing the editor |
| `existing_tissue_mask_nrrd`, `existing_tissue_metadata_json` | Previous W1 final mask and its metadata; required only in `edit_existing` mode |
| `output_dir` | New destination directory |

| Output file | Downstream use |
| --- | --- |
| `MIR_final_eligible_tissue.nrrd` | Final binary tissue eligibility mask for W2–W4 |
| `tissue_preparation.json` | Geometry, parameters, counts, area and source/mask hashes |
| `MIR_final_eligible_tissue.png` | Binary mask preview |
| `MIR_tissue_QC.png` | Six-panel tissue preparation QC |
| Optional intermediate NRRDs | Automatic mask, additions, manual exclusions and excluded border |

The W1 mask is a spatial eligibility mask, not a spectral validity mask. W2 verifies measured and valid spectra. Do not apply W1 border exclusion again during post-prediction analysis.

### Manual editing

Set `manual_mode` to `opencv` to edit interactively; `load` to supply binary NRRDs for the enabled edits; or `none` for automatic-only processing. OpenCV controls: **F** freehand, **B** box, **P** polygon, **H** pan, wheel/+/- zoom, middle-drag pan, **0** fit, right-click/Enter close polygon, **U** undo, **R** reset, **S** save, **Q/Esc** cancel. Cancellation does not publish an output.

### Revise existing tissue preparation

W1 has two processing modes: `new` (default, unchanged) and `edit_existing`.
To edit an existing result, point to the original MIR NRRD, the previous
`MIR_final_eligible_tissue.nrrd`, its `tissue_preparation.json`, and a fresh output directory.
No intermediate files are required. The source and previous mask hashes, native
geometry, section and counts are checked before editing.

For exclusion-only revisions, set `manual_additions: false`; automatic detection
and border erosion are skipped, and only the previous eligible pixels can be
excluded. For additions, W1 recovers the original automatic tissue from the
saved detection parameters, verifies the original threshold/count, and permits
restoration inside the original automatic tissue after border erosion. The
previous eligible pixels are always preserved until explicitly excluded. The
border is never reapplied to the curated mask. Previously excluded regions outside
the original automatic tissue (e.g. original manually added tissue) cannot in
general be recovered safely without intermediate masks. Rerun in `new` mode for
a different automatic detection recipe or for additions beyond this domain.

The saved parameter values take precedence in revision mode. The OpenCV controls
remain the same: use the addition editor to restore selected pixels, then the
exclusion editor to remove selected pixels. In load mode, provide binary masks
of the intended changes, not complete replacement masks. Drawing may begin anywhere (including already excluded tissue); selection outlines
remain visible across the boundary, but changes outside the allowed domain are clipped. Revision QC shows the previous tissue, editing
domain, restored and removed pixels and the new final tissue. The same four
output filenames and W2 metadata contract are retained; revision metadata records
the parent hashes and pixel counts. A fresh directory preserves the previous result.
Existing W2 archives are not automatically modified; use a compatible W2 input
or regenerate W2 for the revised mask.

## W2 — MIR whole-tissue prediction

[Python implementation](MIRWholeTissuePrediction.py) · [Annotated configuration](configs/config_MIR_whole_tissue_prediction.jsonc)

### Description

Applies one or more trusted pretrained checkpoints to a new MIR section. Lazy reads cover only required measured patch context; independent spectra are preprocessed in parallel, standardized using the corresponding checkpoint statistics, and passed to the model. Unavailable context is represented by standardized zero; excluded or invalid tissue is never reported as a predicted pixel.

The model input contract is defined by the trained architecture, patch size, wavenumber axis, channel count, pixel spacing and the **original training spectral preprocessing recipe**. W2 supports AsLS or no baseline correction, followed by Savitzky–Golay or no smoothing (float32). Supply the verified training recipe, not a recipe selected on the new sample. A recipe hash is recorded and checked against the checkpoint when available. Legacy checkpoints without that field require operator verification. Load only model code/checkpoints you trust.

### Input files

| Configuration key | Source and role |
| --- | --- |
| `mir_zarr`, `mir_info`, `mir_reference_nrrd` | Original hyperspectral acquisition, acquisition metadata and native reference image |
| `tissue_mask_nrrd`, `tissue_metadata_json` | Completed W1 mask and metadata |
| `model_definition_py` | Trusted Python architecture |
| `model_wavenumbers_npy` | Exact model spectral axis (cm⁻¹) |
| `preprocessing_metadata_json` | Verified training preprocessing recipe in JSON format |
| `checkpoints` | Explicit list of trusted trained model files with normalization statistics |
| `output_root` | Destination for the prediction archive |

The example configuration is for a 16 × 16-pixel model with 213 spectral channels and an 8-pixel stride. Adapt these to the model, not vice versa. A 16-pixel patch at stride 8 has 8-pixel overlap. Keep `keep_preprocessed_cache: true` if W3 or W4 will be used.

### Reconstruction

For each eligible MIR pixel, all overlapping patch probabilities are combined. Mean and Hann aggregate folds with equal weight; Max supports both ensemble-before-maximum and maximum-before-ensemble.

| Method | Spatial aggregation |
| --- | --- |
| Mean | Uniform average of overlapping predictions |
| Hann | Weighted average with greater influence towards patch centers |
| Max | Maximum overlapping prediction, with configurable ensemble order |

Hann weights are

```text
w(i,j) = max(h(i) × h(j), hann_floor)^hann_alpha
P(x,y) = sum(w × patch_probability) / sum(w)
```

where `h` is the discrete one-dimensional Hann window. Alpha 0 gives uniform weights, 0.5 gives softer Hann weighting, 1 gives the floored standard Hann, and values above 1 strengthen center weighting. The default floor of 0.001 prevents zero edge contributions.

After reconstruction, the default probability threshold is 0.80 and the minimum equivalent plaque radius is 5 µm (area πr²); W2 uses 8-connected objects. These settings are examples, not universal biological detection thresholds.

The MIR background is a raw-offset ratio using the nearest measured bands to 1626, 1630, 1634 and 1466 cm⁻¹: `(mean(A1626,A1630,A1634) - offset) / (A1466 - offset)`, where the offset is the maximum finite numerator. The full measured-field display does not enlarge the prediction domain. The same contrast is used across methods.

### Important outputs

| Prediction archive | Contents |
| --- | --- |
| `patch_probabilities.npy`, `tile_coords_yx.npy` | Unthresholded per-fold patch probabilities and native tile positions |
| `native_reference.nrrd` | Native MIR physical grid |
| `eligible_tissue_mask_on_MIR.npy`, `context_valid.npy` | Final measured/valid prediction domain and valid spectral context |
| `wavenumbers_cm1.npy`, `_preprocessed_context_cache.npy` | Spectral axis and optional float32 cache (required by W3/W4) |
| `MIR_ratio_raw_offset.npy`, `MIR_ratio_full_section_raw_offset.npy` | Eligible-domain and full measured-field ratio maps |
| `patch_archive_manifest.json`, `run_status.json` | Model/recipe provenance, geometry, archive hashes and completion status |

Each **reconstruction** subdirectory contains:

- `{method}_probability.nrrd` for the selected methods, plus binary threshold and radius-filtered masks.
- `MIR_ratio_display.nrrd` and the whole-section ratio figure.
- Method-specific cyan prediction overlays and a combined comparison (PDF/PNG).
- `reconstruction_summary.csv`, `reconstruction_settings.json` and `reconstruction_status.json`.

Use the unthresholded probability image for W3/W4 so their threshold and size cutoff can be selected independently. Reconstruction settings currently do not contain checksums for every output NRRD: keep the maps and settings/status from the same completed reconstruction together.

## W3 — MIR plaque tile analysis (optional)

[Python implementation](MIRPlaqueTileAnalysis.py) · [Annotated configuration](configs/config_MIR_plaque_tile_analysis.jsonc)

### Description

Inspects the predicted plaque objects on the whole section and in selected native MIR tiles. No IF, raw Zarr, model, GPU or training artifacts are needed.

1. Threshold a saved Mean, Hann or Max probability map and label 8-connected objects on the whole section.
2. Separate retained objects (equivalent radius ≥ 5 µm by default) from smaller predictions.
3. Use global object IDs and whole-section radii for objects intersecting a tile; do not re-label clipped objects.
4. Generate the same full-section ratio and normalized negative-second-derivative color scales for all tile crops.
5. Calculate group and individual spectra, including optional low-score reference disks. The disks are model-selected references, not verified plaque-free tissue.

### Inputs shared with W4

| Configuration key | Source |
| --- | --- |
| `tissue_mask_nrrd`, `tissue_metadata_json` | W1 |
| `probability_nrrd`, `ratio_display_nrrd` | Same completed W2 reconstruction |
| `reconstruction_settings_json`, `reconstruction_status_json` | Same W2 reconstruction |
| `prediction_manifest_json`, `prediction_status_json` | W2 archive |
| `native_reference_nrrd`, `eligible_mask_npy`, `context_valid_npy` | W2 archive |
| `wavenumbers_npy`, `preprocessed_cache_npy` | W2 archive; cache must have been retained |
| `output_root` | New parent for analysis results |

Choose the probability file matching the configured method. W4 requires Hann.

### Tile selection and outputs

Default tile size is 160 × 160 MIR pixels with at least 5% eligible tissue. `tile_selection` supports:

- `random`: reproducible sampling across left, center and right regions; one qualifying tile per region by default.
- `all`: every qualifying tile.
- `ids`: explicit tile IDs in `tiles_to_run`.

The workflow saves whole-section ratio and derivative cyan overlays, retained/small binary NRRDs, normalized derivative NRRD, global object and tile metrics, and selected tile reports:

1. Group spectra and predicted-object overview.
2. Individual retained-prediction spectra and object IDs.
3. Individual small-prediction spectra and object IDs.

Empty object categories produce no individual-object pages. PDF reports, optional PNGs and per-tile spectral NPZ arrays are configurable. The original ratio is reused from W2. Tile counts may include an object in more than one tile and must not be summed as unique plaque counts.

**Skip this workflow when only LMD extraction masks are required.**

## W4 — MIR LMD extraction mask

[Python implementation](MIRLMDExtractionMask.py) · [Annotated configuration](configs/config_MIR_LMD_extraction_mask.jsonc)

### Description

Creates two binary native-grid masks directly from the W1/W2 files listed above. Use `hann_probability.nrrd`; the expected Hann alpha and floor must match the W2 reconstruction. No W3 outputs are needed.

| Step | Default setting |
| --- | --- |
| 1. Binarize reconstructed Hann map | Probability ≥ 0.80 |
| 2. Initial connected-component filtering | Equivalent radius ≥ 5 µm (area ≥ 78.54 µm²) |
| 3. Physical dilation | 15 µm |
| 4. Fill internal holes | Enabled |
| 5. Physical erosion | 10 µm |
| 6. Final connected-component filtering | Area ≥ 300 µm² |

W4 defaults to 4-connected foreground and complementary 8-connected hole background, whereas W3 uses 8-connected objects. The masks and counts therefore need not agree exactly. Every morphology stage is restricted to valid eligible tissue; nearby objects may merge. The geometric area of each mask is derived from the native spatial sampling. No shape rejection, laser coordinate transformation or instrument-specific cutting geometry is performed.

### Outputs

- Filtered plaque mask and final LMD mask (native binary NRRDs).
- Normalized negative-second-derivative NRRD.
- Four separate cyan overlay figures: filtered and final masks on the W2 ratio and on normalized derivative images, with geometric material area in mm².
- Combined six-stage black-mask processing figure.
- Settings JSON with input/output checksums, parameters, stage statistics and completion status.

PDFs are saved by default; PNGs, intermediate stage masks and a copy of the W2 ratio NRRD are optional. Rotation applies to display figures only. Exported masks preserve the native geometry and are re-read for verification.

## Spectral maps in W3 and W4

The normalized negative second derivative is computed from the W2 preprocessed absorbance cache:

```math
D_{1630}(x,y)=-\frac{A''_{1626}(x,y)+A''_{1630}(x,y)+A''_{1634}(x,y)}{3}
```

```math
D_{\mathrm{norm}}(x,y)=\frac{D_{1630}(x,y)}{\int_{1600}^{1700}A(x,y,\tilde{\nu})\,d\tilde{\nu}}
```

The closest measured bands are used. W3 defaults to Savitzky–Golay window 11, order 3 and positive Amide I area with interpolated integration endpoints. W4 defaults to window 9, order 3, signed nonzero Amide I area and nearest measured integration endpoints. These are deliberately distinct workflow defaults; match the settings when comparing derivative values quantitatively. The red/blue diverging color scale indicates positive/negative derivative values, not verified biological labels. No baseline correction is repeated.

## Run the workflows

From the repository root, copy and edit the templates with your actual paths. All four modules support `--config-json` (alias `--config`) and `--check-inputs`. A check-only run does not publish analysis results.

```bash
# W1: tissue preparation
python -m spatialmirif.workflows.MIRPredictions.MIRTissuePreparation --config-json config_W1.jsonc

# W2: inference and reconstruction
python -m spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction --config-json config_W2.jsonc

# W3: OPTIONAL spectral inspection
python -m spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis --config-json config_W3.jsonc

# W4: LMD masks, directly from W1/W2
python -m spatialmirif.workflows.MIRPredictions.MIRLMDExtractionMask --config-json config_W4.jsonc
```

### Python API

Each workflow can be run separately. Before each call, populate its configuration with the actual output filenames from its dependencies.

```python
from spatialmirif.workflows.MIRPredictions.MIRTissuePreparation import MIRTissuePreparation
from spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction import MIRWholeTissuePrediction
from spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis import MIRPlaqueTileAnalysis
from spatialmirif.workflows.MIRPredictions.MIRLMDExtractionMask import MIRLMDExtractionMask

w1 = MIRTissuePreparation.RunFromConfig("config_W1.jsonc")
# W2 config points to W1 outputs and original MIR/model files.
w2 = MIRWholeTissuePrediction.RunFromConfig("config_W2.jsonc")
print(w2["archive_dir"], w2["reconstruction_dir"])

# Optional: W3 config points directly to W1/W2 files.
# w3 = MIRPlaqueTileAnalysis.RunFromConfig("config_W3.jsonc")

# W4 config points directly to W1/W2 files.
w4 = MIRLMDExtractionMask.RunFromConfig("config_W4.jsonc")
print(w4["final_lmd_mask"])
```

## Reconstruction and reruns

To change reconstruction methods, Hann alpha/floor or W2 display settings, reuse a completed prediction archive:

```bash
python -m spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction --config-json config_W2.jsonc --reconstruct-archive /path/to/complete_archive
```

Or call `MIRWholeTissuePrediction.ReconstructFromConfig(archive_dir, config_json)` from Python. No new neural-network inference or spectral preprocessing is performed. Older archives may require reading the original four ratio bands to recover a full measured-field display; if those files are unavailable, the existing eligible-domain ratio is used instead.

| Change | Required action |
| --- | --- |
| W1 tissue mask or acquisition/model/stride | New W2 inference; regenerate any downstream analysis |
| Hann alpha/floor or spatial aggregation | W2 reconstruction only; regenerate desired downstream analysis |
| W3 threshold, radius or tile selection | W3 only, using the same probability image |
| W4 threshold, radius, dilation, erosion or final area | W4 only, using the same Hann probability image |

Retain completed W1/W2 outputs and select them explicitly in later configurations. Check source hashes, sample identifiers and completion status; do not combine files from unrelated runs.

## Interpretation and limitations

Outputs are model predictions and candidate extraction regions, not biological ground-truth annotations. W3 is descriptive spectral analysis rather than IF-based validation. Reported material areas are geometric, not protein yields. W4 does not operate a laser or produce an instrument-ready cutting program. Inspect the mask, tissue suitability, native geometry, registration and instrument import/calibration before physical LMD. An empty final mask is reported explicitly.

[Back to overview](#workflow-overview)
