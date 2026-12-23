# MIR–IF dataset preparation workflows

A configurable, reproducible pipeline for constructing immunofluorescence (IF)-guided mid-infrared (MIR) hyperspectral patch datasets. Workflows 1–5 operate on individual tissue sections, starting from spatially aligned images and producing raw and optionally preprocessed hyperspectral patch datasets. Workflow 6 prepares a multi-section, model-independent dataset with frozen labels and grouped splits without copying spectra.

> **MIR-only deployment:** For pretrained-model prediction on new tissue sections, optional tile-level spectral analysis and LMD mask generation without IF, see the [MIR prediction workflows](../MIRPredictions/README.md). These are separate from the IF-guided training-data preparation workflows below.

## Workflow overview

The numbers indicate the recommended execution order. Each workflow is independently executable and consumes explicit input paths rather than requiring the previous workflow to be executed in the same Python session.

| No. | Workflow | Purpose | Configuration (annotated) |
| --- | --- | --- | --- |
| 1 | [MIRIFAlignmentQCWorkflow](#1-mirifalignmentqcworkflow) | Assess and refine MIR–IF registration | [JSONC](configs/config_MIR_IF_alignment_QC.jsonc) |
| 2 | [IFPositivePlaqueDetection](#2-ifpositiveplaquedetection) | Detect, evaluate and curate IF-positive plaque candidates | [JSONC](configs/config_IF_positive_plaques_workflow.jsonc) |
| 3 | [MIRPatchDataset](#3-mirpatchdataset) | Project annotations, select patches, perform spectral QC and generate optional patch overlays | [JSONC](configs/config_MIR_patch_dataset.jsonc) |
| 4 | [MIRHyperspectralDataset](#4-mirhyperspectraldataset) | Extract raw hyperspectral patch tensors | [JSONC](configs/config_MIR_hyperspectral_dataset.jsonc) |
| 5 | [MIRPatchSpectralPreprocessing](#5-mirpatchspectralpreprocessing) | Apply spectral preprocessing and generate diagnostic comparisons | [JSONC](configs/config_MIR_patch_spectral_preprocessing.jsonc) |
| 6 | [MIRMLDatasetPreparation](#6-mirmldatasetpreparation) | Validate multiple sections, freeze supervision and grouped ML splits | [JSONC](configs/config_MIR_ML_dataset.jsonc) |

```mermaid
flowchart TD
    A[Aligned BF, MIR and IF images + IF mask] --> B[1. MIRIFAlignmentQCWorkflow]
    B --> C[2. IFPositivePlaqueDetection]
    C --> D[3. MIRPatchDataset]
    R[Original MIR Zarr + INFO + aligned MIR reference] --> D
    B -. Optional aligned IF intensity reference .-> D
    D -->|Balanced patch manifest| E[4. MIRHyperspectralDataset]
    R --> E
    B -. Aligned IF reference .-> E
    C -. Optional IF diagnostic inputs .-> E
    E -->|Raw tensor, labels, axis, index| F[5. MIRPatchSpectralPreprocessing]
    D -->|MIR annotation and measured-pixel masks| F
    R -->|Aligned MIR reference only| F
    E --> G[6. MIRMLDatasetPreparation]
    F -. input for a separate sections .-> G
    D -. MIR annotations for optional pixel supervision .-> G
    R -. MIR reference for optional pixel supervision .-> G
    G --> H[Frozen development folds and independent test set]
```

[Getting started](#getting-started) · [Run all workflows](#run-all-workflows-for-one-section) · [ML dataset format](#machine-learning-dataset-format) · [Reproducibility and reruns](#reproducibility-and-reruns)

## Getting started

Install the package in your Python environment. For development, run from the repository root:

```bash
python -m pip install -e ".[dev]"
```

### Configuration files

All scientific parameters, input paths, output options, units, and their meanings are explained in the corresponding annotated `.jsonc` files in [configs/](configs/). With native JSONC support installed, users provide the `.jsonc` file directly to the workflow; comments are handled internally and no conversion is required. Standard `.json` files remain supported. Generated metadata and status files remain standard JSON.

Copy the appropriate template into your own experiment's configuration directory, set a unique `sample_name` for each section (use the same identifier across its five section-level configurations), and replace the example input/output paths. Workflow 6 uses a single multi-section configuration with a `dataset_name` and a list of section identifiers and explicit source files for one spectral representation. Use absolute paths when possible, particularly when mixing workflows: `IFPositivePlaqueDetection` resolves relative input paths against the working directory, whereas the other workflows resolve them relative to their configuration file. Use a separate output directory for each workflow and parameter combination. Keep confidential experimental files and sample-specific configurations outside the public repository.

> **Version compatibility:** the `.jsonc` examples and links below are for the JSONC-enabled package release (including its shared configuration reader and annotated templates). For earlier JSON-only versions, use the corresponding `.json` template and remove comments. The annotated files must be present in `configs/` for the JSONC template links and example commands to work.

### Execution conventions

Every workflow supports `--config-json` (also `--config`) and `--check-inputs`. The examples below assume the repository root is the current directory and that the template has been edited to point to valid data, or its path replaced by a private configuration path. `--check-inputs` checks configuration and inputs without producing the scientific dataset; the depth of validation differs by workflow. In particular, `MIRHyperspectralDataset` reports file availability in check-only mode rather than guaranteeing that all required files exist. The full run performs additional data and geometry checks.

`{sample}` in the file paths denotes the `sample_name` configured in the producing workflow. Output paths in the tables are relative to the producing workflow's `paths.output_dir`.

---

## 1. MIRIFAlignmentQCWorkflow

[Python implementation](MIRIFAlignmentQC.py) · [Annotated configuration](configs/config_MIR_IF_alignment_QC.jsonc) · [Alignment/QC algorithms](../../qc/MIRIFAlignmentQC.py)

### Description

Assesses the quality of an existing multimodal alignment using brightfield (BF), MIR, IF and an IF-derived mask. The workflow evaluates structural agreement, rejects gross misalignment outside the supported local-refinement regime, and optionally estimates a residual translation or rigid correction. It verifies the IF/mask geometry and evaluates the accepted alignment after refinement. It is an alignment QC and local-refinement workflow, not an initial registration pipeline or a plaque segmentation method.

### Input files

| Configuration key (`paths`) | Source | Contents and role |
| --- | --- | --- |
| `brightfield` | Upstream imaging/registration | Brightfield reference image (NRRD), providing structural context for registration QC. |
| `mir_aligned` | Upstream MIR registration | Aligned scalar MIR reference image (e.g. at 1650 cm⁻¹); its geometry defines the MIR analysis grid. |
| `if_aligned` | Upstream IF registration | Initially aligned IF intensity image, before optional residual refinement. |
| `mask_aligned` | Upstream IF mask generation/registration | IF-derived mask with the same geometry as `if_aligned`; used for spatial QC and transformed with IF. |
| `output_dir` | User-defined | Destination for accepted registration results, QC figures and provenance. |

### Important output files

| File | Contents / downstream use |
| --- | --- |
| `{sample}_IF_refined_to_MIR.nrrd` | Refined IF image on its original IF sampling grid, when the correction is exported. Use for Workflow 2 when available. |
| `{sample}_IF_mask_refined_to_MIR.nrrd` | Corresponding refined IF mask, when exported. |
| `{sample}_IF_refined_on_MIR_grid.nrrd` | Accepted IF intensities resampled to the exact MIR grid. |
| `{sample}_IF_mask_refined_on_MIR_grid.nrrd` | Accepted IF mask on the exact MIR grid. |
| `{sample}_MIR_IF_alignment_QC_summary.json` | QC metrics, residual transformation, acceptance decisions and output paths. |
| `output_manifest.json` | Authoritative output pointers, including final MIR-grid images and optional native-grid refined images. |
| QC figures | Alignment overlays, structural comparison and plaque-region inspection. |
| `run_status.json`, `run_provenance.json` | Execution status and source provenance. |

**Handoff:** consult `output_manifest.json` rather than assuming optional refined images exist. Workflow 2 should receive the accepted aligned IF intensity image at the intended IF pixel spacing. If no correction is needed and the native-grid refined image was not exported, use the accepted original aligned IF input. Do not silently substitute the MIR-resampled image when the segmentation calibration expects the native IF spacing. Retain the aligned MIR reference for Workflows 3–5.

### Command line

```bash
# Validate configuration and inputs
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRIFAlignmentQC.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_IF_alignment_QC.jsonc --check-inputs

# Execute
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRIFAlignmentQC.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_IF_alignment_QC.jsonc
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRIFAlignmentQCWorkflow

config = "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_IF_alignment_QC.jsonc"
result = MIRIFAlignmentQCWorkflow.RunFromConfig(config)
print(result["manifest"])
```

[Back to overview](#workflow-overview)

---

## 2. IFPositivePlaqueDetection

[Python implementation](IFPositivePlaqueDetection.py) · [Annotated configuration](configs/config_IF_positive_plaques_workflow.jsonc) · [Segmentation algorithms](../../segmentation/)

### Description

Identifies IF-positive plaque candidates within the analysis tissue. The workflow performs tissue detection, optional manual tissue additions and spatial exclusions, threshold comparison, Triangle-guided Laplacian-of-Gaussian (LoG) candidate detection, component selection, morphological and local-contrast QC, and optional manual curation by original candidate ID. Accepted and excluded IDs remain traceable. Protection masks also retain uncertain or excluded candidate signals to support conservative negative sampling in MIR space.

### Input files

| Configuration key (`paths`) | Source | Contents and role |
| --- | --- | --- |
| `if_image` | Workflow 1, accepted IF image (see `output_manifest.json`; `{sample}_IF_refined_to_MIR.nrrd` when exported on the intended IF grid, otherwise accepted original aligned IF input) | Accepted aligned IF intensity image on the intended IF grid. Check the recorded physical spacing against the configured IF pixel-size expectation. |
| `mir_image` | Upstream MIR registration; same NRRD as Workflow 1 `paths.mir_aligned` | Aligned MIR reference path; retained as a reference by this workflow, not used as MIR voxel data for plaque detection. |
| `tissue_addition_png` | Manual tissue annotation (optional) | Polygon/mask for tissue missed by automatic segmentation, when manual additions are enabled. |
| `tissue_addition_metadata_json` | Manual tissue annotation (conditional) | Geometry/provenance of the tissue-addition annotation; required for strict metadata validation of an external mask. |
| `exclusion_png` | Manual exclusion annotation (optional) | Spatial exclusion mask for artefacts or unwanted tissue regions. |
| `exclusion_metadata_json` | Manual exclusion annotation (conditional) | Geometry/provenance of the exclusion mask; required for strict metadata validation of an external mask. |
| `output_dir` | User-defined | Destination for staged detection, QC, curated masks and tables. |

For unattended runs, supply the enabled manual annotations or explicitly disable the relevant annotation switches. Do not enable redraw for external source masks; configure the interactive editor only when it is available and intended.

### Important output files

| File | Contents / downstream use |
| --- | --- |
| `FINAL_positive_plaques/{sample}_IF_positive_plaques_binary.nrrd` | Binary mask of final accepted plaques. |
| `FINAL_positive_plaques/{sample}_IF_positive_plaques_original_IDs.nrrd` | Accepted plaques with stable original candidate IDs; input to Workflows 3 and 4. |
| `FINAL_positive_plaques/{sample}_IF_excluded_candidates_binary.nrrd` | Binary mask of excluded candidates. |
| `FINAL_positive_plaques/{sample}_IF_excluded_candidates_original_IDs.nrrd` | Excluded candidates with their original IDs; input to Workflow 3. |
| `FINAL_positive_plaques/{sample}_IF_all_candidates_audit.csv` | Per-candidate measurements, QC flags and final decisions; input to Workflow 3. |
| `FINAL_positive_plaques/{sample}_IF_positive_plaques.csv` and `{sample}_IF_excluded_candidates.csv` | Accepted and excluded candidate records. |
| `FINAL_positive_plaques/FINAL_positive_plaques_summary.json` | Final counts, original IDs, curation information and source geometry. |
| `15_negative_protection/analysis_tissue.nrrd` | Final IF analysis-tissue mask; input to Workflow 3. |
| `15_negative_protection/manual_spatial_exclusions.nrrd` | Manual spatial exclusions; input to Workflow 3. |
| `15_negative_protection/all_triangle_positive.nrrd` | All retained Triangle-positive signal, not just accepted plaques; input to Workflow 3. |
| `15_negative_protection/all_log_candidates.nrrd` | All selected LoG-guided candidate regions, including QC-flagged candidates; input to Workflow 3. |
| Stage-wise QC tables and figures | Tissue detection, size, shape, local contrast and curation diagnostics. |
| `run_status.json` | Run completion status and final output pointers. |

The masks and original IDs are exported on the aligned IF grid. Projection to the MIR grid is performed in Workflow 3.

### Command line

```bash
python spatialmirif/workflows/MIRIFDatasetPreparation/IFPositivePlaqueDetection.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_IF_positive_plaques_workflow.jsonc --check-inputs

python spatialmirif/workflows/MIRIFDatasetPreparation/IFPositivePlaqueDetection.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_IF_positive_plaques_workflow.jsonc
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import IFPositivePlaqueDetection

config = "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_IF_positive_plaques_workflow.jsonc"
result = IFPositivePlaqueDetection.RunFromConfig(config)
print(result["counts"]["final_accepted"])
```

[Back to overview](#workflow-overview)

---

## 3. MIRPatchDataset

[Python implementation](MIRPatchDataset.py) · [Annotated configuration](configs/config_MIR_patch_dataset.jsonc) · [Patch algorithms](../../patches/)

### Description

Constructs IF-guided MIR patch datasets by projecting accepted and excluded IF plaque annotations onto the aligned MIR reference grid. Positive patch windows are evaluated for tissue coverage, spatial exclusions, tissue-edge proximity and spectral completeness. Candidate-negative patches are sampled from eligible tissue outside protected regions, accounting for accepted plaques, excluded candidates, Triangle-positive signals and LoG-detected candidate regions. Full hyperspectral quality control evaluates measured-pixel coverage and finite spectral values, followed by construction of a balanced positive and candidate-negative dataset from spectral-QC-passing windows. Original IF candidate identities, exclusion categories and spatial coordinates are retained for subsequent analysis and interpretation. Excluded and review candidates are not automatically treated as negative training samples.

The workflow also supports whole-section visualization of the final selected patches and MIR-represented IF-excluded candidates on raw MIR spectral ratio images and aligned IF intensity images. By default, the ratio uses the mean raw intensity between 1626 and 1634 cm⁻¹ relative to the nearest measured channel at 1466 cm⁻¹, employing the maximum-offset formulation `(N - M) / (D - M)`, where `M` is the maximum numerator intensity across the unmasked section. The ratio is restricted to valid, measured analysis tissue outside manual exclusions. The aligned IF intensity image, when provided, is resampled onto the MIR grid for spatial comparison without performing a new registration. These visualizations support assessment of patch distribution, spatial correspondence and candidate exclusion without changing selected patches, class labels or spectra.

### Input files

| Configuration key (`paths`) | Source | Contents and role |
| --- | --- | --- |
| `mir_reference_nrrd` | Upstream MIR registration; same NRRD as Workflow 1 `paths.mir_aligned` | Aligned MIR reference NRRD defining the output pixel grid and geometry. |
| `if_accepted_ids_nrrd` | Workflow 2, `FINAL_positive_plaques/{sample}_IF_positive_plaques_original_IDs.nrrd` | Accepted IF original-ID labels. |
| `if_excluded_ids_nrrd` | Workflow 2, `FINAL_positive_plaques/{sample}_IF_excluded_candidates_original_IDs.nrrd` | Excluded IF original-ID labels. |
| `if_all_candidates_csv` | Workflow 2, `FINAL_positive_plaques/{sample}_IF_all_candidates_audit.csv` | Original-ID audit, including QC reasons and final decisions. |
| `if_analysis_tissue_nrrd` | Workflow 2, `15_negative_protection/analysis_tissue.nrrd` | IF analysis-tissue mask. |
| `if_manual_exclusion_nrrd` | Workflow 2, `15_negative_protection/manual_spatial_exclusions.nrrd` | IF manual spatial exclusion mask. |
| `if_triangle_positive_nrrd` | Workflow 2, `15_negative_protection/all_triangle_positive.nrrd` | Triangle-positive signal requiring protection. |
| `if_all_log_candidates_nrrd` | Workflow 2, `15_negative_protection/all_log_candidates.nrrd` | All selected LoG-guided candidates, including uncertain or excluded regions. |
| `mir_zarr` | Original MIR acquisition | Raw hyperspectral Zarr store (directory); required for full spectral QC and ratio imaging. |
| `mir_info` | Original MIR acquisition | MIR acquisition INFO text file used for spectral calibration; required for full spectral QC and ratio imaging. |
| `if_reference_nrrd` (optional) | Workflow 1, `{sample}_IF_refined_to_MIR.nrrd` if exported; otherwise the accepted original `paths.if_aligned` image (same file as Workflow 2 `paths.if_image`; see `output_manifest.json`) | Aligned IF intensity NRRD for patch overlays. Must share the physical grid of the accepted IF original-ID image. Omit or set to `null` for MIR ratio overlays only. Not required when overlays are disabled. |
| `output_dir` | User-defined | Destination for patch manifests, annotation masks, QC and optional patch overlays. |

**Required for the complete pipeline:** set `output_options.run_full_spectral_qc` to `true`. Otherwise the workflow can produce spatial patches and annotations but does not produce the final spectral-PASS manifest or measured-pixel mask needed by Workflows 4 and 5. Confirm that the original Zarr and aligned MIR reference have identical pixel indexing before enabling direct extraction: matching spatial dimensions alone do not prove physical correspondence. The workflow does not implicitly resample the spectral cube. Use `patch_size: 16` for the default 16 × 16-pixel patches, or keep the selected patch size consistent in Workflow 4.

To enable whole-section patch overlays, set `"generate_patch_overlays": true` under `output_options` in the same Workflow 3 JSONC file. Set it to `false` (the public default) to disable overlay generation while retaining the normal patch-selection and spectral-QC workflow. Overlay generation requires `"run_full_spectral_qc": true` and `"save_figures": true`. For MIR-only overlays, set `paths.if_reference_nrrd` to `null`; provide the aligned IF intensity image to generate both MIR and IF overlays. The overlays reuse the tissue and measured-pixel masks, final balanced manifest and excluded-category patch coordinates generated within this workflow. No additional configuration file or downstream workflow outputs are needed. All ratio and display parameters are documented in the annotated JSONC.

### Important output files

| File | Contents / downstream use |
| --- | --- |
| `04_tissue_projection/MIR_eligible_tissue_before_candidate_protection.nrrd` | Projected tissue excluding manual exclusions, before candidate protection; input to Workflow 5. |
| `05_positive_tissue_QC/` (stage 5) | Positive-window tissue QC and lists of eligible and review windows. |
| `07_IF_excluded_patches/` | Patch manifests and annotations for small, large and other IF-QC-excluded candidates. |
| `11_annotations/MIR_positive_plaque_original_IDs.nrrd` | Accepted plaque IDs projected onto the MIR grid; input to Workflow 5. |
| `11_annotations/MIR_all_protected_regions.nrrd` | Combined protected areas that candidate negatives must avoid; input to Workflows 4 and 5. |
| `11_annotations/MIR_negative_eligible.nrrd` | Tissue eligible for conservative negative sampling; optional diagnostic input to Workflow 4. |
| `11_annotations/` | Additional masks, patch annotations, manifests and GeoJSON for spatial review. |
| `12_spectral_QC/MIR_spectrum_measured_pixels.nrrd` | Measured MIR pixel mask; input to Workflow 5. |
| `12_spectral_QC/MIR_wavenumbers_cm-1.npy` | MIR channel axis captured during full spectral QC. |
| `12_spectral_QC/positive_negative_full_spectral_QC.csv` | Full spectral QC results for eligible positive and sampled negative windows. |
| `12_spectral_QC/IF_size_and_other_excluded_spectral_QC.csv` | Separate audit of IF-excluded windows, not training labels. |
| `14_final_dataset/balanced_positive_negative_manifest.csv` | Final balanced spectral-PASS patch list, labels, original plaque IDs and coordinates; primary input to Workflow 4. |
| `14_final_dataset/final_positive_patches.csv` | Positive subset of final training manifest. |
| `14_final_dataset/final_negative_patches.csv` | Candidate-negative subset of final training manifest. |
| `15_patch_overlays/` (optional) | Quantitative raw maximum-offset MIR ratio NRRD, ratio metadata, MIR and optional IF overlay figures, and independent overlay status/report. |
| `output_manifest.json`, `run_summary.json`, `run_status.json` | Actual output paths, counts and execution status. |

Files in stages 12 and 14 depend on full spectral QC. Optional stage 13 spectral-array exports are not necessary for Workflow 4, which extracts the complete dataset directly from Zarr. Patch overlays are diagnostic outputs and are not required by Workflows 4 or 5.

### Command line

```bash
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRPatchDataset.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_dataset.jsonc --check-inputs

python spatialmirif/workflows/MIRIFDatasetPreparation/MIRPatchDataset.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_dataset.jsonc
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRPatchDataset

config = "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_dataset.jsonc"
result = MIRPatchDataset.RunFromConfig(config)
```

For a completed dataset with successful full spectral QC, generate the overlays using the same configuration (with full spectral QC and figure saving enabled) without repeating patch selection:

```python
result = MIRPatchDataset.GeneratePatchOverlays(config)
```

Use `overwrite=True` to regenerate only the overlays. The equivalent CLI option is `--overlays-only` (add `--overwrite-overlays` to replace existing overlays). This leaves earlier dataset outputs and their top-level manifest and status unchanged; inspect `15_patch_overlays/overlay_status.json` for the overlay run status. The explicit `GeneratePatchOverlays` call enables overlay generation for that call even if the configuration switch is `false`.

[Back to overview](#workflow-overview)

---

## 4. MIRHyperspectralDataset

[Python implementation](MIRHyperspectralDataset.py) · [Annotated configuration](configs/config_MIR_hyperspectral_dataset.jsonc)

### Description

Extracts the complete raw MIR hyperspectral tensor for every window listed in the final balanced manifest. The workflow preserves the manifest ordering, binary labels, spatial coordinates and all spectral channels. It rejects incomplete or nonfinite patches rather than silently dropping samples. Optional scientific exploration includes patch-level and class-level spectra, regional comparisons and registered IF–MIR visualizations. No plaque detection, patch reselection or class rebalancing is performed here.

### Input files

| Configuration key (`paths`) | Source | Contents and role |
| --- | --- | --- |
| `patch_manifest_csv` | Workflow 3, `14_final_dataset/balanced_positive_negative_manifest.csv` | Final selected windows, IDs, coordinates and training labels. |
| `mir_zarr` | Original MIR acquisition; same Zarr store as Workflow 3 `paths.mir_zarr` | Raw hyperspectral Zarr store; every pixel spectrum is extracted. |
| `mir_info` | Original MIR acquisition; same INFO file as Workflow 3 `paths.mir_info` | INFO text file for reader metadata. |
| `mir_reference_nrrd` | Upstream MIR registration; same NRRD as Workflow 3 `paths.mir_reference_nrrd` | Aligned MIR reference defining spatial dimensions and geometry. |
| `if_accepted_ids_nrrd` | Workflow 2, `FINAL_positive_plaques/{sample}_IF_positive_plaques_original_IDs.nrrd` | Accepted IF original-ID labels, needed for regional analysis and registered comparison. |
| `if_reference_nrrd` | Workflow 1, `{sample}_IF_refined_to_MIR.nrrd` if exported; otherwise the accepted original `paths.if_aligned` image (same file as Workflow 2 `paths.if_image`; see `output_manifest.json`) | Accepted aligned IF intensity reference for registered IF–MIR comparison. |
| `if_analysis_tissue_nrrd` | Workflow 2, `15_negative_protection/analysis_tissue.nrrd` | Optional IF analysis-tissue reference path, recorded/checked when supplied. |
| `mir_protected_nrrd` | Workflow 3, `11_annotations/MIR_all_protected_regions.nrrd` | Protection mask for optional regional diagnostics. |
| `mir_negative_eligible_nrrd` | Workflow 3, `11_annotations/MIR_negative_eligible.nrrd` | Eligible tissue mask for optional regional diagnostics. |
| `output_dir` | User-defined | Destination for extracted raw hyperspectral samples and diagnostic outputs. |

The first four inputs are required for full extraction. Supply the relevant optional files when the corresponding figure-generation options are enabled. Use the same `sample_name`, patch size, original Zarr and aligned reference as Workflow 3. For an unpreprocessed dataset, retain the reader's no-normalization/no-pooling settings in the annotated configuration.

### Important output files

| File | Contents / downstream use |
| --- | --- |
| `spectral_patches.npy` | Raw `float32` hyperspectral array, shape `(N, H, W, C)`; principal input to Workflow 5. |
| `patch_labels.npy` | Binary labels, shape `(N,)`, aligned with the sample axis; input to Workflow 5. |
| `wavenumbers_cm1.npy` | MIR spectral axis in cm⁻¹, shape `(C,)`; input to Workflow 5. |
| `patch_index.csv` | One row per sample, containing patch ID, label, bounding coordinates and other available source metadata; input to Workflow 5. |
| `patch_mean_spectra.npy` | Spatial mean spectrum of each patch, shape `(N, C)`, when full-dataset exploration is enabled and figures are saved. Not a replacement for the pixel-resolved tensor. |
| `dataset_metadata.json` | Dataset shape, dtype, class counts, reader settings and source paths. |
| `figures/` | Optional patch, class, regional and registered-comparison figures and summaries. |
| `execution_report.json`, `run_status.json`, `run.log` | Extraction and diagnostic-task results, status and execution log. |

### Command line

```bash
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_hyperspectral_dataset.jsonc --check-inputs

python spatialmirif/workflows/MIRIFDatasetPreparation/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_hyperspectral_dataset.jsonc

# Regenerate diagnostic figures from the existing extracted dataset
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_hyperspectral_dataset.jsonc --mode figures-only
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRHyperspectralDataset

config = "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_hyperspectral_dataset.jsonc"
print(MIRHyperspectralDataset.CheckInputs(config))
result = MIRHyperspectralDataset.RunFromConfig(config)

# Optional: regenerate diagnostic figures without extracting the tensor again
# result = MIRHyperspectralDataset.RunFromConfig(config, mode="figures-only")
```

[Back to overview](#workflow-overview)

---

## 5. MIRPatchSpectralPreprocessing

[Python implementation](MIRPatchSpectralPreprocessing.py) · [Annotated configuration](configs/config_MIR_patch_spectral_preprocessing.jsonc) · [Spectral processing algorithms](../../MIRprocessing/)

### Description

Applies configurable baseline correction and smoothing independently to every MIR pixel spectrum in the raw hyperspectral patch tensor. The default combination is asymmetric least squares (AsLS) followed by Savitzky–Golay (SG) smoothing. Currently implemented choices are AsLS or no baseline correction, and Savitzky–Golay or no smoothing. The original spatial dimensions, spectral axis, labels and patch ordering are preserved; no spatial averaging or spectral normalization is applied to the training tensor.

The workflow also computes conventional second derivatives in memory for scientific diagnostics, compares plaque and surrounding tissue spectra, and generates maximum-offset ratio images for selected examples. Diagnostic selections and display contrast do not alter the exported training data. No full second-derivative training cube or selected ratio NPY arrays are written.

### Input files

| Configuration key (`paths`) | Source | Contents and role |
| --- | --- | --- |
| `spectral_patches_npy` | Workflow 4, `spectral_patches.npy` | Raw hyperspectral tensor `(N,H,W,C)`. |
| `patch_labels_npy` | Workflow 4, `patch_labels.npy` | Binary class labels in tensor order. |
| `wavenumbers_cm1_npy` | Workflow 4, `wavenumbers_cm1.npy` | Spectral axis used for the preprocessing and diagnostics; strictly monotonic and uniformly spaced. |
| `patch_index_csv` | Workflow 4, `patch_index.csv` | Patch IDs, labels, coordinates and original plaque IDs. |
| `mir_positive_ids_nrrd` | Workflow 3, `11_annotations/MIR_positive_plaque_original_IDs.nrrd` | Target and other accepted plaque IDs on the MIR grid. |
| `mir_protected_nrrd` | Workflow 3, `11_annotations/MIR_all_protected_regions.nrrd` | Protected candidate regions; supports conservative negative and regional checks. |
| `mir_eligible_tissue_nrrd` | Workflow 3, `04_tissue_projection/MIR_eligible_tissue_before_candidate_protection.nrrd` | Analysis-tissue mask before candidate protection, for diagnostic regional selection. |
| `mir_measured_pixels_nrrd` | Workflow 3, `12_spectral_QC/MIR_spectrum_measured_pixels.nrrd` | Measured MIR pixels; validates patch coverage. |
| `mir_reference_nrrd` | Upstream MIR registration; same NRRD as Workflow 3 `paths.mir_reference_nrrd` | Aligned MIR reference with matching geometry; used to validate masks and visualize locations. |
| `output_dir` | User-defined | Destination for the method-specific preprocessed dataset and diagnostics. |

All nine input files are explicit; no Zarr access is needed in this workflow. The legacy `input_dir` / `patch_dataset_dir` schema is accepted for migration, but explicit paths are recommended. Do not mix the two schemas.

### Important output files

| File (default AsLS + SG) | Contents / downstream use |
| --- | --- |
| `spectral_patches_AsLS_SG.npy` | Final preprocessed pixel-resolved tensor `(N,H,W,C)`, in the same order as the raw tensor. |
| `patch_mean_spectra_AsLS_SG.npy` | Preprocessed mean spectra `(N,C)` across spatial pixels. |
| `patch_labels.npy`, `wavenumbers_cm1.npy`, `patch_index.csv` | Unchanged copies of labels, spectral axis and index. |
| `selected_patches.csv` | Selected diagnostic patch IDs, class labels and array indices. |
| `selected_patch_region_codes.npy` | Small diagnostic masks identifying target plaque, local and other tissue, other plaque IDs and candidate-negative central pixels. Not a training tensor. |
| `local_spectral_pixel_selection.csv` | Diagnostic regional pixel counts and inclusion decisions. |
| `selected_patch_region_mean_spectra.csv` | Regional mean spectra and variability for selected patches. |
| `selected_patch_region_pixel_statistics.csv` | Regional pixel-count summaries. |
| `full_dataset_patch_mean_spectra.csv` | Full-dataset class summaries derived from patch mean spectra for raw, preprocessed and derivative representations. |
| `preprocessing_QC.csv` | Per-patch processing QC. |
| `ratio_numerical_QC_*.csv`, `ratio_contrast_*.csv` | Ratio band selections, maximum offsets, numerical validity and display-contrast settings (when ratio imaging is enabled). |
| `figures/` | Diagnostic locations, spectra, derivative maps, regional comparisons and ratio images. |
| `dataset_metadata.json`, `preprocessing_parameters.json`, `resolved_config.json` | Output filenames, exact settings, source paths and processing provenance. |
| `execution_report.json`, `run_status.json`, `run.log` | Execution summary, publication status and log. |

The output method tag is automatic:

| Baseline | Smoothing | Hyperspectral filename |
| --- | --- | --- |
| AsLS | SavitzkyGolay | `spectral_patches_AsLS_SG.npy` |
| AsLS | None | `spectral_patches_AsLS.npy` |
| None | SavitzkyGolay | `spectral_patches_SG.npy` |
| None | None | `spectral_patches_Raw.npy` |

Use the `preprocessed_file` and `preprocessed_mean_file` entries in `dataset_metadata.json` rather than hardcoding a filename for other method combinations. Different settings of the same method require distinct output directories. `copy_raw_cube` and `export_baseline_corrected` optionally export the raw and baseline-only tensors; both default to `false`.

The conventional second derivative is computed from the final preprocessed spectra (not its negative). Raw and derivative mean NPY exports and selected ratio NPY exports are intentionally omitted. Diagnostic figures and CSV summaries are retained. For ratios, the default numerator is the mean over 1626–1634 cm⁻¹ and the denominator is the nearest channel to 1466 cm⁻¹. A separate numerator maximum is calculated across valid selected pixels for each representation (raw and preprocessed). The ratio is `(numerator - M) / (denominator - M)`; near-zero denominators are excluded. All configurable bands and display settings are explained in the JSONC file.

### Command line

```bash
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRPatchSpectralPreprocessing.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_spectral_preprocessing.jsonc --check-inputs

python spatialmirif/workflows/MIRIFDatasetPreparation/MIRPatchSpectralPreprocessing.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_spectral_preprocessing.jsonc
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRPatchSpectralPreprocessing

config = "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_patch_spectral_preprocessing.jsonc"
print(MIRPatchSpectralPreprocessing.CheckInputs(config))
result = MIRPatchSpectralPreprocessing.RunFromConfig(config)
print(result["preprocessed_file"])
```

**Safe publication:** the workflow writes to `<output_dir>.partial` and renames the directory to `<output_dir>` only after successful processing and diagnostics. Existing `.partial` or `.backup` directories block execution; inspect the status and log and archive interrupted results only after confirming the original process has stopped. This is not a resume implementation.

[Back to overview](#workflow-overview)

---

## 6. MIRMLDatasetPreparation

[Python implementation](MIRMLDatasetPreparation.py) · [Annotated configuration](configs/config_MIR_ML_dataset.jsonc) · [Dataset loading](../../ml_dataset/)

### Description

Prepares a multi-section, model-independent machine-learning dataset with fixed labels and grouped splits. Each run selects **one spectral representation**: raw Workflow 4 data or a Workflow 5 preprocessing representation such as `AsLS_SG`. Four explicit source files per section are required. The workflow checks patch identities, coordinates, label alignment, tensor dimensions and the shared spectral axis. It trusts the successfully completed upstream workflows: it does not repeat spectral QC, verify upstream status or preprocessing parameters, or re-register images. The representation is declared by the user; use consistently processed files. It references the original cubes; it never creates a combined hyperspectral array, modifies spectra, shuffles patch order, balances classes or removes patches. The number of sections and folds is configurable. No model training or learned feature transformations are performed.

Optional pixel supervision requires only the existing projected IF original-ID labels on the MIR grid. Within positive patches, accepted plaque pixels are `1`; surrounding tissue is `-1` (ignored). Within final candidate-negative patches, all pixels are `0`, relying on the protection, tissue eligibility and measured-pixel QC previously applied by Workflow 3. The workflow checks bounds, target plaque presence and that no accepted plaque occurs in a negative patch; it does not independently verify physical mask alignment. All valid pixel labels are retained independently in every patch, including overlapping coordinates. No ownership or deduplication is applied. Source patches and patch labels remain unchanged. Only the complete per-patch masks are stored.

Independent test sections are specified explicitly. Remaining sections form development data, partitioned into configurable `StratifiedGroupKFold` folds or fixed validation assignments. `group_by` is `section_id` or `slide_id`; groups cannot cross development/test or training/validation. `shuffle: false` is the default. Section/slide grouping does not establish animal-level independence. For a paired raw/preprocessed comparison, prepare the first representation and then set `splitting.reuse_dataset_dir` in the second configuration to the first successful schema-v3 dataset. Reuse verifies ordered patch identities, labels, coordinates, grouping, spectral axis, exact split indices and optional final pixel supervision. Changed sections or labels require a new dataset version. Older deduplicated masks must be regenerated for the first representation before reuse with pixel supervision enabled.

### Input files

| Configuration key | Source | Purpose |
| --- | --- | --- |
| `sections[].section_id`, `slide_id` | User-defined | Section identity must match the patch index sample; slide identity is required for slide grouping. |
| `sections[].paths.spectral_patches_npy` | Workflow 4, `spectral_patches.npy`; or Workflow 5, `spectral_patches_<tag>.npy` | Selected hyperspectral tensor `(N,H,W,C)`. |
| `sections[].paths.patch_labels_npy` | Workflow 4 or 5, `patch_labels.npy` | Binary patch targets in cube order. |
| `sections[].paths.patch_index_csv` | Workflow 4 or 5, `patch_index.csv` | Patch IDs, coordinates and original plaque IDs. |
| `sections[].paths.wavenumbers_cm1_npy` | Workflow 4 or 5, `wavenumbers_cm1.npy` | Spectral axis, identical across sections. |
| `sections[].paths.mir_positive_ids_nrrd` | Workflow 3, `11_annotations/MIR_positive_plaque_original_IDs.nrrd` | Original plaque IDs on MIR grid; required only for pixel supervision. |
| `splitting.reuse_dataset_dir` | Previous Workflow 6 (schema 3), `dataset_metadata.json`, `run_status.json`, `patch_index.csv`, `wavenumbers_cm1.npy`, `splits.npz`, `summary.csv`, optional `pixel_labels/` | Optional frozen source dataset; must be separate from the new output directory. |
| `output_options.output_dir` | User-defined | Destination for the compact final dataset. |

Use the explicit file paths and representation tag in the annotated JSONC. For raw data, select `Raw` and Workflow 4 files. For preprocessed data, select the Workflow 5 representation (e.g. `AsLS_SG`) and its matching four files. Do not mix representations within a run. With `supervision.generate_pixel_labels: false`, omit the plaque-ID mask for patch-only classification. `save_figures: false` is the default to minimize outputs; enable it only for optional QC figures. Schema 3 replaces the previous longer input schema; use the updated templates and prepare new frozen datasets.

### Important output files

| File or directory | Contents / downstream use |
| --- | --- |
| `patch_index.csv` | Global index, local array index, original patch metadata, section/slide identifiers, patch labels and fold assignments. |
| `wavenumbers_cm1.npy` | Common spectral axis. |
| `splits.npz` | Frozen global patch indices: `development`, `independent_test`, and `fold_01_train`, `fold_01_validation`, etc. |
| `summary.csv` | One table of total, section, development, independent-test, and fold train/validation counts, including positive/negative patches before/after preparation and optional supervised and ignored pixel occurrence counts before/after preparation. No patches are removed. |
| `pixel_labels/{section}.npy` | Optional final `(N,H,W)` int8 per-patch supervision masks (`-1/0/1`). |
| `dataset_metadata.json` | Resolved configuration, source paths and fingerprints, representation, geometry, operations, warnings and total counts. |
| `run_status.json`, `run.log` | Execution status, frozen output checksums and progress. |
| `QC/` | Optional PNG/PDF patch counts, fold assignments, fold sample counts, pixel-label distributions and per-section patch/label examples when `save_figures: true`. |

Before/after counts refer to Workflow 6 inputs (already selected and spectrally QC-validated patches), not the earlier IF candidate pool. Input and output patch counts and labels must agree. When pixel supervision is enabled, all valid supervised pixel occurrences are retained, including overlapping physical coordinates. Counts are occurrences, not unique physical MIR pixels. Before/after supervision counts agree. Cross-validation train sets overlap across folds and must not be summed to calculate dataset size.

Preserve original source cubes at their recorded paths. Source cube SHA-256 hashing is enabled by default; `hash_inputs: false` records size and modification time instead. Small source files and frozen outputs are always hashed. `verify_hashes=True` in the loader additionally verifies recorded cube SHA-256 values. Full `CheckInputs` checks the four core files, optional plaque-ID masks and splits, and records source fingerprints in memory without writing outputs. With `hash_inputs: true`, hashing reads the cubes but does not process spectral values. The workflow publishes outputs only after success, using `<output_dir>.partial`; existing partial/backup directories require review before rerun.

### Command line

```bash
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRMLDatasetPreparation.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_ML_dataset.jsonc --check-inputs
python spatialmirif/workflows/MIRIFDatasetPreparation/MIRMLDatasetPreparation.py --config-json spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_ML_dataset.jsonc
```

### Python API

```python
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRMLDatasetPreparation

raw_out = MIRMLDatasetPreparation.RunFromConfig("configs/ML_Raw.jsonc")
pre_out = MIRMLDatasetPreparation.RunFromConfig("configs/ML_AsLS_SG.jsonc")
```

Use separate output directories and set `reuse_dataset_dir` in the second configuration to the first output directory. The data loader retrieves source spectra using memory-mapped arrays; it does not train models or apply preprocessing:

```python
from spatialmirif.ml_dataset import MIRDataset

# Representation is read from the selected output directory.
dataset = MIRDataset("/path/to/ML_Raw")
train = dataset.get_split(fold=1, split="train")
validation = dataset.get_split(fold=1, split="validation")
final_development = dataset.get_split(split="development")
test = dataset.get_split(split="independent_test")
patch, label = train[0]  # (H,W,C), scalar patch label

# Only when pixel supervision was enabled:
pixel_train = dataset.get_split(fold=1, split="train", target="pixel")
spectrum, pixel_label = pixel_train[0]
mask_train = dataset.get_split(fold=1, split="train", target="pixel_mask")
patch, pixel_mask = mask_train[0]
```

For pixel segmentation, ignore label `-1` during loss and evaluation and skip all-ignored batches in the external ML training code. Reserve independent testing for the final model. Fit learned scaling, PCA, feature selection, early stopping and thresholds on development data only. Evaluation on curated patches does not establish whole-tissue or animal-level generalization.

[Back to overview](#workflow-overview)

---

## Run all workflows for one section

After preparing five private JSONC files with consistent source and destination paths, the following Python runner executes the workflow classes in order. Update `config_dir` to the location of your configurations. Each workflow still performs its own input validation. The paths in later configurations must refer to the actual preceding outputs; paths are not automatically wired between workflows.

```python
from pathlib import Path

from spatialmirif.workflows.MIRIFDatasetPreparation import (
    MIRIFAlignmentQCWorkflow,
    IFPositivePlaqueDetection,
    MIRPatchDataset,
    MIRHyperspectralDataset,
    MIRPatchSpectralPreprocessing,
)

config_dir = Path("/path/to/private/configs")

pipeline = [
    (MIRIFAlignmentQCWorkflow, "config_MIR_IF_alignment_QC.jsonc"),
    (IFPositivePlaqueDetection, "config_IF_positive_plaques_workflow.jsonc"),
    (MIRPatchDataset, "config_MIR_patch_dataset.jsonc"),
    (MIRHyperspectralDataset, "config_MIR_hyperspectral_dataset.jsonc"),
    (MIRPatchSpectralPreprocessing, "config_MIR_patch_spectral_preprocessing.jsonc"),
]

results = {}
for workflow, filename in pipeline:
    print(f"RUNNING: {workflow.__name__}")
    results[workflow.__name__] = workflow.RunFromConfig(config_dir / filename)
```

Run Workflow 6 once per selected representation after completing the required section-level datasets, rather than calling it once per section. Workflow 5 is optional when using raw spectra only. For independent runs, call only the desired workflow. Existing upstream results can be reused if their geometry, manifest, label order and provenance remain valid. Enable `generate_patch_overlays` in Workflow 3 to include stage 15 in the normal sequence; no separate overlay workflow or configuration is needed. This example deliberately does not skip existing outputs; see the rerun guidance below.

## Machine learning dataset format

The two primary datasets are the raw tensor produced by `MIRHyperspectralDataset` and the method-specific tensor produced by `MIRPatchSpectralPreprocessing`. They contain corresponding samples.

| Array | Shape | Meaning |
| --- | --- | --- |
| Raw `spectral_patches.npy` | `(N,H,W,C)` | Raw MIR patch spectra. |
| Preprocessed `spectral_patches_AsLS_SG.npy` | `(N,H,W,C)` | Baseline-corrected and smoothed MIR patch spectra. |
| `patch_labels.npy` | `(N,)` | One binary label per patch. |
| `wavenumbers_cm1.npy` | `(C,)` | Spectral channel coordinates. |
| `patch_index.csv` | N rows | Patch identifiers, class labels and spatial coordinates. |

`N` is the number of selected patches, `H` and `W` are their spatial dimensions (16 × 16 by default), and `C` is the number of spectral channels. Class `1` denotes an accepted IF-positive plaque patch; class `0` denotes a candidate-negative tissue patch, not proof of biological plaque absence. These are patch-level labels, not per-pixel ground truth. Positive patches may include surrounding tissue.

### Load and verify paired datasets

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd

raw_dir = Path("/path/to/raw_dataset")
pre_dir = Path("/path/to/preprocessed_dataset")

metadata = json.loads((pre_dir / "dataset_metadata.json").read_text())
X_raw = np.load(raw_dir / "spectral_patches.npy", mmap_mode="r")
X_pre = np.load(pre_dir / metadata["preprocessed_file"], mmap_mode="r")
y = np.load(raw_dir / "patch_labels.npy", allow_pickle=False)
axis = np.load(raw_dir / "wavenumbers_cm1.npy", allow_pickle=False)
index = pd.read_csv(raw_dir / "patch_index.csv")

assert X_raw.shape == X_pre.shape
assert len(X_raw) == len(y) == len(index)
assert X_raw.shape[-1] == len(axis)
np.testing.assert_array_equal(y, np.load(pre_dir / "patch_labels.npy"))
np.testing.assert_array_equal(axis, np.load(pre_dir / "wavenumbers_cm1.npy"))
pd.testing.assert_frame_equal(index, pd.read_csv(pre_dir / "patch_index.csv"))

print("Tensor shape:", X_raw.shape)
print("Positive:", int((y == 1).sum()))
print("Candidate-negative:", int((y == 0).sum()))
```

For comparative ML experiments, use identical training, validation and test partitions for the two representations. Group partitions by section or slide as appropriate for the study design; verify biological independence separately. Workflow 6 freezes the shared partitions and optional pixel supervision. The six workflows prepare datasets; they do not train or evaluate a classifier.

## Reproducibility and reruns

- Inspect each workflow's `run_status.json`, manifests and reports before consuming its outputs. A successful software run is not a substitute for inspection of scientific QC and registration metrics.
- Set `overwrite_existing: false` to protect existing outputs. Use new output directories for different parameter sets or explicitly enable overwrite after review. Workflows do not automatically invalidate downstream datasets when upstream selection or settings change.
- Workflow 3 must complete full spectral QC for the complete chain. Workflow 4 may report `partial_success` when optional diagnostics fail and continuation is enabled; inspect the report rather than treating this as unqualified success.
- Workflow 3 publishes optional patch overlays using `15_patch_overlays.partial`. Inspect any residual `.partial` or `.backup` directory before retrying; use the overlay-only API or CLI to regenerate figures without changing the existing dataset.
- Workflow 4 stages its tensor in `spectral_patches.partial.npy` during extraction. Workflows 5 and 6 stage their entire result directories using `.partial`. These workflows do not provide automatic resume from an interrupted run.
- Workflow 6 references existing hyperspectral patch tensors by absolute path. Preserve the source arrays and frozen outputs; source fingerprints and frozen output checksums detect changes. Use a new versioned output directory when changing the section list, patch labels or supervision. `reuse_dataset_dir` can reuse assignments for a new spectral representation after identity checks.
- Keep the annotated configuration, effective settings, source provenance and generated metadata with each experiment. All parameter documentation is maintained in the linked JSONC templates; the workflow implementations remain the authoritative source of validation and behavior.
- Run the package tests with `python -m pytest -q` after an installation or update. Synthetic tests do not require confidential experimental data.

[Back to overview](#workflow-overview)
