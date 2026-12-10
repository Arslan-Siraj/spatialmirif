# `spatialmirif` alignment QC execution: direct JSON execution

```powershell
python spatialmirif/workflows/MIRIFAlignmentQC.py `
  --config-json spatialmirif/workflows/configs/S1_N3_MIR_IF_alignment_QC.json `
  --check-inputs

python spatialmirif/workflows/MIRIFAlignmentQC.py `
  --config-json spatialmirif/workflows/configs/S1_N3_MIR_IF_alignment_QC.json
```

You can also call it from Python:

```python
from spatialmirif.workflows import MIRIFAlignmentQCWorkflow

result = MIRIFAlignmentQCWorkflow.RunFromConfig(
    r"spatialmirif/workflows/configs/config_MIR_IF_alignment_QC.json"
)

# TODO:
# will check later if need a files name directly for other workflow run after this? 
# so all-in-1 workflows might possible for each section
```

# `spatialmirif` IF-positive plaque detection: direct JSON execution

```powershell
python spatialmirif/workflows/IFPositivePlaqueDetection.py --config-json spatialmirif/workflows/configs/config_IF_positive_plaques_workflow.json --check-inputs
python spatialmirif/workflows/IFPositivePlaqueDetection.py --config-json spatialmirif/workflows/configs/config_IF_positive_plaques_workflow.json
```

You can also call it from Python:

```python
from spatialmirif.workflows import IFPositivePlaqueDetection
result = IFPositivePlaqueDetection.RunFromConfig(
    r'spatialmirif/workflows/configs/config_IF_positive_plaques.json'
)
print(result['counts']['final_accepted'])
# TODO:
# will check later if need a files name directly for other workflow run after this? 
# so all-in-1 workflows might possible for each section
```

# `spatialmirif` IF-positive/Negative patches extraction: direct JSON execution

```powershell
python spatialmirif/workflows/MIRPatchDataset.py --config-json spatialmirif/workflows/configs/config_MIR_patch_datasets.json --check-inputs
python spatialmirif/workflows/MIRPatchDataset.py --config-json spatialmirif/workflows/configs/config_MIR_patch_datasets.json
```

```python
from spatialmirif.workflows import MIRPatchDataset
result = MIRPatchDataset.RunFromConfig(
    r'spatialmirif/workflows/configs/config_MIR_patch_datasets.json'
)
```

# `spatialmirif` IF-positive/Negative hyperspectra extraction: direct JSON execution

```powershell
python spatialmirif/workflows/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/configs/config_MIR_hyperspectral_dataset.json --check-inputs
python spatialmirif/workflows/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/configs/config_MIR_hyperspectral_dataset.json
# Existing dataset only (no new extraction):
python spatialmirif/workflows/MIRHyperspectralDataset.py --config-json spatialmirif/workflows/configs/config_MIR_hyperspectral_dataset.json --mode figures-only
```

Or import after installing `spatialmirif`:

```python
from spatialmirif.workflows import MIRHyperspectralDataset
result = MIRHyperspectralDataset.RunFromConfig('spatialmirif/workflows/configs/config_MIR_hyperspectral_dataset.json')
```

# `spatialmirif` MIR Patch hyperspectra Preprocessing : direct JSON execution

```powershell
python spatialmirif/workflows/MIRPatchSpectralPreprocessing.py --config-json spatialmirif/workflows/configs/config_MIR_patch_spectral_preprocessing.json --check-inputs
python spatialmirif/workflows/MIRPatchSpectralPreprocessing.py --config-json spatialmirif/workflows/configs/config_MIR_patch_spectral_preprocessing.json
```

Or import after installing `spatialmirif`:

```python
from spatialmirif.workflows import MIRPatchSpectralPreprocessing
config = 'spatialmirif/workflows/configs/config_MIR_patch_spectral_preprocessing.json'
print(MIRPatchSpectralPreprocessing.CheckInputs(config))
result = MIRPatchSpectralPreprocessing.RunFromConfig(config)
```

- `preprocessing.baseline.method`: `AsLS` or `None`. Parameters for AsLS: `lam`, `p`, `niter`. The method registry is the extension point for a future RubberBand implementation in the core `BaselineCorrection` class. RubberBand is not currently available and an attempt to choose it raises an explicit error. The workflow does not claim support for the unimplemented TopHat/Median/Gaussian algorithms either.
- `preprocessing.smoothing.method`: `SavitzkyGolay` or `None`; set `window_length`, `polyorder`, `mode`. For `None`, remove method-specific parameters or use `{}`. Unknown keys fail rather than being ignored.
- `preprocessing.second_derivative`: `window_length`, `polyorder`, `mode`. **Always calculated**, including when either other method is disabled. Conventional d²A/dν² (not its negative) on the final preprocessed spectra using physical spectral spacing. No normalization. Intermediate arrays cast to chosen `dtype` before next operation, matching the tutorial's float32 pipeline. Requires finite, strictly monotonic and uniformly spaced spectral channels. No automatic resampling.
- `spectral_analysis`: number of diagnostic examples per class, seed, local Euclidean radius (3 px), number of valid central negative pixels (15 per patch), minimum region pixels (3), spectral zoom ranges, map wavenumbers, reference bands, individual spectra and standard deviation display. All valid target plaque pixels used. Local and remaining unlabelled tissue exclude other accepted IDs; default does not exclude other protected but unlabelled tissue, matching tutorial. Set `exclude_protected_surrounding: true` to exclude it. Regions with too few pixels are recorded but omitted from spectral means. Candidate-negative labels and unlabelled pixels are not proof of absence of plaque.
- `ratio_imaging`: mean numerator interval, nearest denominator channel, median half-width or percentiles (`median_half_width: null`), gamma, manual limits, denominator epsilon, common or per-patch contrast. Raw and processed maximum-offset ratios only. M is a separate common maximum per representation across the selected examples' valid pixels, not the full section. All valid pixels used, not only regional selections. Ratio values and audit metadata are saved; clipping affects display only.
- `output_options`: optional raw copy and baseline-corrected cube export, save/show figures, progress, per-positive and combined plots, figure formats and dpi. Default 600 dpi PNG/PDF matches tutorial; choose 300 dpi for lower memory and file size. Use `save_figures: false` to skip figure rendering (numerical diagnostic CSV/NPY outputs still generated). Default overwrite is false; with true, a successful run replaces the entire previous output directory. Never use an input directory as output. A failed run leaves a `.partial` directory for inspection and does not publish an incomplete dataset; inspect/remove or rename that directory before retrying. Previous output is preserved until new results are ready.

## Main outputs

- `spectral_patches_preprocessed.npy` and `spectral_patches_second_derivative.npy`, same `(N,H,W,C)` shape and row order as raw. Baseline-only and raw copies optional. All patch pixels processed regardless of annotation masks.
- Exact copies of labels, patch index and wavenumbers. Raw input path and chosen methods recorded in `dataset_metadata.json`. `resolved_config.json`, `preprocessing_parameters.json`, `execution_report.json`, `run_status.json`, `run.log`, per-patch QC, patch mean arrays.
- `selected_patches.csv`, `selected_patch_region_codes.npy` (0 excluded, 1 target, 2 local, 3 other accepted ID, 4 other unlabelled, 5 negative centre), regional pixel counts, selected and full-dataset spectral statistics, offset ratio arrays and contrast/QC CSVs with requested and actual spectral channels.
- `figures/`: whole-tissue example locations, single target pixel, region maps, individual positive patch spectral figures, combined positive patch zoom figures, group-level spectra (full range, 1500–1750, 1600–1700 by default), full-dataset means, spatial maps (raw, baseline corrected, preprocessed and second derivative), offset ratio comparison and positive plaque outline views. No standalone negative-patch spectral figures. Combined means equally weight patch means; shading is between-patch SD. Individual plots show within-region pixel SD.

The original data stay in Workflow 4 by default; set `copy_raw_cube: true` for a self-contained training dataset. Keep separate output directories for different method configurations.
