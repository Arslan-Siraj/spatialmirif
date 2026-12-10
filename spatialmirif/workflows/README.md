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

## Inputs

The public configuration uses nine explicit input files and one output directory.
The four dataset files come from Workflow 4: `spectral_patches_npy`,
`patch_labels_npy`, `wavenumbers_cm1_npy`, and `patch_index_csv`.
The four MIR annotation paths come from Workflow 3: `mir_positive_ids_nrrd`,
`mir_protected_nrrd`, `mir_eligible_tissue_nrrd`, `mir_measured_pixels_nrrd`.
`mir_reference_nrrd` is the aligned MIR reference. Paths are resolved relative to
the configuration file, unless absolute. The actual input filenames need not
match the standard output filenames. Old folder-based configurations are accepted
for migration and resolved internally to explicit filenames; mixed schemas fail.

## Final arrays (default AsLS + SG)

- `spectral_patches_AsLS_SG.npy` (full preprocessed N,Y,X,C cube, original order)
- `patch_mean_spectra_AsLS_SG.npy` (mean of all spatial pixels in each patch)
- `patch_labels.npy`, `wavenumbers_cm1.npy`, `patch_index.csv` (unchanged input metadata)
- `selected_patch_region_codes.npy` (small diagnostic masks, not a training cube)

The method tag is automatic: `AsLS_SG`, `AsLS`, `SG`, or `Raw` for the currently
implemented methods. The algorithm name and exact parameters are recorded in
`dataset_metadata.json`, `resolved_config.json` and `preprocessing_parameters.json`.
`dataset_metadata.json` provides `preprocessed_file` and `preprocessed_mean_file`.
Different parameter sets with the same method tag should use separate output directories.

The original raw dataset is unchanged. The optional `copy_raw_cube` and
`export_baseline_corrected` flags remain available, defaulting to false.
The second derivative is always conventional (not negative), calculated in RAM
for each patch. Its full pixel cube is never allocated on disk. Only selected
example derivative patches and per-patch derivative means are held in memory
for diagnostics. Raw and derivative mean NPY exports and selected ratio NPY
exports are removed. Numerical/contrast QC, regional spectral summaries and all
existing figures are retained, including the derivative and ratio images. No
second-derivative training cube is published; `derivative_file` is null.

## Safe execution

Results are written to `<output_dir>.partial` and published by renaming that
folder to `<output_dir>` on success. A pre-existing `.partial` or `.backup`
folder blocks execution rather than silently deleting it. If an earlier run
is still active, do not move or remove its files. Once it has stopped, inspect
its status and logs and archive the old staging directory, or choose a fresh
output directory. This is not a resume implementation. An existing complete
output is protected by `overwrite_existing: false`; use a new directory for
a comparison run. Existing outputs do not automatically migrate.

The original data stay in Workflow 4 by default; set `copy_raw_cube: true` for a self-contained training dataset. Keep separate output directories for different method configurations.
