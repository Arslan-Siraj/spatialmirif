# MIRIFValidation

**MIRIFPlaqueCorrespondence** compares pretrained MIR model predictions with registered IF plaque references on an entire section. It uses the curated tissue and labels from MIRIFDatasetPreparation, not MIR-only deployment outputs. No training or new IF annotation is performed.

```mermaid
flowchart TD
    A["Original MIR Zarr + INFO + native MIR reference"] --> C["Measured projected IF tissue"]
    B["Dataset preparation: W2 native IF and W3 projected tissue/IDs"] --> C
    D["Trusted checkpoints + training spectral recipe"] --> E["Lazy spatial reads and parallel preprocessing"]
    C --> E
    E --> F["Archived fold/patch probabilities + spectral cache"]
    F --> G["Select Mean, Hann or Max"]
    G --> H["Threshold + global radius filter"]
    B --> I["IF correspondence and one-to-one matching"]
    H --> I
    I --> J["Whole-section figures and one folder per selected tile"]
    F -. "Reuse without inference" .-> G
```

## Individual inputs

Relative paths are resolved from the JSONC file location. Zarr is the only acquisition directory. Select the actual aligned native IF image used by W2/W3, not simply any refined image.

| Configuration key | Source |
|---|---|
| mir_zarr, mir_info, mir_reference_nrrd | Original MIR acquisition and aligned 1650 image |
| if_display_nrrd | Actual IF image used in dataset W2/W3 (read their effective configurations) |
| if_native_ids_nrrd (optional) | W2 FINAL_positive_plaques/<sample>_IF_positive_plaques_original_IDs.nrrd |
| if_native_tissue_nrrd (optional) | W2 15_negative_protection/analysis_tissue.nrrd |
| if_mir_ids_nrrd | W3 11_annotations/MIR_positive_plaque_original_IDs.nrrd |
| if_mir_tissue_nrrd | W3 04_tissue_projection/MIR_eligible_tissue_before_candidate_protection.nrrd |
| measured_mask_nrrd | W3 12_spectral_QC/MIR_spectrum_measured_pixels.nrrd |
| protected_regions_nrrd (optional) | W3 11_annotations/MIR_all_protected_regions.nrrd; only excludes uncertain locations from background references |
| model_definition_py, model_wavenumbers_npy, checkpoints, preprocessing_metadata_json | Original trusted training artifacts; the report requires AsLS + Savitzky–Golay |
| output_root | Parent of new settings-tagged result folders |

Supply native IF IDs and tissue for exact original contours and tile numbering. The inferred domain is IF-derived eligible tissue intersected with measured/finite spectra. No additional border erosion is applied. The model never reads IF intensities or plaque labels. Missing patch context is treated as normalized zero by the shared inference engine. The cache may include measured context immediately outside eligible tissue.

## Run

Copy [config_MIR_IF_plaque_correspondence.jsonc](configs/config_MIR_IF_plaque_correspondence.jsonc) and edit its paths. Use a PyTorch installation matched to your CPU/CUDA driver; install the inference dependencies as needed with pip install -e ".[inference]". Only enable trusted_model_files for your own verified architecture and checkpoints.

```python
from spatialmirif.workflows.MIRIFValidation.MIRIFPlaqueCorrespondence import MIRIFPlaqueCorrespondence
result = MIRIFPlaqueCorrespondence.RunFromConfig("config_MIR_IF_plaque_correspondence.jsonc")
print(result)
```

```bash
python -m spatialmirif.workflows.MIRIFValidation.MIRIFPlaqueCorrespondence --config-json config_MIR_IF_plaque_correspondence.jsonc --check-inputs
python -m spatialmirif.workflows.MIRIFValidation.MIRIFPlaqueCorrespondence --config-json config_MIR_IF_plaque_correspondence.jsonc
```

## Settings

- **inference**: device "auto" selects CUDA when available, otherwise CPU. Patch size 16, stride 8 and 213 channels must match model/acquisition. CPU workers, preprocess batch/group, row block and max read pixels control bounded lazy/parallel preprocessing. Training baseline and smoothing parameters come from the supplied recipe, not from validation slides.
- **reconstruction**: one method per run (mean, hann, max). Defaults: Hann alpha 0.5, floor 0.001, threshold 0.70, minimum equivalent radius 5 µm, 4-neighbour connectivity. Max order is either ensemble_then_spatial or spatial_then_ensemble; it does not affect Mean/Hann.
- **analysis**: default strict matching requires 50% coverage of the IF reference by one retained component and IoU ≥ 0.10, complete objects on the evaluation domain, with maximum-cardinality one-to-one assignment and IoU tie-break. Equivalent radius is calculated from native MIR area. Background regions are sampled from low-score measured tissue away from predictions, IF annotations and optional protected regions; they are not verified negative labels.
- **reports**: tile_selection is all, random (up to three, one per available left/center/right spatial region), or ids with tile_ids. Random seed fixes selection; tile IDs are unchanged. Format is pdf, png or both. Default tile size 160 IF pixels. save_detail_files enables auxiliary CSV/NPZ/bitmap exports, off by default. save_nrrd controls reconstructed map/mask export. Figure generation is sequential and closes figures/PDFs per tile; inference and spectral preprocessing use the existing bounded parallel backend.
- Whole-field MIR ratio uses raw-offset mean(1626, 1630, 1634)/1466 cm⁻¹, with fixed global contrast applied before cropping. Normalized negative second derivative uses minus the mean SG second derivative at those bands divided by integrated corrected absorbance from 1600–1700 cm⁻¹, on valid preprocessed tissue. The derivative display is computed in bounded row blocks from disk-backed data.

## Reuse

Set prediction_mode to reuse and reuse.files_json to a previous run's reuse_individual_files.json. Alternatively supply the ten individual archive file paths under reuse. Keep the same source tissue/reference, stride, patch size, model class and channel count. Existing notebook archives with IF-guided provenance are accepted. Model files and raw Zarr are not read during reuse; archive integrity and source-domain hashes are checked. Threshold, method, radius, report format and tile selection can be changed without inference. Changed source tissue, stride or training artifacts require a new inference run. A new results directory is always created.

## Outputs

```text
<output_root>/<sample>_<model>_<method>_.../
  run_status.json
  settings.json
  reuse_individual_files.json
  prediction_archive/          # new mode only; preserve for reuse
  input_contract/              # IF-derived adapter for shared engine (new only)
  section_summary.csv
  matched_pair_spectral_metrics.csv
  radius_stratified_IF_recovery.csv
  tile_coordinates.csv
  three_report_tile_summary.csv
  ... whole-section overlays, diagnostic figures and optional NRRD maps
  tile_reports/
    Tile_001/
      01_Tile_group_spectra.pdf
      02_Individual_retained_plaques.pdf
      03_Individual_small_plaques.pdf
    Tile_002/
      ...
```

PDFs are multipage **per tile**, not combined across tiles. Retained or small-object pages are omitted when that category is empty. PNG mode writes figures per page in the same tile directories. All scientific calculations use native MIR pixels, with only display maps resampled to IF geometry. Tile selection changes tile reporting only, not section-wide inference or correspondence.

## Interpretation

This analysis is descriptive MIR–IF correspondence, not an automatic declaration of independent test performance. IF is a reference modality, not exhaustive ground truth. Report projected-reference coverage separately from recovery. For independent evaluation, freeze the trained model and analysis rule and use sections held out from training/tuning. The whole-section diagnostic includes coverage, total vs largest-component recovery, size-stratified matching/recovery, and paired equivalent radius with IoU.
