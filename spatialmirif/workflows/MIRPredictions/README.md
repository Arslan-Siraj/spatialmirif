# MIR prediction workflows

MIR-only deployment and analysis of new tissue sections, independent of IF images,
IF annotations, training patches, and evaluation reports. Training is outside
this workflow family. Existing IF-based workflows remain available separately.

| Workflow | Purpose | Status |
| --- | --- | --- |
| W1 | MIR tissue preparation | Implemented |
| W2 | Whole-tissue pretrained model inference and reusable probability reconstruction | Planned |
| W3 | Whole-section and tile-level predicted plaque spectral analysis | Planned |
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
