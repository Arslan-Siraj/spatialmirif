# SpatialMIRIF workflows

SpatialMIRIF organizes reproducible workflows by purpose. Each family has its own
documentation, annotated JSONC configuration templates and executable Python modules.
The workflows within each family can also be run individually using one configuration
file per step.

| Workflow family | Purpose | Documentation |
| --- | --- | --- |
| [MIRIFDatasetPreparation](MIRIFDatasetPreparation/) | IF-guided MIR dataset preparation: alignment, annotation, patches, spectra, preprocessing and frozen ML splits | [README](MIRIFDatasetPreparation/README.md) · [Configurations](MIRIFDatasetPreparation/configs/) |
| [MIRPredictions](MIRPredictions/) | MIR-only deployment of pretrained models, optional plaque analysis and LMD masks | [README](MIRPredictions/README.md) · [Configurations](MIRPredictions/configs/) |

```mermaid
flowchart TD
    A["Aligned MIR and IF images + MIR spectra"] --> B["MIRIFDatasetPreparation"]
    B --> C["Prepared datasets + frozen development/test splits"]
    C --> D["Model training outside SpatialMIRIF"]
    D --> E["Pretrained model + spectral metadata"]
    F["New MIR section (no IF required)"] --> G["MIRPredictions"]
    E --> G
    G --> H["Whole-tissue predictions"]
    H -.-> I["Optional tile-level plaque analysis"]
    H --> J["LMD extraction masks"]
```

## Choosing a workflow

- Use **MIRIFDatasetPreparation** when preparing IF-guided training or evaluation data.
  Its six steps prepare datasets but do not train models.
- Use **MIRPredictions** when applying an already trained model to a new MIR section.
  W1 (tissue preparation), W2 (prediction) and W4 (LMD mask) form the extraction
  pipeline; W3 (tile analysis) is optional.

## Shared conventions

The common [configuration reader](config_io.py) supports JSON and JSONC.
Keep shared algorithms outside the workflow families and put example configuration
files and family-specific documentation in the relevant family directory.
Add future workflow families as sibling packages, each with a README and configs/
directory. Update this index and the package-data declaration when adding a family.

## Compatibility

Existing Python imports and direct scripts at the old workflow module locations
remain supported through compatibility wrappers. New code should import from the
family-specific modules. The example templates formerly in workflows/configs/
now live in each family's configs/ directory; update paths to those templates.
Private configuration files stored elsewhere and existing data/output folders are
not moved. Relative data paths in copied or moved configurations must be checked
against the workflow's documented path-resolution rules.
