# SpatialMIRIF workflows

SpatialMIRIF organizes reproducible workflows by purpose. Each family has its own
documentation, annotated JSONC configuration templates and executable Python modules.
The workflows within each family can also be run individually using one configuration
file per step.

| Workflow family | Purpose | Documentation |
| --- | --- | --- |
| [MIRIFDatasetPreparation](MIRIFDatasetPreparation/) | IF-guided MIR dataset preparation: alignment, annotation, patches, spectra, preprocessing and frozen ML splits | [README](MIRIFDatasetPreparation/README.md) · [Configurations](MIRIFDatasetPreparation/configs/) |
| [MIRPredictions](MIRPredictions/) | MIR-only deployment of pretrained models, optional plaque analysis and LMD masks | [README](MIRPredictions/README.md) · [Configurations](MIRPredictions/configs/) |
| [MIRIFValidation](MIRIFValidation/) | IF-guided whole-section validation of pretrained MIR models, plaque matching and tile reports | [README](MIRIFValidation/README.md) · [Configurations](MIRIFValidation/configs/) |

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
    B --> K["Projected IF tissue and plaque labels"]
    K --> L["MIRIFValidation"]
    E --> L
    L --> M["Whole-section IF correspondence and tile reports"]
```

## Choosing a workflow

- Use **MIRIFDatasetPreparation** when preparing IF-guided training or evaluation data.
  Its six steps prepare datasets but do not train models.
- Use **MIRPredictions** when applying an already trained model to a new MIR section.
  W1 (tissue preparation), W2 (prediction) and W4 (LMD mask) form the extraction
  pipeline; W3 (tile analysis) is optional.

- Use **MIRIFValidation** to compare pretrained model predictions against registered IF references on a section. It uses prepared IF masks and labels, not MIR-only deployment outputs.

## Workflow organization

Each workflow belongs to its corresponding workflow family.
Python implementations, annotated configuration templates,
and workflow-specific documentation are maintained together.

Import workflows from their respective family modules:

- `spatialmirif.workflows.MIRIFDatasetPreparation`
- `spatialmirif.workflows.MIRPredictions`
- `spatialmirif.workflows.MIRIFValidation`

Shared configuration parsing is provided by `config_io.py`.
