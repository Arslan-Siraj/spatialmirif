#!/usr/bin/env python3
"""Organize the SpatialMIRIF workflow families while preserving old Python entry points.

Run from the repository root:
    python organize_spatialmirif_workflows.py --dry-run
    python organize_spatialmirif_workflows.py
    python -m pytest -q

Alternatively pass --repo /path/to/spatialmirif, or --test to run pytest
after applying. Uses only Python's standard library. No data are processed.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

FAMILY = "MIRIFDatasetPreparation"
PRED = "MIRPredictions"
WF = Path("spatialmirif/workflows")
DATASET = {
    "MIRIFAlignmentQC": ("MIRIFAlignmentQCWorkflow", "config_MIR_IF_alignment_QC.jsonc"),
    "IFPositivePlaqueDetection": ("IFPositivePlaqueDetection", "config_IF_positive_plaques_workflow.jsonc"),
    "MIRPatchDataset": ("MIRPatchDataset", "config_MIR_patch_dataset.jsonc"),
    "MIRHyperspectralDataset": ("MIRHyperspectralDataset", "config_MIR_hyperspectral_dataset.jsonc"),
    "MIRPatchSpectralPreprocessing": ("MIRPatchSpectralPreprocessing", "config_MIR_patch_spectral_preprocessing.jsonc"),
    "MIRMLDatasetPreparation": ("MIRMLDatasetPreparation", "config_MIR_ML_dataset.jsonc"),
}
PREDICTIONS = {
    "MIRTissuePreparation": "config_MIR_tissue_preparation.jsonc",
    "MIRWholeTissuePrediction": "config_MIR_whole_tissue_prediction.jsonc",
    "MIRPlaqueTileAnalysis": "config_MIR_plaque_tile_analysis.jsonc",
    "MIRLMDExtractionMask": "config_MIR_LMD_extraction_mask.jsonc",
}
CONFIG_FAMILY = {v[1]: FAMILY for v in DATASET.values()} | {v: PRED for v in PREDICTIONS.values()}

OVERVIEW = """# SpatialMIRIF workflows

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
"""


def rewrite_refs(s: str) -> str:
    """Update old qualified module references and template paths."""
    for mod in DATASET:
        s = s.replace(f"spatialmirif.workflows.{mod}", f"spatialmirif.workflows.{FAMILY}.{mod}")
        s = s.replace(f"spatialmirif/workflows/{mod}.py", f"spatialmirif/workflows/{FAMILY}/{mod}.py")
    for config, family in CONFIG_FAMILY.items():
        s = s.replace(f"spatialmirif/workflows/configs/{config}", f"spatialmirif/workflows/{family}/configs/{config}")
    return s


def moved_source(s: str) -> str:
    # These are the only code changes in the six scientific workflow modules:
    # relative import depth, direct-script bootstrap, and documented paths.
    s = re.sub(r"(?m)^(\s*from )\.\.(?!\.)([A-Za-z_])", r"\1...\2", s)
    s = re.sub(r"(?m)^(\s*from )\.config_io\b", r"\1..config_io", s)
    s = re.sub(r"(__package__\s*=\s*['\"])spatialmirif\.workflows(['\"])", rf"\1spatialmirif.workflows.{FAMILY}\2", s)
    s = s.replace("Path(__file__).resolve().parents[2]", "Path(__file__).resolve().parents[3]")
    # Also catches _Path(__file__) since Path(...) is a substring.
    return rewrite_refs(s).replace("spatialmirif/workflows/configs/", f"spatialmirif/workflows/{FAMILY}/configs/")


def wrapper(mod: str) -> str:
    return f'''"""Compatibility entry point; use spatialmirif.workflows.{FAMILY}.{mod}."""
from importlib import import_module as _import_module
from pathlib import Path as _Path
import sys as _sys

if __name__ == "__main__" and not __package__:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

_impl = _import_module("spatialmirif.workflows.{FAMILY}.{mod}")

if __name__ == "__main__":
    raise SystemExit(_impl.main())

# Preserve public imports, including the original class and functions.
from spatialmirif.workflows.{FAMILY}.{mod} import *  # noqa: F403,E402

def __getattr__(name):
    return getattr(_impl, name)
'''


def plan(repo: Path):
    changes: dict[Path, bytes | None] = {}
    read = lambda p: (repo/p).read_text(encoding="utf-8")
    def put(p, s):
        changes[p] = s.encode("utf-8") if isinstance(s, str) else s
    def new(p, s):
        if (repo/p).exists():
            raise RuntimeError(f"Destination already exists: {p}; refusing to overwrite")
        put(p, s)
    def move(p, q):
        new(q, (repo/p).read_bytes())
        changes[p] = None

    if not (repo/"pyproject.toml").is_file() or tomllib.loads(read(Path("pyproject.toml")))["project"]["name"] != "spatialmirif":
        raise RuntimeError("Not the SpatialMIRIF repository root")
    if (repo/WF/FAMILY).exists():
        raise RuntimeError("MIRIFDatasetPreparation already exists. Review the current layout; no files changed.")
    if not (repo/WF/PRED/"README.md").is_file():
        raise RuntimeError("Expected updated MIRPredictions family and README")
    actual_configs = {p.name for p in (repo/WF/"configs").iterdir()}
    if actual_configs != set(CONFIG_FAMILY):
        raise RuntimeError(f"Unexpected shared config contents. Missing={set(CONFIG_FAMILY)-actual_configs}; extra={actual_configs-set(CONFIG_FAMILY)}. Move any extra files manually or extend the mapping.")

    for mod, (_, cfg) in DATASET.items():
        old = WF/f"{mod}.py"
        new(WF/FAMILY/f"{mod}.py", moved_source(read(old)))
        put(old, wrapper(mod))
        move(WF/"configs"/cfg, WF/FAMILY/"configs"/cfg)
    for mod, cfg in PREDICTIONS.items():
        if not (repo/WF/PRED/f"{mod}.py").is_file():
            raise FileNotFoundError(repo/WF/PRED/f"{mod}.py")
        move(WF/"configs"/cfg, WF/PRED/"configs"/cfg)

    init = read(WF/"__init__.py")
    # Keep root class exports untouched (via compatibility wrappers).
    new(WF/FAMILY/"__init__.py", init.replace("Reproducible section-level and multi-section workflows.", "IF-guided MIR dataset preparation workflows."))
    dataset_doc = rewrite_refs(read(WF/"README.md")).replace("from spatialmirif.workflows import", f"from spatialmirif.workflows.{FAMILY} import")
    dataset_doc = dataset_doc.replace("# spatialmirif workflows", "# MIR–IF dataset preparation workflows", 1)
    dataset_doc = dataset_doc.replace("(MIRPredictions/README.md)", "(../MIRPredictions/README.md)")
    for folder in ("qc", "segmentation", "patches", "MIRprocessing", "ml_dataset"):
        dataset_doc = dataset_doc.replace(f"](../{folder}/", f"](../../{folder}/")
    new(WF/FAMILY/"README.md", dataset_doc)
    put(WF/"README.md", OVERVIEW)
    pred_doc = read(WF/PRED/"README.md").replace("../configs/", "configs/").replace("(../README.md)", f"(../{FAMILY}/README.md)")
    put(WF/PRED/"README.md", rewrite_refs(pred_doc))

    # Update old paths in all existing test files (including direct-file loader tests).
    for p in sorted((repo/"tests").rglob("*.py")):
        rel = p.relative_to(repo)
        old = read(rel)
        updated = rewrite_refs(old)
        for mod in DATASET:
            updated = re.sub(rf"""(['"]workflows['"]\s*/\s*)(['"]{mod}\.py['"])""", rf"\1'{FAMILY}' / \2", updated)
        for mod in DATASET:
            cls = DATASET[mod][0]
            updated = re.sub(rf"from spatialmirif\.workflows import (?!\w*,){cls}\b", f"from spatialmirif.workflows.{FAMILY} import {cls}", updated)
        if updated != old:
            put(rel, updated)

    new(Path("tests/test_workflow_families.py"), REGRESSION_TEST)
    project = read(Path("pyproject.toml"))
    old_line = '"spatialmirif.workflows" = ["configs/*.json", "configs/*.jsonc"]'
    if project.count(old_line) != 1:
        raise RuntimeError("Unexpected package-data section. Update it manually before migration.")
    project = project.replace(old_line,
        '"spatialmirif.workflows" = ["README.md"]\n'
        f'"spatialmirif.workflows.{FAMILY}" = ["README.md", "configs/*.json", "configs/*.jsonc"]\n'
        f'"spatialmirif.workflows.{PRED}" = ["README.md", "configs/*.json", "configs/*.jsonc"]')
    put(Path("pyproject.toml"), project)
    root_readme = Path("README.md")
    if root_readme.is_file() or (repo/root_readme).is_file():
        old = read(root_readme)
        updated = rewrite_refs(old)
        if "spatialmirif/workflows/README.md" not in updated:
            updated = updated.rstrip() + "\n\n## Workflows\n\nSee the [workflow families](spatialmirif/workflows/README.md) for documentation, configurations and execution instructions.\n"
        if updated != old:
            put(root_readme, updated)
    return changes


REGRESSION_TEST = '''"""Regression tests for workflow organization and old import compatibility."""
import importlib
from importlib.resources import files
import subprocess
import sys
import pytest

DATASET = {
    "MIRIFAlignmentQC": ("MIRIFAlignmentQCWorkflow", "config_MIR_IF_alignment_QC.jsonc"),
    "IFPositivePlaqueDetection": ("IFPositivePlaqueDetection", "config_IF_positive_plaques_workflow.jsonc"),
    "MIRPatchDataset": ("MIRPatchDataset", "config_MIR_patch_dataset.jsonc"),
    "MIRHyperspectralDataset": ("MIRHyperspectralDataset", "config_MIR_hyperspectral_dataset.jsonc"),
    "MIRPatchSpectralPreprocessing": ("MIRPatchSpectralPreprocessing", "config_MIR_patch_spectral_preprocessing.jsonc"),
    "MIRMLDatasetPreparation": ("MIRMLDatasetPreparation", "config_MIR_ML_dataset.jsonc"),
}
PREDICTIONS = {
    "MIRTissuePreparation": "config_MIR_tissue_preparation.jsonc",
    "MIRWholeTissuePrediction": "config_MIR_whole_tissue_prediction.jsonc",
    "MIRPlaqueTileAnalysis": "config_MIR_plaque_tile_analysis.jsonc",
    "MIRLMDExtractionMask": "config_MIR_LMD_extraction_mask.jsonc",
}

@pytest.mark.parametrize("module,entry", DATASET.items())
def test_legacy_and_canonical_exports(module, entry):
    class_name, _ = entry
    root = importlib.import_module("spatialmirif.workflows")
    family = importlib.import_module("spatialmirif.workflows.MIRIFDatasetPreparation")
    canonical = importlib.import_module(f"{family.__name__}.{module}")
    legacy = importlib.import_module(f"{root.__name__}.{module}")
    cls = getattr(canonical, class_name)
    assert getattr(legacy, class_name) is cls
    assert getattr(root, class_name) is cls
    assert getattr(family, class_name) is cls
    assert callable(cls.RunFromConfig)

@pytest.mark.parametrize("family,templates", [
    ("MIRIFDatasetPreparation", [e[1] for e in DATASET.values()]),
    ("MIRPredictions", list(PREDICTIONS.values())),
])
def test_packaged_configuration_templates(family, templates):
    import json
    from spatialmirif.workflows.config_io import strip_jsonc_comments
    package = files(f"spatialmirif.workflows.{family}")
    assert package.joinpath("README.md").is_file()
    configs = package.joinpath("configs")
    assert {p.name for p in configs.iterdir() if p.name.endswith(".jsonc")} == set(templates)
    for name in templates:
        cfg = json.loads(strip_jsonc_comments(configs.joinpath(name).read_text(encoding="utf-8")))
        assert isinstance(cfg, dict) and cfg

@pytest.mark.parametrize("module", PREDICTIONS)
def test_prediction_public_api(module):
    mod = importlib.import_module(f"spatialmirif.workflows.MIRPredictions.{module}")
    assert callable(getattr(mod, module).RunFromConfig)

@pytest.mark.parametrize("module", [
    "spatialmirif.workflows.MIRHyperspectralDataset",
    "spatialmirif.workflows.MIRIFDatasetPreparation.MIRHyperspectralDataset",
])
def test_module_cli_help(module):
    result = subprocess.run([sys.executable, "-m", module, "--help"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "--config-json" in result.stdout
'''


def validate(repo, changes):
    for p, content in changes.items():
        if content is not None and p.suffix == ".py":
            ast.parse(content, filename=str(p))
        elif content is not None and p.suffix == ".toml":
            tomllib.loads(content.decode("utf-8"))
    ns = {}
    exec(compile((repo/WF/"config_io.py").read_bytes(), "config_io.py", "exec"), ns)
    for p, content in changes.items():
        if content is not None and p.suffix == ".jsonc":
            assert isinstance(json.loads(ns["strip_jsonc_comments"](content.decode("utf-8-sig"))), dict)


def apply(repo, changes):
    # Keep in-memory originals to roll back on I/O errors; no user data touched.
    originals = {p: (repo/p).read_bytes() if (repo/p).exists() else None for p in changes}
    applied = []
    try:
        for p, content in changes.items():
            dest = repo/p
            applied.append(p)
            if content is None:
                dest.unlink()
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
        (repo/WF/"configs").rmdir()
    except Exception:
        for p in reversed(applied):
            dest = repo/p
            if originals[p] is None:
                dest.unlink(missing_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(originals[p])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--test", action="store_true", help="Run the full pytest suite after applying.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        changes = plan(repo)
        validate(repo, changes)
        for p, content in changes.items():
            print(f"{'REMOVE' if content is None else 'EDIT' if (repo/p).exists() else 'ADD':6} {p}")
        if args.dry_run:
            print("Dry run passed; no files changed.")
            return 0
        apply(repo, changes)
        print("Migration applied. Review git status and git diff; all original config values preserved.")
        if args.test:
            return subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=repo)
        print("Next: python -m pytest -q")
        return 0
    except Exception as exc:
        print(f"Migration stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
