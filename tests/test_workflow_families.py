"""Regression tests for the SpatialMIRIF workflow families."""

import importlib
from importlib.resources import files
import json
import subprocess
import sys

import pytest

from spatialmirif.workflows.config_io import strip_jsonc_comments


DATASET = {
    "MIRIFAlignmentQC": (
        "MIRIFAlignmentQCWorkflow",
        "config_MIR_IF_alignment_QC.jsonc",
    ),
    "IFPositivePlaqueDetection": (
        "IFPositivePlaqueDetection",
        "config_IF_positive_plaques_workflow.jsonc",
    ),
    "MIRPatchDataset": (
        "MIRPatchDataset",
        "config_MIR_patch_dataset.jsonc",
    ),
    "MIRHyperspectralDataset": (
        "MIRHyperspectralDataset",
        "config_MIR_hyperspectral_dataset.jsonc",
    ),
    "MIRPatchSpectralPreprocessing": (
        "MIRPatchSpectralPreprocessing",
        "config_MIR_patch_spectral_preprocessing.jsonc",
    ),
    "MIRMLDatasetPreparation": (
        "MIRMLDatasetPreparation",
        "config_MIR_ML_dataset.jsonc",
    ),
}

PREDICTIONS = {
    "MIRTissuePreparation":
        "config_MIR_tissue_preparation.jsonc",
    "MIRWholeTissuePrediction":
        "config_MIR_whole_tissue_prediction.jsonc",
    "MIRPlaqueTileAnalysis":
        "config_MIR_plaque_tile_analysis.jsonc",
    "MIRLMDExtractionMask":
        "config_MIR_LMD_extraction_mask.jsonc",
}


@pytest.mark.parametrize("module,entry", DATASET.items())
def test_dataset_public_api(module, entry):
    class_name, _ = entry

    root = importlib.import_module(
        "spatialmirif.workflows"
    )

    family = importlib.import_module(
        "spatialmirif.workflows.MIRIFDatasetPreparation"
    )

    canonical = importlib.import_module(
        f"{family.__name__}.{module}"
    )

    cls = getattr(canonical, class_name)

    assert getattr(root, class_name) is cls
    assert getattr(family, class_name) is cls
    assert callable(cls.RunFromConfig)


@pytest.mark.parametrize("family,templates", [
    (
        "MIRIFDatasetPreparation",
        [entry[1] for entry in DATASET.values()],
    ),
    (
        "MIRPredictions",
        list(PREDICTIONS.values()),
    ),
    ("MIRIFValidation", ["config_MIR_IF_plaque_correspondence.jsonc"]),
])
def test_packaged_configuration_templates(family, templates):

    package = files(f"spatialmirif.workflows.{family}")

    assert package.joinpath("README.md").is_file()

    configs = package.joinpath("configs")

    assert {
        p.name
        for p in configs.iterdir()
        if p.name.endswith(".jsonc")
    } == set(templates)

    for name in templates:
        cfg = json.loads(
            strip_jsonc_comments(
                configs.joinpath(name).read_text(
                    encoding="utf-8"
                )
            )
        )

        assert isinstance(cfg, dict) and cfg


@pytest.mark.parametrize("module", PREDICTIONS)
def test_prediction_public_api(module):

    mod = importlib.import_module(
        f"spatialmirif.workflows.MIRPredictions.{module}"
    )

    assert callable(getattr(mod, module).RunFromConfig)


def test_module_cli_help():

    module = (
        "spatialmirif.workflows."
        "MIRIFDatasetPreparation.MIRHyperspectralDataset"
    )

    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "--config-json" in result.stdout

def test_validation_public_api():
    from spatialmirif.workflows import MIRIFPlaqueCorrespondence
    from spatialmirif.workflows.MIRIFValidation import MIRIFPlaqueCorrespondence as family
    assert family is MIRIFPlaqueCorrespondence
    assert callable(family.RunFromConfig)
