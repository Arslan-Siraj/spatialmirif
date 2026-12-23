"""Direct hyperspectral workflow tests using the public JSONC template."""
from pathlib import Path
import importlib.util
import json

MODULE = Path(__file__).resolve().parents[1] / "spatialmirif/workflows/MIRIFDatasetPreparation/MIRHyperspectralDataset.py"
CONFIG = Path(__file__).resolve().parents[1] / "spatialmirif/workflows/MIRIFDatasetPreparation/configs/config_MIR_hyperspectral_dataset.jsonc"
spec = importlib.util.spec_from_file_location("mir_hyperspectral", MODULE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_module_exports_class():
    assert hasattr(mod, "MIRHyperspectralDataset")
    assert callable(mod.MIRHyperspectralDataset.RunFromConfig)


def test_config_is_valid_and_matches_upstream_manifest():
    cfg = mod.read_config(CONFIG)
    assert cfg["sample_name"] == "example"
    assert cfg["paths"]["patch_manifest_csv"].endswith("balanced_positive_negative_manifest.csv")
    assert cfg["parameters"]["zarr_pooling"] == "None"


def test_check_only_does_not_execute_extraction(monkeypatch, capsys):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("extraction called")

    monkeypatch.setattr(mod, "extract_dataset", fail_if_called)
    assert mod.main(["--config-json", str(CONFIG), "--check-inputs"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert "inputs" in checked


def test_compatible_config_alias(capsys):
    assert mod.main(["--config", str(CONFIG), "--check-inputs"]) == 0


def test_missing_config_exits_nonzero(capsys):
    assert mod.main(["--config-json", str(CONFIG.parent / "missing.jsonc")]) == 1
    assert "ERROR" in capsys.readouterr().err
