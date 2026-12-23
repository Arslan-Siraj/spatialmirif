"""Compatibility entry point; use spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchSpectralPreprocessing."""
from importlib import import_module as _import_module
from pathlib import Path as _Path
import sys as _sys

if __name__ == "__main__" and not __package__:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

_impl = _import_module("spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchSpectralPreprocessing")

if __name__ == "__main__":
    raise SystemExit(_impl.main())

# Preserve public imports, including the original class and functions.
from spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchSpectralPreprocessing import *  # noqa: F403,E402

def __getattr__(name):
    return getattr(_impl, name)
