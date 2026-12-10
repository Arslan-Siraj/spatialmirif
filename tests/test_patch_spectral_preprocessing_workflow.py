"""Tests for MIRPatchSpectralPreprocessing using synthetic data."""

import importlib
import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


w = importlib.import_module(
    "spatialmirif.workflows.MIRPatchSpectralPreprocessing"
)


# ============================================================
# Synthetic hyperspectral dataset fixture
# ============================================================

@pytest.fixture
def dataset(tmp_path, monkeypatch):

    src = tmp_path / "raw"
    src.mkdir()

    patch = tmp_path / "patch"
    patch.mkdir()

    # Synthetic descending MIR spectral axis
    axis = np.arange(
        1800.0,
        1399.0,
        -4.0,
    )

    rng = np.random.default_rng(42)

    x = np.arange(len(axis))

    # Synthetic baseline and spectral absorption bands
    base = (
        0.2
        + 0.001 * x
        + 0.15 * np.exp(-((axis - 1630) / 18)**2)
        + 0.08 * np.exp(-((axis - 1466) / 12)**2)
    )

    # Two synthetic hyperspectral patches:
    # one positive and one candidate-negative
    X = (
        base[None, None, None, :]
        + rng.normal(
            0,
            0.002,
            (2, 16, 16, len(axis)),
        )
    ).astype("float32")

    np.save(
        src / "spectral_patches.npy",
        X,
    )

    np.save(
        src / "patch_labels.npy",
        [1, 0],
    )

    np.save(
        src / "wavenumbers_cm1.npy",
        axis,
    )

    # Synthetic patch manifest
    manifest = pd.DataFrame([
        dict(
            patch_id="pos",
            sample="S",
            label=1,
            x0=0,
            y0=0,
            x1=16,
            y1=16,
            source_if_label=7,
        ),
        dict(
            patch_id="neg",
            sample="S",
            label=0,
            x0=16,
            y0=0,
            x1=32,
            y1=16,
            source_if_label=np.nan,
        ),
    ])

    manifest.to_csv(
        src / "patch_index.csv",
        index=False,
    )

    # Create temporary annotation paths
    for name in w.ANNOTATIONS.values():

        p = patch / name

        p.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        p.touch()

    ref = tmp_path / "ref.nrrd"
    ref.touch()

    # Synthetic plaque IDs on MIR spatial grid
    ids = np.zeros(
        (16, 32),
        dtype=int,
    )

    # Target plaque: 9 pixels
    ids[6:9, 6:9] = 7

    # Additional plaque ID: 1 pixel
    ids[1, 1] = 8

    ann = {
        "reference": np.ones_like(ids, dtype=float),
        "ids": ids,
        "protected": ids > 0,
        "tissue": np.ones_like(ids, dtype=bool),
        "measured": np.ones_like(ids, dtype=bool),
    }

    # Replace annotation loading with synthetic annotations
    monkeypatch.setattr(
        w,
        "read_annotations",
        lambda cfg: ann,
    )

    # Synthetic workflow configuration
    config = {
        "sample_name": "S",
        "paths": {
            "input_dir": str(src),
            "patch_dataset_dir": str(patch),
            "mir_reference_nrrd": str(ref),
            "output_dir": str(tmp_path / "out"),
        },
        "output_options": {
            "save_figures": False,
            "show_progress": False,
            "dpi": 35,
            "figure_formats": ["png"],
        },
        "spectral_analysis": {
            "examples_per_class": 1,
            "max_individual_spectra": 2,
        },
    }

    path = tmp_path / "cfg.json"

    path.write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    return path, config, X, axis, ann


# ============================================================
# 1. Complete hyperspectral dataset export
# ============================================================

def test_full_export(dataset):

    path, cfg, X, axis, ann = dataset

    old = (
        Path(cfg["paths"]["input_dir"])
        / "spectral_patches.npy"
    )

    original = old.read_bytes()

    # Correct workflow class name
    report = w.MIRPatchSpectralPreprocessing.RunFromConfig(
        path
    )

    out = Path(report["output_dir"])

    assert report["status"] == "success"

    pre = np.load(
        out / "spectral_patches_preprocessed.npy"
    )

    d2 = np.load(
        out / "spectral_patches_second_derivative.npy"
    )

    # Spatial and spectral dimensions must remain unchanged
    assert pre.shape == d2.shape == X.shape

    assert np.isfinite(pre).all()
    assert np.isfinite(d2).all()

    # Verify conventional second derivative
    expected = w.SpectralDerivative.apply(
        pre,
        x_axis=axis,
        order=2,
        window_length=11,
        polyorder=3,
        negative=False,
    )

    np.testing.assert_allclose(
        d2,
        expected,
        rtol=1e-6,
        atol=1e-10,
    )

    # Verify original raw data are unchanged
    assert old.read_bytes() == original

    assert not (
        out / "spectral_patches.npy"
    ).exists()

    # Verify manifest preservation
    assert (
        out / "patch_index.csv"
    ).read_bytes() == (
        old.parent / "patch_index.csv"
    ).read_bytes()

    # Verify label preservation
    assert np.array_equal(
        np.load(out / "patch_labels.npy"),
        [1, 0],
    )

    # Verify spatial region codes
    codes = np.load(
        out / "selected_patch_region_codes.npy"
    )

    # 15 central candidate-negative pixels
    assert (codes[1] == 5).sum() == 15

    # 9 target plaque pixels
    assert (codes[0] == 1).sum() == 9

    # 1 additional plaque pixel
    assert (codes[0] == 3).sum() == 1

    # Other tissue and surrounding pixels
    assert (codes[0] == 4).any()
    assert (codes[0] == 2).any()

    status = json.loads(
        (out / "run_status.json").read_text(
            encoding="utf-8"
        )
    )

    assert status["status"] == "success"

    ratio_qc = pd.read_csv(
        out / "ratio_numerical_QC_Mean1626_1634_over_1466.csv"
    )

    assert len(ratio_qc) == 4

    # Existing successful outputs must be protected
    with pytest.raises(FileExistsError):

        w.run(path)


# ============================================================
# 2. Disabled and unsupported preprocessing methods
# ============================================================

def test_methods_none_and_invalid(dataset):

    path, cfg, X, axis, _ = dataset

    cfg["preprocessing"] = {
        "baseline": {
            "method": "None",
        },
        "smoothing": {
            "method": "None",
        },
    }

    path.write_text(
        json.dumps(cfg),
        encoding="utf-8",
    )

    settings = w.read_config(path)

    pre, d2 = w.process_batch(
        X[0],
        axis,
        settings,
    )

    # No baseline or smoothing must preserve raw values
    np.testing.assert_array_equal(
        pre,
        X[0],
    )

    # Second derivative must still be calculated
    assert d2.shape == pre.shape

    # RubberBand is currently unsupported
    cfg["preprocessing"]["baseline"]["method"] = (
        "RubberBand"
    )

    path.write_text(
        json.dumps(cfg),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="not implemented",
    ):

        w.read_config(path)


# ============================================================
# 3. Regional spatial pixel selection
# ============================================================

def test_region_partition(dataset):

    path, cfg, X, axis, ann = dataset

    a = w.read_config(path)["spectral_analysis"]

    m = w.region_masks(
        ann["ids"][:, :16],
        ann["tissue"][:, :16],
        ann["protected"][:, :16],
        1,
        7,
        a,
    )

    # Regions must not overlap
    assert not (
        m["target"] & m["local"]
    ).any()

    assert not (
        m["local"] & m["other_tissue"]
    ).any()

    # All synthetic valid pixels must belong to a region
    assert (
        m["target"]
        | m["local"]
        | m["other_tissue"]
        | m["other_ids"]
    ).all()

    # Candidate-negative patches cannot contain protected pixels
    with pytest.raises(
        ValueError,
        match="protected",
    ):

        w.region_masks(
            ann["ids"][:, :16],
            ann["tissue"][:, :16],
            ann["protected"][:, :16],
            0,
            None,
            a,
        )


# ============================================================
# 4. Input validation and workflow failure handling
# ============================================================

def test_check_only_and_failure(dataset):

    path, cfg, X, axis, ann = dataset

    # Correct workflow class name
    result = w.MIRPatchSpectralPreprocessing.CheckInputs(
        path
    )

    assert result["status"] == "inputs_validated"

    # Checking inputs must not create output dataset
    assert not Path(
        cfg["paths"]["output_dir"]
    ).exists()

    # Introduce an invalid synthetic spectrum
    X[0, 0, 0, 0] = np.nan

    np.save(
        Path(cfg["paths"]["input_dir"])
        / "spectral_patches.npy",
        X,
    )

    with pytest.raises(
        ValueError,
        match="pos",
    ):

        w.run(path)

    # Failed processing must not publish incomplete results
    assert not Path(
        cfg["paths"]["output_dir"]
    ).exists()

    partial_status = (
        Path(cfg["paths"]["output_dir"] + ".partial")
        / "run_status.json"
    )

    status = json.loads(
        partial_status.read_text(encoding="utf-8")
    )

    assert status["status"] == "failed"


# ============================================================
# 5. Automatic scientific figure generation
# ============================================================

def test_figures(dataset, monkeypatch):

    import matplotlib

    matplotlib.use(
        "Agg",
        force=True,
    )

    path, cfg, X, axis, _ = dataset

    cfg["output_options"]["save_figures"] = True

    path.write_text(
        json.dumps(cfg),
        encoding="utf-8",
    )

    result = w.run(path)

    out = Path(result["output_dir"])

    expected = [
        "03_positive_patch_01_full_range",
        "03_positive_patch_01_1500_1750",
        "03_positive_patch_01_1600_1700",
        "03_combined_positive_patches_1500_1750",
        "05_class_and_region_mean_spectra_1600_1700",
        "07_ratio_comparison_Mean1626_1634_over_1466",
        "08_positive_ratio_outline_Mean1626_1634_over_1466",
    ]

    for name in expected:

        figure_path = (
            out / "figures" / f"{name}.png"
        )

        assert figure_path.stat().st_size > 100


# ============================================================
# 6. Maximum-offset spectral ratio calculation
# ============================================================

def test_ratio_numerics(dataset):

    path, cfg, X, axis, _ = dataset

    c = w.read_config(path)

    examples = [
        dict(
            raw=X[i],
            pre=X[i] * 2,
            valid=np.ones(
                X.shape[1:3],
                dtype=bool,
            ),
            label=1-i,
            patch_id=str(i),
        )
        for i in range(2)
    ]

    ratios, audit, contrast, tag, label = (
        w.compute_ratios(
            axis,
            examples,
            c,
        )
    )

    # Independently calculate the expected ratio
    ni = (
        (axis >= 1626)
        & (axis <= 1634)
    )

    di = np.argmin(
        np.abs(axis - 1466)
    )

    n = X[..., ni].mean(
        axis=-1,
        dtype=float,
    )

    d = X[..., di].astype(float)

    M = n.max()

    exp = np.divide(
        n - M,
        d - M,
        out=np.full(
            n.shape,
            np.nan,
        ),
        where=np.abs(d - M) > 1e-8,
    )

    np.testing.assert_allclose(
        np.stack(ratios["raw"][0]),
        exp,
        equal_nan=True,
    )

    # Maximum-offset ratios must be invariant to uniform
    # positive multiplicative scaling
    np.testing.assert_allclose(
        ratios["raw"][0],
        ratios["pre"][0],
        equal_nan=True,
    )


# ============================================================
# 7. Synthetic NRRD geometry validation
# ============================================================

def test_real_geometry_if_available(tmp_path):

    sitk = pytest.importorskip("SimpleITK")

    # Artificial reference image
    ref = sitk.GetImageFromArray(
        np.zeros(
            (16, 32),
            dtype=np.float32,
        )
    )

    ref.SetSpacing(
        (0.005, 0.005)
    )

    ref.SetOrigin(
        (1.0, 2.0)
    )

    path = tmp_path / "ref.nrrd"

    sitk.WriteImage(
        ref,
        str(path),
    )

    # Artificial annotations with identical geometry
    for name in w.ANNOTATIONS.values():

        p = tmp_path / name

        p.parent.mkdir(
            exist_ok=True,
            parents=True,
        )

        sitk.WriteImage(
            ref,
            str(p),
        )

    cfg = {
        "paths": {
            "mir_reference_nrrd": str(path),
            "patch_dataset_dir": str(tmp_path),
        },
    }

    assert w.read_annotations(
        cfg
    )["ids"].shape == (16, 32)

    # Deliberately introduce inconsistent spatial geometry
    bad = sitk.Image(ref)

    bad.SetOrigin(
        (0.0, 0.0)
    )

    sitk.WriteImage(
        bad,
        str(
            tmp_path
            / w.ANNOTATIONS["ids"]
        ),
    )

    with pytest.raises(
        ValueError,
        match="GetOrigin",
    ):

        w.read_annotations(cfg)


# ============================================================
# 8. Conventional second derivative and batch invariance
# ============================================================

def test_signed_second_derivative_and_batch_invariance(
    dataset,
):

    path, cfg, X, axis, _ = dataset

    cfg["preprocessing"] = {
        "baseline": {
            "method": "None",
        },
        "smoothing": {
            "method": "None",
        },
        "dtype": "float64",
    }

    path.write_text(
        json.dumps(cfg),
        encoding="utf-8",
    )

    c = w.read_config(path)

    # Analytical quadratic spectrum
    # Its conventional second derivative is exactly +2
    data = np.broadcast_to(
        (axis - 1600.0)**2,
        (4, len(axis)),
    ).copy()

    pre, d2 = w.process_batch(
        data,
        axis,
        c,
    )

    np.testing.assert_array_equal(
        pre,
        data,
    )

    np.testing.assert_allclose(
        d2,
        2.0,
        rtol=0,
        atol=1e-8,
    )

    # Processing each spectrum individually must produce
    # the same result as processing the batch
    individual_d2 = np.concatenate([
        w.process_batch(
            data[i:i+1],
            axis,
            c,
        )[1]

        for i in range(len(data))
    ])

    np.testing.assert_allclose(
        d2,
        individual_d2,
        atol=1e-10,
    )


# ============================================================
# 9. Numerical preprocessing parity and optional exports
# ============================================================

def test_notebook_parity_and_optional_exports(dataset):

    path, cfg, X, axis, _ = dataset

    cfg["output_options"].update(
        copy_raw_cube=True,
        export_baseline_corrected=True,
    )

    path.write_text(
        json.dumps(cfg),
        encoding="utf-8",
    )

    c = w.read_config(path)

    result = w.run(path)

    out = Path(result["output_dir"])

    # Independently apply the core preprocessing algorithms
    bc = w.BaselineCorrection.apply(
        X[0],
        strategy="AsLS",
        lam=1e5,
        p=0.01,
        niter=20,
    ).astype("float32")

    sg = w.SpectralSmoothing.apply(
        bc,
        strategy="SavitzkyGolay",
        window_length=7,
        polyorder=2,
    ).astype("float32")

    d2 = w.SpectralDerivative.apply(
        sg,
        x_axis=axis,
        order=2,
        window_length=11,
        polyorder=3,
        negative=False,
    ).astype("float32")

    # Baseline-corrected spectra
    np.testing.assert_array_equal(
        np.load(
            out / "spectral_patches_baseline_corrected.npy"
        )[0],
        bc,
    )

    # Baseline-corrected and smoothed spectra
    np.testing.assert_array_equal(
        np.load(
            out / "spectral_patches_preprocessed.npy"
        )[0],
        sg,
    )

    # Conventional second derivative
    np.testing.assert_array_equal(
        np.load(
            out / "spectral_patches_second_derivative.npy"
        )[0],
        d2,
    )

    # Optional copy of original raw hyperspectral dataset
    np.testing.assert_array_equal(
        np.load(
            out / "spectral_patches.npy"
        ),
        X,
    )

    assert "COMPLETE" in (
        out / "run.log"
    ).read_text(
        encoding="utf-8"
    )

    metadata = json.loads(
        (out / "dataset_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(
        metadata["source_files"]
    ) == 9