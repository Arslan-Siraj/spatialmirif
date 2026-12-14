"""Generate quantitative MIR band and ratio images on a declared reference grid.

Spectral arithmetic uses the existing SpatialData/Dask reader backend. Reference
geometry is assigned without registration, interpolation, flipping or rotation.
The caller must ensure that reference and source have identical pixel ordering.
PNG/PDF contrast settings never modify the quantitative float32 NRRD.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def _select_band(axis, band, max_distance_cm1=None):
    """Scalar: nearest channel; pair: inclusive interval, all channels."""
    axis = np.asarray(axis, dtype=float)
    if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all():
        raise ValueError("Invalid wavenumber axis")
    if np.unique(axis).size != axis.size:
        raise ValueError("Duplicate wavenumbers are ambiguous")
    if max_distance_cm1 is not None:
        max_distance_cm1 = float(max_distance_cm1)
        if not np.isfinite(max_distance_cm1) or max_distance_cm1 < 0:
            raise ValueError("max_distance_cm1 must be finite and nonnegative")
    requested = np.asarray(band, dtype=float)
    if not np.isfinite(requested).all():
        raise ValueError("Nonfinite requested wavenumber")
    if requested.ndim == 0:
        center = float(requested)
        if not axis.min() <= center <= axis.max():
            raise ValueError(f"Requested {center:g} outside spectral range")
        i = int(np.argmin(np.abs(axis - center)))
        if max_distance_cm1 is not None and abs(axis[i] - center) > max_distance_cm1:
            raise ValueError(f"No channel within tolerance of {center:g} cm^-1")
        return np.array([i]), center
    if requested.shape != (2,):
        raise ValueError("Specify one wavenumber or a (lower, upper) range")
    lo, hi = sorted(requested.tolist())
    if lo < axis.min() or hi > axis.max():
        raise ValueError(f"Band [{lo:g}, {hi:g}] outside spectral range")
    indices = np.flatnonzero((axis >= lo) & (axis <= hi))
    if not indices.size:
        raise ValueError(f"No measured channels in [{lo:g}, {hi:g}] cm^-1")
    return indices, [lo, hi]


def _tag(band):
    def number(x):
        return format(float(x), ".12g").replace("-", "m").replace(".", "p").replace("+", "p")
    if np.isscalar(band):
        return number(band)
    return "Mean" + "_".join(number(x) for x in band)


def _safe_ratio(numerator, denominator, epsilon=1e-8, offset=0.0):
    import dask.array as da
    epsilon, offset = float(epsilon), float(offset)
    if not np.isfinite(epsilon) or epsilon < 0 or not np.isfinite(offset):
        raise ValueError("epsilon must be nonnegative and offset finite")
    n, d = numerator + offset, denominator + offset
    valid = da.isfinite(n) & da.isfinite(d) & (da.fabs(d) > epsilon)
    # Avoid evaluating division by zero even in masked locations.
    result = da.where(valid, n, 0.0) / da.where(valid, d, 1.0)
    return da.where(valid & da.isfinite(result), result, np.nan)


def _contrast(image, vmin=None, vmax=None, gamma=1.0, percentiles=(2, 98)):
    """Calculate contrast only from finite quantitative pixels."""
    valid = np.asarray(image)[np.isfinite(image)].astype(np.float64)
    if not valid.size:
        raise ValueError("No valid finite pixels available for display/QC")
    p0, p1 = map(float, percentiles)
    gamma = float(gamma)
    if not 0 <= p0 < p1 <= 100 or not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Invalid percentiles or gamma")
    a, b = np.percentile(valid, [p0, p1])
    low = float(a if vmin is None else vmin)
    high = float(b if vmax is None else vmax)
    if low == high and vmin is None and vmax is None:
        delta = max(abs(low) * 1e-6, 1e-6)
        low, high = low - delta, high + delta
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Display limits must be finite and vmin < vmax")
    p = np.percentile(valid, [1, 2, 5, 25, 50, 75, 95, 98, 99])
    return {
        "valid_pixels": int(valid.size),
        "invalid_pixels": int(np.asarray(image).size - valid.size),
        "minimum": float(valid.min()), "maximum": float(valid.max()),
        "mean": float(valid.mean()), "std": float(valid.std()),
        **{f"p{k:02d}": float(v) for k, v in zip([1, 2, 5, 25, 50, 75, 95, 98, 99], p)},
        "display_percentiles": [p0, p1], "display_vmin": low,
        "display_vmax": high, "gamma": gamma,
        "fraction_below_vmin": float(np.mean(valid < low)),
        "fraction_above_vmax": float(np.mean(valid > high)),
    }


def _geometry(image):
    return {"size": list(image.GetSize()), "origin": list(image.GetOrigin()),
            "spacing": list(image.GetSpacing()), "direction": list(image.GetDirection())}


def _check_same_grid(image, reference):
    if image.GetDimension() != reference.GetDimension() or image.GetSize() != reference.GetSize():
        raise ValueError("Image and reference dimensions/sizes differ")
    for key in ("GetOrigin", "GetSpacing", "GetDirection"):
        if not np.allclose(getattr(image, key)(), getattr(reference, key)(), rtol=0, atol=1e-8):
            raise ValueError(f"Image and reference differ in {key}; no implicit resampling")


def _save_figures(array, png, pdf, qc, *, cmap, background, dpi, figure_width, spacing):
    # An explicit noninteractive canvas also works on headless Linux servers.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps
    from matplotlib.colors import PowerNorm

    h, w = array.shape
    ratio = (h * spacing[1]) / (w * spacing[0])
    fig = Figure(figsize=(figure_width, figure_width * ratio), dpi=dpi, frameon=False)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    cm = colormaps[cmap].copy()
    cm.set_bad(background)
    ax.imshow(np.ma.masked_invalid(array), cmap=cm,
              norm=PowerNorm(qc["gamma"], vmin=qc["display_vmin"], vmax=qc["display_vmax"], clip=True),
              interpolation="nearest", origin="upper", aspect="auto", rasterized=True)
    ax.set_axis_off()
    for path in (png, pdf):
        fig.savefig(path, dpi=dpi, bbox_inches=None, pad_inches=0, facecolor="white")
    fig.clear()


class SpectralRatioImaging:
    """Band/ratio image generation using existing SpatialData-backed MIR readers.

    Parameters
    ----------
    source : path or reader
        Historical raw MIR Zarr (hypercube, wvnm), vector spectral NRRD, or
        existing ZarrSpectrumReader/NRRDSpectrumReader instance.
    reference_nrrd : path, optional
        Any NRRD defining the same ordered XY pixel grid. Only its header is
        read. Optional; otherwise use the reader geometry (including INFO spacing).
        When supplied, its complete geometry takes precedence over reader/INFO
        geometry, even when origin, spacing or direction differ.
        An explicit reference asserts pixel-for-pixel correspondence; this
        class does not establish that correspondence through registration.
    """

    def __init__(self, source, output_dir, reference_nrrd=None, *,
                 info_path=None, x_axis=None, overwrite=False,
                 pz=None):
        import dask.array as da
        import SimpleITK as sitk
        from ..io import ZarrSpectrumReader, NRRDSpectrumReader
        from ..spatial.backend import _affine_from_sitk
        from spatialdata.transformations import Affine

        if hasattr(source, "GetSpatialData") and hasattr(source, "GetXAxis"):
            self.reader = source
        else:
            path = Path(source).expanduser().resolve()
            if path.suffix.lower() == ".nrrd":
                self.reader = NRRDSpectrumReader(path, x_axis=x_axis)
            else:
                self.reader = ZarrSpectrumReader(path, info_path=info_path, pz=pz,
                    normalization="None", pooling="None", image_normalization="None")
        self.reference_path = (Path(reference_nrrd).expanduser().resolve()
                               if reference_nrrd is not None else None)
        self.geometry_source = "reference_nrrd" if self.reference_path else "reader"
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.overwrite = bool(overwrite)
        source_path = Path(self.reader.path()).expanduser().resolve()
        if source_path.is_dir() and (self.output_dir == source_path or source_path in self.output_dir.parents):
            raise ValueError("Output directory must not be inside the source Zarr store")
        self.source_sdata = self.reader.GetSpatialData()
        self.axis = np.asarray(self.reader.GetXAxis(), dtype=np.float64)
        source_image = self.source_sdata.images["mir_raw"]
        if "z" in source_image.dims:
            if source_image.sizes["z"] != 1:
                raise ValueError("Only 2D and singleton-Z MIR sections are supported")
            source_image = source_image.isel(z=0, drop=True)
        self.cube = da.asarray(source_image.transpose("c", "y", "x").data)
        if self.cube.shape[0] != self.axis.size:
            raise ValueError("Spectral channels and wavenumber axis disagree")
        self.shape = tuple(map(int, self.cube.shape[1:]))
        if self.reference_path is not None:
            ref = sitk.ImageFileReader()
            ref.SetFileName(str(self.reference_path))
            ref.ReadImageInformation()
        else:
            # Never invent a physical spacing when the reader cannot supply it.
            spacing = tuple(map(float, self.reader.GetSpacing()))
            origin = tuple(map(float, self.reader.GetOrigin()))
            direction = tuple(map(float, self.reader.GetDirection()))
            dim = len(spacing)
            if dim not in (2, 3) or len(origin) != dim or len(direction) != dim**2:
                raise ValueError("Incomplete source geometry; supply reference_nrrd")
            if not np.all(np.isfinite(spacing + origin + direction)) or min(spacing) <= 0:
                raise ValueError("Invalid source geometry")
            size = list(self.shape[::-1]) + ([1] if dim == 3 else [])
            ref = sitk.Image(size, sitk.sitkUInt8)
            ref.SetSpacing(spacing)
            ref.SetOrigin(origin)
            ref.SetDirection(direction)
        self.reference = ref
        self.geometry_metadata = {
            "geometry_source": self.geometry_source,
            "reference_nrrd": str(self.reference_path) if self.reference_path else None,
            "reader_info_path": str(self.reader.info_path) if getattr(self.reader, "info_path", None) else None,
            "geometry": _geometry(ref),
            "geometry_policy": ("Explicit reference NRRD header overrides reader/INFO geometry; "
                                "caller asserts identical pixel ordering; no resampling or rotation"
                                if self.reference_path else
                                "Native reader geometry from source metadata or INFO spacing; "
                                "no resampling or rotation"),
        }
        dim = ref.GetDimension()
        if dim not in (2, 3) or (dim == 3 and ref.GetSize()[2] != 1):
            raise ValueError("Reference must be 2D or singleton-Z 3D")
        if tuple(ref.GetSize()[:2]) != self.shape[::-1]:
            raise ValueError(f"Reference XY size {ref.GetSize()[:2]} does not match MIR {self.shape[::-1]}")
        affine = _affine_from_sitk(ref.GetSpacing(), ref.GetOrigin(), ref.GetDirection())
        axes = ("x", "y") if dim == 2 else ("x", "y", "z")
        self._transformation = {"sample_mm": Affine(affine, input_axes=axes, output_axes=axes)}
        self.valid = np.asarray(self.reader.GetMaskArray(), dtype=bool)
        if self.valid.ndim == 3 and self.valid.shape[0] == 1:
            self.valid = self.valid[0]
        if self.valid.shape != self.shape:
            raise ValueError("Reader valid mask has incompatible shape")
        self.tissue_mask = None
        self.tissue_metadata = None
        self._images = {}
        self._metadata = {}

    def GetGeometry(self):
        """Return a detached report of the effective output geometry and provenance."""
        import copy
        return copy.deepcopy(self.geometry_metadata)

    def _band(self, band, max_distance_cm1):
        import dask.array as da
        indices, request = _select_band(self.axis, band, max_distance_cm1)
        data = da.take(self.cube, indices, axis=0).astype(np.float64)
        # Arithmetic mean of sampled channels, not a spectral integral.
        image = data.mean(axis=0)
        return image, {"requested_cm_1": request,
                       "selected_cm_1": self.axis[indices].tolist(),
                       "channel_indices": indices.tolist(), "pooling": "mean"}

    def DetectTissue(self, wavenumber=1650, *, gaussian_sigma=2.0,
                     min_size=500, closing_radius=5, fill_holes=True,
                     keep_largest=False, threshold=None, save=True):
        """Detect tissue on an independent intensity band, not on a ratio.

        Threshold is in raw intensity units; None selects Otsu. Review the
        exported mask before scientific use. No registration is performed.
        """
        from scipy import ndimage as ndi
        from skimage.filters import threshold_otsu
        from skimage.morphology import disk
        import SimpleITK as sitk
        band, selected = self._band(wavenumber, None)
        array = np.asarray(band.compute(), dtype=float)
        valid = self.valid & np.isfinite(array)
        if not valid.any():
            raise ValueError("No valid pixels for tissue detection")
        if not np.isfinite(gaussian_sigma) or gaussian_sigma < 0 or int(min_size) < 1 or int(closing_radius) < 0:
            raise ValueError("Invalid tissue morphology parameters")
        weights = ndi.gaussian_filter(valid.astype(float), gaussian_sigma)
        smooth = np.divide(ndi.gaussian_filter(np.where(valid, array, 0.), gaussian_sigma),
                           weights, out=np.zeros_like(array), where=weights > 1e-8)
        if threshold is None:
            if np.ptp(smooth[valid]) == 0:
                raise ValueError("Constant tissue reference; supply an explicit threshold")
            threshold = float(threshold_otsu(smooth[valid]))
        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        mask = valid & (smooth > threshold)
        labels, _ = ndi.label(mask)
        sizes = np.bincount(labels.ravel())
        keep = sizes >= int(min_size)
        keep[0] = False
        mask = keep[labels]
        if closing_radius:
            radius = int(closing_radius)
            # Padding prevents closing from eroding tissue at the image boundary.
            padded = np.pad(mask, radius, mode="edge")
            mask = ndi.binary_closing(padded, structure=disk(radius))[radius:-radius, radius:-radius]
        if fill_holes:
            mask = ndi.binary_fill_holes(mask)
        mask &= valid
        if keep_largest and mask.any():
            labels, _ = ndi.label(mask)
            sizes = np.bincount(labels.ravel()); sizes[0] = 0
            mask = labels == sizes.argmax()
        if not mask.any():
            raise ValueError("No tissue detected; review threshold and min_size")
        metadata = {"band": selected, "threshold": float(threshold),
                    "gaussian_sigma": float(gaussian_sigma), "min_size": int(min_size),
                    "closing_radius": int(closing_radius), "fill_holes": bool(fill_holes),
                    "keep_largest": bool(keep_largest), "tissue_pixels": int(mask.sum()),
                    **self.GetGeometry()}
        if save:
            folder = self.output_dir / "tissue"
            folder.mkdir(parents=True, exist_ok=True)
            paths = [folder / ("Valid_tissue_mask." + ext) for ext in ("nrrd", "png", "pdf", "json")]
            protected = {self.reference_path, Path(self.reader.path()).resolve()}
            for path in paths:
                if path.resolve() in protected or (path.exists() and not self.overwrite):
                    raise FileExistsError(path)
            data = mask.astype(np.uint8)
            ref = self.reference
            out = sitk.GetImageFromArray(data[None] if ref.GetDimension() == 3 else data)
            out.SetOrigin(ref.GetOrigin()); out.SetSpacing(ref.GetSpacing()); out.SetDirection(ref.GetDirection())
            _check_same_grid(out, ref)
            sitk.WriteImage(out, str(paths[0]), True)
            verify = sitk.ImageFileReader(); verify.SetFileName(str(paths[0])); verify.ReadImageInformation()
            _check_same_grid(verify, ref)
            _save_figures(data, paths[1], paths[2], _contrast(data, 0, 1), cmap="gray",
                          background="#b5b5b5", dpi=200, figure_width=8., spacing=ref.GetSpacing())
            paths[3].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self.tissue_mask = mask
        self.tissue_metadata = metadata
        return mask.copy()

    def GenerateWavenumberImage(self, wavenumber, *, name=None, max_distance_cm1=None, use_tissue_mask=False, **display):
        """Export one nearest channel or the mean of an inclusive band."""
        image, selected = self._band(wavenumber, max_distance_cm1)
        name = name or f"MIR_{_tag(selected['requested_cm_1'])}"
        return self._export(name, image, {"operation": "band_mean", "band": selected}, use_tissue_mask=use_tissue_mask, **display)

    def _prepare_ratio_bands(self, n, ns, d, ds, offset_mode):
        """Materialize reusable 2D float64 bands, retaining their Dask chunking.

        Cache only for one batch (or one numerator-max ratio). Never cache the
        hyperspectral cube. Oversized pairs keep the original lazy path.
        """
        import dask
        import dask.array as da
        from collections import OrderedDict

        cache = getattr(self, "_ratio_batch_cache", None)
        if cache is None:
            if offset_mode != "numerator_max":
                return n, d
            cache = OrderedDict()
        limit = 256 * 1024**2
        nk, dk = tuple(ns["channel_indices"]), tuple(ds["channel_indices"])
        graphs = {nk: n, dk: d}
        sizes = {k: int(a.nbytes) for k, a in graphs.items()}
        if sum(sizes.values()) > limit:
            return n, d
        missing = [k for k in graphs if k not in cache]
        # Protect both bands of this ratio while evicting older entries.
        required = sum(sizes[k] for k in missing)
        while sum(a.nbytes for a in cache.values()) + required > limit:
            victim = next(k for k in cache if k not in graphs)
            del cache[victim]
        if missing:
            # Compute together so Dask may share source-chunk reads.
            arrays = dask.compute(*(graphs[k] for k in missing))
            for k, array in zip(missing, arrays):
                # Preserve the original reduction chunk boundaries (including max).
                # name=False avoids hashing entire materialized images. Cache the
                # resulting graph too, to avoid copying the same NumPy band again.
                cache[k] = da.from_array(array, chunks=graphs[k].chunks, name=False)
        for k in graphs:
            cache.move_to_end(k)
        return cache[nk], cache[dk]

    def GenerateRatioImage(self, numerator, denominator, *, name=None,
                           epsilon=None, offset=0.0, offset_mode="constant",
                           max_distance_cm1=None, **display):
        """Export (mean(numerator)+offset)/(mean(denominator)+offset).

        offset_mode="numerator_max" reproduces the original raw-section
        method: subtract the full, unmasked numerator maximum from both bands.
        Nonfinite full-section maxima raise rather than silently ignoring pixels.
        Default epsilon is zero in this mode and 1e-8 for constant offsets.
        """
        n, ns = self._band(numerator, max_distance_cm1)
        d, ds = self._band(denominator, max_distance_cm1)
        if offset_mode not in ("constant", "numerator_max"):
            raise ValueError("offset_mode must be constant or numerator_max")
        section_max = None
        if offset_mode == "numerator_max" and float(offset) != 0.0:
            raise ValueError("Do not supply an explicit offset with numerator_max")
        n, d = self._prepare_ratio_bands(n, ns, d, ds, offset_mode)
        if offset_mode == "numerator_max":
            section_max = float(n.max().compute())
            if not np.isfinite(section_max):
                raise ValueError("Full-section numerator maximum is not finite")
            offset = -section_max
        epsilon = (0.0 if offset_mode == "numerator_max" else 1e-8) if epsilon is None else float(epsilon)
        prefix = "Raw_offset_ratio" if offset_mode == "numerator_max" else "Ratio"
        name = name or f"{prefix}_{_tag(ns['requested_cm_1'])}_over_{_tag(ds['requested_cm_1'])}"
        return self._export(name, _safe_ratio(n, d, epsilon, offset), {
            "operation": "ratio", "numerator": ns, "denominator": ds,
            "epsilon": float(epsilon), "offset": float(offset),
            "offset_mode": offset_mode, "full_section_numerator_max": section_max,
            "formula": "(mean(numerator)+offset)/(mean(denominator)+offset)",
        }, **display)

    def GenerateRatioImages(self, ratios, **display):
        """Batch mapping: name -> {numerator, denominator, optional settings}."""
        from collections import OrderedDict
        previous = getattr(self, "_ratio_batch_cache", None)
        self._ratio_batch_cache = OrderedDict()
        try:
            items = ratios.items()
            try:
                from tqdm.auto import tqdm
            except ImportError:
                pass
            else:
                items = tqdm(items, total=len(ratios), desc="MIR ratio images",
                             unit="image", dynamic_ncols=True)
            return {name: self.GenerateRatioImage(name=name, **{**display, **spec})
                    for name, spec in items}
        finally:
            self._ratio_batch_cache = previous

    @staticmethod
    def CheckContrast(nrrd_path, *, vmin=None, vmax=None, gamma=1.0, percentiles=(2, 98)):
        """Inspect an existing scalar NRRD without modifying its values or geometry."""
        import SimpleITK as sitk
        image = sitk.ReadImage(str(nrrd_path))
        if image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError("Expected a scalar NRRD")
        array = sitk.GetArrayFromImage(image)
        if image.GetDimension() == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            raise ValueError("Expected a 2D or singleton-Z image")
        return _contrast(array, vmin, vmax, gamma, percentiles)

    def GetSpatialData(self):
        """Return derived quantitative images with reference transformations."""
        from spatialdata import SpatialData
        return SpatialData(images=dict(self._images), attrs={
            "spatial_unit": "mm", **self.GetGeometry(),
            "spectral_image_metadata": dict(self._metadata),
        })

    def _export(self, name, image, metadata, *, vmin=None, vmax=None, gamma=1.0,
                percentiles=(2, 98), cmap="gray", background="#b5b5b5", dpi=600,
                figure_width=8.0, use_tissue_mask=True, median_half_width=None):
        import dask.array as da
        import SimpleITK as sitk
        from spatialdata.models import Image2DModel, Image3DModel
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ValueError("name must start with a letter and contain only letters, digits and underscores")
        if not np.isfinite(figure_width) or figure_width <= 0 or int(dpi) <= 0:
            raise ValueError("figure_width and dpi must be positive")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        paths = {ext: self.output_dir / f"{name}.{ext}" for ext in ("nrrd", "png", "pdf", "json")}
        protected = {self.reference_path, Path(self.reader.path()).expanduser().resolve()}
        for path in paths.values():
            if path.resolve() in protected:
                raise ValueError(f"Refusing to overwrite an input: {path}")
            if path.exists() and not self.overwrite:
                raise FileExistsError(path)
        finite = da.isfinite(image) & (da.fabs(image) <= np.finfo(np.float32).max)
        mask = self.valid if not use_tissue_mask or self.tissue_mask is None else self.valid & self.tissue_mask
        array = da.where(mask & finite, image, np.nan).astype(np.float32).compute()
        if median_half_width is not None:
            if vmin is not None or vmax is not None:
                raise ValueError("median_half_width cannot be combined with manual limits")
            half = float(median_half_width)
            if not np.isfinite(half) or half <= 0:
                raise ValueError("median_half_width must be positive and finite")
            values = array[np.isfinite(array)]
            if not values.size:
                raise ValueError("No valid finite pixels available for display/QC")
            center = float(np.median(values))
            vmin, vmax = center - half, center + half
        qc = _contrast(array, vmin, vmax, gamma, percentiles)
        qc["median_half_width"] = None if median_half_width is None else float(median_half_width)
        ref = self.reference
        if ref.GetDimension() == 3:
            data = array[np.newaxis, :, :]
            element = Image3DModel.parse(da.from_array(data[np.newaxis], chunks="auto"),
                dims=("c", "z", "y", "x"), c_coords=[name], transformations=self._transformation)
        else:
            data = array
            element = Image2DModel.parse(da.from_array(data[np.newaxis], chunks="auto"),
                dims=("c", "y", "x"), c_coords=[name], transformations=self._transformation)
        # Scalar NRRD. Deliberately do not copy source spectral metadata into a ratio.
        out = sitk.GetImageFromArray(data, isVector=False)
        out.SetOrigin(ref.GetOrigin())
        out.SetSpacing(ref.GetSpacing())
        out.SetDirection(ref.GetDirection())
        out.SetMetaData("Modality", "MIR")
        out.SetMetaData("spatialmirif.spectral_image", json.dumps(metadata, allow_nan=False))
        _check_same_grid(out, ref)
        sitk.WriteImage(out, str(paths["nrrd"]), True)
        # Read header back to verify preservation through NRRD serialization.
        verify = sitk.ImageFileReader()
        verify.SetFileName(str(paths["nrrd"]))
        verify.ReadImageInformation()
        _check_same_grid(verify, ref)
        _save_figures(array, paths["png"], paths["pdf"], qc, cmap=cmap,
                      background=background, dpi=int(dpi), figure_width=float(figure_width),
                      spacing=ref.GetSpacing())
        record = {**metadata, "name": name, "source": str(self.reader.path()),
                  **self.GetGeometry(),
                  "tissue_detection": self.tissue_metadata if use_tissue_mask else None,
                  "contrast": qc, "display": {"cmap": cmap, "background": background,
                                                "dpi": int(dpi), "figure_width": float(figure_width)},
                  "outputs": {k: str(v) for k, v in paths.items()}}
        paths["json"].write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self._images[name] = element
        self._metadata[name] = record
        return {**{k: str(v) for k, v in paths.items()}, "contrast": qc, "metadata": record}
