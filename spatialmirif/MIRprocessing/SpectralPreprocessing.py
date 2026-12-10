"""Independent per-spectrum MIR preprocessing, spectral axis last.

AsLS follows Eilers & Boelens (2005) and OCTAVVS's weighting/convergence
convention, using a symmetric positive-definite pentadiagonal solver.
No spatial fitting, pooling, or dataset-level normalization is performed.
"""
from dataclasses import dataclass, asdict
import operator
import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer')
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}')
    return value


def _axis(x, channels=None, uniform=False):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError('Expected finite 1D wavenumber axis with >=3 channels')
    if channels is not None and len(x) != channels:
        raise ValueError('Spectral axis does not match last dimension')
    dx = np.diff(x)
    if not (np.all(dx > 0) or np.all(dx < 0)):
        raise ValueError('Wavenumber axis must be strictly monotonic')
    if uniform and not np.allclose(dx, dx.mean(), rtol=1e-4, atol=1e-8):
        raise ValueError('SG/AsLS pipeline requires uniformly spaced channels; resample explicitly first')
    return x


def _spectra(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] < 3:
        raise ValueError('Expected (..., C) with at least three channels')
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite spectrum; mask invalid pixels before processing')
    return a


def asls_baseline(spectra, lam=1e5, p=0.01, niter=20):
    """Estimate baseline independently for each spectrum; returns float64.

    Lambda is a channel-index penalty, not a physical wavenumber penalty.
    Equality residuals get weight 0.5, as in OCTAVVS. No clipping.
    """
    a = _spectra(spectra)
    lam, p = float(lam), float(p)
    niter = _integer(niter, 'niter')
    if not np.isfinite(lam) or lam <= 0 or not 0 < p < 1:
        raise ValueError('Require finite lam > 0 and 0 < p < 1')
    c = a.shape[-1]
    # D.T @ D, where D is the (C-2) x C second-difference matrix.
    # Lower banded layout: main, first lower, second lower diagonals.
    band = np.zeros((3, c), dtype=np.float64)
    for k, v in enumerate((1., -2., 1.)):
        band[0, k:k+c-2] += v*v
    band[1, :c-2] -= 2
    band[1, 1:c-1] -= 2
    band[2, :c-2] = 1
    band *= lam
    flat = a.reshape(-1, c)
    out = np.empty_like(flat)
    for i, y in enumerate(flat):
        w = np.ones(c)
        ab = band.copy()
        for _ in range(niter):
            ab[0] = band[0] + w
            z = solveh_banded(ab, w*y, lower=True, check_finite=False)
            new = (p - .5) * np.sign(y-z) + .5
            if np.array_equal(new, w):
                break
            w = new
        out[i] = z
    return out.reshape(a.shape)


def _sg_settings(window_length, polyorder, order, channels, mode):
    w = _integer(window_length, 'window_length')
    p = _integer(polyorder, 'polyorder', 0)
    d = _integer(order, 'derivative order', 0)
    if w % 2 != 1 or w > channels or not d <= p < w:
        raise ValueError('Require odd window <= channels and derivative <= polyorder < window')
    if mode not in ('interp', 'mirror', 'nearest', 'constant', 'wrap'):
        raise ValueError('Unsupported SG boundary mode')
    return w, p, d


def sg_filter(spectra, window_length=7, polyorder=2, *, order=0,
              wavenumbers=None, mode='interp'):
    """SG smoothing (order=0) or derivative in physical cm^-1 units."""
    a = _spectra(spectra)
    w, p, d = _sg_settings(window_length, polyorder, order, a.shape[-1], mode)
    delta = 1.
    if wavenumbers is not None:
        x = _axis(wavenumbers, a.shape[-1], uniform=True)
        delta = float(np.diff(x).mean())  # signed: correct odd derivative on descending axis
    elif d:
        raise ValueError('Physical wavenumbers required for derivatives')
    return savgol_filter(a, w, p, deriv=d, delta=delta, axis=-1, mode=mode)


def normalize_spectra(spectra, method='none', epsilon=1e-12):
    """Per-spectrum L2 or population-SNV; degenerate spectra become zero."""
    a = _spectra(spectra)
    method = str(method).lower()
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if method == 'none':
        return a.copy()
    if method == 'vector':
        b = a
        scale = np.linalg.norm(a, axis=-1, keepdims=True)
    elif method == 'snv':
        b = a - a.mean(axis=-1, keepdims=True)
        scale = b.std(axis=-1, keepdims=True, ddof=0)
    else:
        raise ValueError('normalization must be none, vector or snv')
    return np.divide(b, scale, out=np.zeros_like(b), where=scale > epsilon)


@dataclass(frozen=True)
class PreprocessingSettings:
    baseline: bool = True
    lam: float = 1e5
    p: float = .01
    niter: int = 20
    smoothing: bool = True
    sg_window: int = 7
    sg_polyorder: int = 2
    normalization: str = 'none'
    epsilon: float = 1e-12
    derivative_order: int = 0
    derivative_window: int = 11
    derivative_polyorder: int = 3
    negative_derivative: bool = False
    mode: str = 'interp'
    batch_size: int = 256
    dtype: str = 'float32'


class SpectralPreprocessing:
    """Configure once, apply the same operations to any (..., C) input.

    transform: bounded working batches for NumPy/memmap; optional out array.
    transform_lazy: Dask block graph with full spectra and bounded pixel chunks.
    Mask shape is input.shape[:-1]; excluded spectra are always NaN in output.
    Nonfinite unmasked spectra raise (never silently imputed).
    """
    def __init__(self, wavenumbers, settings=None, **kwargs):
        if settings is not None and kwargs:
            raise ValueError('Pass settings or keyword parameters, not both')
        if isinstance(settings, dict):
            settings = PreprocessingSettings(**settings)
        self.settings = settings if settings is not None else PreprocessingSettings(**kwargs)
        s = self.settings
        if not isinstance(s, PreprocessingSettings):
            raise TypeError('Expected PreprocessingSettings or dictionary')
        self.wavenumbers = _axis(wavenumbers, uniform=s.baseline or s.smoothing or bool(s.derivative_order)).copy()
        self.wavenumbers.setflags(write=False)
        c = len(self.wavenumbers)
        if s.baseline and (not np.isfinite(s.lam) or s.lam <= 0 or not 0 < s.p < 1):
            raise ValueError('Invalid AsLS parameters')
        _integer(s.niter, 'niter'); _integer(s.batch_size, 'batch_size')
        if s.smoothing:
            _sg_settings(s.sg_window, s.sg_polyorder, 0, c, s.mode)
        if _integer(s.derivative_order, 'derivative_order', 0) not in (0, 1, 2):
            raise ValueError('derivative_order must be 0, 1, or 2')
        if s.derivative_order:
            _sg_settings(s.derivative_window, s.derivative_polyorder, s.derivative_order, c, s.mode)
        if s.normalization.lower() not in ('none', 'vector', 'snv'):
            raise ValueError('Unknown normalization')
        if not np.isfinite(s.epsilon) or s.epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        if np.dtype(s.dtype) not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('dtype must be float32 or float64')

    def metadata(self):
        return {'settings': asdict(self.settings), 'spectral_axis': -1,
                'operation_order': ['AsLS', 'SG smoothing', 'normalization', 'SG derivative'],
                'wavenumber_units': 'cm^-1', 'invalid_pixels': 'NaN',
                'normalization_scope': 'per spectrum', 'asls_penalty_units': 'channel index'}

    def _batch(self, data):
        s = self.settings
        a = _spectra(data)
        if s.baseline:
            a = a - asls_baseline(a, s.lam, s.p, s.niter)
        if s.smoothing:
            a = sg_filter(a, s.sg_window, s.sg_polyorder, mode=s.mode)
        a = normalize_spectra(a, s.normalization, s.epsilon)
        if s.derivative_order:
            a = sg_filter(a, s.derivative_window, s.derivative_polyorder,
                          order=s.derivative_order, wavenumbers=self.wavenumbers, mode=s.mode)
            if s.negative_derivative:
                a = -a
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite preprocessing result')
        result = a.astype(s.dtype)
        if not np.isfinite(result).all():
            raise ValueError('Preprocessing result overflows requested dtype')
        return result

    def transform(self, spectra, mask=None, *, out=None, show_progress=True):
        """Process a NumPy array/memmap, preserving shape. Do not pass Dask here."""
        if hasattr(spectra, '__dask_graph__'):
            raise TypeError('Use transform_lazy for Dask arrays')
        a = np.asarray(spectra)
        c = len(self.wavenumbers)
        if a.ndim < 1 or a.shape[-1] != c:
            raise ValueError('Input shape must be (..., matching channels)')
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != a.shape[:-1]:
                raise ValueError('Mask must match all non-spectral dimensions')
        if out is None:
            out = np.empty(a.shape, dtype=self.settings.dtype)
        if out.shape != a.shape or out.dtype != np.dtype(self.settings.dtype):
            raise ValueError('Output shape/dtype mismatch')
        if np.may_share_memory(a, out):
            raise ValueError('Input/output must not share memory')
        # Index batches via unravel_index: no full contiguous copy for noncontiguous input.
        n = int(np.prod(a.shape[:-1], dtype=np.int64)) if a.ndim > 1 else 1
        starts = range(0, n, self.settings.batch_size)
        if show_progress:
            try:
                from tqdm.auto import tqdm
            except ImportError:
                pass
            else:
                starts = tqdm(starts, desc='Spectral preprocessing', unit='batch')
        for start in starts:
            end = min(start+self.settings.batch_size, n)
            ix = np.unravel_index(np.arange(start, end), a.shape[:-1]) if a.ndim > 1 else ()
            batch = a[ix].reshape(-1, c)
            keep = np.ones(len(batch), bool) if mask is None else np.asarray(mask[ix]).reshape(-1)
            result = np.full(batch.shape, np.nan, dtype=self.settings.dtype)
            if keep.any():
                result[keep] = self._batch(batch[keep])
            out[ix] = result if a.ndim > 1 else result[0]
        return out

    def transform_lazy(self, spectra, mask=None):
        """Return a lazy Dask array; full spectral channels stay together.

        Spatial/sample chunks are capped at batch_size spectra per block.
        No computation or whole-cube materialization is triggered here.
        """
        import dask.array as da
        a = da.asarray(spectra)
        if a.ndim < 1 or a.shape[-1] != len(self.wavenumbers):
            raise ValueError('Input shape must be (..., matching channels)')
        budget = self.settings.batch_size
        chunks = [1] * (a.ndim-1)
        for i in reversed(range(a.ndim-1)):
            chunks[i] = min(max(1, int(a.shape[i])), budget)
            budget = max(1, budget // chunks[i])
        a = a.rechunk(tuple(chunks)+(-1,))
        dtype = np.dtype(self.settings.dtype)
        meta = np.empty((0,)*a.ndim, dtype=dtype)
        if mask is None:
            return a.map_blocks(lambda b: self.transform(b, show_progress=False), dtype=dtype, meta=meta)
        m = da.asarray(mask).astype(bool)
        if m.shape != a.shape[:-1]:
            raise ValueError('Mask must match all non-spectral dimensions')
        m = m.rechunk(a.chunks[:-1])[..., None]
        return da.map_blocks(lambda b, v: self.transform(b, v[..., 0], show_progress=False),
                             a, m, dtype=dtype, chunks=a.chunks, meta=meta)
