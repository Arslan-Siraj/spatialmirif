"""MIR normalization kernel; historical methods retain their original semantics."""
import numpy as np
from .SpectralPreprocessing import normalize_spectra


class SpectrumNormalization:
    SUPPORTED = {'None', 'TIC', 'Sum', 'Mean', 'Max', 'RMS', 'Vector', 'SNV'}

    @staticmethod
    def factor(spectra, x_axis, strategy='None'):
        spectra = np.asarray(spectra, dtype=np.float32)
        strategy = strategy.value if hasattr(strategy, 'value') else str(strategy)
        if spectra.ndim != 2:
            raise ValueError('spectra must have shape [number_of_spectra, channels].')
        if strategy == 'None':
            return np.ones((spectra.shape[0], 1), dtype=np.float32)
        if strategy == 'TIC':
            if spectra.shape[1] == 1:
                factors = spectra[:, 0]
            else:
                x_axis = np.asarray(x_axis, dtype=np.float64)
                dx = np.diff(x_axis)
                factors = np.sum(0.5 * (spectra[:, :-1] + spectra[:, 1:]) * dx[None, :], axis=1)
                factors = np.abs(factors)
        elif strategy == 'Sum':
            factors = np.sum(spectra, axis=1)
        elif strategy == 'Mean':
            factors = np.mean(spectra, axis=1)
        elif strategy == 'Max':
            factors = np.max(spectra, axis=1)
        elif strategy == 'RMS':
            factors = np.sqrt(np.mean(np.square(spectra, dtype=np.float64), axis=1))
        elif strategy == 'Vector':
            factors = np.linalg.norm(spectra.astype(np.float64), axis=1)
        elif strategy == 'SNV':
            raise ValueError('SNV requires centering; use SpectrumNormalization.apply')
        else:
            raise ValueError(f'Unsupported normalization {strategy!r}. Supported: {sorted(SpectrumNormalization.SUPPORTED)}')
        factors = np.asarray(factors, dtype=np.float32)
        factors[~np.isfinite(factors)] = 1.0
        factors[factors == 0] = 1.0
        return factors[:, None]

    @staticmethod
    def apply(spectra, x_axis=None, strategy='None', *, epsilon=1e-12):
        method = strategy.value if hasattr(strategy, 'value') else str(strategy)
        if method.lower() in ('vector', 'snv'):
            return normalize_spectra(spectra, method, epsilon).astype(np.float32)
        spectra = np.asarray(spectra, dtype=np.float32)
        return (spectra / SpectrumNormalization.factor(spectra, x_axis, strategy)).astype(np.float32, copy=False)
