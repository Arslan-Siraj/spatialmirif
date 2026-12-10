import numpy as np
from .SpectralPreprocessing import asls_baseline


class BaselineCorrection:
    SUPPORTED = {'None', 'TopHat', 'Median', 'AsLS'}

    @staticmethod
    def apply(spectra, strategy='None', half_window_size=50, *,
              lam=1e5, p=.01, niter=20, return_baseline=False):
        strategy = strategy.value if hasattr(strategy, 'value') else str(strategy)
        if strategy == 'None':
            return spectra
        if strategy.lower() == 'asls':
            baseline = asls_baseline(spectra, lam, p, niter)
            return baseline if return_baseline else np.asarray(spectra) - baseline
        raise NotImplementedError(f"Baseline correction '{strategy}' is not implemented yet.")
