from .SpectralPreprocessing import sg_filter


class SpectralSmoothing:
    SUPPORTED = {'None', 'SavitzkyGolay', 'Gaussian'}

    @staticmethod
    def apply(spectra, strategy='None', half_window_size=2, *,
              window_length=None, polyorder=2, mode='interp'):
        strategy = strategy.value if hasattr(strategy, 'value') else str(strategy)
        if strategy == 'None':
            return spectra
        if strategy == 'SavitzkyGolay':
            window = 2*half_window_size+1 if window_length is None else window_length
            return sg_filter(spectra, window, polyorder, mode=mode)
        raise NotImplementedError(f"Spectral smoothing '{strategy}' is not implemented yet.")
