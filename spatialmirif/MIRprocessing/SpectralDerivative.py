"""Savitzky–Golay derivatives on the physical spectral axis."""
from .SpectralPreprocessing import sg_filter


class SpectralDerivative:
    @staticmethod
    def apply(spectra, x_axis, order=2, window_length=11, polyorder=3,
              mode='interp', negative=False):
        if order not in (1, 2):
            raise ValueError('order must be 1 or 2')
        result = sg_filter(spectra, window_length, polyorder, order=order,
                           wavenumbers=x_axis, mode=mode)
        return -result if negative else result
