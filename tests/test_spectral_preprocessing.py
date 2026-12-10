import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve
from spatialmirif.MIRprocessing.SpectralPreprocessing import (
    SpectralPreprocessing, asls_baseline, sg_filter, normalize_spectra,
)
from spatialmirif.MIRprocessing.BaselineCorrection import BaselineCorrection
from spatialmirif.MIRprocessing.Smoothing import SpectralSmoothing
from spatialmirif.MIRprocessing.Normalization import SpectrumNormalization
from spatialmirif.MIRprocessing.SpectralDerivative import SpectralDerivative

def reference_asls(y, lam=1e5, p=.01, niter=20):
    n = len(y)
    d = sparse.csc_matrix(np.diff(np.eye(n), 2))
    penalty = lam * (d @ d.T)
    w = np.ones(n)
    for _ in range(niter):
        z = spsolve(sparse.diags(w, format='csc') + penalty, w*y)
        new = (p-.5)*np.sign(y-z)+.5
        if np.array_equal(new, w):
            break
        w = new
    return z


@pytest.mark.parametrize('c', [3, 5, 64, 101])
def test_asls_reference(c):
    x = np.linspace(0, 1, c)
    y = .2 + x + np.exp(-((x-.4)/.09)**2) + .002*np.sin(39*x)
    np.testing.assert_allclose(asls_baseline(y), reference_asls(y), rtol=2e-8, atol=2e-8)


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('descending', [False, True])
def test_derivative(order, descending):
    x = np.arange(1100., 1200., 2.)
    if descending: x = x[::-1]
    y = (x-1150)**2
    expected = 2*(x-1150) if order == 1 else np.full_like(x, 2)
    np.testing.assert_allclose(sg_filter(y, 11, 3, order=order, wavenumbers=x), expected, atol=1e-9)


@pytest.mark.parametrize('method', ['none', 'vector', 'snv'])
@pytest.mark.parametrize('order', [0, 1, 2])
def test_same_pixel_across_shapes(method, order):
    rng = np.random.default_rng(42)
    x = np.arange(1700., 1500., -2.)
    data = rng.random((2, 4, 4, len(x)))
    p = SpectralPreprocessing(x, normalization=method, derivative_order=order, batch_size=7)
    whole = p.transform(data, show_progress=False)
    patch = p.transform(data[1], show_progress=False)
    pixel = p.transform(data[1, 2, 3], show_progress=False)
    np.testing.assert_allclose(whole[1], patch, atol=1e-7)
    np.testing.assert_allclose(whole[1,2,3], pixel, atol=1e-7)


def test_normalization():
    a = np.array([[1., 2., 3.], [0., 0., 0.]])
    v = normalize_spectra(a, 'vector')
    assert np.linalg.norm(v[0]) == pytest.approx(1)
    s = normalize_spectra(a, 'snv')
    assert s[0].mean() == pytest.approx(0)
    assert s[0].std() == pytest.approx(1)
    assert np.array_equal(s[1], np.zeros(3))


def test_mask_and_memmap(tmp_path):
    x = np.arange(20.)
    a = np.ones((3,4,20)); a[0,0] = np.nan
    mask = np.ones((3,4), bool); mask[0,0] = False
    p = SpectralPreprocessing(x, baseline=False, smoothing=False, batch_size=5)
    out = np.lib.format.open_memmap(tmp_path/'out.npy', mode='w+', dtype='float32', shape=a.shape)
    assert p.transform(a, mask, out=out, show_progress=False) is out
    assert np.isnan(out[0,0]).all()
    assert np.all(out[mask] == 1)
    with pytest.raises(ValueError): p.transform(a, show_progress=False)
    assert np.isnan(p.transform(a[0,0], False, show_progress=False)).all()


def test_noncontiguous_and_validation():
    x = np.arange(20.)
    a = np.arange(240.).reshape(3,4,20).transpose(1,0,2)
    p = SpectralPreprocessing(x, baseline=False, smoothing=False)
    np.testing.assert_array_equal(p.transform(a, show_progress=False), a)
    with pytest.raises(ValueError): SpectralPreprocessing(x, sg_window=6)
    x[5] += .2
    with pytest.raises(ValueError): SpectralPreprocessing(x)


def test_individual_classes():
    x = np.arange(20.)
    y = np.sin(x/4)+3
    b = BaselineCorrection.apply(y, 'AsLS', return_baseline=True)
    np.testing.assert_allclose(BaselineCorrection.apply(y, 'AsLS'), y-b)
    np.testing.assert_allclose(SpectralSmoothing.apply(y, 'SavitzkyGolay', window_length=7), sg_filter(y))
    np.testing.assert_allclose(SpectrumNormalization.apply(y, strategy='Vector'), normalize_spectra(y,'vector'), atol=1e-7)
    np.testing.assert_allclose(SpectralDerivative.apply(y,x), sg_filter(y,11,3,order=2,wavenumbers=x))
    assert BaselineCorrection.apply(y) is y
    assert SpectralSmoothing.apply(y) is y


def test_lazy():
    da = pytest.importorskip('dask.array')
    x = np.arange(20.)
    a = np.random.default_rng(4).random((3,7,20))
    mask = np.ones((3,7), bool); mask[1,2] = False
    a[1,2] = np.nan
    p = SpectralPreprocessing(x, batch_size=4, derivative_order=2)
    lazy = p.transform_lazy(da.from_array(a,chunks=(2,3,5)), mask)
    assert lazy.chunks[-1] == (20,)
    np.testing.assert_allclose(lazy.compute(), p.transform(a,mask,show_progress=False), equal_nan=True, atol=1e-7)
