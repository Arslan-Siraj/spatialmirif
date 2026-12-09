"""Synthetic integration tests for the SpatialData-backed ratio generator."""
import numpy as np
import pytest
import SimpleITK as sitk
import zarr

from spatialmirif.MIRprocessing.SpectralRatioImaging import (
    SpectralRatioImaging, _contrast, _select_band,
)


@pytest.fixture
def dataset(tmp_path):
    # Descending, irregular spectral axis: no interpolation or sorted-axis assumption.
    axis = np.array([1650., 1634., 1630., 1626., 1466.])
    cube = np.broadcast_to(np.array([10., 9., 6., 3., 2.], np.float32), (3, 4, 5)).copy()
    cube[0, 0, -1] = 0  # invalid denominator
    cube[0, 1, -1] = np.nan
    valid = np.ones((3, 4), dtype=np.uint8)
    valid[0, 2] = 0
    path = tmp_path / 'mir.zarr'
    root = zarr.open_group(str(path), mode='w')
    root.create_array('hypercube', data=cube, chunks=(2, 2, 5))
    root.create_array('wvnm', data=axis)
    root.create_array('mask', data=valid)
    root.attrs.update({'spacing': [0.004, 0.006], 'origin': [0., 0.],
                       'direction': [1., 0., 0., 1.]})
    ref = sitk.GetImageFromArray(np.zeros((3, 4), dtype=np.float32))
    ref.SetSpacing((0.004, 0.006))
    ref.SetOrigin((2.3, -1.7))
    ref.SetDirection((0., -1., 1., 0.))
    reference = tmp_path / 'reference.nrrd'
    sitk.WriteImage(ref, str(reference))
    return path, reference, ref


def test_band_selection():
    axis = [1650, 1634, 1630, 1626, 1466]
    ids, _ = _select_band(axis, (1626, 1634))
    np.testing.assert_array_equal(ids, [1, 2, 3])
    ids, _ = _select_band(axis, 1627, 2)
    np.testing.assert_array_equal(ids, [3])
    with pytest.raises(ValueError):
        _select_band(axis, (1600, 1610))
    with pytest.raises(ValueError):
        _select_band(axis, 1627, .1)


def test_ratio_reference_and_contrast(dataset, tmp_path):
    source, reference, ref = dataset
    imager = SpectralRatioImaging(source, tmp_path/'out', reference)
    a = imager.GenerateRatioImage((1626,1634),1466, name='Ratio_A',
                                   vmin=1, vmax=4, gamma=.75, dpi=50, figure_width=2)
    b = imager.GenerateRatioImage((1626,1634),1466, name='Ratio_B',
                                   vmin=2, vmax=5, gamma=1.5, dpi=50, figure_width=2)
    image = sitk.ReadImage(a['nrrd'])
    for getter in ('GetSize','GetSpacing','GetOrigin','GetDirection'):
        np.testing.assert_allclose(getattr(image,getter)(), getattr(ref,getter)(), atol=1e-8, rtol=0)
    expected = np.full((3,4), 3., dtype=np.float32)
    expected[0,:3] = np.nan
    np.testing.assert_allclose(sitk.GetArrayFromImage(image), expected, equal_nan=True)
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk.ReadImage(b['nrrd'])), expected, equal_nan=True)
    assert a['contrast']['valid_pixels'] == 9
    assert a['metadata']['numerator']['selected_cm_1'] == [1634.,1630.,1626.]
    for result in (a,b):
        from pathlib import Path
        for key in ('nrrd','png','pdf','json'):
            assert Path(result[key]).is_file()
    assert set(imager.GetSpatialData().images) == {'Ratio_A','Ratio_B'}
    assert SpectralRatioImaging.CheckContrast(a['nrrd'])['mean'] == 3.
    with pytest.raises(FileExistsError):
        imager.GenerateRatioImage((1626,1634),1466,name='Ratio_A')


def test_single_band_and_singleton_z_reference(dataset, tmp_path):
    source, _, _ = dataset
    ref = sitk.GetImageFromArray(np.zeros((1,3,4), dtype=np.float32))
    ref.SetOrigin((1.0,2.0,3.0))
    ref.SetSpacing((.004,.006,.01))
    ref.SetDirection((0.,-1.,0.,1.,0.,0.,0.,0.,1.))
    path = tmp_path/'ref3d.nrrd'
    sitk.WriteImage(ref,str(path))
    imager = SpectralRatioImaging(source,tmp_path/'out3d',path)
    result = imager.GenerateWavenumberImage(1650, dpi=50, figure_width=2)
    image = sitk.ReadImage(result['nrrd'])
    assert image.GetDimension() == 3
    for getter in ('GetSize','GetSpacing','GetOrigin','GetDirection'):
        np.testing.assert_allclose(getattr(image,getter)(),getattr(ref,getter)(),atol=1e-8,rtol=0)
    expected = np.full((1,3,4),10.,dtype=np.float32)
    expected[0,0,2] = np.nan
    np.testing.assert_allclose(sitk.GetArrayFromImage(image),expected,equal_nan=True)


def test_reject_wrong_reference_size(dataset, tmp_path):
    source, _, _ = dataset
    wrong = tmp_path/'wrong.nrrd'
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((5,4),np.float32)),str(wrong))
    with pytest.raises(ValueError,match='XY size'):
        SpectralRatioImaging(source,tmp_path/'wrong_out',wrong)


def test_flat_contrast():
    info = _contrast(np.ones((2,2)))
    assert info['display_vmin'] < 1 < info['display_vmax']


def test_source_geometry_without_reference(dataset, tmp_path):
    source, _, _ = dataset
    imager = SpectralRatioImaging(source, tmp_path/'native')
    result = imager.GenerateWavenumberImage(1650, dpi=50, figure_width=2)
    image = sitk.ReadImage(result['nrrd'])
    np.testing.assert_allclose(image.GetOrigin(), (0,0))
    np.testing.assert_allclose(image.GetSpacing(), (.004,.006))
    np.testing.assert_allclose(image.GetDirection(), (1,0,0,1))
    assert result['metadata']['reference_nrrd'] is None
    assert result['metadata']['geometry_source'] == 'reader'


def test_detect_and_apply_tissue(tmp_path):
    axis = np.array([1466.,1626.,1650.])
    cube = np.ones((24,32,3), dtype=np.float32)
    cube[...,1] = 100.  # background ratio contaminates unmasked contrast
    cube[5:19,8:24,:] = [2.,1.6,10.]
    path = tmp_path/'tissue.zarr'
    root = zarr.open_group(str(path), mode='w')
    root.create_array('hypercube', data=cube, chunks=(8,8,3))
    root.create_array('wvnm', data=axis)
    root.attrs.update({'spacing':[.004,.005], 'origin':[2.,-3.], 'direction':[0.,-1.,1.,0.]})
    imager = SpectralRatioImaging(path,tmp_path/'out')
    mask = imager.DetectTissue(1650,gaussian_sigma=0,min_size=1,closing_radius=0)
    assert mask.sum() == 14*16
    result = imager.GenerateRatioImage(1626,1466,dpi=50,figure_width=2)
    out = sitk.ReadImage(result['nrrd'])
    arr = sitk.GetArrayFromImage(out)
    assert np.isnan(arr[~mask]).all()
    np.testing.assert_allclose(arr[mask], .8)
    assert result['contrast']['valid_pixels'] == mask.sum()
    exported = sitk.ReadImage(str(tmp_path/'out/tissue/Valid_tissue_mask.nrrd'))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(exported), mask)
    assert exported.GetOrigin() == out.GetOrigin() == (2.,-3.)
    band = imager.GenerateWavenumberImage(1650,dpi=50,figure_width=2)
    assert band['contrast']['valid_pixels'] == 24*32


def test_info_geometry_and_external_override(tmp_path):
    """INFO provides native spacing; external header wins for every field."""
    from spatialdata.transformations import get_transformation
    axis = np.array([1466., 1626., 1650.])
    cube = np.ones((24, 32, 3), dtype=np.float32)
    cube[..., 1] = 100.
    cube[5:19, 8:24, :] = [2., 1.6, 10.]
    path = tmp_path / 'mir.zarr'
    root = zarr.open_group(str(path), mode='w')
    root.create_array('hypercube', data=cube, chunks=(8, 8, 3))
    root.create_array('wvnm', data=axis)
    info = tmp_path / 'sample_INFO.txt'
    info.write_text('X pixelsize: 4.0\nY pixelsize: 5.0\n')
    native = SpectralRatioImaging(path, tmp_path/'native', info_path=info)
    assert native.reference.GetOrigin() == (0., 0.)
    np.testing.assert_allclose(native.reference.GetSpacing(), (.004, .005))
    ref = sitk.GetImageFromArray(np.zeros((24,32), np.float32))
    ref.SetOrigin((13.5, -8.25))
    ref.SetSpacing((.007, .009))
    ref.SetDirection((0., -1., 1., 0.))
    reference = tmp_path/'external.nrrd'
    sitk.WriteImage(ref, str(reference))
    aligned = SpectralRatioImaging(path, tmp_path/'aligned', reference_nrrd=reference, info_path=info)
    for obj in (native, aligned):
        mask = obj.DetectTissue(1650, gaussian_sigma=0, min_size=1, closing_radius=0)
        assert mask.sum() == 14*16
        ratio = obj.GenerateRatioImage(1626, 1466, dpi=50, figure_width=2)
        band = obj.GenerateWavenumberImage(1650, dpi=50, figure_width=2)
        for file in (ratio['nrrd'], band['nrrd'], str(obj.output_dir/'tissue/Valid_tissue_mask.nrrd')):
            out = sitk.ReadImage(file)
            for getter in ('GetSize','GetOrigin','GetSpacing','GetDirection'):
                np.testing.assert_allclose(getattr(out,getter)(), getattr(obj.reference,getter)(), atol=1e-8, rtol=0)
        sdata = obj.GetSpatialData()
        element = sdata.images['Ratio_1626_over_1466']
        matrix = get_transformation(element, to_coordinate_system='sample_mm').to_affine_matrix(('x','y'), ('x','y'))
        linear = np.array(obj.reference.GetDirection()).reshape(2,2) @ np.diag(obj.reference.GetSpacing())
        np.testing.assert_allclose(matrix[:2,:2], linear)
        np.testing.assert_allclose(matrix[:2,2], np.array(obj.reference.GetOrigin()) - linear @ np.array([.5,.5]))
    assert aligned.GetGeometry()['geometry_source'] == 'reference_nrrd'
    assert native.GetGeometry()['geometry_source'] == 'reader'
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk.ReadImage(str(native.output_dir/'Ratio_1626_over_1466.nrrd'))),
                               sitk.GetArrayFromImage(sitk.ReadImage(str(aligned.output_dir/'Ratio_1626_over_1466.nrrd'))), equal_nan=True)


def test_external_reference_without_source_geometry(tmp_path):
    path = tmp_path/'no_geometry.zarr'
    root = zarr.open_group(str(path), mode='w')
    root.create_array('hypercube', data=np.ones((3,4,2), np.float32))
    root.create_array('wvnm', data=np.array([1466., 1626.]))
    with pytest.raises(ValueError, match='spacing'):
        SpectralRatioImaging(path, tmp_path/'native')
    ref = sitk.GetImageFromArray(np.zeros((3,4), np.float32))
    ref.SetOrigin((8., -3.))
    ref.SetSpacing((.004, .006))
    reference = tmp_path/'reference.nrrd'
    sitk.WriteImage(ref, str(reference))
    imager = SpectralRatioImaging(path, tmp_path/'aligned', reference_nrrd=reference)
    result = imager.GenerateRatioImage(1626, 1466, dpi=50, figure_width=2)
    assert sitk.ReadImage(result['nrrd']).GetOrigin() == ref.GetOrigin()


def test_no_external_mask_api():
    import inspect
    assert "mask_nrrd" not in inspect.signature(SpectralRatioImaging).parameters
    assert not hasattr(SpectralRatioImaging, "SetTissueMask")
    assert not hasattr(SpectralRatioImaging, "GetTissueMask")


def test_full_section_max_before_mask(dataset, tmp_path):
    source, reference, ref = dataset
    # The largest mean numerator is outside the reader mask.
    root = zarr.open_group(str(source), mode='r+')
    root['hypercube'][0, 2, 1:4] = [30, 30, 30]
    # One denominator equals the full-section max, so its ratio is invalid.
    root['hypercube'][1, 0, 4] = 30
    imager = SpectralRatioImaging(source, tmp_path/'offset', reference)
    result = imager.GenerateRatioImage((1626, 1634), 1466,
        offset_mode='numerator_max', median_half_width=.1, dpi=50, figure_width=2)
    arr = sitk.GetArrayFromImage(sitk.ReadImage(result['nrrd']))
    assert result['metadata']['full_section_numerator_max'] == 30
    assert result['metadata']['offset'] == -30
    assert np.isnan(arr[0, 2]) and np.isnan(arr[1, 0]) and np.isnan(arr[0, 1])
    np.testing.assert_allclose(arr[2, 2], (6-30)/(2-30), rtol=1e-6)
    assert result['contrast']['display_vmax'] - result['contrast']['display_vmin'] == pytest.approx(.2)
