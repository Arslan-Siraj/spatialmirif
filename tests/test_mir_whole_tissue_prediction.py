import json
from pathlib import Path
import numpy as np
import pytest

from spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction import (
    bounded_chunk_plan, read_preprocessing, reconstruct, reconstruct_archive, sha256, write_json,
)


def test_training_recipe_from_metadata(tmp_path):
    p=tmp_path/'preprocessing_parameters.json'
    recipe={'dtype':'float32','baseline':{'method':'AsLS','parameters':{'lam':25000.,'p':.02,'niter':11}},
            'smoothing':{'method':'SavitzkyGolay','parameters':{'window_length':9,'polyorder':3}}}
    p.write_text(json.dumps(recipe))
    d=read_preprocessing(p,213)
    assert d['baseline_parameters']==recipe['baseline']['parameters']
    assert d['smoothing_parameters']=={'window_length':9,'polyorder':3,'mode':'interp'}
    assert d['metadata_sha256']==sha256(p)
    recipe['baseline']['method']='Other'
    p.write_text(json.dumps(recipe))
    with pytest.raises(ValueError):read_preprocessing(p,213)


def test_lazy_plan_and_reconstruction():
    wanted=np.zeros((17,23),bool);wanted[1:4,2:7]=True;wanted[13:,18:]=True
    plan,active,total=bounded_chunk_plan(wanted,(7,10),(8,15),4,20)
    cover=np.zeros_like(wanted,int)
    for y0,y1,x0,x1 in plan:
        cover[y0:y1,x0:x1]+=wanted[y0:y1,x0:x1]
        assert (y1-y0)*(x1-x0)<=20
    assert np.array_equal(cover,wanted)
    assert active<total
    score=np.array([[[[.25]*4]*4,[[.75]*4]*4]],np.float32)
    coords=np.array([[0,0],[0,2]])
    mask=np.ones((4,6),bool)
    mean,_,_=reconstruct(score,coords,mask,'mean')
    maximum,_,_=reconstruct(score,coords,mask,'max')
    hann,_,_=reconstruct(score,coords,mask,'hann')
    assert np.allclose(mean[:,2:4],.5)
    assert np.allclose(maximum[:,2:4],.75)
    assert np.isfinite(hann).all() and (hann>=.25).all() and (hann<=.75).all()


def test_reconstruction_pdf_and_legacy_ratio(tmp_path,monkeypatch):
    monkeypatch.setenv('MPLBACKEND','Agg')
    import SimpleITK as sitk
    archive=tmp_path/'archive';archive.mkdir()
    scores=np.ones((1,1,16,16),np.float32)*.9
    eligible=np.ones((16,16),bool)
    ratio=np.linspace(.75,.92,256,dtype=np.float32).reshape(16,16)
    np.save(archive/'patch_probabilities.npy',scores)
    np.save(archive/'tile_coords_yx.npy',np.array([[0,0]]))
    np.save(archive/'eligible_tissue_mask_on_MIR.npy',eligible)
    np.save(archive/'MIR_ratio_raw_offset.npy',ratio)
    ref=sitk.GetImageFromArray(ratio);ref.SetSpacing((.004338395,.004338395));ref.SetOrigin((1.3,2.4))
    sitk.WriteImage(ref,str(archive/'native_reference.nrrd'))
    m=dict(sample='synthetic',folds=[1],tile_count=1,patch_size=16,shape=[16,16],native_shape=[16,16],
           ratio_numerator_bands=[1626.,1630.,1634.],ratio_denominator_band=1466.,
           archive_sha256={f.name:sha256(f) for f in archive.iterdir()})
    write_json(archive/'patch_archive_manifest.json',m)
    write_json(archive/'run_status.json',dict(status='success',manifest_sha256=sha256(archive/'patch_archive_manifest.json')))
    result=reconstruct_archive(archive,dict(dpi=45))
    dest=Path(result['reconstruction_dir'])
    for name in ['MIR_ratio_image','mean_MIR_ratio_cyan_predictions','hann_MIR_ratio_cyan_predictions','max_MIR_ratio_cyan_predictions','whole_MIR_ratio_prediction_comparison']:
        assert (dest/(name+'.pdf')).read_bytes().startswith(b'%PDF')
    for row in result['summary']:assert row['retained_objects']==1 and row['retained_pixels']==256
    assert json.loads((dest/'reconstruction_settings.json').read_text())['ratio_domain_used']=='eligible'
    im=sitk.ReadImage(str(dest/'hann_filtered_plaque_mask.nrrd'))
    np.testing.assert_allclose(im.GetOrigin(),ref.GetOrigin())
    np.testing.assert_allclose(im.GetSpacing(),ref.GetSpacing())


def test_legacy_full_ratio_recovery(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    from spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction import recover_full_ratio_from_raw
    shape=(8,9)
    axis=np.array([1466.,1626.,1630.,1634.])
    raw=np.empty((*shape,4),float)
    raw[:,:,0]=.4
    raw[:,:,1:]=.2+np.arange(shape[0]*shape[1]).reshape(shape)[:,:,None]/1000
    eligible=np.zeros(shape,bool);eligible[2:6,2:6]=True
    offset=.8
    ratio=((raw[:,:,1:].mean(-1)-offset)/(raw[:,:,0]-offset)).astype(np.float32)
    legacy=np.where(eligible,ratio,np.nan)
    class Lazy:
        def __init__(self,a):self.a=a;self.ndim=a.ndim;self.shape=a.shape
        def __getitem__(self,k):return Lazy(self.a[k])
        def compute(self):return self.a
    class Reader:
        def __init__(self,*a,**k):pass
        def GetCube(self,lazy=True):assert lazy;return Lazy(raw)
        def GetXAxis(self):return axis
        def GetSpacing(self):return (.004338395,.004338395)
        def GetMaskArray(self):return np.ones(shape,np.uint8)
    monkeypatch.setitem(sys.modules,'spatialmirif.io.ZarrSpectrumReader',SimpleNamespace(ZarrSpectrumReader=Reader))
    z=tmp_path/'raw.zarr';z.mkdir()
    info=tmp_path/'INFO.txt';info.write_text('test')
    np.save(tmp_path/'wavenumbers_cm1.npy',axis)
    m=dict(source_zarr=str(z),source_info=str(info),ratio_numerator_bands=axis[1:].tolist(),ratio_denominator_band=axis[0],ratio_offset=offset)
    ref=SimpleNamespace(GetSpacing=lambda:(.004338395,.004338395))
    recovered=recover_full_ratio_from_raw(tmp_path,m,eligible,legacy,ref)
    np.testing.assert_array_equal(recovered,ratio)
    corrupted=legacy.copy();corrupted[3,3]+=.1
    with pytest.raises(AssertionError):recover_full_ratio_from_raw(tmp_path,m,eligible,corrupted,ref)
