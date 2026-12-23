"""Synthetic tests for the optional, read-only MIRPatchDataset overlay stage."""
from pathlib import Path
import importlib
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from spatialmirif.patches import overlays as o


def test_settings_defaults_and_partial_override():
    p = o.validate_overlay_settings({'dpi': 30})
    assert p['numerator'] == [1626, 1634]
    assert p['denominator'] == 1466
    assert p['median_half_width'] == .10
    assert p['gamma'] == .75
    assert p['if_percentiles'] == [30, 99.8]
    assert p['dpi'] == 30
    p['numerator'][0] = 100
    assert o.validate_overlay_settings({})['numerator'] == [1626, 1634]
    assert o.validate_overlay_settings({'numerator': 1626})['numerator'] == 1626


@pytest.mark.parametrize('bad', [
    {'unknown': 1}, {'numerator': [1634, 1626]}, {'numerator': True},
    {'gamma': 0}, {'if_percentiles': [95, 30]}, {'dpi': 3.5},
    {'vmin': .5}, {'median_half_width': None, 'vmin': 1, 'vmax': .5},
    {'median_half_width': -1}, {'denominator': float('nan')},
])
def test_invalid_settings(bad):
    with pytest.raises((TypeError, ValueError)):
        o.validate_overlay_settings(bad)


def _write(root, rel, rows):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _rows(root):
    train = [dict(patch_id='P', x0=0, y0=0, x1=2, y1=2, training_label=1),
             dict(patch_id='N', x0=2, y0=2, x1=4, y1=4, training_label=0)]
    _write(root, o.MANIFEST, train)
    for i,(category,_,_) in enumerate(o.EXCLUDED):
        rows = [dict(patch_id=category, x0=i, y0=1, x1=i+2, y1=3)] if i<2 else []
        _write(root, f'07_IF_excluded_patches/{category}/patch_manifest.csv', rows)
    return train


def test_exact_category_bounds_and_empty_exclusions(tmp_path):
    _rows(tmp_path)
    training, excluded = o.read_patch_groups(tmp_path, (6,6), 2)
    assert training[0][0] == 'Positive' and training[0][2] == 'lime'
    assert training[1][0] == 'Negative' and training[1][2] == 'yellow'
    np.testing.assert_array_equal(training[0][1], [[0,0,2,2]])
    np.testing.assert_array_equal(training[1][1], [[2,2,4,4]])
    assert [len(g[1]) for g in excluded] == [1,1,0]
    assert excluded[2][1].shape == (0,4)


@pytest.mark.parametrize('change', [dict(x0=.5), dict(x1=8), dict(x1=3), dict(training_label=2), dict(patch_id='N')])
def test_bad_training_bounds_or_labels(tmp_path, change):
    rows = _rows(tmp_path)
    rows[0].update(change)
    _write(tmp_path,o.MANIFEST,rows)
    with pytest.raises(ValueError):
        o.read_patch_groups(tmp_path, (6,6), 2)


def test_rendering_and_stage_publication(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    _rows(tmp_path)
    train, excluded = o.read_patch_groups(tmp_path, (6,6), 2)
    stage, final, backup = [tmp_path/p for p in ('stage.partial','stage','stage.backup')]
    stage.mkdir()
    image = np.linspace(.6, 1, 36).reshape(6,6)
    image[-1,:] = np.nan
    files = o._draw(image, train+excluded, 'overlay', stage, lo=.6, hi=1, gamma=.75, dpi=30)
    assert len(files)==2 and all(Path(f).stat().st_size>0 for f in files)
    record = o._rewrite_paths({'files':files, 'source':str(tmp_path/'input.nrrd')},stage,final)
    assert record['source']==str(tmp_path/'input.nrrd')
    o._publish(stage,final,backup)
    assert all(Path(f).exists() for f in record['files'])
    assert not stage.exists() and not backup.exists()
    stage.mkdir(); (stage/'replacement').write_text('ok')
    o._publish(stage,final,backup)
    assert (final/'replacement').is_file() and not (final/'overlay.png').exists()


@pytest.mark.parametrize("with_if", [True, False])
def test_pipeline_with_mock_ratio_reader(tmp_path, monkeypatch, with_if):
    """Exercise the full overlay orchestration without proprietary data or NRRD I/O.

    The ratio engine is mocked; its real algorithm is covered by the package's
    SpectralRatioImaging tests. Actual SimpleITK grid operations are tested below.
    """
    root = tmp_path/'patches'; root.mkdir(); _rows(root)
    source = tmp_path/'source'; source.mkdir()
    inputs = {k:str(source/k) for k in ('mir_reference_nrrd','mir_zarr','mir_info','if_reference_nrrd','if_accepted_ids_nrrd')}
    if not with_if: inputs.pop('if_reference_nrrd')
    for p in inputs.values(): Path(p).touch()
    before = {p: p.read_bytes() for p in root.rglob('*.csv')}
    mask = np.ones((6,6), bool); mask[0,0]=False
    excluded = np.zeros_like(mask); excluded[0,1]=True
    measured = np.ones_like(mask); measured[0,2]=False
    valid = mask & ~excluded & measured
    reader_valid = np.ones_like(mask); reader_valid[0,3]=False
    ratio_mask = valid & reader_valid
    ratio_mask[0,4] = False  # Simulated zero denominator.
    ratio = np.where(ratio_mask, .8, np.nan)
    fake_sitk = types.SimpleNamespace(ReadImage=lambda path: object())
    monkeypatch.setitem(sys.modules,'SimpleITK',fake_sitk)
    monkeypatch.setattr(o, '_array2d', lambda image: np.zeros_like(mask))
    def on_grid(path, ref, mask=False):
        if str(path).endswith(o.TISSUE): return globals_mask
        if str(path).endswith(o.MANUAL): return excluded
        if str(path).endswith(o.MEASURED): return measured
        return ratio
    globals_mask = mask
    monkeypatch.setattr(o,'_on_grid',on_grid)
    def if_display(path, ids, ref, valid, percentiles):
        np.testing.assert_array_equal(valid,ratio_mask)
        assert percentiles==[30,99.8]
        return np.where(valid,.5,np.nan),0,1
    monkeypatch.setattr(o,'_if_on_mir',if_display)
    class FakeImager:
        def __init__(self, *, source, info_path, reference_nrrd, output_dir, pz, overwrite):
            self.output_dir=Path(output_dir); self.valid=reader_valid.copy()
            assert source==inputs['mir_zarr'] and not overwrite
        def GenerateRatioImage(self, **kw):
            assert kw['offset_mode']=='numerator_max' and kw['use_tissue_mask'] is False
            assert kw['numerator']==[1626,1634] and kw['denominator']==1466
            assert kw['median_half_width']==.1 and kw['gamma']==.75
            np.testing.assert_array_equal(self.valid, valid & reader_valid)
            result={ext:str(self.output_dir/f'ratio.{ext}') for ext in ('nrrd','png','pdf','json')}
            for ext in ('nrrd','png','pdf'): Path(result[ext]).write_text('stub')
            result['contrast']={'display_vmin':.7,'display_vmax':.9}
            result['metadata']={'outputs':{ext:result[ext] for ext in ('nrrd','png','pdf','json')}}
            Path(result['json']).write_text(json.dumps(result['metadata']))
            return result
    fake = types.ModuleType('spatialmirif.MIRprocessing'); fake.SpectralRatioImaging=FakeImager
    monkeypatch.setitem(sys.modules,'spatialmirif.MIRprocessing',fake)
    cfg={'sample_name':'synthetic','parameters':{'patch_size':2,'zarr_pz_um':10,'patch_overlay':{'dpi':30}},
         'output_options':{'show_figures':False}}
    report=o.generate_patch_overlays(cfg,inputs,root)
    dest=root/o.STAGE
    assert report['status']=='success' and report['training_data_changed'] is False
    assert report['finite_ratio_pixels']==int(ratio_mask.sum())
    assert len(report['figures']) == (18 if with_if else 6)  # 3 ratio plus up to 7 IF types.
    assert (report['if_contrast'] is not None) == with_if
    assert all(Path(p).is_file() for p in report['figures'])
    assert all(Path(p).parent==dest for p in report['figures'])
    assert Path(report['ratio']['nrrd']).is_file()
    assert '.partial' not in (dest/'ratio.json').read_text()
    assert not (root/(o.STAGE+'.partial')).exists()
    assert before=={p:p.read_bytes() for p in before}
    with pytest.raises(FileExistsError): o.generate_patch_overlays(cfg,inputs,root)


def test_real_geometry_and_if_resampling(tmp_path):
    sitk=pytest.importorskip('SimpleITK')
    a=np.arange(36,dtype=np.float32).reshape(6,6)
    ref=sitk.GetImageFromArray(a);ref.SetSpacing((.004,.005));ref.SetOrigin((1.,2.))
    p=tmp_path/'ref.nrrd';sitk.WriteImage(ref,str(p))
    np.testing.assert_array_equal(o._on_grid(p,ref),a)
    wrong=sitk.Image(ref);wrong.SetOrigin((0.,2.));wp=tmp_path/'wrong.nrrd';sitk.WriteImage(wrong,str(wp))
    with pytest.raises(ValueError,match='geometry mismatch'):o._on_grid(wp,ref)
    valid=np.ones_like(a,dtype=bool);valid[0,0]=False
    display,lo,hi=o._if_on_mir(p,p,ref,valid,[30,99.8])
    np.testing.assert_allclose(display[valid],a[valid],atol=1e-5)
    assert np.isnan(display[0,0]) and lo<hi


def test_overlays_only_uses_completed_dataset_without_rerunning(tmp_path, monkeypatch):
    """Integration test for the actual installed MIRPatchDataset entry point."""
    w=importlib.import_module('spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchDataset')
    assert hasattr(w.MIRPatchDataset,'GeneratePatchOverlays')
    root=tmp_path/'output';root.mkdir()
    inputs={}
    for key in w.REQUIRED_IMAGE_NAMES:
        path=tmp_path/'inputs'/key;path.parent.mkdir(exist_ok=True);path.touch();inputs[key]=str(path)
    zarr=tmp_path/'inputs'/'spectra.zarr';zarr.mkdir();inputs['mir_zarr']=str(zarr)
    info=tmp_path/'inputs'/'INFO.txt';info.touch();inputs['mir_info']=str(info)
    # IF accepted map normally sits inside FINAL_positive_plaques; use proper hierarchy
    # to avoid the original output-protection check on the source ancestor.
    ids=tmp_path/'if_workflow'/'FINAL_positive_plaques'/'ids.nrrd';ids.parent.mkdir(parents=True);ids.touch()
    inputs['if_accepted_ids_nrrd']=str(ids)
    cfg={'$schema_version':1,'sample_name':'synthetic','paths':{**inputs,'output_dir':str(root)},
         'parameters':{'patch_size':2},'output_options':{'run_full_spectral_qc':True,'save_figures':True}}
    path=tmp_path/'cfg.jsonc';path.write_text('// annotated input\n'+json.dumps(cfg))
    status=root/'run_status.json';status.write_text(json.dumps({'status':'success','sample_name':'synthetic','full_spectral_QC_completed':True}))
    (root/'output_manifest.json').write_text(json.dumps({'input_paths':inputs}))
    previous=status.read_bytes()
    monkeypatch.setattr(w,'run_section',lambda *a,**k: pytest.fail('must not rerun dataset'))
    calls=[]
    def mock(cfg,inputs,dest,*,overwrite):
        calls.append((cfg,inputs,dest,overwrite));return {'output_dir':str(dest/o.STAGE)}
    monkeypatch.setattr(o,'generate_patch_overlays',mock)
    w.MIRPatchDataset.GeneratePatchOverlays(path)
    assert len(calls)==1 and calls[0][0]['output_options']['generate_patch_overlays'] is True
    assert calls[0][2]==root and calls[0][3] is False and status.read_bytes()==previous
    assert w.main(['--config-json',str(path),'--overlays-only','--overwrite-overlays'])==0
    assert calls[-1][3] is True and status.read_bytes()==previous
    status.write_text(json.dumps({'status':'failed','sample_name':'synthetic','full_spectral_QC_completed':True}))
    with pytest.raises(ValueError,match='successful MIRPatchDataset'):
        w.MIRPatchDataset.GeneratePatchOverlays(path)
