"""Synthetic tests for the explicit-file Workflow 5 and final-only exports."""
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

w = importlib.import_module('spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchSpectralPreprocessing')


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    src=tmp_path/'raw';src.mkdir();patch=tmp_path/'patch';patch.mkdir()
    axis=np.arange(1800.,1399.,-4.)
    rng=np.random.default_rng(42)
    x=np.arange(len(axis)); base=.2+.001*x+.15*np.exp(-((axis-1630)/18)**2)+.08*np.exp(-((axis-1466)/12)**2)
    X=(base[None,None,None,:]+rng.normal(0,.002,(2,16,16,len(axis)))).astype('float32')
    np.save(src/'spectral_patches.npy',X);np.save(src/'patch_labels.npy',[1,0]);np.save(src/'wavenumbers_cm1.npy',axis)
    pd.DataFrame([dict(patch_id='pos',sample='S',label=1,x0=0,y0=0,x1=16,y1=16,source_if_label=7),dict(patch_id='neg',sample='S',label=0,x0=16,y0=0,x1=32,y1=16,source_if_label=np.nan)]).to_csv(src/'patch_index.csv',index=False)
    for name in w.ANNOTATIONS.values():
        p=patch/name;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
    ref=tmp_path/'ref.nrrd';ref.touch()
    ids=np.zeros((16,32),int);ids[6:9,6:9]=7;ids[1,1]=8
    ann={'reference':np.ones_like(ids,float),'ids':ids,'protected':ids>0,'tissue':np.ones_like(ids,bool),'measured':np.ones_like(ids,bool)}
    monkeypatch.setattr(w,'read_annotations',lambda cfg:ann)
    # Deliberately use nonstandard source filenames: the workflow must read the
    # explicit paths, not reconstruct input paths from directory conventions.
    paths = {'mir_reference_nrrd': str(ref), 'output_dir': str(tmp_path/'out')}
    for key, name in w.DATASET_FILES.items():
        target = src / ('source_' + name)
        (src/name).rename(target)
        paths[key] = str(target)
    for key, name in w.ANNOTATIONS.items():
        target = patch / ('source_' + Path(name).name)
        (patch/name).rename(target)
        paths[w.ANNOTATION_PATH_KEYS[key]] = str(target)
    config={'sample_name':'S','paths':paths,'output_options':{'save_figures':False,'show_progress':False,'dpi':35,'figure_formats':['png']},'spectral_analysis':{'examples_per_class':1,'max_individual_spectra':2}}
    path=tmp_path/'cfg.json';path.write_text(json.dumps(config))
    return path,config,X,axis,ann


def test_full_export(dataset, monkeypatch):
    path,cfg,X,axis,ann=dataset
    old=Path(cfg['paths']['spectral_patches_npy']);original=old.read_bytes()
    # Verify no full derivative cube is allocated even inside the .partial directory.
    allocated = []
    open_memmap = np.lib.format.open_memmap
    def tracked_memmap(filename, *args, **kwargs):
        mode = kwargs.get('mode', args[0] if args else 'r+')
        if mode.startswith('w'):
            allocated.append(Path(filename).name)
        return open_memmap(filename, *args, **kwargs)
    monkeypatch.setattr(np.lib.format, 'open_memmap', tracked_memmap)
    report=w.MIRPatchSpectralPreprocessing.RunFromConfig(path);out=Path(report['output_dir'])
    assert allocated == ['spectral_patches_AsLS_SG.npy']
    assert not out.with_name(out.name + '.partial').exists()
    assert report['status']=='success'
    pre=np.load(out/'spectral_patches_AsLS_SG.npy')
    assert pre.shape==X.shape and np.isfinite(pre).all()
    assert report['preprocessed_file']=='spectral_patches_AsLS_SG.npy'
    assert report['derivative_file'] is None
    assert report['second_derivative_exported'] is False
    assert report['ratio_arrays_exported'] is False
    assert {f.name for f in out.glob('*.npy')} == {
        'spectral_patches_AsLS_SG.npy', 'patch_mean_spectra_AsLS_SG.npy',
        'patch_labels.npy', 'wavenumbers_cm1.npy', 'selected_patch_region_codes.npy',
    }
    np.testing.assert_allclose(np.load(out/'patch_mean_spectra_AsLS_SG.npy'),
                               pre.mean(axis=(1,2),dtype=np.float64))
    # The conventional derivative remains numerically correct in the CSV diagnostics.
    expected=w.SpectralDerivative.apply(pre,x_axis=axis,order=2,window_length=11,polyorder=3,negative=False).astype('float32')
    summary=pd.read_csv(out/'full_dataset_patch_mean_spectra.csv')
    for i, label in enumerate([1,0]):
        rows=summary[(summary.representation=='d2') & (summary.label==label)]
        np.testing.assert_allclose(rows['mean'],expected[i].mean(axis=(0,1),dtype=np.float64),rtol=1e-6,atol=1e-10)
    assert old.read_bytes()==original and not (out/'spectral_patches.npy').exists()
    assert (out/'patch_index.csv').read_bytes()==Path(cfg['paths']['patch_index_csv']).read_bytes()
    assert np.array_equal(np.load(out/'patch_labels.npy'),[1,0])
    codes=np.load(out/'selected_patch_region_codes.npy')
    assert (codes[1]==5).sum()==15 and (codes[0]==1).sum()==9 and (codes[0]==3).sum()==1
    assert (codes[0]==4).any() and (codes[0]==2).any()
    assert json.loads((out/'run_status.json').read_text())['status']=='success'
    assert len(pd.read_csv(out/'ratio_numerical_QC_Mean1626_1634_over_1466.csv'))==4
    with pytest.raises(FileExistsError):w.run(path)


def test_methods_none_and_invalid(dataset):
    path,cfg,X,axis,_=dataset
    cfg['preprocessing']={'baseline':{'method':'None'},'smoothing':{'method':'None'}};path.write_text(json.dumps(cfg))
    settings=w.read_config(path);p,d=w.process_batch(X[0],axis,settings)
    np.testing.assert_array_equal(p,X[0]);assert d.shape==p.shape
    cfg['preprocessing']['baseline']['method']='RubberBand';path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='not implemented'):w.read_config(path)


def test_region_partition(dataset):
    path,cfg,X,axis,ann=dataset;a=w.read_config(path)['spectral_analysis']
    m=w.region_masks(ann['ids'][:,:16],ann['tissue'][:,:16],ann['protected'][:,:16],1,7,a)
    assert not (m['target']&m['local']).any()
    assert not (m['local']&m['other_tissue']).any()
    assert (m['target']|m['local']|m['other_tissue']|m['other_ids']).all()
    with pytest.raises(ValueError,match='protected'):w.region_masks(ann['ids'][:,:16],ann['tissue'][:,:16],ann['protected'][:,:16],0,None,a)


def test_check_only_and_failure(dataset):
    path,cfg,X,axis,ann=dataset
    assert w.MIRPatchSpectralPreprocessing.CheckInputs(path)['status']=='inputs_validated'
    assert not Path(cfg['paths']['output_dir']).exists()
    X[0,0,0,0]=np.nan;np.save(Path(cfg['paths']['spectral_patches_npy']),X)
    with pytest.raises(ValueError,match='pos'):w.run(path)
    assert not Path(cfg['paths']['output_dir']).exists()
    assert json.loads((Path(cfg['paths']['output_dir']+'.partial')/'run_status.json').read_text())['status']=='failed'


def test_figures(dataset, monkeypatch):
    import matplotlib
    matplotlib.use('Agg',force=True)
    path,cfg,X,axis,_=dataset
    cfg['output_options']['save_figures']=True
    path.write_text(json.dumps(cfg))
    result=w.run(path);out=Path(result['output_dir'])
    expected=['03_positive_patch_01_full_range','03_positive_patch_01_1500_1750','03_positive_patch_01_1600_1700','03_combined_positive_patches_1500_1750','05_class_and_region_mean_spectra_1600_1700','07_ratio_comparison_Mean1626_1634_over_1466','08_positive_ratio_outline_Mean1626_1634_over_1466']
    for name in expected:assert (out/'figures'/f'{name}.png').stat().st_size>100


def test_ratio_numerics(dataset):
    path,cfg,X,axis,_=dataset; c=w.read_config(path)
    examples=[dict(raw=X[i],pre=X[i]*2,valid=np.ones(X.shape[1:3],bool),label=1-i,patch_id=str(i)) for i in range(2)]
    ratios,audit,contrast,tag,label=w.compute_ratios(axis,examples,c)
    ni=(axis>=1626)&(axis<=1634);di=np.argmin(abs(axis-1466));n=X[...,ni].mean(-1,dtype=float);d=X[...,di].astype(float);M=n.max()
    exp=np.divide(n-M,d-M,out=np.full(n.shape,np.nan),where=abs(d-M)>1e-8)
    np.testing.assert_allclose(np.stack(ratios['raw'][0]),exp,equal_nan=True)
    np.testing.assert_allclose(ratios['raw'][0],ratios['pre'][0],equal_nan=True)


def test_real_geometry_if_available(tmp_path):
    sitk=pytest.importorskip('SimpleITK')
    ref=sitk.GetImageFromArray(np.zeros((16,32),np.float32));ref.SetSpacing((.005,.005));ref.SetOrigin((1.,2.))
    path=tmp_path/'ref.nrrd';sitk.WriteImage(ref,str(path))
    for name in w.ANNOTATIONS.values():
        p=tmp_path/name;p.parent.mkdir(exist_ok=True,parents=True);sitk.WriteImage(ref,str(p))
    cfg={'paths':{'mir_reference_nrrd':str(path), **{w.ANNOTATION_PATH_KEYS[k]: str(tmp_path/v) for k,v in w.ANNOTATIONS.items()}}}
    assert w.read_annotations(cfg)['ids'].shape==(16,32)
    bad=sitk.Image(ref);bad.SetOrigin((0.,0.));sitk.WriteImage(bad,str(tmp_path/w.ANNOTATIONS['ids']))
    with pytest.raises(ValueError,match='GetOrigin'):w.read_annotations(cfg)


def test_signed_second_derivative_and_batch_invariance(dataset):
    path,cfg,X,axis,_=dataset
    cfg['preprocessing']={'baseline':{'method':'None'},'smoothing':{'method':'None'},'dtype':'float64'}
    path.write_text(json.dumps(cfg)); c=w.read_config(path)
    data=np.broadcast_to((axis-1600.)**2,(4,len(axis))).copy()
    pre,d2=w.process_batch(data,axis,c)
    np.testing.assert_array_equal(pre,data)
    np.testing.assert_allclose(d2,2.,rtol=0,atol=1e-8)
    np.testing.assert_allclose(d2,np.concatenate([w.process_batch(data[i:i+1],axis,c)[1] for i in range(len(data))]),atol=1e-10)


def test_notebook_parity_and_optional_exports(dataset):
    path,cfg,X,axis,_=dataset
    cfg['output_options'].update(copy_raw_cube=True,export_baseline_corrected=True)
    path.write_text(json.dumps(cfg)); c=w.read_config(path)
    result=w.run(path);out=Path(result['output_dir'])
    bc=w.BaselineCorrection.apply(X[0],strategy='AsLS',lam=1e5,p=.01,niter=20).astype('float32')
    sg=w.SpectralSmoothing.apply(bc,strategy='SavitzkyGolay',window_length=7,polyorder=2).astype('float32')
    d2=w.SpectralDerivative.apply(sg,x_axis=axis,order=2,window_length=11,polyorder=3,negative=False).astype('float32')
    np.testing.assert_array_equal(np.load(out/'spectral_patches_baseline_corrected.npy')[0],bc)
    np.testing.assert_array_equal(np.load(out/'spectral_patches_AsLS_SG.npy')[0],sg)
    summary=pd.read_csv(out/'full_dataset_patch_mean_spectra.csv')
    np.testing.assert_allclose(summary[(summary.representation=='d2') & (summary.label==1)]['mean'],d2.mean(axis=(0,1),dtype=np.float64),rtol=1e-6,atol=1e-10)
    assert not (out/'spectral_patches_second_derivative.npy').exists()
    np.testing.assert_array_equal(np.load(out/'spectral_patches.npy'),X)
    assert 'COMPLETE' in (out/'run.log').read_text()
    assert len(json.loads((out/'dataset_metadata.json').read_text())['source_files'])==9


@pytest.mark.parametrize('baseline,smoothing,tag', [
    ('AsLS', 'SavitzkyGolay', 'AsLS_SG'),
    ('AsLS', 'None', 'AsLS'),
    ('None', 'SavitzkyGolay', 'SG'),
    ('None', 'None', 'Raw'),
])
def test_method_specific_names(dataset, baseline, smoothing, tag):
    path,cfg,X,axis,_=dataset
    cfg['preprocessing']={'baseline':{'method':baseline},'smoothing':{'method':smoothing}}
    path.write_text(json.dumps(cfg))
    c=w.read_config(path)
    assert w.preprocessing_tag(c)==tag
    report=w.MIRPatchSpectralPreprocessing.CheckInputs(path)
    assert report['preprocessed_file']==f'spectral_patches_{tag}.npy'


def test_explicit_relative_paths_and_missing_file(dataset):
    path,cfg,X,axis,_=dataset
    cfg['paths']={k:str(Path(v).relative_to(path.parent)) for k,v in cfg['paths'].items()}
    path.write_text(json.dumps(cfg))
    result=w.MIRPatchSpectralPreprocessing.CheckInputs(path)
    assert len(result['required_files'])==9
    assert all(Path(p).is_absolute() for p in result['required_files'])
    cfg['paths']['patch_labels_npy']='nonexistent_labels.npy'
    path.write_text(json.dumps(cfg))
    with pytest.raises(FileNotFoundError,match='nonexistent_labels.npy'):
        w.MIRPatchSpectralPreprocessing.CheckInputs(path)


def test_legacy_config_normalizes_to_explicit_paths(dataset):
    path,cfg,X,axis,_=dataset
    src=Path(cfg['paths']['spectral_patches_npy']).parent
    patch=Path(cfg['paths']['mir_positive_ids_nrrd']).parent
    for k,name in w.DATASET_FILES.items():
        Path(cfg['paths'][k]).rename(src/name)
    for k,name in w.ANNOTATIONS.items():
        dest=patch/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        Path(cfg['paths'][w.ANNOTATION_PATH_KEYS[k]]).rename(dest)
    cfg['paths']={'input_dir':str(src),'patch_dataset_dir':str(patch),
                  'mir_reference_nrrd':cfg['paths']['mir_reference_nrrd'],
                  'output_dir':cfg['paths']['output_dir']}
    path.write_text(json.dumps(cfg))
    c=w.read_config(path)
    assert set(c['paths'])==set(w.INPUT_PATH_KEYS)|{'output_dir'}
    assert w.MIRPatchSpectralPreprocessing.CheckInputs(path)['status']=='inputs_validated'


def test_output_overlap_and_existing_partial(dataset):
    path,cfg,X,axis,_=dataset
    original=cfg['paths']['output_dir']
    cfg['paths']['output_dir']=str(Path(cfg['paths']['spectral_patches_npy']).parent)
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='overlap'):
        w.run(path)
    cfg['paths']['output_dir']=original
    path.write_text(json.dumps(cfg))
    partial=Path(original+'.partial');partial.mkdir()
    sentinel=partial/'keep.txt';sentinel.write_text('existing unfinished run')
    with pytest.raises(FileExistsError,match='partial/backup'):
        w.run(path)
    assert sentinel.read_text()=='existing unfinished run'
