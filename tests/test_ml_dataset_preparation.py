"""Synthetic datasets in the actual Workflow 3/4/5 output format; no private data."""
import importlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from spatialmirif.ml_dataset import MIRDataset
from spatialmirif.ml_dataset.pixel_labels import build_pixel_labels
from spatialmirif.ml_dataset.validation import read_positive_ids
from spatialmirif.workflows.MIRIFDatasetPreparation import MIRMLDatasetPreparation

wf = importlib.import_module('spatialmirif.workflows.MIRIFDatasetPreparation.MIRMLDatasetPreparation')


def write_json(p,obj):
    p.write_text(json.dumps(obj),encoding='utf-8')


def make_section(root,sid,*,slide=None):
    paths={}
    # W3-style schema: sample_name, training_label, source_if_label.
    df=pd.DataFrame([dict(patch_id=f'{sid}_POS_1',sample_name=sid,training_label=1,source_if_label=1,x0=0,y0=0,x1=2,y1=2,patch_size=2),
                     dict(patch_id=f'{sid}_POS_2',sample_name=sid,training_label=1,source_if_label=2,x0=1,y0=0,x1=3,y1=2,patch_size=2),
                     dict(patch_id=f'{sid}_NEG_1',sample_name=sid,training_label=0,source_if_label=None,x0=4,y0=0,x1=6,y1=2,patch_size=2),
                     dict(patch_id=f'{sid}_NEG_2',sample_name=sid,training_label=0,source_if_label=None,x0=4,y0=2,x1=6,y1=4,patch_size=2)])
    p3=root/sid/'w3'
    df['sample']=sid;df['label']=df.training_label;df['plaque_id']=df.source_if_label
    for name,cube_name in [('raw','spectral_patches.npy'),('pre','spectral_patches_AsLS_SG.npy')]:
        d=root/sid/name;d.mkdir(parents=True);paths[name]=str(d)
        X=np.arange(4*2*2*4,dtype=np.float32).reshape(4,2,2,4)
        if name=='pre': X+=10
        np.save(d/cube_name,X);np.save(d/'patch_labels.npy',df.label.to_numpy(dtype=np.int8));np.save(d/'wavenumbers_cm1.npy',np.array([1800.,1700.,1600.,1500.]))
        df.to_csv(d/'patch_index.csv',index=False)
    return dict(section_id=sid,slide_id=slide or sid,paths={'raw_dataset_dir':paths['raw'],'preprocessed_dataset_dir':paths['pre'],'patch_dataset_dir':str(p3)})


def section_files(section, representation, *, pixel=False):
    p=section['paths'];d=Path(p['raw_dataset_dir' if representation=='Raw' else 'preprocessed_dataset_dir'])
    files=dict(spectral_patches_npy=str(d/('spectral_patches.npy' if representation=='Raw' else 'spectral_patches_AsLS_SG.npy')),
               patch_labels_npy=str(d/'patch_labels.npy'),patch_index_csv=str(d/'patch_index.csv'),wavenumbers_cm1_npy=str(d/'wavenumbers_cm1.npy'))
    if pixel:
        f=Path(p['patch_dataset_dir'])/'11_annotations/MIR_positive_plaque_original_IDs.nrrd'
        f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b'synthetic')
        files['mir_positive_ids_nrrd']=str(f)
    return {**section,'paths':files}


def config(tmp_path,n=4,representation='Raw',pixel=False):
    sections=[section_files(make_section(tmp_path,f's{i}'),representation,pixel=pixel) for i in range(n)]
    c={'$schema_version':3,'dataset_name':'example','sections':sections,'spectral_representation':representation,
       'splitting':{'independent_test_sections':[f's{n-1}'],'n_splits':min(3,n-1)},'supervision':{'generate_pixel_labels':pixel},
       'output_options':{'output_dir':str(tmp_path/'frozen'),'save_figures':False}}
    p=tmp_path/'config.jsonc';save(c,p)
    return c,p


def switch_to_pre(c,root):
    c['spectral_representation']='AsLS_SG'
    for s in c['sections']:
        d=root/s['section_id']/'pre';p=s['paths']
        p.update(spectral_patches_npy=str(d/'spectral_patches_AsLS_SG.npy'),patch_labels_npy=str(d/'patch_labels.npy'),patch_index_csv=str(d/'patch_index.csv'),wavenumbers_cm1_npy=str(d/'wavenumbers_cm1.npy'))


def save(c,p): p.write_text('// test JSONC\n'+json.dumps(c),encoding='utf-8')


def masks():
    a=np.zeros((4,6),dtype=np.int32);a[0,1]=1;a[1,1]=2
    return a


def test_multi_section_and_loader(tmp_path):
    c,p=config(tmp_path,7)
    assert MIRMLDatasetPreparation.CheckInputs(p)['n_sections']==7
    out=Path(c['output_options']['output_dir']);assert not out.exists()
    MIRMLDatasetPreparation.RunFromConfig(p)
    assert not (out/'04_combined_cubes').exists()
    assert not list(out.rglob('spectral_patches*.npy'))
    raw=MIRDataset(out,'Raw',verify_hashes=True)
    switch_to_pre(c,tmp_path);c['splitting']['reuse_dataset_dir']=str(out);c['output_options']['output_dir']=str(tmp_path/'pre_frozen');save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    pre=MIRDataset(tmp_path/'pre_frozen','AsLS_SG')
    assert len(raw)==28 and np.array_equal(raw.labels,pre.labels)
    test=raw.get_split(split='independent_test');assert len(test)==4
    allval=[]
    for i in range(1,4):
        tr=raw.get_split(i,'train');v=raw.get_split(i,'validation');pv=pre.get_split(i,'validation')
        assert not set(tr.indices)&set(v.indices) and not set(tr.indices)&set(test.indices)
        assert not set(v.indices)&set(test.indices)
        assert set(raw.index.iloc[tr.indices].section_id).isdisjoint(raw.index.iloc[v.indices].section_id)
        assert np.array_equal(v.indices,pv.indices)
        x,y=v[0];xp,yp=pv[0];np.testing.assert_array_equal(xp,x+10);assert y==yp
        allval.extend(v.indices)
    assert sorted(allval)==raw.get_split(split='development').indices.tolist()
    with pytest.raises(FileExistsError): MIRMLDatasetPreparation.RunFromConfig(p)


@pytest.mark.parametrize('representation', ['Raw','AsLS_SG'])
def test_single_representation(tmp_path,representation):
    c,p=config(tmp_path,3,representation=representation)
    import shutil
    for s in c['sections']: shutil.rmtree(tmp_path/s['section_id']/('raw' if representation=='AsLS_SG' else 'pre'))
    save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    d=MIRDataset(c['output_options']['output_dir'],representation)
    assert d[0][0].shape==(2,2,4)
    assert not (d.root/'pixel_labels').exists()
    with pytest.raises(ValueError,match='Pixel supervision'): d.get_split(1,target='pixel')


@pytest.mark.parametrize('problem,match', [('axis','incompatible'),('label','labels, index'),('slide','slide_id crosses'),('count','development groups'),('fixed','Duplicate')])
def test_invalid_inputs(tmp_path,problem,match):
    c,p=config(tmp_path,representation='AsLS_SG');d=Path(c['sections'][0]['paths']['spectral_patches_npy']).parent
    if problem=='axis': np.save(d/'wavenumbers_cm1.npy',[1801.,1700.,1600.,1500.])
    if problem=='label': np.save(d/'patch_labels.npy',[0,1,0,0])
    if problem=='reorder':
        q=pd.read_csv(d/'patch_index.csv');q.iloc[[1,0,2,3]].to_csv(d/'patch_index.csv',index=False)
    if problem=='slide':
        c['splitting']['group_by']='slide_id'
        c['sections'][0]['slide_id']=c['sections'][-1]['slide_id']='same_slide'
    if problem=='count': c['splitting']['n_splits']=4
    if problem=='fixed': c['splitting']['fixed_validation_folds']={'1':['s0'],'2':['s0'],'3':['s2']}
    save(c,p)
    with pytest.raises(ValueError,match=match): MIRMLDatasetPreparation.CheckInputs(p)
    assert not Path(c['output_options']['output_dir']).exists()


def test_grouping_and_fixed(tmp_path):
    c,p=config(tmp_path,5);c['splitting'].update(group_by='slide_id',n_splits=2,fixed_validation_folds={'1':['s0','s1'],'2':['s2','s3']})
    for s,a in zip(c['sections'],['a','a','b','b','c']):s['slide_id']=a
    save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    d=MIRDataset(c['output_options']['output_dir']);v=d.get_split(1,'validation')
    assert set(d.index.iloc[v.indices].section_id)=={'s0','s1'}
    c['splitting']['fixed_validation_folds']={'1':['s0','s2'],'2':['s1','s3']};save(c,p)
    with pytest.raises(ValueError,match='slide_id overlap'): MIRMLDatasetPreparation.CheckInputs(p)


def test_reuse_and_source_mutation(tmp_path):
    c,p=config(tmp_path);MIRMLDatasetPreparation.RunFromConfig(p);old=Path(c['output_options']['output_dir'])
    c['splitting']['reuse_dataset_dir']=str(old);c['splitting']['random_seed']=999;c['output_options']['output_dir']=str(tmp_path/'v2')
    switch_to_pre(c,tmp_path);save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    a=pd.read_csv(old/'patch_index.csv');b=pd.read_csv(tmp_path/'v2/patch_index.csv');pd.testing.assert_frame_equal(a,b)
    with np.load(old/'splits.npz') as first, np.load(tmp_path/'v2/splits.npz') as second:
        for k in first.files: np.testing.assert_array_equal(first[k],second[k])
    path=Path(c['sections'][0]['paths']['spectral_patches_npy']);x=np.load(path);x+=1;np.save(path,x)
    with pytest.raises(ValueError,match='Frozen source changed'): MIRDataset(tmp_path/'v2','AsLS_SG')


def test_pixel_targets_and_loader(tmp_path,monkeypatch):
    c,p=config(tmp_path,3,pixel=True)
    monkeypatch.setattr(wf,'read_positive_ids',lambda ap:masks());save(c,p)
    MIRMLDatasetPreparation.RunFromConfig(p);d=MIRDataset(c['output_options']['output_dir'])
    targets=np.load(d.root/'pixel_labels/s0.npy')
    summary=pd.read_csv(d.root/'summary.csv');r=summary.loc[summary.section_id.eq('s0')].iloc[0]
    assert r.positive_pixels_before==4 and (targets==1).sum()==4 and (targets==0).sum()==8
    assert r.supervised_pixels_before==12 and r.supervised_pixels_after==12 and r.supervised_pixels_removed==0
    assert r.patches_before==r.patches_after==4 and r.patches_removed==0
    assert len(list((d.root/'pixel_labels').glob('*.npy')))==3
    view=d.get_split(split='independent_test',target='pixel');assert len(view)==12 and view[0][0].shape==(4,)
    v=d.get_split(split='independent_test',target='pixel_mask');assert v[0][1].shape==(2,2)
    # Positive windows share the two accepted pixels; background stays ignored.
    assert (targets[0]==1).sum()==2 and (targets[1]==1).sum()==2
    assert (targets[:2]==-1).sum()==4
    assert (targets[2:]==0).all()
    assert d.metadata['pixel_label_policy']=='all_patch_occurrences'
    assert r.pixel_occurrences==16
    idx=pd.read_csv(Path(c['sections'][0]['paths']['patch_index_csv']))
    m=masks();m[0,4]=3
    with pytest.raises(ValueError,match='overlaps accepted plaque'): build_pixel_labels(idx,m,(2,2))
    m=masks();m[1,1]=0
    with pytest.raises(ValueError,match='lacks target plaque ID'): build_pixel_labels(idx,m,(2,2))
    with pytest.raises(ValueError,match='Out-of-grid'): build_pixel_labels(idx,masks()[:,:5],(2,2))


def test_read_projected_plaque_ids(tmp_path):
    sitk=pytest.importorskip('SimpleITK')
    a=masks();im=sitk.GetImageFromArray(a[None]);im.SetSpacing((0.002,0.002,0.01));im.SetOrigin((1.,2.,3.))
    p=tmp_path/'ids.nrrd';sitk.WriteImage(im,str(p));np.testing.assert_array_equal(read_positive_ids(p),a)
    sitk.WriteImage(sitk.GetImageFromArray(a.astype(np.float32)),str(p))
    with pytest.raises(ValueError,match='nonnegative integers'): read_positive_ids(p)


def test_output_protection_and_frozen_files(tmp_path):
    c,p=config(tmp_path);old=c['output_options']['output_dir'];c['output_options']['output_dir']=str(Path(c['sections'][0]['paths']['spectral_patches_npy']).parent);save(c,p)
    with pytest.raises(ValueError,match='overlap'): MIRMLDatasetPreparation.CheckInputs(p)
    c['output_options']['output_dir']=old;save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    f=Path(old)/'splits.npz'
    with np.load(f) as z: arrays={k:z[k] for k in z.files}
    arrays['fold_01_train']=arrays['fold_01_train'][::-1];np.savez(f,**arrays)
    with pytest.raises(ValueError,match='Frozen source'): MIRDataset(old)


def test_failure_retains_partial(tmp_path):
    c,p=config(tmp_path);c['splitting']['n_splits']=99;save(c,p)
    with pytest.raises(ValueError): MIRMLDatasetPreparation.RunFromConfig(p)
    out=Path(c['output_options']['output_dir']);assert not out.exists()
    assert json.loads((out.with_name(out.name+'.partial')/'run_status.json').read_text())['status']=='failed'


def test_nine_sections_five_folds_and_figures(tmp_path):
    c,p=config(tmp_path,9);c['splitting'].update(n_splits=5,independent_test_sections=['s2','s5','s8']);c['output_options']['save_figures']=True
    save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    d=MIRDataset(c['output_options']['output_dir']);test=d.get_split(split='independent_test')
    assert len(test)==12
    sizes=[]
    for i in range(1,6):
        v=d.get_split(i,'validation');sizes.append(len(v.indices)//4)
        assert not set(v.indices)&set(test.indices)
    assert sorted(sizes)==[1,1,1,1,2]
    for name in ('class_distribution','section_split_overview','fold_distribution'):
        for ext in ('png','pdf'): assert (d.root/'QC'/f'{name}.{ext}').stat().st_size>100


def test_only_section_and_slide_metadata(tmp_path):
    c,p=config(tmp_path,4)
    c['sections'][0]['slide_id']=c['sections'][-1]['slide_id']='same_slide'
    save(c,p)
    MIRMLDatasetPreparation.RunFromConfig(p)
    d=MIRDataset(c['output_options']['output_dir'])
    assert 'animal_id' not in d.index.columns
    # Section grouping permits different sections of one slide in different splits.
    assert set(d.get_split(split='development').indices).isdisjoint(d.get_split(split='independent_test').indices)
    assert {'section_id','slide_id','role','cv_fold'}<=set(d.index.columns)
    c['splitting']['group_by']='animal_id';save(c,p)
    with pytest.raises(ValueError,match='group_by must be section_id or slide_id'):
        MIRMLDatasetPreparation.CheckInputs(p)
    c['splitting']['group_by']='section_id';c['sections'][0]['animal_id']='old_field';save(c,p)
    with pytest.raises(ValueError,match='unknown=.*animal_id'):
        MIRMLDatasetPreparation.CheckInputs(p)


def test_no_shuffle_default_preserves_order(tmp_path):
    c,p=config(tmp_path,7)
    assert wf.read_config(p)['splitting']['shuffle'] is False
    MIRMLDatasetPreparation.RunFromConfig(p)
    d=MIRDataset(c['output_options']['output_dir'],'Raw')
    assert d.index.section_id.tolist()==[s['section_id'] for s in c['sections'] for _ in range(4)]
    assert d.index.local_index.tolist()==list(range(4))*7
    for i in range(1,4):
        for split in ('train','validation'):
            ids=d.get_split(i,split).indices
            assert np.all(np.diff(ids)>0)
    for k,s in enumerate(c['sections']):
        source=np.load(Path(s['paths']['spectral_patches_npy']))
        for j in range(4):
            np.testing.assert_array_equal(d[k*4+j][0],source[j])


def test_reuse_rejects_reordered_patch_id(tmp_path):
    c,p=config(tmp_path);MIRMLDatasetPreparation.RunFromConfig(p);old=c['output_options']['output_dir']
    switch_to_pre(c,tmp_path);c['splitting']['reuse_dataset_dir']=old;c['output_options']['output_dir']=str(tmp_path/'next')
    f=Path(c['sections'][0]['paths']['patch_index_csv']);df=pd.read_csv(f);df.iloc[[1,0,2,3]].to_csv(f,index=False);save(c,p)
    with pytest.raises(ValueError,match='identical ordered patch identities'): MIRMLDatasetPreparation.CheckInputs(p)


def test_minimal_output_summary(tmp_path):
    c,p=config(tmp_path,4);result=MIRMLDatasetPreparation.RunFromConfig(p);out=Path(c['output_options']['output_dir'])
    assert {f.name for f in out.iterdir()}=={'dataset_metadata.json','patch_index.csv','wavenumbers_cm1.npy','splits.npz','summary.csv','run_status.json','run.log'}
    assert result['patches_before']==result['patches_after']==16
    summary=pd.read_csv(out/'summary.csv');assert len(summary)==1+4+2+6
    assert (summary.patches_before==summary.patches_after).all();assert (summary.patches_removed==0).all()
    assert summary.loc[summary.name.eq('independent_test'),'patches_after'].iloc[0]==4


@pytest.mark.parametrize('representation', ['Raw','AsLS_SG'])
def test_exactly_four_source_files(tmp_path, representation):
    c,p=config(tmp_path,representation=representation)
    for section in c['sections']:
        assert len(section['paths'])==4
        d=Path(section['paths']['spectral_patches_npy']).parent
        assert len(list(d.iterdir()))==4
    MIRMLDatasetPreparation.RunFromConfig(p)
    assert len(MIRDataset(c['output_options']['output_dir']))==16


def test_optional_mask_required_only_for_pixel_supervision(tmp_path):
    c,p=config(tmp_path)
    c['supervision']['generate_pixel_labels']=True;save(c,p)
    with pytest.raises(ValueError,match='missing=.*mir_positive_ids_nrrd'):
        MIRMLDatasetPreparation.CheckInputs(p)


def test_no_repeat_spectral_qc_or_source_mutation(tmp_path):
    c,p=config(tmp_path)
    # The source values are deliberately invalid to demonstrate that upstream spectral QC
    # is not repeated here; such a cube is not suitable for real training.
    f=Path(c['sections'][0]['paths']['spectral_patches_npy']);a=np.load(f);a[0,0,0,0]=np.nan;np.save(f,a)
    original=f.read_bytes()
    MIRMLDatasetPreparation.RunFromConfig(p)
    assert f.read_bytes()==original
    assert np.isnan(MIRDataset(c['output_options']['output_dir'])[0][0][0,0,0])


def test_overlapping_positive_and_negative_occurrences_preserved(tmp_path):
    c,_=config(tmp_path,3,pixel=True)
    idx=pd.read_csv(c['sections'][0]['paths']['patch_index_csv'])
    # Deliberately overlap negative windows, while preserving valid upstream labels.
    idx.loc[3,['x0','y0','x1','y1']]=[4,1,6,3]
    a,counts=build_pixel_labels(idx,masks(),(2,2))
    assert (a[:2]==1).sum()==4
    assert (a[2:]==0).all()
    assert counts['n_negative_pixels']==8
    order=[3,1,2,0]
    b,other=build_pixel_labels(idx.iloc[order],masks(),(2,2))
    np.testing.assert_array_equal(b,a[order])
    assert counts==other


def test_full_pixel_masks_reuse_and_qc(tmp_path,monkeypatch):
    c,p=config(tmp_path,3,pixel=True)
    monkeypatch.setattr(wf,'read_positive_ids',lambda _:masks())
    c['output_options']['save_figures']=True
    save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    raw=MIRDataset(c['output_options']['output_dir'])
    qc=raw.root/'QC'
    for name in ('class_distribution','section_split_overview','fold_distribution','pixel_supervision_distribution'):
        for ext in ('png','pdf'): assert (qc/f'{name}.{ext}').stat().st_size>100
    for s in c['sections']:
        for ext in ('png','pdf'): assert (qc/'patch_label_examples'/f"{s['section_id']}.{ext}").stat().st_size>100
    assert not list(qc.glob('*dedup*'))
    switch_to_pre(c,tmp_path)
    c['splitting']['reuse_dataset_dir']=str(raw.root)
    c['output_options'].update(output_dir=str(tmp_path/'pre_frozen'),save_figures=False)
    save(c,p);MIRMLDatasetPreparation.RunFromConfig(p)
    pre=MIRDataset(c['output_options']['output_dir'])
    with np.load(raw.root/'splits.npz') as a, np.load(pre.root/'splits.npz') as b:
        for k in a.files: np.testing.assert_array_equal(a[k],b[k])
    for sid in raw.index.section_id.unique():
        np.testing.assert_array_equal(raw._mask(sid),pre._mask(sid))
    a=raw.get_split(split='independent_test',target='pixel')
    b=pre.get_split(split='independent_test',target='pixel')
    assert len(a)==len(b)==12
    np.testing.assert_array_equal(a.pixel_index,b.pixel_index)
    for i in range(len(a)):
        x,y=a[i];xp,yp=b[i]
        np.testing.assert_array_equal(xp,x+10);assert y==yp


def test_legacy_pixel_policy_requires_regeneration(tmp_path,monkeypatch):
    c,p=config(tmp_path,3,pixel=True)
    monkeypatch.setattr(wf,'read_positive_ids',lambda _:masks())
    MIRMLDatasetPreparation.RunFromConfig(p)
    raw=Path(c['output_options']['output_dir'])
    metadata=wf.read_json(raw/'dataset_metadata.json')
    metadata.pop('pixel_label_policy')
    write_json(raw/'dataset_metadata.json',metadata)
    # Simulate a valid legacy frozen output without the policy marker.
    status=wf.read_json(raw/'run_status.json')
    for rec in status['frozen_files']:
        if rec['relative_path']=='dataset_metadata.json':
            record=wf.fingerprint(raw/'dataset_metadata.json');record.pop('path')
            rec.update(record)
    write_json(raw/'run_status.json',status)
    switch_to_pre(c,tmp_path);c['splitting']['reuse_dataset_dir']=str(raw)
    c['output_options']['output_dir']=str(tmp_path/'pre_frozen');save(c,p)
    with pytest.raises(ValueError,match='legacy pixel supervision'):
        MIRMLDatasetPreparation.CheckInputs(p)
