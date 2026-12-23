"""Prepare frozen multi-section MIR ML datasets, without copying spectra or training models."""
from __future__ import annotations

if __name__ == '__main__' and not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0,str(_Path(__file__).resolve().parents[3]))
    __package__ = 'spatialmirif.workflows.MIRIFDatasetPreparation'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import re
import shutil
import sys
import traceback
import numpy as np
import pandas as pd
from ..config_io import load_config
from ...ml_dataset.validation import (IDENTITY, load_representation, read_positive_ids, read_json,
                                    fingerprint, verify_fingerprint, sha256_file)
from ...ml_dataset.pixel_labels import build_pixel_labels, PIXEL_LABEL_POLICY
from ...ml_dataset.splitting import make_splits

SCHEMA_VERSION = 3
SPLIT_DEFAULTS = dict(method='StratifiedGroupKFold',group_by='section_id',n_splits=5,
                      shuffle=False,random_seed=42,fixed_validation_folds=None,reuse_dataset_dir=None)
SUPERVISION_DEFAULTS = dict(generate_pixel_labels=True)
OPTION_DEFAULTS = dict(overwrite_existing=False,save_figures=False,hash_inputs=True)


def _now(): return datetime.now(timezone.utc).isoformat()


def _json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n',encoding='utf-8')


def _object(obj,allowed,required,context):
    if not isinstance(obj,dict): raise ValueError(f'{context} must be an object')
    if set(obj)-set(allowed) or set(required)-set(obj):
        raise ValueError(f'{context}: unknown={sorted(set(obj)-set(allowed))}, missing={sorted(set(required)-set(obj))}')
    return obj


def _identifier(value,context,optional=False):
    if value is None and optional: return None
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value) or value in ('.','..'):
        raise ValueError(f'Invalid {context}: {value!r}')
    return value


def _path(value,root,*,reject_symlink=False):
    if not isinstance(value,str) or not value.strip(): raise ValueError('Expected nonempty path string')
    if os.name!='nt' and re.match(r'^[A-Za-z]:[\\/]',value): raise ValueError(f'Windows path requires native Windows: {value}')
    p=Path(value).expanduser()
    p=p if p.is_absolute() else root/p
    if reject_symlink and p.is_symlink(): raise ValueError(f'Output directory must not be a symlink: {p}')
    return str(p.resolve())


def _bools(obj,keys):
    for key in keys:
        if type(obj[key]) is not bool: raise ValueError(f'{key} must be true or false')


def read_config(config_json):
    path=Path(config_json).expanduser().resolve();root=path.parent
    c=load_config(path)
    required=['$schema_version','dataset_name','sections','spectral_representation','splitting','output_options']
    _object(c,[*required,'supervision'],required,'configuration')
    if type(c['$schema_version']) is not int or c['$schema_version']!=SCHEMA_VERSION: raise ValueError('Expected schema version 3 (four core files and optional plaque-ID mask)')
    _identifier(c['dataset_name'],'dataset_name')
    _identifier(c['spectral_representation'],'spectral_representation')
    sp=_object(c['splitting'],[*SPLIT_DEFAULTS,'independent_test_sections'],['independent_test_sections'],'splitting')
    sp=SPLIT_DEFAULTS|sp
    if sp['method']!='StratifiedGroupKFold': raise ValueError('Supported method: StratifiedGroupKFold (or fixed/reused assignments)')
    if sp['group_by'] not in ('section_id','slide_id'): raise ValueError('group_by must be section_id or slide_id')
    if type(sp['n_splits']) is not int or sp['n_splits']<2: raise ValueError('n_splits must be an integer >=2')
    if type(sp['random_seed']) is not int or not 0<=sp['random_seed']<2**32: raise ValueError('Invalid random_seed')
    _bools(sp,['shuffle'])
    ts=sp['independent_test_sections']
    if not isinstance(ts,list) or not ts: raise ValueError('Specify at least one independent test section')
    for s in ts: _identifier(s,'test section')
    if len(ts)!=len(set(ts)): raise ValueError('Repeated independent test sections')
    if sp['fixed_validation_folds'] is not None:
        if not isinstance(sp['fixed_validation_folds'],dict): raise ValueError('fixed_validation_folds must be an object or null')
        for f, members in sp['fixed_validation_folds'].items():
            if not isinstance(members,list): raise ValueError('Each fixed fold must be a section list')
            for s in members: _identifier(s,'fixed fold section')
    if sp['reuse_dataset_dir'] is not None:
        if sp['fixed_validation_folds'] is not None: raise ValueError('Choose fixed folds or reuse, not both')
        sp['reuse_dataset_dir']=_path(sp['reuse_dataset_dir'],root)
    sup=SUPERVISION_DEFAULTS|_object(c.get('supervision',{}),SUPERVISION_DEFAULTS,[],'supervision')
    _bools(sup,SUPERVISION_DEFAULTS)
    opt=OPTION_DEFAULTS|_object(c['output_options'],[*OPTION_DEFAULTS,'output_dir'],['output_dir'],'output_options')
    _bools(opt,OPTION_DEFAULTS);opt['output_dir']=_path(opt['output_dir'],root,reject_symlink=True)
    sections=c['sections']
    if not isinstance(sections,list) or not sections: raise ValueError('sections must be a nonempty list')
    seen=set()
    required_paths={'spectral_patches_npy','patch_labels_npy','patch_index_csv',
                    'wavenumbers_cm1_npy'}
    annotation_paths={'mir_positive_ids_nrrd'}
    for s in sections:
        _object(s,['section_id','slide_id','paths','brain_region','morphology_group'],['section_id','paths'],'section')
        sid=_identifier(s['section_id'],'section_id')
        if sid in seen: raise ValueError(f'Duplicate section: {sid}')
        seen.add(sid)
        s['slide_id']=_identifier(s.get('slide_id'),'slide_id',optional=True)
        for k in ('brain_region','morphology_group'):
            if s.get(k) is not None and not isinstance(s[k],str): raise ValueError(f'{k} must be text or null')
            s.setdefault(k,None)
        paths=s['paths'];mandatory=required_paths|(annotation_paths if sup['generate_pixel_labels'] else set())
        _object(paths,required_paths|annotation_paths,mandatory,f'{sid} paths')
        for k,v in paths.items():
            if k in mandatory or v is not None: paths[k]=_path(v,root)
        for k in ('spectral_patches_npy','patch_labels_npy','wavenumbers_cm1_npy'):
            if Path(paths[k]).suffix.lower()!='.npy': raise ValueError(f'{sid}: {k} requires a .npy file')
    if not set(ts)<=seen: raise ValueError('Unknown independent test section')
    c.update(splitting=sp,supervision=sup,output_options=opt)
    return c


def _protect_output(config_json,c):
    out=Path(c['output_options']['output_dir']); candidates=[out,out.with_name(out.name+'.partial'),out.with_name(out.name+'.backup')]
    inputs=[Path(config_json).resolve()]
    for s in c['sections']: inputs.extend(Path(v) for v in s['paths'].values() if v is not None)
    if c['splitting']['reuse_dataset_dir']: inputs.append(Path(c['splitting']['reuse_dataset_dir']))
    for dest in candidates:
        if dest.is_symlink(): raise ValueError(f'Output symlink not supported: {dest}')
        for src in inputs:
            if dest==src or dest in src.parents or src in dest.parents:
                raise ValueError(f'Unsafe output/input overlap: {dest} and {src}')
    return out


def _reuse_folds(c,index,axis):
    base=c['splitting']['reuse_dataset_dir']
    if base is None: return c['splitting']['fixed_validation_folds']
    base=Path(base)
    if read_json(base/'run_status.json').get('status')!='success': raise ValueError('Reuse dataset is not complete')
    old=read_json(base/'dataset_metadata.json')
    if old.get('schema_version')!=SCHEMA_VERSION: raise ValueError('Reuse requires a schema version 3 dataset')
    for r in read_json(base/'run_status.json')['frozen_files']:
        p=(base/r['relative_path']).resolve()
        if base not in p.parents: raise ValueError('Unsafe frozen file location')
        if sha256_file(p)!=r['sha256']: raise ValueError(f'Frozen output changed: {p}')
    if old['group_by']!=c['splitting']['group_by'] or old['n_splits']!=c['splitting']['n_splits'] or set(old['independent_test_sections'])!=set(c['splitting']['independent_test_sections']):
        raise ValueError('Reuse requires identical test sections, grouping and fold count')
    cols=['global_index','local_index','section_id','slide_id',*IDENTITY]
    prev=pd.read_csv(base/'patch_index.csv',dtype={'patch_id':str,'section_id':str,'sample':str,'slide_id':str})
    a=prev[cols].astype('string').fillna('');b=index[cols].astype('string').fillna('')
    for key in ('plaque_id',):
        a[key]=pd.to_numeric(prev[key],errors='coerce').fillna(-1).astype(int).astype(str)
        b[key]=pd.to_numeric(index[key],errors='coerce').fillna(-1).astype(int).astype(str)
    if not a.equals(b) or not np.array_equal(np.load(base/'wavenumbers_cm1.npy',allow_pickle=False),axis):
        raise ValueError('Reuse requires identical ordered patch identities, grouping metadata, labels and spectral axis')
    if bool(old['pixel_supervision'])!=bool(c['supervision']['generate_pixel_labels']):
        raise ValueError('Reuse requires the same pixel supervision setting')
    if c['supervision']['generate_pixel_labels'] and old.get('pixel_label_policy') != PIXEL_LABEL_POLICY:
        raise ValueError('Reuse source has legacy pixel supervision; regenerate the first representation with all patch occurrences before reusing its splits')
    return {str(f):prev.loc[prev.cv_fold.eq(f),'section_id'].drop_duplicates().tolist() for f in range(1,old['n_splits']+1)}


def prepare(config_json,c, *, progress=None):
    """Check structural compatibility and prepare frozen splits read-only."""
    _protect_output(config_json,c)
    rows=[];sources=[];records=[]; cache={}; targets={}; summaries=[];axis=None;shape=None;offset=0; warnings=[];cube_owners={}
    def record(path,kind,section,rep=None):
        p=str(Path(path).resolve())
        if p not in cache: cache[p]=fingerprint(p,c['output_options']['hash_inputs'] or kind!='cube')
        records.append({**cache[p],'section_id':section,'representation':rep,'kind':kind})
    for section in c['sections']:
        sid=section['section_id'];paths=section['paths'];reference=None
        if progress: progress(f'Validating section {sid}')
        rep=c['spectral_representation']
        files={'cube':paths['spectral_patches_npy'],'labels':paths['patch_labels_npy'],
               'index':paths['patch_index_csv'],'axis':paths['wavenumbers_cm1_npy']}
        cp=str(Path(files['cube']).resolve())
        if cp in cube_owners: raise ValueError('Same cube assigned to multiple sections')
        cube_owners[cp]=sid
        for k,p in files.items(): record(p,k,sid,rep)
        loaded=load_representation(files,sid)
        if shape is None: shape=loaded['shape'][1:];axis=loaded['axis'].copy()
        if loaded['shape'][1:]!=shape or not np.array_equal(axis,loaded['axis']): raise ValueError(f'{sid}/{rep}: incompatible patch dimensions or wavenumber axis')
        reference=loaded['index']
        sources.append(dict(section_id=sid,representation=rep,cube_path=cp,labels_path=str(loaded['files']['labels']),
                            patch_index_path=str(loaded['files']['index']),axis_path=str(loaded['files']['axis']),
                            n_patches=len(reference),dtype=loaded['dtype']))
        # Preserve the complete source index (additional columns remain available).
        df=reference.copy()
        for key in ('global_index','local_index','section_id','slide_id','brain_region','morphology_group','role','cv_fold'):
            if key in df: raise ValueError(f'{sid}: reserved combined index field already exists: {key}')
        for key in ('section_id','slide_id','brain_region','morphology_group'): df[key]=section[key]
        df['local_index']=np.arange(len(df),dtype=np.int64);df['global_index']=offset+df.local_index;offset+=len(df)
        rows.append(df)
        summaries.append(dict(section_id=sid,slide_id=section['slide_id'],n_patches=len(df),n_positive_patches=int(df.label.sum()),n_negative_patches=int(df.label.eq(0).sum())))
        if c['supervision']['generate_pixel_labels']:
            mask_path=paths['mir_positive_ids_nrrd']
            record(mask_path,'annotation_accepted',sid)
            mask,counts=build_pixel_labels(reference,read_positive_ids(mask_path),shape[:2])
            targets[sid]=(mask,counts)
    # Input protection also covers all resolved files, including symlink targets.
    out=Path(c['output_options']['output_dir'])
    for p in cache:
        src=Path(p)
        for dest in (out,out.with_name(out.name+'.partial'),out.with_name(out.name+'.backup')):
            if dest==src or dest in src.parents or src in dest.parents: raise ValueError(f'Output overlaps resolved input {src}')
    index=pd.concat(rows,ignore_index=True)
    # Stable section order is the supplied configuration order, and patch order is never changed.
    fixed=_reuse_folds(c,index,axis)
    index,assignment,test,folds,summary=make_splits(index,c['splitting'],fixed)
    if len(index)!=sum(r['n_patches'] for r in summaries):
        raise AssertionError('Patch count changed during split preparation')
    for r in summaries:
        labels=index.loc[index.section_id.eq(r['section_id']),'label']
        if len(labels)!=r['n_patches'] or int(labels.eq(1).sum())!=r['n_positive_patches'] or int(labels.eq(0).sum())!=r['n_negative_patches']:
            raise AssertionError('Section class counts changed during split preparation')
    warnings.append('Source representation, upstream QC and MIR mask alignment are assumed correct; not independently revalidated.')
    warnings.append('Section/slide holdout does not establish biological specimen independence.')
    if c['splitting']['group_by']=='section_id': warnings.append('Section grouping may share slides between splits; verify study design.')
    reuse=c['splitting']['reuse_dataset_dir']
    if reuse:
        expected={'development':np.flatnonzero(index.role.eq('development').to_numpy()),'independent_test':test}
        for f,(t,v) in folds.items():
            expected[f'fold_{f:02d}_train']=t;expected[f'fold_{f:02d}_validation']=v
        with np.load(Path(reuse)/'splits.npz',allow_pickle=False) as previous_splits:
            if set(previous_splits.files)!=set(expected) or any(not np.array_equal(previous_splits[k],v) for k,v in expected.items()):
                raise ValueError('Reused split indices differ from the frozen source dataset')
    if reuse and targets:
        for sid,(mask,_) in targets.items():
            old=np.load(Path(reuse)/'pixel_labels'/f'{sid}.npy',allow_pickle=False)
            if not np.array_equal(old,mask): raise ValueError(f'{sid}: frozen pixel labels changed; create a new dataset version')
    for r in cache.values(): verify_fingerprint(r)
    return dict(index=index,assignment=assignment,test=test,folds=folds,fold_summary=summary,targets=targets,
                sources=sources,records=records,axis=axis,shape=shape,warnings=list(dict.fromkeys(warnings)),section_summary=pd.DataFrame(summaries))


def _build_example_patch_figure_data(c, data):
    """Yield one deterministic positive/negative example per section; no data changes."""
    if not data['targets']:
        return
    axis = np.asarray(data['axis'])
    band_idx = int(np.argmin(np.abs(axis - 1650.0)))
    for source in data['sources']:
        sid = source['section_id']
        section = data['index'].loc[data['index'].section_id.eq(sid)]
        targets = data['targets'][sid][0]
        cube = np.load(source['cube_path'], mmap_mode='r', allow_pickle=False)
        examples = dict(section_id=sid, representation=c['spectral_representation'],
                        band_cm1=float(axis[band_idx]))
        for label, name in ((1, 'positive'), (0, 'negative')):
            candidates = section.loc[section.label.eq(label)]
            if candidates.empty:
                continue
            # Prefer the first patch with supervised pixels; never change patch ordering.
            row = next((r for r in candidates.itertuples() if np.any(targets[int(r.local_index)] == label)),
                       next(candidates.itertuples()))
            i = int(row.local_index)
            examples[f'{name}_image'] = np.array(cube[i, :, :, band_idx], copy=True)
            examples[f'{name}_labels'] = targets[i]
            examples[f'{name}_patch_id'] = str(row.patch_id)
        yield examples


def _write_outputs(stage,c,data):
    """Publish only final references, frozen split indices, targets and one summary."""
    index=data['index'];assignment=data['assignment'];test=data['test'];folds=data['folds']
    index.to_csv(stage/'patch_index.csv',index=False)
    np.save(stage/'wavenumbers_cm1.npy',data['axis'])
    dev=np.flatnonzero(index.role.eq('development').to_numpy())
    split_arrays={'development':dev,'independent_test':test}
    for f,(t,v) in folds.items():
        split_arrays[f'fold_{f:02d}_train']=t
        split_arrays[f'fold_{f:02d}_validation']=v
    np.savez_compressed(stage/'splits.npz',**split_arrays)
    targets=data['targets'];pixel_qc=None
    if targets:
        folder=stage/'pixel_labels';folder.mkdir()
        for sid,(mask,_) in targets.items(): np.save(folder/f'{sid}.npy',mask)
        pixel_qc=pd.DataFrame([dict(section_id=sid,**counts) for sid,(_,counts) in targets.items()])
    ss=data['section_summary'].merge(assignment[['section_id','role','cv_fold']],on='section_id')
    def count_row(scope,name,ids,*,sid=None,slide=None,role=None,fold=None):
        sub=index.iloc[ids]; p=int(sub.label.eq(1).sum()); n=int(sub.label.eq(0).sum())
        row=dict(scope=scope,name=name,representation=c['spectral_representation'],section_id=sid,slide_id=slide,role=role,cv_fold=fold,
                 sections=';'.join(sub.section_id.drop_duplicates()),n_sections=int(sub.section_id.nunique()),
                 patches_before=p+n,positive_patches_before=p,negative_patches_before=n,
                 patches_after=p+n,positive_patches_after=p,negative_patches_after=n,patches_removed=0)
        if targets:
            counts=[targets[s][1] for s in sub.section_id.unique()]
            # Count patch pixel occurrences, not distinct physical MIR coordinates.
            row.update(positive_pixels_after=sum(z['n_positive_pixels'] for z in counts),
                       negative_pixels_after=sum(z['n_negative_pixels'] for z in counts),
                       ignored_pixels_after=sum(z['n_ignored_patch_pixels'] for z in counts))
            for name in ('positive','negative','ignored'):
                row[f'{name}_pixels_before']=row[f'{name}_pixels_after']
            row['supervised_pixels_after']=row['positive_pixels_after']+row['negative_pixels_after']
            row['supervised_pixels_before']=row['supervised_pixels_after']
            row['pixel_occurrences']=row['supervised_pixels_after']+row['ignored_pixels_after']
            row['supervised_pixels_removed']=0
        return row
    rows=[count_row('dataset','all',np.arange(len(index)))]
    for r in ss.itertuples():
        rows.append(count_row('section',r.section_id,np.flatnonzero(index.section_id.eq(r.section_id)),
                              sid=r.section_id,slide=r.slide_id,role=r.role,fold=None if pd.isna(r.cv_fold) else int(r.cv_fold)))
    rows.extend([count_row('split','development',dev,role='development'),
                 count_row('split','independent_test',test,role='independent_test')])
    for f,(t,v) in folds.items():
        rows.extend([count_row('fold',f'fold_{f:02d}_train',t,role='train',fold=f),
                     count_row('fold',f'fold_{f:02d}_validation',v,role='validation',fold=f)])
    pd.DataFrame(rows).to_csv(stage/'summary.csv',index=False)
    if c['output_options']['save_figures']:
        from ...ml_dataset.visualization import save_qc_figures
        qc = stage/'QC'
        qc.mkdir()
        examples = _build_example_patch_figure_data(c, data)
        save_qc_figures(qc, ss, assignment, data['fold_summary'], pixel_qc, example_patches=examples)
    import sklearn
    _json(stage/'dataset_metadata.json',dict(schema_version=SCHEMA_VERSION,dataset_name=c['dataset_name'],
          n_sections=len(ss),n_patches=len(index),patch_shape=list(data['shape'][:2]),n_channels=data['shape'][-1],
          representation=c['spectral_representation'],spectral_axis_units='cm^-1',
          upstream_validation_repeated=False,representation_user_declared=True,
          pixel_supervision=bool(targets),pixel_labels={'-1':'ignore','0':'upstream-validated candidate-negative','1':'accepted IF plaque'},
          pixel_label_policy=PIXEL_LABEL_POLICY if targets else None,
          group_by=c['splitting']['group_by'],n_splits=c['splitting']['n_splits'],independent_test_sections=c['splitting']['independent_test_sections'],
          split_method='reused' if c['splitting']['reuse_dataset_dir'] else 'fixed' if c['splitting']['fixed_validation_folds'] is not None else 'StratifiedGroupKFold',
          sklearn_version=sklearn.__version__,hash_inputs=c['output_options']['hash_inputs'],warnings=data['warnings'],
          spectra_copied=False,patches_removed=0,model_training=False,
          operations=['structural_input_validation','frozen_grouped_splits']+(['complete_patch_pixel_supervision'] if targets else []),
          spectra_modified=False,patch_order_preserved=True,sections=data['sources'],source_provenance=data['records'],configuration=c,
          summary=rows[0]))
    frozen=[]
    for p in sorted(stage.rglob('*')):
        if p.is_file() and p.suffix in ('.npy','.npz','.csv','.json') and p.name!='run_status.json':
            r=fingerprint(p);r.pop('path');frozen.append({**r,'relative_path':p.relative_to(stage).as_posix()})
    return rows[0],frozen


def run_section(config_json, *, check_only=False):
    config_json=Path(config_json).expanduser().resolve();c=read_config(config_json);out=_protect_output(config_json,c)
    if check_only:
        d=prepare(config_json,c)
        return dict(status='inputs_validated',n_sections=len(c['sections']),n_patches=len(d['index']),warnings=d['warnings'],output_dir=str(out))
    opts=c['output_options']
    if out.exists() and (not out.is_dir() or not opts['overwrite_existing']): raise FileExistsError(f'Output exists: {out}; choose a new dataset version or explicitly enable overwrite')
    stage=out.with_name(out.name+'.partial');backup=out.with_name(out.name+'.backup')
    if stage.exists() or backup.exists(): raise FileExistsError(f'Inspect previous partial/backup: {stage}, {backup}')
    stage.mkdir(parents=True)
    status=dict(status='running',dataset_name=c['dataset_name'],started_utc=_now(),output_dir=str(out))
    _json(stage/'run_status.json',status)
    try:
        def log(message):
            print(message,flush=True)
            with (stage/'run.log').open('a',encoding='utf-8') as f: f.write(f'{_now()} {message}\n')
        log('Preparing referenced multi-section dataset; no spectral cubes will be copied')
        data=prepare(config_json,c,progress=log)
        for w in data['warnings']: log('WARNING: '+w)
        summary,frozen=_write_outputs(stage,c,data)
        for r in data['records']: verify_fingerprint(r)
        status.update(status='success',finished_utc=_now(),n_sections=len(c['sections']),n_patches=len(data['index']),summary=summary,frozen_files=frozen)
        log(f"Patches before/after: {summary['patches_before']}/{summary['patches_after']}; removed: 0")
        if 'supervised_pixels_before' in summary: log(f"Supervised pixel occurrences before/after: {summary['supervised_pixels_before']}/{summary['supervised_pixels_after']}")
        log('Dataset validated; publishing frozen labels and splits')
        _json(stage/'run_status.json',status)
        if out.exists(): os.replace(out,backup)
        try: os.replace(stage,out)
        except Exception:
            if backup.exists() and not out.exists(): os.replace(backup,out)
            raise
        if backup.exists(): shutil.rmtree(backup)
        return {'status':'success','output_dir':str(out),'summary_csv':str(out/'summary.csv'),**summary}
    except Exception as e:
        if stage.exists():
            status.update(status='failed',finished_utc=_now(),error=str(e),traceback=traceback.format_exc())
            _json(stage/'run_status.json',status)
        raise


class MIRMLDatasetPreparation:
    """Model-independent multi-section dataset workflow."""
    @classmethod
    def RunFromConfig(cls,config_json): return run_section(config_json)
    @classmethod
    def CheckInputs(cls,config_json): return run_section(config_json,check_only=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-json','--config',required=True,dest='config_json')
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args(argv)
    try:
        result=run_section(args.config_json,check_only=args.check_inputs)
        print(json.dumps(result,indent=2))
    except Exception as e:
        print(f'ERROR ({type(e).__name__}): {e}',file=sys.stderr);return 1
    return 0


if __name__=='__main__': raise SystemExit(main())
