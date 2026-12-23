"""Workflow 5: preprocess extracted MIR patches and generate scientific diagnostics.

Inputs are explicit files from Workflows 3 and 4. The final hyperspectral cube
is named after the selected baseline/smoothing methods. Conventional second
derivatives are computed in memory for analysis only (no derivative cube).
The numerical kernels remain in MIRprocessing. Results are published from a
.partial directory only after successful completion.
"""
from __future__ import annotations

# Support direct script execution, consistently with MIRPatchDataset.py.
if __name__ == '__main__' and not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _repo_root = str(_Path(__file__).resolve().parents[3])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)
    __package__ = 'spatialmirif.workflows.MIRIFDatasetPreparation'

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import logging
import json
from pathlib import Path
import shutil
import traceback
import os
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from ...MIRprocessing import BaselineCorrection, SpectralSmoothing, SpectralDerivative

BASELINES = {'AsLS': {'lam': 1e5, 'p': .01, 'niter': 20}, 'None': {}}
SMOOTHERS = {'SavitzkyGolay': {'window_length': 7, 'polyorder': 2, 'mode': 'interp'}, 'None': {}}
DEFAULTS = {
    'preprocessing': {'baseline': {'method': 'AsLS', 'parameters': {}},
                      'smoothing': {'method': 'SavitzkyGolay', 'parameters': {}},
                      'second_derivative': {'window_length': 11, 'polyorder': 3, 'mode': 'interp'},
                      'batch_size': 256, 'dtype': 'float32'},
    'spectral_analysis': {'examples_per_class': 5, 'random_seed': 42,
                          'surrounding_distance_pixels': 3, 'negative_centre_pixels': 15,
                          'minimum_region_pixels': 3, 'exclude_protected_surrounding': False,
                          'zoom_ranges_cm1': [[1500, 1750], [1600, 1700]],
                          'map_wavenumbers_cm1': [1650, 1630], 'reference_bands_cm1': [1626, 1630, 1634, 1650, 1690],
                          'show_individual_spectra': True, 'max_individual_spectra': 24,
                          'show_std': True},
    'ratio_imaging': {'enabled': True, 'numerator': [1626, 1634], 'denominator': 1466,
                      'median_half_width': .10, 'percentiles': [2, 98], 'gamma': .75,
                      'vmin': None, 'vmax': None, 'denominator_epsilon': 1e-8,
                      'contrast_scope': 'shared', 'background': '#b5b5b5'},
    'output_options': {'overwrite_existing': False, 'copy_raw_cube': False,
                       'num_workers': 1,
                       'save_figures': True, 'show_figures': False, 'show_progress': True,
                       'figure_workers': 1,
                       'export_baseline_corrected': False,
                       'individual_positive_figures': True, 'combined_positive_figures': True,
                       'figure_formats': ['png', 'pdf'], 'dpi': 600}
}
# Keys are explicit input filenames; values are the standard Workflow 4 names.
DATASET_FILES = {
    'spectral_patches_npy': 'spectral_patches.npy',
    'patch_labels_npy': 'patch_labels.npy',
    'wavenumbers_cm1_npy': 'wavenumbers_cm1.npy',
    'patch_index_csv': 'patch_index.csv',
}
REQUIRED_FILES = tuple(DATASET_FILES.values())
ANNOTATIONS = {'ids': '11_annotations/MIR_positive_plaque_original_IDs.nrrd',
               'protected': '11_annotations/MIR_all_protected_regions.nrrd',
               'tissue': '04_tissue_projection/MIR_eligible_tissue_before_candidate_protection.nrrd',
               'measured': '12_spectral_QC/MIR_spectrum_measured_pixels.nrrd'}
ANNOTATION_PATH_KEYS = {
    'ids': 'mir_positive_ids_nrrd',
    'protected': 'mir_protected_nrrd',
    'tissue': 'mir_eligible_tissue_nrrd',
    'measured': 'mir_measured_pixels_nrrd',
}
INPUT_PATH_KEYS = (*DATASET_FILES, *ANNOTATION_PATH_KEYS.values(), 'mir_reference_nrrd')


def _resolve_input_paths(supplied, config_dir):
    """Resolve explicit file paths; accept the old directory format for migration."""
    if not isinstance(supplied, dict):
        raise ValueError('paths must be an object')
    explicit = set(INPUT_PATH_KEYS) | {'output_dir'}
    legacy = {'input_dir', 'patch_dataset_dir', 'mir_reference_nrrd', 'output_dir'}
    if set(supplied) not in (explicit, legacy):
        raise ValueError(f'paths must contain exactly {sorted(explicit)}; '
                         'do not mix legacy directories with explicit paths')
    resolved = {}
    for key, value in supplied.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Invalid path {key}')
        item = Path(value).expanduser()
        resolved[key] = str((config_dir / item).resolve())
    if set(resolved) == legacy:
        # Legacy configurations are normalized to the explicit schema. All
        # resolved_config.json files therefore record the actual input files.
        source = Path(resolved.pop('input_dir'))
        patch = Path(resolved.pop('patch_dataset_dir'))
        for key, filename in DATASET_FILES.items():
            resolved[key] = str((source / filename).resolve())
        for key, filename in ANNOTATIONS.items():
            resolved[ANNOTATION_PATH_KEYS[key]] = str((patch / filename).resolve())
    return resolved



def _json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')
    os.replace(temp, path)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _merge(default, supplied, where):
    if not isinstance(supplied, dict):
        raise ValueError(f'{where} must be an object')
    unknown = set(supplied) - set(default)
    if unknown:
        raise ValueError(f'Unknown {where} keys: {sorted(unknown)}')
    return {k: (_merge(v, supplied[k], f'{where}.{k}') if isinstance(v, dict) and v and k in supplied
                else copy.deepcopy(supplied.get(k, v))) for k, v in default.items()}


def _positive_int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be integer >= {minimum}')
    return value


def _method(spec, registry, name):
    method = spec['method']
    if method not in registry:
        raise ValueError(f'{name} method {method!r} not implemented; available: {list(registry)}')
    spec['parameters'] = _merge(registry[method], spec['parameters'], name + '.parameters')


def read_config(path):
    path = Path(path).expanduser().resolve()
    from spatialmirif.workflows.config_io import load_config
    supplied = load_config(path)
    unknown = set(supplied) - {'$schema_version', 'sample_name', 'paths', *DEFAULTS}
    if unknown or supplied.get('$schema_version', 1) != 1:
        raise ValueError(f'Unknown configuration fields or schema version: {unknown}')
    cfg = {k: _merge(v, supplied.get(k, {}), k) for k, v in DEFAULTS.items()}
    cfg['$schema_version'] = 1
    cfg['sample_name'] = supplied['sample_name']
    if not isinstance(cfg['sample_name'], str) or not cfg['sample_name'].strip():
        raise ValueError('sample_name required')
    cfg['paths'] = _resolve_input_paths(supplied['paths'], path.parent)
    p, a, r, o = (cfg[k] for k in ('preprocessing', 'spectral_analysis', 'ratio_imaging', 'output_options'))
    _method(p['baseline'], BASELINES, 'baseline')
    _method(p['smoothing'], SMOOTHERS, 'smoothing')
    _positive_int(p['batch_size'], 'batch_size')
    if p['dtype'] not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    for key in ('examples_per_class', 'minimum_region_pixels', 'negative_centre_pixels', 'max_individual_spectra'):
        _positive_int(a[key], key)
    _positive_int(a['random_seed'], 'random_seed', 0)
    if not np.isfinite(a['surrounding_distance_pixels']) or a['surrounding_distance_pixels'] <= 0:
        raise ValueError('surrounding distance must be positive')
    for bounds in a['zoom_ranges_cm1']:
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError('Invalid spectral zoom range')
    if not a['map_wavenumbers_cm1'] or not np.isfinite(a['map_wavenumbers_cm1']).all():
        raise ValueError('At least one finite map wavenumber required')
    if not np.isfinite(a['reference_bands_cm1']).all():
        raise ValueError('Invalid reference bands')
    if len(r['numerator']) != 2 or not np.isfinite(r['numerator']).all() or r['numerator'][0] > r['numerator'][1]:
        raise ValueError('Invalid numerator interval')
    if not np.isfinite(r['denominator']) or not np.isfinite(r['gamma']) or r['gamma'] <= 0 or not np.isfinite(r['denominator_epsilon']) or r['denominator_epsilon'] <= 0:
        raise ValueError('Invalid ratio parameters')
    if r['contrast_scope'] not in ('shared', 'per_patch'):
        raise ValueError('Unknown contrast scope')
    if r['median_half_width'] is not None and (not np.isfinite(r['median_half_width']) or r['median_half_width'] <= 0):
        raise ValueError('median_half_width must be positive or null')
    if len(r['percentiles']) != 2 or not 0 <= r['percentiles'][0] < r['percentiles'][1] <= 100:
        raise ValueError('Invalid percentiles')
    for k in ('vmin', 'vmax'):
        if r[k] is not None and not np.isfinite(r[k]):
            raise ValueError(f'{k} must be finite or null')
    if r['vmin'] is not None and r['vmax'] is not None and r['vmin'] >= r['vmax']:
        raise ValueError('vmax must exceed vmin')
    _positive_int(o['dpi'], 'dpi')
    _positive_int(o['figure_workers'], 'figure_workers')
    _positive_int(o['num_workers'], 'num_workers')
    if not o['figure_formats'] or not set(o['figure_formats']) <= {'png', 'pdf'}:
        raise ValueError('figure_formats must contain png and/or pdf')
    for section, keys in [(a, ('exclude_protected_surrounding','show_individual_spectra','show_std')), (r, ('enabled',)), (o, ('overwrite_existing','copy_raw_cube','save_figures','show_figures','show_progress','export_baseline_corrected','individual_positive_figures','combined_positive_figures'))]:
        for k in keys:
            if not isinstance(section[k], bool): raise ValueError(f'{k} must be Boolean')
    return cfg


def preprocessing_name(cfg):
    p = cfg['preprocessing']
    methods = [p['baseline']['method'], p['smoothing']['method']]
    return ' + '.join('SG' if m == 'SavitzkyGolay' else m for m in methods if m != 'None') or 'No preprocessing'


def preprocessing_tag(cfg):
    """Stable filename identifier; use the actual method names, not parameters."""
    name = preprocessing_name(cfg)
    return 'Raw' if name == 'No preprocessing' else name.replace(' + ', '_')


def process_batch(data, axis, cfg, *, return_corrected=False):
    """Use package kernels, no duplication; always derive conventional d²/dν²."""
    p = cfg['preprocessing']
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite input spectrum')
    b, s = p['baseline'], p['smoothing']
    corrected = np.asarray(BaselineCorrection.apply(data, strategy=b['method'], **b['parameters']), dtype=p['dtype'])
    if corrected.shape != data.shape or not np.isfinite(corrected).all():
        raise ValueError('Invalid baseline correction output')
    pre = SpectralSmoothing.apply(corrected, strategy=s['method'], **s['parameters'])
    pre = np.asarray(pre, dtype=p['dtype'])
    d2 = SpectralDerivative.apply(pre, x_axis=axis, order=2, negative=False, **p['second_derivative'])
    d2 = np.asarray(d2, dtype=p['dtype'])
    if pre.shape != data.shape or d2.shape != data.shape or not np.isfinite(pre).all() or not np.isfinite(d2).all():
        raise ValueError('Invalid preprocessing output')
    return (corrected, pre, d2) if return_corrected else (pre, d2)


def load_dataset(cfg):
    paths = cfg['paths']
    X = np.load(paths['spectral_patches_npy'], mmap_mode='r', allow_pickle=False)
    labels = np.load(paths['patch_labels_npy'], allow_pickle=False)
    axis = np.load(paths['wavenumbers_cm1_npy'], allow_pickle=False).astype(float)
    idx = pd.read_csv(paths['patch_index_csv'])
    if X.ndim != 4 or any(n <= 0 for n in X.shape) or X.dtype.kind != 'f' or axis.ndim != 1 or X.shape[-1] != len(axis):
        raise ValueError('Expected floating N,Y,X,C dataset with matching spectral axis')
    if labels.shape != (len(X),) or len(idx) != len(X) or not np.isin(labels, [0,1]).all() or not np.array_equal(idx['label'].to_numpy(), labels):
        raise ValueError('Dataset labels or manifest order mismatch')
    if not idx.patch_id.is_unique or idx.patch_id.isna().any():
        raise ValueError('Missing or duplicate patch IDs')
    if 'sample' in idx and not idx['sample'].eq(cfg['sample_name']).all():
        raise ValueError('Manifest sample differs from configuration')
    if set(labels.tolist()) != {0, 1}:
        raise ValueError('Both positive and candidate-negative patches required')
    if len(axis) < 3 or not np.isfinite(axis).all():
        raise ValueError('Invalid spectral axis')
    dx = np.diff(axis)
    if not (np.all(dx > 0) or np.all(dx < 0)) or not np.allclose(dx, dx.mean(), rtol=1e-4, atol=1e-8):
        raise ValueError('Second derivative requires strictly monotonic uniform spectral axis')
    for k in ('x0','y0','x1','y1'):
        v = pd.to_numeric(idx[k], errors='raise').to_numpy()
        if not np.isfinite(v).all() or not np.equal(v, np.floor(v)).all():
            raise ValueError(f'Invalid coordinates: {k}')
        idx[k] = v.astype(np.int64)
    if not ((idx.x0 >= 0) & (idx.y0 >= 0) & (idx.x1-idx.x0 == X.shape[2]) & (idx.y1-idx.y0 == X.shape[1])).all():
        raise ValueError('Patch coordinates do not match cube dimensions')
    # Exercise numerical parameter validation on a single synthetic spectrum before writing.
    process_batch(np.ones((1, len(axis)), dtype=float), axis, cfg)
    return X, labels, axis, idx


def read_annotations(cfg):
    import SimpleITK as sitk
    ref = sitk.ReadImage(cfg['paths']['mir_reference_nrrd'])
    def as2d(im):
        arr = sitk.GetArrayFromImage(im)
        if arr.ndim == 3 and arr.shape[0] == 1: arr = arr[0]
        if arr.ndim != 2 or im.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('Expected scalar 2D/single-slice MIR image')
        return arr
    result = {'reference': as2d(ref)}
    for key, path_key in ANNOTATION_PATH_KEYS.items():
        name = cfg['paths'][path_key]
        im = sitk.ReadImage(name)
        if im.GetDimension() != ref.GetDimension() or im.GetSize() != ref.GetSize():
            raise ValueError(f'MIR geometry size mismatch: {name}')
        for getter in ('GetOrigin','GetSpacing','GetDirection'):
            if not np.allclose(getattr(im,getter)(), getattr(ref,getter)(), atol=1e-6, rtol=0):
                raise ValueError(f'MIR geometry {getter} mismatch: {name}')
        arr = as2d(im)
        if not np.isfinite(arr).all(): raise ValueError(f'Nonfinite annotation: {name}')
        if key == 'ids':
            if (arr < 0).any() or not np.equal(arr, np.floor(arr)).all(): raise ValueError('Invalid original plaque IDs')
            result[key] = arr
        else: result[key] = arr > 0
    return result


def region_masks(ids, valid, protected, label, target_id, a):
    """Spatial masks only for diagnostics, never used to crop the training cubes."""
    valid = np.asarray(valid, dtype=bool)
    blank = np.zeros_like(valid)
    if label == 1:
        original = ids == target_id
        target = original & valid
        if not target.any(): raise ValueError('Target plaque has no valid MIR pixels')
        eligible = valid & (ids == 0)
        if a['exclude_protected_surrounding']: eligible &= ~protected
        dist = distance_transform_edt(~original)
        local = eligible & (dist <= a['surrounding_distance_pixels'])
        other = eligible & ~local
        return {'target': target, 'local': local, 'other_tissue': other,
                'other_ids': valid & (ids > 0) & ~original, 'negative': blank}
    if protected.any() or (ids > 0).any():
        raise ValueError('Candidate-negative patch intersects protected or accepted plaque pixels')
    yy, xx = np.indices(valid.shape)
    distance = (yy-(valid.shape[0]-1)/2)**2 + (xx-(valid.shape[1]-1)/2)**2
    candidates = np.flatnonzero(valid.ravel())
    chosen = candidates[np.argsort(distance.ravel()[candidates], kind='stable')[:a['negative_centre_pixels']]]
    centre = blank.copy(); centre.flat[chosen] = True
    return {'target':blank.copy(), 'local':blank.copy(), 'other_tissue':blank.copy(), 'other_ids':blank.copy(), 'negative':centre}


def prepare_examples(cfg, labels, idx, annotations, shape):
    a = cfg['spectral_analysis']; rng = np.random.default_rng(a['random_seed'])
    H,W = annotations['reference'].shape
    if not ((idx.x1 <= W) & (idx.y1 <= H)).all(): raise ValueError('Patch footprint exceeds MIR reference')
    # Check every patch's measured footprint; all training spectra must be present.
    for row in idx.itertuples(index=False):
        if not annotations['measured'][row.y0:row.y1,row.x0:row.x1].all():
            raise ValueError(f'Unmeasured pixel in {row.patch_id}')
    picks = []
    for label in (1,0):
        choices = np.flatnonzero(labels == label)
        picks.extend(rng.choice(choices, min(len(choices), a['examples_per_class']), replace=False).tolist())
    examples = []
    for i in picks:
        row = idx.iloc[i]; sl = np.s_[row.y0:row.y1,row.x0:row.x1]
        label = int(labels[i]); target_id = None
        if label:
            value = row.get('source_if_label', row.get('plaque_id'))
            if pd.isna(value): value = row.get('plaque_id')
            if value is None or pd.isna(value) or float(value) != int(value) or int(value) <= 0:
                raise ValueError(f'Missing original plaque ID for {row.patch_id}')
            target_id = int(value)
        valid = annotations['tissue'][sl] & annotations['measured'][sl]
        try: masks = region_masks(annotations['ids'][sl], valid, annotations['protected'][sl], label, target_id, a)
        except ValueError as exc: raise ValueError(f'{row.patch_id}: {exc}') from exc
        if valid.shape != shape: raise ValueError('Annotation patch shape mismatch')
        examples.append(dict(i=i, patch_id=str(row.patch_id), label=label, target_id=target_id, row=row, valid=valid, **masks))
    return examples


def _check_paths(cfg):
    p = cfg['paths']
    out = Path(p['output_dir'])
    required = [Path(p[key]) for key in INPUT_PATH_KEYS]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError('Missing input files:\n' + '\n'.join(missing))
    # The output, staging and backup directories may never contain any input.
    # Inputs can live in independently chosen directories, with arbitrary names.
    destinations = (out, out.with_name(out.name + '.partial'),
                    out.with_name(out.name + '.backup'))
    for dest in destinations:
        for source in required:
            if dest == source or dest in source.parents or source in dest.parents:
                raise ValueError(f'Output directory would overlap input file: {source}')
        if dest.is_symlink():
            raise ValueError(f'Output/staging/backup must not be a symlink: {dest}')
    return required


def _progress(items, enabled):
    if enabled:
        try:
            from tqdm.auto import tqdm
            return tqdm(items, desc='Workflow 5: spectral preprocessing', unit='patch')
        except ImportError:
            warnings.warn('tqdm unavailable; using periodic console progress')
    return items



# ---------------------------------------------------------------------------
# Scientific visualization and diagnostic helpers (Workflow 5)
# ---------------------------------------------------------------------------

GROUPS = [('target','Target plaque','firebrick',1), ('local','Local surrounding','royalblue',2),
          ('other_tissue','Other unlabelled tissue','forestgreen',4), ('negative','Candidate-negative centre','darkorange',5)]
REPS = ('raw','pre','d2')
COLORS = ['#d4d4d4','firebrick','royalblue','#e6b422','forestgreen','darkorange']


def validate_analysis_axis(axis,cfg):
    a,r = cfg['spectral_analysis'], cfg['ratio_imaging']
    for lo,hi in a['zoom_ranges_cm1']:
        if not ((axis>=lo)&(axis<=hi)).any(): raise ValueError(f'No spectral channels in zoom {lo}–{hi}')
    for wn in a['map_wavenumbers_cm1']:
        if not axis.min()<=wn<=axis.max(): raise ValueError(f'Map wavenumber outside axis: {wn}')
    if r['enabled']:
        if not ((axis>=r['numerator'][0])&(axis<=r['numerator'][1])).any(): raise ValueError('No numerator channels')
        if not axis.min()<=r['denominator']<=axis.max(): raise ValueError('Denominator outside spectral axis')


def ranges(axis,cfg):
    yield float(axis.min()),float(axis.max()),'full_range'
    for lo,hi in cfg['spectral_analysis']['zoom_ranges_cm1']:
        yield float(lo),float(hi),f'{lo:g}_{hi:g}'


def finite_values(images):
    arrays=[x[np.isfinite(x)] for x in images]
    return np.concatenate(arrays) if arrays else np.empty(0)


def region_map(e):
    m=np.zeros(e['valid'].shape,dtype=np.uint8)
    m[e['other_ids']]=3
    for key,_,_,code in GROUPS: m[e[key]]=code
    return m


def ratio_limits(values,r):
    med=float(np.median(values)) if len(values) else np.nan
    if not len(values): lo,hi=0.,1.
    elif r['median_half_width'] is not None: lo,hi=med-r['median_half_width'],med+r['median_half_width']
    else: lo,hi=np.percentile(values,r['percentiles'])
    lo=float(lo if r['vmin'] is None else r['vmin']); hi=float(hi if r['vmax'] is None else r['vmax'])
    if lo==hi and r['vmin'] is None and r['vmax'] is None: hi=lo+max(abs(lo)*1e-8,1e-12)
    if hi<=lo: raise ValueError('Ratio vmax must exceed vmin')
    return lo,hi,med


def compute_ratios(axis,examples,cfg):
    """One numerator maximum per representation across selected valid examples."""
    r=cfg['ratio_imaging']; ni=np.flatnonzero((axis>=r['numerator'][0])&(axis<=r['numerator'][1])); di=int(np.argmin(abs(axis-r['denominator'])))
    tag=f'Mean{r["numerator"][0]:g}_{r["numerator"][1]:g}_over_{r["denominator"]:g}'
    label=f'Mean {r["numerator"][0]:g}–{r["numerator"][1]:g} / {axis[di]:g} cm⁻¹'
    meta=dict(numerator_requested_min_cm1=r['numerator'][0],numerator_requested_max_cm1=r['numerator'][1],
              numerator_channels_cm1=', '.join(f'{v:.12g}' for v in axis[ni]),numerator_n_channels=len(ni),
              numerator_aggregation='mean',offset_mode='numerator_max',denominator_requested_cm1=r['denominator'],
              denominator_actual_cm1=float(axis[di]),offset_scope='selected examples valid pixels',formula='(numerator-M)/(denominator-M)')
    result={}; audit=[]; contrasts=[]
    for key in ('raw','pre'):
        nums=[e[key][...,ni].mean(-1,dtype=np.float64) for e in examples]; dens=[e[key][...,di].astype(float) for e in examples]
        valid=[e['valid']&np.isfinite(n)&np.isfinite(d) for e,n,d in zip(examples,nums,dens)]
        pool=finite_values([np.where(m,n,np.nan) for m,n in zip(valid,nums)])
        if not len(pool): raise ValueError(f'No valid ratio numerator pixels: {key}')
        offset=float(pool.max()); imgs=[]
        for e,n,d,m in zip(examples,nums,dens,valid):
            keep=m&(np.abs(d-offset)>r['denominator_epsilon'])
            image=np.divide(n-offset,d-offset,out=np.full(n.shape,np.nan),where=keep);image[~np.isfinite(image)]=np.nan;imgs.append(image)
            audit.append(dict(patch_id=e['patch_id'],label=e['label'],representation=key,offset=offset,
                              valid_input_pixels=int(m.sum()),valid_ratio_pixels=int(np.isfinite(image).sum()),
                              excluded_small_denominator=int((m&~keep).sum()),
                              denominator_min_abs=float(np.min(np.abs(d[m]-offset))) if m.any() else np.nan,**meta))
        pool_ratio=finite_values(imgs)
        if not len(pool_ratio): warnings.warn(f'No valid ratio denominators for {key}; inspect numerical QC', RuntimeWarning)
        shared=ratio_limits(pool_ratio,r); limits=[]
        for e,img in zip(examples,imgs):
            v=img[np.isfinite(img)];lo,hi,med=shared if r['contrast_scope']=='shared' else ratio_limits(v,r);limits.append((lo,hi))
            contrasts.append(dict(patch_id=e['patch_id'],label=e['label'],representation=key,offset=offset,vmin=lo,vmax=hi,median=med,
                                  gamma=r['gamma'],contrast_scope=r['contrast_scope'],valid_ratio_pixels=len(v),
                                  patch_median=float(np.median(v)) if len(v) else np.nan,median_half_width=r['median_half_width'],
                                  clipped_fraction=float(((v<lo)|(v>hi)).mean()) if len(v) else np.nan,**meta))
        result[key]=(imgs,limits)
    return result,audit,contrasts,tag,label


# Optional process-parallel diagnostic figure export.
def diagnostics(cfg,out,axis,examples,reference,labels,full_means,*,logger=None):
    import matplotlib.pyplot as plt
    from ..._parallel_figures import figure_exporter
    o = cfg['output_options']
    a = cfg['spectral_analysis']
    nr = 1 + len(a['zoom_ranges_cm1'])
    npos = sum(e['label'] == 1 for e in examples)
    nfig = (3 + 2 * nr + (nr * npos if o['individual_positive_figures'] else 0)
            + (nr - 1 if o['combined_positive_figures'] else 0)
            + len(a['map_wavenumbers_cm1']) + (2 if cfg['ratio_imaging']['enabled'] else 0))
    with figure_exporter(workers=o.get('figure_workers', 1),
                         show=o['show_figures'], progress=o['show_progress'],
                         save=o['save_figures'], total=nfig) as exporter:
        result = _diagnostics_impl(cfg,out,axis,examples,reference,labels,full_means,exporter)
    # All exports are complete before Workflow 5 can publish its output.
    (logger or logging.getLogger(__name__)).info(
        'FIGURE_EXPORT | parallel=%d | serial=%d | summed_save_seconds=%.6f',
        exporter.parallel_jobs, exporter.serial_jobs, exporter.save_seconds)
    return result


def _diagnostics_impl(cfg,out,axis,examples,reference,labels,full_means,exporter):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm,PowerNorm,TwoSlopeNorm
    from matplotlib.patches import Rectangle,Patch
    a,r,o=(cfg[k] for k in ('spectral_analysis','ratio_imaging','output_options'))
    pre_name=preprocessing_name(cfg); titles={'raw':'Raw','pre':pre_name,'d2':'Second derivative'}
    figs=out/'figures';figs.mkdir(); figures=[]; draw=o['save_figures'] or o['show_figures']
    cmap=ListedColormap(COLORS); norm=BoundaryNorm(np.arange(-.5,6.5),cmap.N)
    gray=plt.get_cmap('gray').copy(); gray.set_bad(r['background']); div=plt.get_cmap('RdBu_r').copy();div.set_bad(r['background'])
    rng=np.random.default_rng(a['random_seed']); minpix=a['minimum_region_pixels']
    def finish(fig,name):
        try:
            if o['save_figures']:
                paths = [figs/f'{name}.{ext}' for ext in o['figure_formats']]
                exporter.submit(fig, paths, o['dpi'])
                figures.extend(str(path.relative_to(out)) for path in paths)
            if o['show_figures']: plt.show()
        finally:
            plt.close(fig)
    def format_ax(ax,key,lo,hi):
        ax.set(title=titles[key],xlabel='Wavenumber (cm⁻¹)',ylabel='d²A/dν²' if key=='d2' else 'MIR intensity',xlim=(hi,lo))
        if r['numerator'][1]>=lo and r['numerator'][0]<=hi: ax.axvspan(r['numerator'][0],r['numerator'][1],color='gray',alpha=.12)
        for wn in a['reference_bands_cm1']:
            if lo<=wn<=hi:ax.axvline(wn,color='gray',lw=.6,ls='--',alpha=.5)
        if key=='d2':ax.axhline(0,color='black',lw=.6,alpha=.5)
        ax.grid(alpha=.12)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,loc='best')
    def map_ax(ax,e):
        ax.imshow(region_map(e),cmap=cmap,norm=norm,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
        counts=' / '.join(str(int(e[k].sum())) for k in ('target','local','other_tissue')) if e['label'] else str(int(e['negative'].sum()))
        ax.set_title(f'{e["patch_id"]}\n'+(f'ID {e["target_id"]}\nTarget / local / other: {counts} pixels' if e['label'] else f'Negative centre: {counts} pixels'),fontsize=9)
    legend=[Patch(color=c,label=t) for c,t in zip(COLORS,['Excluded / invalid','Target plaque','Local surrounding','Other accepted IDs','Other unlabelled tissue','Negative centre'])]
    stats=[]; mean_frames=[]; summary={}; sample={}
    for e in examples:
        for group,name,color,_ in GROUPS:
            mask=e[group]; n=int(mask.sum()); applicable=(e['label']==1 and group!='negative') or (e['label']==0 and group=='negative')
            if not applicable:continue
            stats.append(dict(array_index=e['i'],patch_id=e['patch_id'],plaque_id=e['target_id'],label=e['label'],region=name,n_pixels=n,included=n>=minpix))
            sample[(e['i'],group)]=rng.choice(n,min(n,a['max_individual_spectra']),replace=False)
            if n<minpix:continue
            for key in REPS:
                data=e[key][mask]; mu=data.mean(0,dtype=np.float64); sd=data.std(0,dtype=np.float64)
                summary.setdefault((key,group),[]).append((mu,n))
                mean_frames.append(pd.DataFrame(dict(patch_id=e['patch_id'],region=name,representation=key,wavenumber_cm1=axis,mean=mu,std_within_region=sd,n_pixels=n)))
    sdf=pd.DataFrame(stats);sdf.to_csv(out/'local_spectral_pixel_selection.csv',index=False)
    pd.DataFrame([dict(array_index=e['i'],patch_id=e['patch_id'],label=e['label'],plaque_id=e['target_id']) for e in examples]).to_csv(out/'selected_patches.csv',index=False)
    if not mean_frames:raise ValueError('No selected regions meet minimum_region_pixels')
    pd.concat(mean_frames,ignore_index=True).to_csv(out/'selected_patch_region_mean_spectra.csv',index=False)
    sdf[sdf.included].groupby('region').agg(n_patches=('patch_id','count'),total_pixels=('n_pixels','sum'),mean_pixels_per_patch=('n_pixels','mean')).reset_index().to_csv(out/'selected_patch_region_pixel_statistics.csv',index=False)
    # Persist exact analysis masks (not training masks), same order as selected_patches.csv.
    np.save(out/'selected_patch_region_codes.npy',np.stack([region_map(e) for e in examples]))
    full_frames=[]
    for key in REPS:
        for label in (1,0):
            data=full_means[key][labels==label]
            full_frames.append(pd.DataFrame(dict(representation=key,label=label,wavenumber_cm1=axis,mean=data.mean(0),std_between_patches=data.std(0),n_patches=len(data))))
    pd.concat(full_frames,ignore_index=True).to_csv(out/'full_dataset_patch_mean_spectra.csv',index=False)
    def region_lines(ax,e,key,sm):
        for group,name,color,_ in GROUPS:
            if group=='negative':continue
            data=e[key][e[group]];n=len(data)
            if n<minpix:continue
            if a['show_individual_spectra']:
                for j in sample[(e['i'],group)]:ax.plot(axis[sm],data[j,sm],color=color,lw=.5,alpha=.10)
            mu=data.mean(0,dtype=np.float64);sd=data.std(0,dtype=np.float64)
            ax.plot(axis[sm],mu[sm],color=color,lw=1.8,label=f'{name} (n={n})')
            if a['show_std']:ax.fill_between(axis[sm],(mu-sd)[sm],(mu+sd)[sm],color=color,alpha=.12)
    if draw:
        # Whole-tissue overview and exact selected pixel masks.
        fig,ax=plt.subplots(figsize=(12,8),constrained_layout=True);ax.imshow(reference,cmap='gray')
        for e in examples:
            row=e['row'];color='lime' if e['label'] else 'orange'
            ax.add_patch(Rectangle((row.x0-.5,row.y0-.5),row.x1-row.x0,row.y1-row.y0,fill=False,edgecolor=color,lw=1.5));ax.text(row.x0,row.y0,str(e['i']),color=color,fontsize=7)
        ax.set_title('Selected MIR patches | green: positive; orange: candidate negative');ax.axis('off');finish(fig,'01_selected_patch_locations')
        e=next(e for e in examples if e['label']==1);y,x=np.argwhere(e['target'])[int(e['target'].sum())//2]
        fig,axs=plt.subplots(3,1,figsize=(14,9),constrained_layout=True)
        raw=e['raw'][y,x];b=cfg['preprocessing']['baseline'];bc=e['bc'][y,x]
        axs[0].plot(axis,raw,label='Raw');axs[0].plot(axis,raw-bc,'--',label='Estimated baseline' if b['method']!='None' else 'No baseline removed')
        axs[1].plot(axis,bc,label='Baseline corrected');axs[1].plot(axis,e['pre'][y,x],label=pre_name)
        axs[2].plot(axis,e['d2'][y,x],label='Second derivative')
        for ax,key in zip(axs,REPS):format_ax(ax,key,axis.min(),axis.max())
        fig.suptitle(f'Single target pixel | {e["patch_id"]} | x={x}, y={y}');finish(fig,'02_single_plaque_pixel_preprocessing')
        pos=[e for e in examples if e['label']==1];neg=[e for e in examples if e['label']==0]
        fig,axs=plt.subplots(2,max(len(pos),len(neg)),figsize=(3*max(len(pos),len(neg)),6),squeeze=False,constrained_layout=True)
        for ax in axs.flat:ax.axis('off')
        for row,group in enumerate((pos,neg)):
            for col,e in enumerate(group):map_ax(axs[row,col],e)
        fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=8);finish(fig,'05D_local_pixel_selection')
        for lo,hi,tag in ranges(axis,cfg):
            sm=(axis>=lo)&(axis<=hi)
            fig,axs=plt.subplots(3,1,figsize=(16,11),constrained_layout=True)
            for ax,key in zip(axs,REPS):
                for group,name,color,_ in GROUPS:
                    records=summary.get((key,group),[])
                    if not records:continue
                    data=np.stack([m for m,n in records]);mu=data.mean(0);sd=data.std(0);n=sum(n for m,n in records)
                    ax.plot(axis[sm],mu[sm],color=color,lw=2,label=f'{name} ({len(records)} patches, {n} pixels)')
                    if a['show_std']:ax.fill_between(axis[sm],(mu-sd)[sm],(mu+sd)[sm],color=color,alpha=.12)
                format_ax(ax,key,lo,hi)
            fig.suptitle('Regional spectra | equal weight per patch; shading: between-patch SD');finish(fig,f'05_class_and_region_mean_spectra_{tag}')
            if o['individual_positive_figures']:
                for j,e in enumerate(pos,1):
                    fig=plt.figure(figsize=(16,10),constrained_layout=True);gs=fig.add_gridspec(3,2,width_ratios=[1,4]); ax_map=fig.add_subplot(gs[:,0]);map_ax(ax_map,e)
                    ax_map.legend(handles=legend[:-1],loc='upper center',bbox_to_anchor=(.5,-.05),fontsize=8,frameon=False)
                    for i,key in enumerate(REPS):
                        ax=fig.add_subplot(gs[i,1]);region_lines(ax,e,key,sm);format_ax(ax,key,lo,hi)
                    fig.suptitle(f'{e["patch_id"]} | {lo:g}–{hi:g} cm⁻¹ | shading: within-region SD');finish(fig,f'03_positive_patch_{j:02d}_{tag}')
            if o['combined_positive_figures'] and tag!='full_range':
                fig,axs=plt.subplots(len(pos),4,figsize=(22,3.8*len(pos)),gridspec_kw={'width_ratios':[1,2.5,2.5,2.5]},squeeze=False,constrained_layout=True)
                for row,e in enumerate(pos):
                    map_ax(axs[row,0],e)
                    for col,key in enumerate(REPS,1):region_lines(axs[row,col],e,key,sm);format_ax(axs[row,col],key,lo,hi)
                fig.legend(handles=legend[:-1],loc='lower center',ncol=5,fontsize=8);fig.suptitle(f'Positive patches | {lo:g}–{hi:g} cm⁻¹');finish(fig,f'03_combined_positive_patches_{tag}')
            # Full dataset patch means, separately from region-specific statistics.
            fig,axs=plt.subplots(3,1,figsize=(14,10),constrained_layout=True)
            for ax,key in zip(axs,REPS):
                for label,color,name in [(1,'firebrick','Positive'),(0,'darkorange','Candidate negative')]:
                    d=full_means[key][labels==label];mu=d.mean(0);sd=d.std(0)
                    ax.plot(axis[sm],mu[sm],color=color,label=f'{name} ({len(d)} patches)')
                    if a['show_std']:ax.fill_between(axis[sm],(mu-sd)[sm],(mu+sd)[sm],color=color,alpha=.12)
                format_ax(ax,key,lo,hi)
            fig.suptitle('Full dataset: all-pixel patch means');finish(fig,f'09_full_dataset_mean_spectra_{tag}')
        # Spectral maps at each chosen wavenumber, common scale per representation.
        for wn in a['map_wavenumbers_cm1']:
            k=int(np.argmin(abs(axis-wn)));fig,axs=plt.subplots(len(examples),4,figsize=(12,2.4*len(examples)),squeeze=False,constrained_layout=True)
            map_titles={**titles,'bc':cfg['preprocessing']['baseline']['method']+' corrected' if cfg['preprocessing']['baseline']['method']!='None' else 'No baseline correction'}
            for col,key in enumerate(('raw','bc','pre','d2')):
                imgs=[np.where(e['valid'],e[key][...,k],np.nan) for e in examples];v=finite_values(imgs)
                if key=='d2':
                    lim=max(float(np.percentile(abs(v),98)) if len(v) else 0,1e-12); nm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
                else:
                    lo,hi=np.percentile(v,[2,98]) if len(v) else (0,1);nm=PowerNorm(.75,vmin=lo,vmax=max(hi,lo+max(abs(lo)*1e-8,1e-12)),clip=True)
                for row,(e,img) in enumerate(zip(examples,imgs)):
                    ax=axs[row,col];im=ax.imshow(img,cmap=div if key=='d2' else gray,norm=nm,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
                    if row==0:ax.set_title(f'{map_titles[key]}\n{axis[k]:g} cm⁻¹')
                    if col==0:ax.set_ylabel(f'{"POS" if e["label"] else "NEG"} | {e["i"]}')
                fig.colorbar(im,ax=list(axs[:,col]),shrink=.5)
            finish(fig,f'06_spectral_maps_{wn:g}')
    if r['enabled']:
        ratios,audit,contrasts,tag,label=compute_ratios(axis,examples,cfg)
        pd.DataFrame(audit).to_csv(out/f'ratio_numerical_QC_{tag}.csv',index=False)
        pd.DataFrame(contrasts).to_csv(out/f'ratio_contrast_{tag}.csv',index=False)
        if draw:
            fig,axs=plt.subplots(len(examples),2,figsize=(9,2.6*len(examples)),squeeze=False,constrained_layout=True)
            for col,(key,(imgs,limits)) in enumerate(ratios.items()):
                for row,(e,img,(lo,hi)) in enumerate(zip(examples,imgs,limits)):
                    ax=axs[row,col];im=ax.imshow(img,cmap=gray,norm=PowerNorm(r['gamma'],vmin=lo,vmax=hi,clip=True),interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
                    if row==0:ax.set_title(f'{titles[key]} offset ratio\n{label}')
                    if col==0:ax.set_ylabel(f'{"POS" if e["label"] else "NEG"} | {e["i"]}')
                    if r['contrast_scope']=='per_patch':fig.colorbar(im,ax=ax,shrink=.65)
                if r['contrast_scope']=='shared':fig.colorbar(im,ax=list(axs[:,col]),shrink=.5)
            fig.suptitle(f'Maximum-offset ratio | {label}');finish(fig,f'07_ratio_comparison_{tag}')
            imgs,limits=ratios['pre'];pos_indices=[i for i,e in enumerate(examples) if e['label']]
            fig,axs=plt.subplots(len(pos_indices),2,figsize=(8,3*len(pos_indices)),squeeze=False,constrained_layout=True)
            for row,i in enumerate(pos_indices):
                e=examples[i];lo,hi=limits[i]
                for col in (0,1):
                    ax=axs[row,col];im=ax.imshow(imgs[i],cmap=gray,norm=PowerNorm(r['gamma'],vmin=lo,vmax=hi,clip=True),interpolation='nearest')
                    if col:
                        h,w=e['target'].shape;ax.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(e['target'],1),levels=[.5],colors='cyan',linewidths=.8);ax.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5))
                    ax.axis('off');ax.set_title(f'{e["patch_id"]} | '+('Target outline' if col else 'Ratio only'),fontsize=9)
                fig.colorbar(im,ax=list(axs[row,:]),shrink=.7)
            fig.suptitle(f'{pre_name} offset ratio | {label}');finish(fig,f'08_positive_ratio_outline_{tag}')
    return {'selected_examples':len(examples),'figures':figures,'region_codes':{'0':'excluded/invalid','1':'target','2':'local surrounding','3':'other accepted IDs','4':'other unlabelled tissue','5':'candidate-negative centre'},'regional_weighting':'equal per patch; descriptive only'}


# ---------------------------------------------------------------------------
# Workflow execution and public API
# ---------------------------------------------------------------------------

# Optional bounded process parallelism for Workflow 5.
# Workers never write the output memmap or generate figures.
_PP_WORKER_STATE = None


def _pp_worker_init(raw_path, axis, cfg):
    global _PP_WORKER_STATE
    raw = np.load(raw_path, mmap_mode='r', allow_pickle=False)
    _PP_WORKER_STATE = (raw, axis, cfg)


def _pp_worker(task):
    """Use exactly the existing per-patch batch boundaries and numerical kernels."""
    i, keep_corrected = task
    raw, axis, cfg = _PP_WORKER_STATE
    p = cfg['preprocessing']
    flat = np.asarray(raw[i]).reshape(-1, len(axis))
    a = np.empty(flat.shape, dtype=p['dtype'])
    b = np.empty_like(a)
    bc = np.empty_like(a) if keep_corrected else None
    batch = p['batch_size']
    for start in range(0, len(flat), batch):
        sl = slice(start, start + batch)
        corrected, a[sl], b[sl] = process_batch(flat[sl], axis, cfg, return_corrected=True)
        if bc is not None:
            bc[sl] = corrected
    return i, a, b, bc


@contextmanager
def _pp_parallel_results(cfg, axis, n_patches, example_ids):
    """Bound the number of submitted/retained patches; return in manifest order."""
    workers = min(cfg['output_options']['num_workers'], n_patches)
    if workers <= 1:
        yield None
        return
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    keep_all = cfg['output_options']['export_baseline_corrected']
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context('spawn'),
        initializer=_pp_worker_init,
        initargs=(cfg['paths']['spectral_patches_npy'], axis, cfg),
    ) as executor:
        def results():
            # Python versions before 3.14 do not support map(buffersize=...).
            # Small windows keep submitted work and returned arrays bounded.
            width = 2 * workers
            for start in range(0, n_patches, width):
                tasks = [(i, keep_all or i in example_ids)
                         for i in range(start, min(start + width, n_patches))]
                yield from executor.map(_pp_worker, tasks, chunksize=1)
        yield results()


def run(config_json, *, check_only=False):
    cfg = read_config(config_json)
    files = _check_paths(cfg)
    config_file = Path(config_json).expanduser().resolve()
    output = Path(cfg['paths']['output_dir'])
    for dest in (output, output.with_name(output.name+'.partial'), output.with_name(output.name+'.backup')):
        if dest == config_file or dest in config_file.parents:
            raise ValueError('Output directory would contain the input configuration file')
    X, labels, axis, idx = load_dataset(cfg)
    annotations = read_annotations(cfg)
    examples = prepare_examples(cfg, labels, idx, annotations, X.shape[1:3])
    validate_analysis_axis(axis, cfg)
    out = Path(cfg['paths']['output_dir']); opts = cfg['output_options']; p = cfg['preprocessing']
    tag = preprocessing_tag(cfg)
    preprocessed_file = f'spectral_patches_{tag}.npy'
    preprocessed_mean_file = f'patch_mean_spectra_{tag}.npy'
    info = dict(sample_name=cfg['sample_name'], shape=list(X.shape), positive=int((labels==1).sum()),
                candidate_negative=int((labels==0).sum()), preprocessing=preprocessing_name(cfg),
                preprocessing_tag=tag, preprocessed_file=preprocessed_file,
                second_derivative='conventional d²/dν² of preprocessed spectrum (diagnostics only)',
                output_dir=str(out))
    if check_only: return {'status':'inputs_validated', **info, 'required_files':[str(x) for x in files]}
    if out.exists() and not opts['overwrite_existing']: raise FileExistsError(f'Output already exists: {out}')
    if out.exists() and not out.is_dir(): raise ValueError('Output path is not a directory')
    stage = out.with_name(out.name+'.partial'); backup = out.with_name(out.name+'.backup')
    if stage.exists() or backup.exists(): raise FileExistsError(f'Inspect previous partial/backup before continuing: {stage}, {backup}')
    stage.mkdir(parents=True)
    status = {'status':'running', 'started_utc':_now(), **info}
    _json(stage/'run_status.json', status)
    _json(stage/'resolved_config.json', cfg)
    pre = bc_store = None
    logger = logging.getLogger(f'spatialmirif.workflows.MIRIFDatasetPreparation.MIRPatchSpectralPreprocessing.{id(stage)}')
    logger.setLevel(logging.INFO); logger.propagate = False
    handler = logging.FileHandler(stage/'run.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(handler)
    logger.info('START | %s | shape=%s | %s', cfg['sample_name'], X.shape, preprocessing_name(cfg))
    try:
        shape = X.shape; dtype = p['dtype']; paths = cfg['paths']
        pre = np.lib.format.open_memmap(stage/preprocessed_file, mode='w+', dtype=dtype, shape=shape)
        if opts['export_baseline_corrected']:
            bc_store = np.lib.format.open_memmap(stage/'spectral_patches_baseline_corrected.npy', mode='w+', dtype=dtype, shape=shape)
        example_bc = {e['i']: np.empty(shape[1:], dtype=dtype) for e in examples}
        example_d2 = {}  # Only the selected example derivative patches are retained.
        raw_means = np.empty((len(X), len(axis)), np.float64)
        pre_means = np.empty_like(raw_means); d2_means = np.empty_like(raw_means)
        batch = p['batch_size']; qc = []
        logger.info('EXECUTION | requested workers=%d | effective workers=%d | batch_size=%d',
                    opts['num_workers'], min(opts['num_workers'], len(X)), batch)
        with _pp_parallel_results(cfg, axis, len(X), set(example_bc)) as parallel_results:
            for i in _progress(range(len(X)), opts['show_progress']):
                flat = np.asarray(X[i]).reshape(-1, len(axis))
                a = pre[i].reshape(flat.shape)
                # One derivative patch in RAM, not an N × H × W × C disk array.
                b = np.empty(flat.shape, dtype=dtype)
                try:
                    if parallel_results is None:
                        for start in range(0,len(flat),batch):
                            sl = slice(start,start+batch)
                            corrected, a[sl], b[sl] = process_batch(flat[sl],axis,cfg,return_corrected=True)
                            if bc_store is not None:
                                bc_store[i].reshape(flat.shape)[sl] = corrected
                            if i in example_bc:
                                example_bc[i].reshape(flat.shape)[sl] = corrected
                    else:
                        j, pa, pb, pc = next(parallel_results)
                        if j != i:
                            raise RuntimeError(f'Parallel patch order mismatch: {j} != {i}')
                        a[:] = pa
                        b[:] = pb
                        if bc_store is not None:
                            bc_store[i].reshape(flat.shape)[:] = pc
                        if i in example_bc:
                            example_bc[i].reshape(flat.shape)[:] = pc
                        del pa, pb, pc
                except Exception as exc: raise ValueError(f'Preprocessing failed for {idx.iloc[i].patch_id}: {exc}') from exc
                raw_means[i] = flat.mean(0,dtype=np.float64); pre_means[i] = a.mean(0,dtype=np.float64); d2_means[i] = b.mean(0,dtype=np.float64)
                qc.append(dict(patch_id=idx.iloc[i].patch_id, label=int(labels[i]), pixels=len(flat), status='PASS'))
                if i in example_bc:
                    example_d2[i] = b.reshape(shape[1:])
                del a,b
                if (i+1)%100==0 or i+1==len(X):
                    pre.flush()
                    if bc_store is not None: bc_store.flush()
                    logger.info('PROCESSED | %d/%d patches', i+1, len(X))
                    status['completed_patches'] = i+1; _json(stage/'run_status.json',status)
                    if opts['show_progress']: print(f'Processed {i+1}/{len(X)} patches', flush=True)
        pre.flush()
        if bc_store is not None:
            bc_store.flush(); del bc_store; bc_store=None
        for key, filename in DATASET_FILES.items():
            if key != 'spectral_patches_npy' or opts['copy_raw_cube']:
                shutil.copy2(paths[key], stage/filename)
        # Raw and second derivative patch means are used by diagnostics in RAM.
        np.save(stage/preprocessed_mean_file, pre_means)
        pd.DataFrame(qc).to_csv(stage/'preprocessing_QC.csv',index=False)
        for e in examples:
            i = e['i']; e.update(raw=np.asarray(X[i]),bc=example_bc[i],pre=np.asarray(pre[i]),d2=example_d2[i])
        logger.info('DIAGNOSTICS | selected examples=%d', len(examples))
        from time import perf_counter
        diagnostic_start = perf_counter()
        logger.info('DIAGNOSTICS | requested figure workers=%d', opts['figure_workers'])
        result = diagnostics(cfg,stage,axis,examples,annotations['reference'],labels,{'raw':raw_means,'pre':pre_means,'d2':d2_means},logger=logger)
        diagnostic_elapsed = perf_counter() - diagnostic_start
        logger.info('DIAGNOSTICS_COMPLETE | seconds=%.6f', diagnostic_elapsed)
        if opts['show_progress']:
            print(f'Diagnostics complete: {diagnostic_elapsed:.3f}s', flush=True)
        for e in examples:
            for k in ('raw','bc','pre','d2'): e.pop(k,None)
        del pre; pre=None
        # File names relative to output; source raw path remains explicit when not copied.
        info.update(dtype=dtype, raw_source=paths['spectral_patches_npy'], raw_copied=opts['copy_raw_cube'],
                    preprocessed_mean_file=preprocessed_mean_file, derivative_file=None,
                    second_derivative_exported=False, ratio_arrays_exported=False,
                    baseline_corrected_file='spectral_patches_baseline_corrected.npy' if opts['export_baseline_corrected'] else None,
                    operation_order=['baseline','smoothing'],
                    diagnostic_operation_order=['conventional second derivative of stored preprocessed values'],
                    intermediate_dtype=dtype,
                    spatial_averaging=False, normalization='none', spectral_axis_units='cm^-1',
                    source_files=[str(x) for x in files],
                    config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest())
        _json(stage/'dataset_metadata.json',info)
        _json(stage/'preprocessing_parameters.json',p)
        report = {**info, **result, 'status':'success','finished_utc':_now()}
        _json(stage/'execution_report.json',report)
        status.update(status='success',finished_utc=_now(),completed_patches=len(X)); _json(stage/'run_status.json',status)
        logger.info('COMPLETE | %d figures | publishing dataset', len(result['figures']))
        handler.flush(); handler.close(); logger.removeHandler(handler)
        if out.exists(): os.replace(out,backup)
        try: os.replace(stage,out)
        except BaseException:
            if backup.exists(): os.replace(backup,out)
            raise
        if backup.exists():
            try: shutil.rmtree(backup)
            except OSError as exc: warnings.warn(f'New dataset published; old backup retained: {exc}')
        return report
    except BaseException as exc:
        if handler in logger.handlers: logger.exception('FAILED')
        status.update(status='failed',finished_utc=_now(),error=str(exc),traceback=traceback.format_exc())
        if stage.exists(): _json(stage/'run_status.json',status)
        raise
    finally:
        if handler in logger.handlers:
            logger.removeHandler(handler); handler.close()


class MIRPatchSpectralPreprocessing:
    """JSON-configured Workflow 5, matching existing workflow entry points."""
    @classmethod
    def RunFromConfig(cls, config_json): return run(config_json)
    @classmethod
    def CheckInputs(cls, config_json): return run(config_json,check_only=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-json','--config',required=True)
    parser.add_argument('--check-inputs',action='store_true')
    args=parser.parse_args(argv)
    print(json.dumps(run(args.config_json,check_only=args.check_inputs),indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
