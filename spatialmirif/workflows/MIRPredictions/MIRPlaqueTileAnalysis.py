"""W3: MIR-only post-prediction plaque and tile spectral analysis.

Uses saved W1/W2 files; no model, IF, training or raw hyperspectral input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from ..config_io import load_config

DEFAULT_ANALYSIS = {'method': 'hann',
 'threshold': 0.8,
 'tile_size': 160,
 'min_tissue_fraction': 0.05,
 'tile_selection': 'random',
 'tiles_to_run': [9, 18],
 'random_per_region': 1,
 'random_require_plaques': True,
 'random_seed': 42,
 'objects_per_page': 8,
 'save_pdf': True,
 'save_png': False,
 'save_auxiliary_files': False,
 'save_tile_spectra': True,
 'dpi': 300,
 'background_score_max': 0.15,
 'background_radius': 3,
 'background_count': 10,
 'background_min_distance': 5,
 'background_center_separation': 11,
 'deriv_window': 11,
 'deriv_polyorder': 3,
 'neg2_bands_cm1': [1626.0, 1630.0, 1634.0],
 'neg2_amide_i': [1600.0, 1700.0],
 'neg2_block_rows': 32,
 'neg2_display_percentile': 99.0,
 'neg2_vlim': None,
 'neg2_min_amide_area': 1e-12,
 'min_plaque_radius_um': 5.0,
 'show_figures': False}
PATH_KEYS = ['context_valid_npy', 'eligible_mask_npy', 'native_reference_nrrd', 'output_root', 'prediction_manifest_json', 'prediction_status_json', 'preprocessed_cache_npy', 'probability_nrrd', 'ratio_display_nrrd', 'reconstruction_settings_json', 'reconstruction_status_json', 'tissue_mask_nrrd', 'tissue_metadata_json', 'wavenumbers_npy']

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def tag(x):
    return np.format_float_positional(float(x), precision=12, trim="-").replace(".", "p")

def validate_analysis(a):
    if a["method"] not in ("mean", "hann", "max"):
        raise ValueError("method must be mean, hann or max")
    if a["tile_selection"] not in ("random", "all", "ids"):
        raise ValueError("tile_selection must be random, all or ids")
    ints = ("tile_size", "random_per_region", "objects_per_page", "dpi",
            "background_radius", "background_count", "background_min_distance",
            "background_center_separation", "deriv_window", "deriv_polyorder",
            "neg2_block_rows", "random_seed")
    for k in ints:
        if type(a[k]) is not int or a[k] < (0 if k in ("background_count", "background_min_distance", "random_seed") else 1):
            raise ValueError(f"Invalid integer setting: {k}")
    for k in ("random_require_plaques", "save_pdf", "save_png", "save_auxiliary_files", "save_tile_spectra", "show_figures"):
        if type(a[k]) is not bool:
            raise ValueError(f"Expected boolean: {k}")
    if not (a["save_pdf"] or a["save_png"]):
        raise ValueError("Select at least one figure output format")
    numbers = ("threshold", "min_plaque_radius_um", "min_tissue_fraction",
               "background_score_max", "neg2_display_percentile", "neg2_min_amide_area")
    for k in numbers:
        if type(a[k]) not in (int, float) or not np.isfinite(a[k]):
            raise ValueError(f"Invalid numeric setting: {k}")
    if not (0 <= a["background_score_max"] < a["threshold"] < 1 and
            a["min_plaque_radius_um"] >= 0 and 0 <= a["min_tissue_fraction"] <= 1 and
            0 < a["neg2_display_percentile"] <= 100 and a["neg2_min_amide_area"] > 0):
        raise ValueError("Invalid threshold, radius, tissue fraction or derivative limits")
    if not (1 <= a["objects_per_page"] <= 10 and a["deriv_window"] % 2 == 1 and
            a["deriv_window"] > a["deriv_polyorder"] >= 2):
        raise ValueError("Invalid SG derivative or pagination settings")
    if a["neg2_vlim"] is not None and (type(a["neg2_vlim"]) not in (int, float) or
            not np.isfinite(a["neg2_vlim"]) or a["neg2_vlim"] <= 0):
        raise ValueError("neg2_vlim must be positive or null")
    for key, n in (("neg2_bands_cm1", 3), ("neg2_amide_i", 2)):
        v = a[key]
        if not isinstance(v, (tuple, list)) or len(v) != n or not all(type(x) in (float, int) and np.isfinite(x) for x in v) or not all(x < y for x, y in zip(v, v[1:])):
            raise ValueError(f"Invalid ascending wavenumbers: {key}")
    ids = a["tiles_to_run"]
    if not isinstance(ids, list) or not all(type(i) is int and i > 0 for i in ids) or len(ids) != len(set(ids)) or (a["tile_selection"] == "ids" and not ids):
        raise ValueError("tiles_to_run must contain unique positive tile IDs")

def read_config(path):
    """Parse JSON/JSONC, resolve explicit paths relative to the config."""
    file = Path(path).expanduser().resolve()
    cfg = load_config(file)
    if cfg.get("$schema_version") != 1 or set(cfg) - {"$schema_version", "sample_name", "paths", "analysis"}:
        raise ValueError("Invalid W3 schema")
    sample = cfg.get("sample_name")
    if not isinstance(sample, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sample):
        raise ValueError("Invalid sample_name")
    p = cfg.get("paths")
    if not isinstance(p, dict) or set(p) != set(PATH_KEYS):
        raise ValueError(f"Expected explicit W3 paths: {PATH_KEYS}")
    if not all(isinstance(v, str) and v for v in p.values()):
        raise ValueError("Each path must be a nonempty string")
    p = {k: (file.parent / Path(v).expanduser()).resolve() for k, v in p.items()}
    for k, v in p.items():
        if k != "output_root" and not v.is_file():
            raise FileNotFoundError(f"{k}: {v}")
    a = cfg.get("analysis", {})
    if not isinstance(a, dict) or set(a) - set(DEFAULT_ANALYSIS):
        raise ValueError("Unknown W3 analysis settings")
    a = {**DEFAULT_ANALYSIS, **a}
    validate_analysis(a)
    return {"sample_name": sample, "paths": p, "analysis": a}

def load_inputs(cfg):
    """Load verified native-grid maps and memory-map the spectral cache."""
    import SimpleITK as sitk
    SAMPLE=cfg["sample_name"]
    W1_MASK=cfg["paths"]["tissue_mask_nrrd"]
    W1_JSON=cfg["paths"]["tissue_metadata_json"]
    PROB_FILE=cfg["paths"]["probability_nrrd"]
    RATIO_FILE=cfg["paths"]["ratio_display_nrrd"]
    RECON_SETTINGS_FILE=cfg["paths"]["reconstruction_settings_json"]
    RECON_STATUS_FILE=cfg["paths"]["reconstruction_status_json"]
    MANIFEST_FILE=cfg["paths"]["prediction_manifest_json"]
    STATUS_FILE=cfg["paths"]["prediction_status_json"]
    REFERENCE_FILE=cfg["paths"]["native_reference_nrrd"]
    ELIGIBLE_FILE=cfg["paths"]["eligible_mask_npy"]
    CONTEXT_VALID_FILE=cfg["paths"]["context_valid_npy"]
    WAVENUMBERS_FILE=cfg["paths"]["wavenumbers_npy"]
    CACHE_FILE=cfg["paths"]["preprocessed_cache_npy"]
    METHOD=cfg["analysis"]["method"]
    THRESHOLD=cfg["analysis"]["threshold"]
    TILE_SIZE=cfg["analysis"]["tile_size"]
    MIN_TISSUE_FRACTION=cfg["analysis"]["min_tissue_fraction"]
    TILE_SELECTION=cfg["analysis"]["tile_selection"]
    TILES_TO_RUN=cfg["analysis"]["tiles_to_run"]
    RANDOM_PER_REGION=cfg["analysis"]["random_per_region"]
    RANDOM_REQUIRE_PLAQUES=cfg["analysis"]["random_require_plaques"]
    RANDOM_SEED=cfg["analysis"]["random_seed"]
    OBJECTS_PER_PAGE=cfg["analysis"]["objects_per_page"]
    SAVE_PDF=cfg["analysis"]["save_pdf"]
    SAVE_PNG=cfg["analysis"]["save_png"]
    SAVE_AUXILIARY_FILES=cfg["analysis"]["save_auxiliary_files"]
    SAVE_TILE_SPECTRA=cfg["analysis"]["save_tile_spectra"]
    DPI=cfg["analysis"]["dpi"]
    BACKGROUND_SCORE_MAX=cfg["analysis"]["background_score_max"]
    BACKGROUND_RADIUS=cfg["analysis"]["background_radius"]
    BACKGROUND_COUNT=cfg["analysis"]["background_count"]
    BACKGROUND_MIN_DISTANCE=cfg["analysis"]["background_min_distance"]
    BACKGROUND_CENTER_SEPARATION=cfg["analysis"]["background_center_separation"]
    DERIV_WINDOW=cfg["analysis"]["deriv_window"]
    DERIV_POLYORDER=cfg["analysis"]["deriv_polyorder"]
    NEG2_BANDS_CM1=cfg["analysis"]["neg2_bands_cm1"]
    NEG2_AMIDE_I=cfg["analysis"]["neg2_amide_i"]
    NEG2_BLOCK_ROWS=cfg["analysis"]["neg2_block_rows"]
    NEG2_DISPLAY_PERCENTILE=cfg["analysis"]["neg2_display_percentile"]
    NEG2_VLIM=cfg["analysis"]["neg2_vlim"]
    NEG2_MIN_AMIDE_AREA=cfg["analysis"]["neg2_min_amide_area"]
    INITIAL_RADIUS_UM=cfg["analysis"]["min_plaque_radius_um"]
    SHOW=cfg["analysis"]["show_figures"]
    WHOLE_SHOW=SHOW
    # Explicit inputs only. No raw MIR Zarr, IF, trained model or patch score archive.
    required=[W1_MASK,W1_JSON,PROB_FILE,RATIO_FILE,RECON_SETTINGS_FILE,RECON_STATUS_FILE,
              MANIFEST_FILE,STATUS_FILE,REFERENCE_FILE,ELIGIBLE_FILE,CONTEXT_VALID_FILE,
              WAVENUMBERS_FILE,CACHE_FILE]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Set the individual W1/W2 files:\n'+'\n'.join(missing))
    m=read_json(MANIFEST_FILE)
    r=read_json(RECON_SETTINGS_FILE)
    st=read_json(STATUS_FILE)
    manifest_hash=digest(MANIFEST_FILE)
    if not (st['status']=='success' and st['manifest_sha256']==manifest_hash): raise ValueError("Input or analysis invariant failed: st['status']=='success' and st['manifest_sha256']==manifest_hash")
    if not (read_json(RECON_STATUS_FILE)['status']=='success'): raise ValueError("Input or analysis invariant failed: read_json(RECON_STATUS_FILE)['status']=='success'")
    if not (m['sample']==SAMPLE and r['source_manifest_sha256']==manifest_hash and METHOD in r['methods']): raise ValueError("Input or analysis invariant failed: m['sample']==SAMPLE and r['source_manifest_sha256']==manifest_hash and METHOD in r['methods']")
    if not (PROB_FILE.name==f'{METHOD}_probability.nrrd'): raise ValueError('Choose the matching probability image for METHOD')
    # Read contrast from the saved W2 reconstruction exactly.
    RATIO_LIMITS=tuple(r['ratio_limits'])
    RATIO_GAMMA=float(r['ratio_gamma'])
    if len(RATIO_LIMITS)!=2 or not np.isfinite(RATIO_LIMITS).all() or RATIO_LIMITS[0]>=RATIO_LIMITS[1] or not np.isfinite(RATIO_GAMMA) or RATIO_GAMMA<=0: raise ValueError('Invalid W2 contrast settings')
    w1=read_json(W1_JSON)
    if not (w1['status']=='success' and w1['sample']==SAMPLE): raise ValueError("Input or analysis invariant failed: w1['status']=='success' and w1['sample']==SAMPLE")
    if not (digest(W1_MASK)==w1['mask_sha256']==m['tissue_mask_sha256']): raise ValueError("Input or analysis invariant failed: digest(W1_MASK)==w1['mask_sha256']==m['tissue_mask_sha256']")
    if 'tissue_metadata_sha256' in m and digest(W1_JSON)!=m['tissue_metadata_sha256']: raise ValueError('W1 metadata checksum mismatch')
    for name,p in [('eligible_tissue_mask_on_MIR.npy',ELIGIBLE_FILE),('context_valid.npy',CONTEXT_VALID_FILE),('native_reference.nrrd',REFERENCE_FILE),('wavenumbers_cm1.npy',WAVENUMBERS_FILE),('_preprocessed_context_cache.npy',CACHE_FILE)]:
        if name in m['archive_sha256'] and digest(p)!=m['archive_sha256'][name]: raise ValueError(f'Checksum mismatch: {name}')
    ref=sitk.ReadImage(str(REFERENCE_FILE))
    H,W=map(int,m['shape'])
    native_shape=tuple(m['native_shape'])
    def read_grid(p):
        im=sitk.ReadImage(str(p))
        if not (im.GetSize()==ref.GetSize() and im.GetDimension()==ref.GetDimension() and im.GetNumberOfComponentsPerPixel()==1): raise ValueError(p)
        for attr in ('GetSpacing','GetOrigin','GetDirection'):
            np.testing.assert_allclose(getattr(im,attr)(),getattr(ref,attr)(),rtol=0,atol=1e-6,err_msg=str(p))
        return sitk.GetArrayFromImage(im).reshape(H,W)
    w1_mask=read_grid(W1_MASK)
    if not (np.isin(w1_mask,[0,1,255]).all()): raise ValueError('Input or analysis invariant failed: np.isin(w1_mask,[0,1,255]).all()')
    w1_mask=w1_mask>0
    covered=np.load(ELIGIBLE_FILE,allow_pickle=False)
    context_valid=np.load(CONTEXT_VALID_FILE,allow_pickle=False)
    if not np.isin(covered,[0,1,255]).all() or not np.isin(context_valid,[0,1,255]).all(): raise ValueError('W2 masks must be binary')
    covered=covered.astype(bool);context_valid=context_valid.astype(bool)
    if not (covered.shape==context_valid.shape==w1_mask.shape==(H,W)): raise ValueError('Input or analysis invariant failed: covered.shape==context_valid.shape==w1_mask.shape==(H,W)')
    if not (not np.any(covered&~w1_mask) and not np.any(covered&~context_valid)): raise ValueError('Input or analysis invariant failed: not np.any(covered&~w1_mask) and not np.any(covered&~context_valid)')
    if not (int(w1_mask.sum())==w1['counts']['final'] and int(covered.sum())==m['final_eligible_pixels']): raise ValueError("Input or analysis invariant failed: int(w1_mask.sum())==w1['counts']['final'] and int(covered.sum())==m['final_eligible_pixels']")
    if not (covered.any()): raise ValueError('Input or analysis invariant failed: covered.any()')
    sx,sy=np.asarray(ref.GetSpacing()[:2],float)*1000
    if not (w1['geometry']['unit']=='mm'): raise ValueError("Input or analysis invariant failed: w1['geometry']['unit']=='mm'")
    pixel_area=float(sx*sy)
    prob=read_grid(PROB_FILE).astype(np.float32)
    if not (np.isfinite(prob[covered]).all() and ((prob[covered]>=0)&(prob[covered]<=1)).all()): raise ValueError('Input or analysis invariant failed: np.isfinite(prob[covered]).all() and ((prob[covered]>=0)&(prob[covered]<=1)).all()')
    if not (not np.isfinite(prob[~covered]).any()): raise ValueError('Input or analysis invariant failed: not np.isfinite(prob[~covered]).any()')
    ratio=read_grid(RATIO_FILE).astype(np.float32)
    if not (ratio.shape==(H,W) and np.isfinite(ratio[covered]).any()): raise ValueError('Input or analysis invariant failed: ratio.shape==(H,W) and np.isfinite(ratio[covered]).any()')
    # Keep W2 full-section display; prediction analysis still restricted to covered pixels.
    wn=np.load(WAVENUMBERS_FILE,allow_pickle=False).astype(float).reshape(-1)
    cache_path=CACHE_FILE
    if not cache_path.is_file():raise FileNotFoundError('W3 spectral reports require the W2 AsLS+SG cache. Use KEEP_PREPROCESSED_CACHE=True in W2.')
    prep_cube=np.load(cache_path,mmap_mode='r',allow_pickle=False)
    if not (prep_cube.shape==(H,W,len(wn)) and len(wn)==int(m['channels'])): raise ValueError("Input or analysis invariant failed: prep_cube.shape==(H,W,len(wn)) and len(wn)==int(m['channels'])")
    if not (np.isfinite(pixel_area) and pixel_area>0): raise ValueError('Invalid pixel spacing')
    if prep_cube.dtype != np.float32: raise ValueError('Expected float32 AsLS+SG cache')
    if not (np.isfinite(wn).all() and (np.all(np.diff(wn)>0) or np.all(np.diff(wn)<0))): raise ValueError('Input or analysis invariant failed: np.isfinite(wn).all() and (np.all(np.diff(wn)>0) or np.all(np.diff(wn)<0))')
    return dict(required=required, m=m, r=r, manifest_hash=manifest_hash, RATIO_LIMITS=RATIO_LIMITS, RATIO_GAMMA=RATIO_GAMMA, w1=w1, ref=ref, H=H, W=W, native_shape=native_shape, w1_mask=w1_mask, covered=covered, context_valid=context_valid, pixel_area=pixel_area, prob=prob, ratio=ratio, wn=wn, cache_path=cache_path, prep_cube=prep_cube)

def _sg_target_plan(n_channels, indices, window, polyorder, delta):
    """Prepare exact mode='interp' SG coefficients at just the requested bands."""
    from scipy.signal import savgol_coeffs
    if window > n_channels:
        raise ValueError("Derivative window exceeds spectral channels")
    half = window // 2
    plan = []
    for idx in indices:
        start = min(max(int(idx) - half, 0), n_channels - window)
        coef = savgol_coeffs(window, polyorder, deriv=2, delta=delta,
                            pos=int(idx) - start, use="dot")
        plan.append((start, coef, int(idx), polyorder, delta))
    return plan

def _sg_target_mean(spectra, plan):
    """Return mean of requested SG derivative channels with float32 rounding."""
    values = np.empty((len(spectra), len(plan)), dtype=np.float32)
    edge_derivative = None
    for j, (start, coef, idx, polyorder, delta) in enumerate(plan):
        half=len(coef)//2
        if idx < half or idx >= spectra.shape[1]-half:
            # scipy mode=interp uses a polynomial fit at edges, which can
            # differ slightly in float32 from the direct coefficient dot.
            if edge_derivative is None:
                from scipy.signal import savgol_filter
                edge_derivative=savgol_filter(spectra,len(coef),polyorder,deriv=2,delta=delta,axis=1)
            values[:,j]=edge_derivative[:,idx]
            continue
        # Only the required small spectral windows, not the full derivative cube.
        # einsum avoids repeated BLAS threading on narrow windows.
        values[:, j] = np.einsum("ij,j->i", spectra[:, start:start+len(coef)], coef,
                                dtype=np.float64, optimize=False)
    return values.mean(axis=1, dtype=np.float64)


def run_analysis(cfg, data, OUT, RUN_TAG):
    """Generate global masks, whole-section maps and selected tile reports."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    from scipy.signal import savgol_filter
    from matplotlib.colors import PowerNorm, Normalize
    SAMPLE=cfg["sample_name"]
    W1_MASK=cfg["paths"]["tissue_mask_nrrd"]
    W1_JSON=cfg["paths"]["tissue_metadata_json"]
    PROB_FILE=cfg["paths"]["probability_nrrd"]
    RATIO_FILE=cfg["paths"]["ratio_display_nrrd"]
    RECON_SETTINGS_FILE=cfg["paths"]["reconstruction_settings_json"]
    RECON_STATUS_FILE=cfg["paths"]["reconstruction_status_json"]
    MANIFEST_FILE=cfg["paths"]["prediction_manifest_json"]
    STATUS_FILE=cfg["paths"]["prediction_status_json"]
    REFERENCE_FILE=cfg["paths"]["native_reference_nrrd"]
    ELIGIBLE_FILE=cfg["paths"]["eligible_mask_npy"]
    CONTEXT_VALID_FILE=cfg["paths"]["context_valid_npy"]
    WAVENUMBERS_FILE=cfg["paths"]["wavenumbers_npy"]
    CACHE_FILE=cfg["paths"]["preprocessed_cache_npy"]
    METHOD=cfg["analysis"]["method"]
    THRESHOLD=cfg["analysis"]["threshold"]
    TILE_SIZE=cfg["analysis"]["tile_size"]
    MIN_TISSUE_FRACTION=cfg["analysis"]["min_tissue_fraction"]
    TILE_SELECTION=cfg["analysis"]["tile_selection"]
    TILES_TO_RUN=cfg["analysis"]["tiles_to_run"]
    RANDOM_PER_REGION=cfg["analysis"]["random_per_region"]
    RANDOM_REQUIRE_PLAQUES=cfg["analysis"]["random_require_plaques"]
    RANDOM_SEED=cfg["analysis"]["random_seed"]
    OBJECTS_PER_PAGE=cfg["analysis"]["objects_per_page"]
    SAVE_PDF=cfg["analysis"]["save_pdf"]
    SAVE_PNG=cfg["analysis"]["save_png"]
    SAVE_AUXILIARY_FILES=cfg["analysis"]["save_auxiliary_files"]
    SAVE_TILE_SPECTRA=cfg["analysis"]["save_tile_spectra"]
    DPI=cfg["analysis"]["dpi"]
    BACKGROUND_SCORE_MAX=cfg["analysis"]["background_score_max"]
    BACKGROUND_RADIUS=cfg["analysis"]["background_radius"]
    BACKGROUND_COUNT=cfg["analysis"]["background_count"]
    BACKGROUND_MIN_DISTANCE=cfg["analysis"]["background_min_distance"]
    BACKGROUND_CENTER_SEPARATION=cfg["analysis"]["background_center_separation"]
    DERIV_WINDOW=cfg["analysis"]["deriv_window"]
    DERIV_POLYORDER=cfg["analysis"]["deriv_polyorder"]
    NEG2_BANDS_CM1=cfg["analysis"]["neg2_bands_cm1"]
    NEG2_AMIDE_I=cfg["analysis"]["neg2_amide_i"]
    NEG2_BLOCK_ROWS=cfg["analysis"]["neg2_block_rows"]
    NEG2_DISPLAY_PERCENTILE=cfg["analysis"]["neg2_display_percentile"]
    NEG2_VLIM=cfg["analysis"]["neg2_vlim"]
    NEG2_MIN_AMIDE_AREA=cfg["analysis"]["neg2_min_amide_area"]
    INITIAL_RADIUS_UM=cfg["analysis"]["min_plaque_radius_um"]
    SHOW=cfg["analysis"]["show_figures"]
    WHOLE_SHOW=SHOW
    required=data["required"]
    m=data["m"]
    r=data["r"]
    manifest_hash=data["manifest_hash"]
    RATIO_LIMITS=data["RATIO_LIMITS"]
    RATIO_GAMMA=data["RATIO_GAMMA"]
    w1=data["w1"]
    ref=data["ref"]
    H=data["H"]
    W=data["W"]
    native_shape=data["native_shape"]
    w1_mask=data["w1_mask"]
    covered=data["covered"]
    context_valid=data["context_valid"]
    pixel_area=data["pixel_area"]
    prob=data["prob"]
    ratio=data["ratio"]
    wn=data["wn"]
    cache_path=data["cache_path"]
    prep_cube=data["prep_cube"]
    # Threshold anew from W2 probabilities. Whole-section 8-connected components
    # determine object IDs and radii BEFORE tiling. This is the W2 connectivity.
    raw_pred=covered&(prob>=THRESHOLD)
    component_ids,n_objects=ndi.label(raw_pred,structure=np.ones((3,3),bool))
    full_counts=np.bincount(component_ids.ravel(),minlength=n_objects+1)
    full_radii=np.sqrt(full_counts*pixel_area/np.pi)
    keep=full_radii>=INITIAL_RADIUS_UM;keep[0]=False
    pred_mir=keep[component_ids]
    small_mir=raw_pred&~pred_mir
    if not (np.array_equal(raw_pred,pred_mir|small_mir) and not np.any(pred_mir&small_mir)): raise ValueError('Input or analysis invariant failed: np.array_equal(raw_pred,pred_mir|small_mir) and not np.any(pred_mir&small_mir)')
    TILE_DIR=OUT/'tiles';TILE_DIR.mkdir()
    def native_nrrd(a,stem,dtype):
        im=sitk.GetImageFromArray(np.asarray(a,dtype=dtype).reshape(native_shape));im.CopyInformation(ref)
        path=OUT/f'{RUN_TAG}_{stem}.nrrd';sitk.WriteImage(im,str(path),True);return path
    if SAVE_AUXILIARY_FILES:
        native_nrrd(raw_pred,'threshold_mask',np.uint8)
    native_nrrd(pred_mir,'retained_plaque_mask',np.uint8)
    native_nrrd(small_mir,'small_plaque_mask',np.uint8)
    if SAVE_AUXILIARY_FILES:
        native_nrrd(ratio,'MIR_ratio_raw_offset',np.float32)
    def area_mm2(mask):return float(np.count_nonzero(mask)*pixel_area/1e6)
    global_objects=[]
    for i in range(1,n_objects+1):
        global_objects.append(dict(object_id=i,kind='retained' if keep[i] else 'small',pixels=int(full_counts[i]),radius_um=float(full_radii[i]),area_mm2=float(full_counts[i]*pixel_area/1e6)))
    pd.DataFrame(global_objects,columns=['object_id','kind','pixels','radius_um','area_mm2']).to_csv(OUT/'whole_section_objects.csv',index=False)
    print('W2 probability:',PROB_FILE,'| ratio:',RATIO_FILE)
    print('W1 eligible:',int(w1_mask.sum()),'| W2 valid:',int(covered.sum()))
    print('Retained plaques:',int(keep.sum()),'| area mm²:',area_mm2(pred_mir))
    print('Small predicted plaques:',int(n_objects-keep.sum()),'| area mm²:',area_mm2(small_mir))
    print('Output:',OUT)


    def compute_neg2_map(prep_cube,wn,covered,block_rows=32):
        order=np.argsort(wn)
        wave=np.asarray(wn,dtype=float)[order]
        step=float(np.median(np.diff(wave)))
        if not (step>0 and DERIV_WINDOW<=len(wave)): raise ValueError('Input or analysis invariant failed: step>0 and DERIV_WINDOW<=len(wave)')
        np.testing.assert_allclose(np.diff(wave),step,rtol=1e-3,atol=1e-4)
        indices=np.array([np.argmin(np.abs(wave-u)) for u in NEG2_BANDS_CM1])
        if not (len(np.unique(indices))==3): raise ValueError('Three distinct measured derivative channels are required.')
        plan=_sg_target_plan(len(wave),indices,DERIV_WINDOW,DERIV_POLYORDER,step)
        lo,hi=NEG2_AMIDE_I
        if not (wave[0]<=lo<hi<=wave[-1]): raise ValueError('Input or analysis invariant failed: wave[0]<=lo<hi<=wave[-1]')
        inner=np.flatnonzero((wave>lo)&(wave<hi))
        x=np.r_[lo,wave[inner],hi]
        def endpoint(spectra,target):
            j=int(np.searchsorted(wave,target))
            if j<len(wave) and wave[j]==target: return spectra[:,j]
            if not (0<j<len(wave)): raise ValueError('Input or analysis invariant failed: 0<j<len(wave)')
            f=(target-wave[j-1])/(wave[j]-wave[j-1])
            return (1-f)*spectra[:,j-1]+f*spectra[:,j]
        integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
        out=np.full(covered.shape,np.nan,np.float32)
        if not (prep_cube.shape==(*covered.shape,len(wave))): raise ValueError('Input or analysis invariant failed: prep_cube.shape==(*covered.shape,len(wave))')
        invalid=0
        for y0 in range(0,covered.shape[0],block_rows):
            y1=min(covered.shape[0],y0+block_rows)
            mask=covered[y0:y1]
            if not mask.any():continue
            yy,xx=np.nonzero(mask)
            spectra=np.asarray(prep_cube[y0+yy,xx],dtype=np.float32)
            if wn[0]>wn[-1]: spectra=spectra[:,::-1]
            finite=np.isfinite(spectra).all(axis=1)&np.any(spectra!=0,axis=1)
            out_values=np.full(len(spectra),np.nan,np.float32)
            if finite.any():
                spec=spectra[finite]
                numerator=-_sg_target_mean(spec,plan)
                band=np.column_stack([endpoint(spec,lo),spec[:,inner],endpoint(spec,hi)])
                den=integrate(band,x=x,axis=1)
                val=np.full(len(spec),np.nan,np.float64)
                valid=np.isfinite(numerator)&np.isfinite(den)&(den>NEG2_MIN_AMIDE_AREA)
                np.divide(numerator,den,out=val,where=valid)
                out_values[finite]=val
            out_values[~np.isfinite(out_values)]=np.nan
            out[y0:y1][mask]=out_values
            invalid+=int(np.count_nonzero(~np.isfinite(out_values)))
        return out,wave[indices],invalid


    Dnorm,neg2_actual_bands,neg2_invalid=compute_neg2_map(prep_cube,wn,covered,NEG2_BLOCK_ROWS)
    finite=Dnorm[np.isfinite(Dnorm)]
    if not len(finite):raise ValueError('No valid normalized negative-second-derivative values.')
    neg2_vlim=float(NEG2_VLIM) if NEG2_VLIM is not None else max(float(np.percentile(np.abs(finite),NEG2_DISPLAY_PERCENTILE)),1e-12)
    gray=plt.get_cmap('gray').copy();gray.set_bad('#b5b5b5')
    ratio_norm=PowerNorm(RATIO_GAMMA,vmin=RATIO_LIMITS[0],vmax=RATIO_LIMITS[1],clip=True)
    ratio_rgb_native=gray(ratio_norm(np.ma.masked_invalid(ratio)),bytes=True)[...,:3].copy()
    neg2_cmap=plt.get_cmap('RdBu_r').copy();neg2_cmap.set_bad('#b5b5b5')
    neg2_norm=Normalize(vmin=-neg2_vlim,vmax=neg2_vlim,clip=True)
    neg2_mappable=plt.cm.ScalarMappable(norm=neg2_norm,cmap=neg2_cmap)
    neg2_rgb_native=neg2_cmap(neg2_norm(np.ma.masked_invalid(Dnorm)),bytes=True)[...,:3].copy()
    deriv_tag='D1630' if tuple(NEG2_BANDS_CM1)==(1626.,1630.,1634.) else 'D'+('_'.join(tag(v) for v in neg2_actual_bands))
    native_nrrd(Dnorm,f'Neg2_{deriv_tag}_normalized',np.float32)
    if SAVE_AUXILIARY_FILES:
        plt.imsave(OUT/f'{RUN_TAG}_Whole_MIR_ratio_display_native.png',ratio_rgb_native)
        plt.imsave(OUT/f'{RUN_TAG}_Whole_Neg2_{deriv_tag}_display_native.png',neg2_rgb_native)
    def contours(ax,mask,color,lw=.6):
        if mask.any():
            h,w=mask.shape
            ax.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(mask.astype(float),1),
                       levels=[.5],colors=[color],linewidths=lw)
    def spatial_panel(ax,image,title):
        ax.imshow(image,interpolation='nearest',origin='upper')
        ax.set_title(title,fontsize=11);ax.set_xlim(-.5,image.shape[1]-.5);ax.set_ylim(image.shape[0]-.5,-.5);ax.axis('off')
    def export(fig,folder,stem,show=SHOW):
        try:
            if SAVE_PNG:fig.savefig(folder/f'{RUN_TAG}_{stem}.png',dpi=DPI,bbox_inches='tight',facecolor='white')
            if SAVE_PDF:fig.savefig(folder/f'{RUN_TAG}_{stem}.pdf',bbox_inches='tight',facecolor='white')
            if show:plt.show()
        finally:plt.close(fig)
    for image,stem,title,add_cbar in [(ratio_rgb_native,'Whole_MIR_ratio_Cyan','MIR raw-offset ratio',False),(neg2_rgb_native,f'Whole_Neg2_{deriv_tag}_Normalized_Cyan',f'Normalized negative second derivative · {deriv_tag} / Amide I area',True)]:
        fig,axes=plt.subplots(1,2,figsize=(15,10),layout='constrained')
        for ax,mask,n,label in zip(axes,[pred_mir,small_mir],[int(keep.sum()),int(n_objects-keep.sum())],[f'Retained R ≥ {INITIAL_RADIUS_UM:g} µm',f'Small R < {INITIAL_RADIUS_UM:g} µm']):
            spatial_panel(ax,image,f'{label} | {n:,} objects | {area_mm2(mask):.5f} mm²')
            contours(ax,mask,'cyan',.35)
        if add_cbar:
            cb=fig.colorbar(neg2_mappable,ax=axes,orientation='horizontal',pad=.03,shrink=.6);cb.set_label('Normalized negative second derivative');cb.set_ticks([-neg2_vlim,0,neg2_vlim])
        fig.suptitle(f'{SAMPLE} | {METHOD} | P ≥ {THRESHOLD:.2f} | {title}')
        export(fig,OUT,stem,WHOLE_SHOW)
    print('Normalized derivative channels:',neg2_actual_bands,'| invalid eligible derivative pixels:',neg2_invalid)


    # Non-overlapping report tiles at native MIR resolution (not inference patches).
    tiles=[]
    for y in range(0,H,TILE_SIZE):
        for x in range(0,W,TILE_SIZE):
            h=min(TILE_SIZE,H-y);w0=min(TILE_SIZE,W-x);sl=np.s_[y:y+h,x:x+w0]
            n=int(covered[sl].sum());f=n/(h*w0)
            if not n or f<MIN_TISSUE_FRACTION:continue
            k=len(tiles)+1
            ids=np.unique(component_ids[sl][raw_pred[sl]])
            tiles.append(dict(tile=k,x=x,y=y,w=w0,h=h,tissue_fraction=f,eligible_pixels=n,retained_pixels=int(pred_mir[sl].sum()),small_pixels=int(small_mir[sl].sum()),retained_objects=int(keep[ids].sum()),small_objects=int((~keep[ids]).sum()),retained_area_mm2=area_mm2(pred_mir[sl]),small_area_mm2=area_mm2(small_mir[sl])))
    if not (tiles): raise ValueError('No retained tissue tiles: lower MIN_TISSUE_FRACTION')
    # Left/center/right strata on the displayed native image x-axis, across tissue extent.
    xs=np.where(covered.any(axis=0))[0]
    edges=np.linspace(xs[0],xs[-1]+1,4)
    for t in tiles:
        mid=t['x']+(t['w']-1)/2
        j=int(np.clip(np.searchsorted(edges[1:-1],mid,side='right'),0,2))
        t['region']=['left','center','right'][j]
    if TILE_SELECTION=='all':
        selected=tiles.copy()
    elif TILE_SELECTION=='ids':
        wanted=set(map(int,TILES_TO_RUN));selected=[t for t in tiles if t['tile'] in wanted]
        if not (wanted=={t['tile'] for t in selected}): raise ValueError('Requested tile IDs not in tile_coordinates.csv')
    else:
        rng=np.random.default_rng(RANDOM_SEED);selected=[]
        for region in ('left','center','right'):
            pool=[t for t in tiles if t['region']==region]
            if RANDOM_REQUIRE_PLAQUES:
                with_pred=[t for t in pool if t['retained_pixels']+t['small_pixels']>0]
                if with_pred:pool=with_pred
                elif pool:print(f'No predicted plaques in {region}; sampling eligible tiles anyway.')
            if not pool:
                print(f'No qualifying tiles in {region}; no substitute chosen.');continue
            idx=rng.choice(len(pool),min(RANDOM_PER_REGION,len(pool)),replace=False)
            selected.extend(pool[int(i)] for i in idx)
    if not (selected): raise ValueError('No tiles selected')
    selected=sorted(selected,key=lambda t:t['tile'])
    chosen={t['tile'] for t in selected}
    metrics=pd.DataFrame(tiles);metrics['selected']=metrics.tile.isin(chosen)
    metrics.to_csv(OUT/'tile_metrics_native_MIR.csv',index=False)
    if SAVE_AUXILIARY_FILES:
        metrics[['tile','x','y','w','h','region','tissue_fraction','selected']].to_csv(OUT/'tile_coordinates.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(14,10),layout='constrained')
    for ax,img,title in zip(axs,[ratio_rgb_native,neg2_rgb_native],['Whole MIR ratio','Whole normalized derivative']):
        spatial_panel(ax,img,title)
        for t in tiles:
            c='cyan' if t['tile'] in chosen else 'yellow'
            ax.add_patch(plt.Rectangle((t['x']-.5,t['y']-.5),t['w'],t['h'],fill=False,edgecolor=c,linewidth=1.1 if t['tile'] in chosen else .3))
            ax.text(t['x']+3,t['y']+12,str(t['tile']),color=c,fontsize=5)
    fig.suptitle(f'{SAMPLE} | {len(tiles)} eligible tiles | {len(selected)} selected (cyan) | {TILE_SIZE} × {TILE_SIZE} MIR pixels')
    export(fig,OUT,'Whole_section_tile_overview',WHOLE_SHOW)
    print(metrics.loc[metrics.selected].to_string(index=False));print('Selected IDs:',sorted(chosen))


    spectral_order=np.argsort(wn);w=wn[spectral_order]
    delta=float(np.median(np.diff(w)))
    np.testing.assert_allclose(np.diff(w),delta,rtol=1e-3,atol=1e-4)
    group_colors={'Retained predictions':'#00a6b8','Small predictions':'#a050af','Low-score reference':'#ed8b00'}
    bgcolor='#ed8b00';obj_colors=list(plt.get_cmap('tab10').colors)
    full_dist=ndi.distance_transform_edt(~raw_pred) if raw_pred.any() else np.full((H,W),np.inf)
    # Full-section means/score metrics for objects; only within-tile spectra for reports.
    score_sum=np.bincount(component_ids[raw_pred],weights=prob[raw_pred],minlength=n_objects+1)
    def extract_tile(t):
        k=int(t['tile']);y,x,h,ww=(t[j] for j in ('y','x','h','w'));box=np.s_[y:y+h,x:x+ww]
        valid=covered[box];q=prob[box];labels=component_ids[box]
        retained=pred_mir[box];small=small_mir[box]
        allowed=valid&(q<=BACKGROUND_SCORE_MAX)&~raw_pred[box]&(full_dist[box]>=BACKGROUND_MIN_DISTANCE)
        rr=BACKGROUND_RADIUS;dy,dx=np.mgrid[-rr:rr+1,-rr:rr+1];disk=dy*dy+dx*dx<=rr*rr
        centers=np.argwhere(ndi.binary_erosion(allowed,structure=disk,border_value=0))
        np.random.default_rng(RANDOM_SEED+k).shuffle(centers)
        bg=np.zeros_like(valid);chosen_centers=[]
        for cy,cx in centers:
            if len(chosen_centers)>=BACKGROUND_COUNT:break
            if any((cy-a)**2+(cx-b)**2<BACKGROUND_CENTER_SEPARATION**2 for a,b in chosen_centers):continue
            reg=bg[cy-rr:cy+rr+1,cx-rr:cx+rr+1]
            if reg.shape!=disk.shape or np.any(reg&disk):continue
            reg[disk]=True;chosen_centers.append((int(cy),int(cx)))
        groups={'Retained predictions':retained,'Small predictions':small,'Low-score reference':bg}
        union=np.logical_or.reduce(list(groups.values()))
        ly,lx=np.where(union)
        spectra=np.asarray(prep_cube[box[0],box[1],:],np.float32)[ly,lx,:][:,spectral_order]
        usable=context_valid[box][ly,lx]&np.isfinite(spectra).all(axis=1)&np.any(spectra!=0,axis=1)
        d2=np.full_like(spectra,np.nan)
        if usable.any():d2[usable]=savgol_filter(spectra[usable],DERIV_WINDOW,DERIV_POLYORDER,deriv=2,delta=delta,axis=1)
        member={name:mask[ly,lx]&usable for name,mask in groups.items()}
        objects=[]
        for kind,mask in [('retained',retained),('small',small)]:
            for oid in np.unique(labels[mask]):
                oid=int(oid);loc=mask&(labels==oid);take=loc[ly,lx]&usable;n=int(loc.sum())
                objects.append(dict(kind=kind,object_id=oid,radius_um=float(full_radii[oid]),whole_pixels=int(full_counts[oid]),tile_pixels=n,whole_area_mm2=float(full_counts[oid]*pixel_area/1e6),tile_area_mm2=float(n*pixel_area/1e6),mean_score=float(q[loc].mean()),whole_mean_score=float(score_sum[oid]/full_counts[oid]),usable=int(take.sum()),crosses_tile=n<int(full_counts[oid]),mask=loc,take=take,absorbance=spectra[take].mean(axis=0) if take.any() else None,derivative=d2[take].mean(axis=0) if take.any() else None))
        return dict(box=box,valid=valid,retained=retained,small=small,bg=bg,centers=chosen_centers,groups=groups,member=member,spectra=spectra,d2=d2,usable=usable,objects=objects,retained_area_mm2=area_mm2(retained),small_area_mm2=area_mm2(small))
    def shared_tile_ylim(d,col,row):
        if d is None: return None
        key='absorbance' if row==1 else 'derivative'
        arr=d['spectra'] if row==1 else d['d2']
        curves=[o[key] for o in d['objects'] if o[key] is not None]
        curves.extend(arr[take].mean(axis=0) for take in d['member'].values() if take.any())
        if not curves: return None
        take=(w>=1600)&(w<=1700) if col==1 else np.ones(len(w),bool)
        vals=np.asarray(curves)[:,take]
        vals=vals[np.isfinite(vals)]
        if not vals.size:return None
        lo,hi=float(vals.min()),float(vals.max())
        if row==2:lo=min(lo,0.);hi=max(hi,0.)
        margin=max((hi-lo)*.06,1e-9)
        return lo-margin,hi+margin

    def spectral_axis(ax,col,row):
        ax.axvspan(1600,1700,color='#f7e8be',alpha=.25,zorder=0)
        ax.axvspan(1620,1640,color='#c8e8ed',alpha=.35,zorder=0)
        for peak,colr in [(1692,'#765799'),(1655,'#777777'),(1630,'#008c92')]:
            ax.axvline(peak,color=colr,ls=':',lw=.8,alpha=.8)
        ax.set_xlim((w.max(),w.min()) if col==0 else (1700,1600))
        ax.set_xlabel('Wavenumber (cm⁻¹)')
        ax.set_ylabel('Absorbance (a.u.)' if row==1 else 'Second derivative')
        if row==2:ax.axhline(0,color='#888888',lw=.6)
        ax.set_title(('AsLS + SG' if row==1 else 'AsLS + SG second derivative')+(' — full MIR' if col==0 else ' — Amide I (1700–1600 cm⁻¹)'),fontsize=11)
        ax.grid(alpha=.15)


    def plot_curves(ax,d,col,row,page=None):
        spectral_axis(ax,col,row)
        ylim=shared_tile_ylim(d,col,row)
        if ylim is not None:ax.set_ylim(*ylim)
        key='absorbance' if row==1 else 'derivative'
        arr=d['spectra'] if row==1 else d['d2']
        if page is None:
            for o in d['objects']:
                if o[key] is not None:ax.plot(w,o[key],color='#aaaaaa',lw=.6,alpha=.5)
            for name,take in d['member'].items():
                if take.any():ax.plot(w,arr[take].mean(axis=0),color=group_colors[name],lw=1.6,label=f'{name} ({take.sum()} px)')
        else:
            for j,o in enumerate(page):
                if o[key] is not None:ax.plot(w,o[key],color=obj_colors[j],lw=1.4,label=str(o['object_id']))
            take=d['member']['Low-score reference']
            if take.any():ax.plot(w,arr[take].mean(axis=0),color=bgcolor,ls=':',lw=1.8,label='Low-score reference')
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False,ncol=2,loc='best')
        else:ax.text(.5,.5,'No usable spectra',ha='center',va='center',transform=ax.transAxes,color='#555555')
    def figure1(t,d,folder):
        box=d['box']
        fig=plt.figure(figsize=(19,12),facecolor='white')
        gs=fig.add_gridspec(3,4,height_ratios=[1.05,1,1],wspace=.37,hspace=.32,left=.06,right=.98,top=.89,bottom=.06)
        for j,(img,label,mask) in enumerate([(ratio_rgb_native,'MIR ratio | retained plaques',d['retained']),(neg2_rgb_native,'Normalized derivative | retained plaques',d['retained']),(ratio_rgb_native,'MIR ratio | small plaques',d['small']),(neg2_rgb_native,'Normalized derivative | small plaques',d['small'])]):
            ax=fig.add_subplot(gs[0,j]);spatial_panel(ax,img[box],label);contours(ax,mask,'cyan');contours(ax,d['bg'],bgcolor,.75)
        for row in (1,2):
            for col in (0,1):plot_curves(fig.add_subplot(gs[row,col*2:col*2+2]),d,col,row)
        fig.suptitle(f'{SAMPLE} | Tile {t["tile"]:03d} | {METHOD} P ≥ {THRESHOLD:.2f} | radius cutoff {INITIAL_RADIUS_UM:g} µm\nRetained material {d["retained_area_mm2"]:.6f} mm² | small material {d["small_area_mm2"]:.6f} mm² | {len(d["centers"])} shared low-score disks',fontsize=14,y=.98)
        export(fig,folder,'Figure1_spatial_group_spectra')
    def figure_objects(t,d,folder,kind):
        objects=[o for o in d['objects'] if o['kind']==kind]
        if not objects:return # No empty object PDFs.
        pages=[objects[i:i+OBJECTS_PER_PAGE] for i in range(0,len(objects),OBJECTS_PER_PAGE)]
        category=f'Retained (R ≥ {INITIAL_RADIUS_UM:g} µm)' if kind=='retained' else f'Small (R < {INITIAL_RADIUS_UM:g} µm)'
        prefix='Figure2_retained' if kind=='retained' else 'Figure3_small_rejected'
        box=d['box']
        for page_num,page in enumerate(pages,1):
            fig=plt.figure(figsize=(19,12),facecolor='white')
            gs=fig.add_gridspec(3,10,height_ratios=[1.10,1,1],wspace=.50,hspace=.38,left=.055,right=.98,top=.89,bottom=.06)
            axmir=fig.add_subplot(gs[0,0:3]);axneg=fig.add_subplot(gs[0,3:6]);axtext=fig.add_subplot(gs[0,6:10]);axtext.axis('off')
            spatial_panel(axmir,ratio_rgb_native[box],'MIR ratio | global object IDs')
            spatial_panel(axneg,neg2_rgb_native[box],'Normalized negative second derivative')
            cax=axneg.inset_axes([.12,-.12,.76,.045]);cb=fig.colorbar(neg2_mappable,cax=cax,orientation='horizontal');cb.set_ticks([-neg2_vlim,0,neg2_vlim]);cb.ax.tick_params(labelsize=7)
            for ax in (axmir,axneg):contours(ax,d['bg'],bgcolor,.8)
            axtext.text(.01,.98,'Matching object colors and IDs in both maps and spectra\nOrange outlines: low-score reference disks',va='top',fontsize=11,transform=axtext.transAxes)
            for j,o in enumerate(page):
                color=obj_colors[j]
                yy,xx=np.where(o['mask']);i=np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2)
                for aximg in (axmir,axneg):
                    contours(aximg,o['mask'],color,1.)
                    aximg.annotate(str(o['object_id']),(xx[i],yy[i]),xytext=(3,3),textcoords='offset points',fontsize=8,color=color,bbox=dict(facecolor='white',edgecolor='none',alpha=.84,pad=.5),clip_on=True)
                axtext.text(.01,.76-j*.085,f"ID {o['object_id']} | r={o['radius_um']:.2f} µm | score={o['mean_score']:.3f} | usable={o['usable']} px",color=color,transform=axtext.transAxes,fontsize=10,va='top')
            for row in (1,2):
                for col in (0,1):plot_curves(fig.add_subplot(gs[row,col*5:col*5+5]),d,col,row,page)
            area=d['retained_area_mm2'] if kind=='retained' else d['small_area_mm2']
            fig.suptitle(f'{SAMPLE} | Tile {t["tile"]:03d} | {METHOD} P ≥ {THRESHOLD:.2f} | {category} | page {page_num}/{len(pages)}\nWithin-tile spectra; radii from full objects | {len(objects)} objects intersect tile | {area:.6f} mm²',fontsize=15,y=.98)
            export(fig,folder,f'{prefix}_page{page_num:02d}')


    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(items,**kwargs):return items
    summary=[];object_rows=[];background_rows=[]
    for t in tqdm(selected,desc='MIR-only tile reports'):
        k=t['tile'];folder=TILE_DIR/f'Tile_{k:03d}';folder.mkdir(exist_ok=True)
        d=extract_tile(t)
        figure1(t,d,folder);figure_objects(t,d,folder,'retained');figure_objects(t,d,folder,'small')
        for o in d['objects']:object_rows.append(dict(tile=k,**{a:b for a,b in o.items() if a not in ('mask','take','absorbance','derivative')}))
        summary.append(dict(tile=k,region=t['region'],eligible_pixels=t['eligible_pixels'],retained_objects=t['retained_objects'],small_objects=t['small_objects'],retained_area_mm2=d['retained_area_mm2'],small_area_mm2=d['small_area_mm2'],background_disks=len(d['centers'])))
        centers=[dict(tile=k,region=i+1,MIR_y=y+t['y'],MIR_x=x+t['x']) for i,(y,x) in enumerate(d['centers'])]
        background_rows.extend(centers)
        if SAVE_AUXILIARY_FILES:
            pd.DataFrame([dict(region=i+1,MIR_y=y+t['y'],MIR_x=x+t['x']) for i,(y,x) in enumerate(d['centers'])],columns=['region','MIR_y','MIR_x']).to_csv(folder/'background_centers.csv',index=False)
        obs=[o for o in d['objects'] if o['absorbance'] is not None]
        if SAVE_TILE_SPECTRA:
            np.savez_compressed(folder/'spectral_means.npz',wavenumbers=w,object_ids=np.asarray([o['object_id'] for o in obs],int),object_kind=np.asarray([o['kind'] for o in obs],dtype='U8'),object_AsLS_SG=np.asarray([o['absorbance'] for o in obs]).reshape(-1,len(w)),object_second_derivative=np.asarray([o['derivative'] for o in obs]).reshape(-1,len(w)),group_names=np.asarray(list(d['member'])),group_AsLS_SG=np.asarray([d['spectra'][take].mean(axis=0) if take.any() else np.full(len(w),np.nan) for take in d['member'].values()]),group_second_derivative=np.asarray([d['d2'][take].mean(axis=0) if take.any() else np.full(len(w),np.nan) for take in d['member'].values()]))
    if SAVE_AUXILIARY_FILES:
        pd.DataFrame(summary).to_csv(OUT/'three_report_tile_summary.csv',index=False)
    metrics['background_disks']=metrics['tile'].map({t['tile']:t['background_disks'] for t in summary})
    metrics.to_csv(OUT/'tile_metrics_native_MIR.csv',index=False)
    pd.DataFrame(background_rows,columns=['tile','region','MIR_y','MIR_x']).to_csv(OUT/'background_centers.csv',index=False)
    pd.DataFrame(object_rows,columns=['tile','kind','object_id','radius_um','whole_pixels','tile_pixels','whole_area_mm2','tile_area_mm2','mean_score','whole_mean_score','usable','crosses_tile']).to_csv(OUT/'individual_object_report_metrics.csv',index=False)
    settings=dict(sample=SAMPLE,source_manifest=str(MANIFEST_FILE),source_manifest_sha256=manifest_hash,source_reconstruction_settings_file=str(RECON_SETTINGS_FILE),ratio_file=str(RATIO_FILE),ratio_file_sha256=digest(RATIO_FILE),input_files=[str(p) for p in required],probability_file=str(PROB_FILE),probability_sha256=digest(PROB_FILE),w1_mask=str(W1_MASK),w1_mask_sha256=w1['mask_sha256'],method=METHOD,source_reconstruction_settings=r,threshold=THRESHOLD,initial_radius_um=INITIAL_RADIUS_UM,connectivity=8,tile_size_mir_pixels=TILE_SIZE,min_tissue_fraction=MIN_TISSUE_FRACTION,tile_selection=TILE_SELECTION,selected_tile_ids=sorted(chosen),random_seed=RANDOM_SEED,random_per_region=RANDOM_PER_REGION,random_require_plaques=RANDOM_REQUIRE_PLAQUES,low_score_reference_max=BACKGROUND_SCORE_MAX,background_radius_px=BACKGROUND_RADIUS,background_min_distance_px=BACKGROUND_MIN_DISTANCE,background_center_separation_px=BACKGROUND_CENTER_SEPARATION,ratio_limits=RATIO_LIMITS,ratio_gamma=RATIO_GAMMA,negative_derivative_bands=neg2_actual_bands.tolist(),neg2_vlim=neg2_vlim,derivative_window=DERIV_WINDOW,derivative_polyorder=DERIV_POLYORDER,amide_I_limits=NEG2_AMIDE_I,retained_objects=int(keep.sum()),small_objects=int(n_objects-keep.sum()),retained_area_mm2=area_mm2(pred_mir),small_area_mm2=area_mm2(small_mir),spectral_cache=str(cache_path),note='Predicted objects only; low-score reference disks are model-selected, not verified negative tissue. Objects crossing tiles retain global IDs and whole-section radii; tile counts must not be summed to infer unique objects.')
    settings['analysis_config']=cfg['analysis']
    settings['whole_derivative_implementation']='targeted_savgol_interp_coefficients'
    settings['auxiliary_outputs_saved']=SAVE_AUXILIARY_FILES
    write_json(OUT/'settings.json',settings)
    print(pd.DataFrame(summary).to_string(index=False));print('Completed reports:',OUT)

    return {"output_dir": str(OUT), "retained_objects": int(keep.sum()), "small_objects": int(n_objects-keep.sum()), "selected_tile_ids": sorted(chosen), "summary": summary}


class MIRPlaqueTileAnalysis:
    """W3 public API; input files are never modified."""

    @classmethod
    def RunFromConfig(cls, config_json):
        cfg = read_config(config_json)
        data = load_inputs(cfg)
        a = cfg["analysis"]
        r, m = data["r"], data["m"]
        method = a["method"]
        if method == "hann":
            method += f'_alpha{tag(r["hann_alpha"])}_floor{tag(r["hann_floor"])}'
        run_tag = (f'{cfg["sample_name"]}_{method}_stride{m["stride"]}'
                   f'_P{tag(a["threshold"]*100)}_R{tag(a["min_plaque_radius_um"])}um'
                   f'_tile{a["tile_size"]}_{a["tile_selection"]}')
        out = cfg["paths"]["output_root"] / (run_tag + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True, exist_ok=False)
        status = out / "run_status.json"
        write_json(status, {"status": "running", "sample": cfg["sample_name"]})
        try:
            result = run_analysis(cfg, data, out, run_tag)
            write_json(status, {"status": "success", "sample": cfg["sample_name"],
                               "settings_sha256": digest(out / "settings.json")})
        except (Exception, KeyboardInterrupt) as exc:
            write_json(status, {"status": "failed", "error": str(exc), "sample": cfg["sample_name"]})
            raise
        return result

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json", "--config", required=True)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.check_inputs:
            cfg = read_config(args.config_json)
            data = load_inputs(cfg)
            print(f'W3 input checks passed: {cfg["sample_name"]} | {int(data["covered"].sum())} eligible pixels | {len(data["wn"])} spectral channels')
        else:
            result = MIRPlaqueTileAnalysis.RunFromConfig(args.config_json)
            print(json.dumps(result, indent=2, allow_nan=False))
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
