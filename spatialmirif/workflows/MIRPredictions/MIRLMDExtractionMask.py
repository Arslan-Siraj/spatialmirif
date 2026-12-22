"""W4 — MIR-only LMD extraction mask preparation from completed W1/W2.

No IF, W3 outputs, raw cube, patch predictions, model inference or training.
Native masks are extraction candidates, not an instrument cutting program.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
from ..config_io import load_config

DEFAULT_EXTRACTION = {'method': 'hann',
 'expected_hann_alpha': 0.5,
 'expected_hann_floor': 0.001,
 'threshold': 0.8,
 'initial_radius_um': 5.0,
 'dilation_um': 15.0,
 'erosion_um': 10.0,
 'final_area_um2': 300.0,
 'foreground_connectivity': 4,
 'deriv_window': 9,
 'deriv_polyorder': 3,
 'neg2_bands_cm1': [1626.0, 1630.0, 1634.0],
 'amide_i_limits': [1600.0, 1700.0],
 'min_abs_amide_area': 1e-12,
 'positive_amide_area_only': False,
 'deriv_display_percentile': 99.0,
 'deriv_block_rows': 32,
 'rotation_k': 3,
 'dpi': 300,
 'contour_linewidth': 0.4,
 'save_pdf': True,
 'save_png': False,
 'copy_ratio_nrrd': False,
 'save_stage_masks': False,
 'show_figures': False}
PATH_KEYS = ['context_valid_npy', 'eligible_mask_npy', 'native_reference_nrrd', 'output_root', 'prediction_manifest_json', 'prediction_status_json', 'preprocessed_cache_npy', 'probability_nrrd', 'ratio_display_nrrd', 'reconstruction_settings_json', 'reconstruction_status_json', 'tissue_mask_nrrd', 'tissue_metadata_json', 'wavenumbers_npy']

def require(cond,msg):
    if not cond:raise ValueError(msg)
def tag(v):return np.format_float_positional(float(v),precision=12,trim='-').replace('.','p')
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def validate_extraction(a):
    """Reject invalid configuration before opening or modifying output folders."""
    require(a["method"] == "hann", "W4 expects a saved Hann probability image.")
    floats = ("expected_hann_alpha", "expected_hann_floor", "threshold",
              "initial_radius_um", "dilation_um", "erosion_um", "final_area_um2",
              "min_abs_amide_area", "deriv_display_percentile", "contour_linewidth")
    for k in floats:
        require(type(a[k]) in (int,float) and np.isfinite(a[k]), f"Invalid numeric setting: {k}")
    require(a["expected_hann_alpha"] >= 0 and 0 < a["expected_hann_floor"] <= 1,
            "Invalid expected Hann parameters.")
    require(0 < a["threshold"] < 1, "Threshold must be between zero and one.")
    require(all(a[k] >= 0 for k in ("initial_radius_um","dilation_um","erosion_um","final_area_um2")),
            "Physical size settings must be nonnegative.")
    require(type(a["foreground_connectivity"]) is int and a["foreground_connectivity"] in (4,8),
            "Foreground connectivity must be 4 or 8.")
    for k in ("deriv_window","deriv_polyorder","deriv_block_rows","dpi"):
        require(type(a[k]) is int and a[k] > 0, f"Invalid positive integer: {k}")
    require(a["deriv_window"] % 2 == 1 and a["deriv_window"] > a["deriv_polyorder"] >= 2,
            "Invalid SG derivative window/order.")
    for key,n in (("neg2_bands_cm1",3),("amide_i_limits",2)):
        v=a[key]
        require(isinstance(v,(list,tuple)) and len(v)==n and
                all(type(x) in (int,float) and np.isfinite(x) for x in v) and
                all(x<y for x,y in zip(v,v[1:])),f"Invalid increasing wavenumber list: {key}")
    require(0<a["deriv_display_percentile"]<=100 and a["min_abs_amide_area"]>0 and
            a["contour_linewidth"]>0,"Invalid derivative or plotting limits.")
    require(type(a["rotation_k"]) is int and 0<=a["rotation_k"]<=3,
            "rotation_k must be 0, 1, 2 or 3 (figure display only).")
    for k in ("positive_amide_area_only","show_figures","save_pdf","save_png","copy_ratio_nrrd","save_stage_masks"):
        require(type(a[k]) is bool, f"Expected boolean: {k}")
    require(a["save_pdf"] or a["save_png"], "Select at least one figure output format.")

def read_config(path):
    file=Path(path).expanduser().resolve()
    cfg=load_config(file)
    require(cfg.get("$schema_version")==1 and not (set(cfg)-{"$schema_version","sample_name","paths","extraction"}),
            "Invalid W4 schema.")
    sample=cfg.get("sample_name")
    require(isinstance(sample,str) and re.fullmatch(r"[A-Za-z0-9_-]+",sample),"Invalid sample_name.")
    p=cfg.get("paths")
    require(isinstance(p,dict) and set(p)==set(PATH_KEYS),f"Expected explicit W4 paths: {PATH_KEYS}")
    require(all(isinstance(v,str) and v for v in p.values()),"Each path must be a nonempty string.")
    p={k:(file.parent/Path(v).expanduser()).resolve() for k,v in p.items()}
    for k,v in p.items():
        if k!="output_root" and not v.is_file():raise FileNotFoundError(f"{k}: {v}")
    a=cfg.get("extraction",{})
    require(isinstance(a,dict) and not (set(a)-set(DEFAULT_EXTRACTION)),"Unknown W4 extraction settings.")
    a={**DEFAULT_EXTRACTION,**a}
    validate_extraction(a)
    return {"sample_name":sample,"paths":p,"extraction":a}

def load_inputs(cfg):
    """Load verified native-grid maps; cache is opened read-only via memmap."""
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
    METHOD=cfg["extraction"]["method"]
    EXPECTED_HANN_ALPHA=cfg["extraction"]["expected_hann_alpha"]
    EXPECTED_HANN_FLOOR=cfg["extraction"]["expected_hann_floor"]
    THRESHOLD=cfg["extraction"]["threshold"]
    INITIAL_RADIUS_UM=cfg["extraction"]["initial_radius_um"]
    DILATION_UM=cfg["extraction"]["dilation_um"]
    EROSION_UM=cfg["extraction"]["erosion_um"]
    FINAL_AREA_UM2=cfg["extraction"]["final_area_um2"]
    FOREGROUND_CONNECTIVITY=cfg["extraction"]["foreground_connectivity"]
    DERIV_WINDOW=cfg["extraction"]["deriv_window"]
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
    if not cache_path.is_file():raise FileNotFoundError('W4 normalized derivative requires the W2 AsLS+SG cache. Use KEEP_PREPROCESSED_CACHE=True in W2.')
    prep_cube=np.load(cache_path,mmap_mode='r',allow_pickle=False)
    if not (prep_cube.shape==(H,W,len(wn)) and len(wn)==int(m['channels'])): raise ValueError("Input or analysis invariant failed: prep_cube.shape==(H,W,len(wn)) and len(wn)==int(m['channels'])")
    if not (np.isfinite(pixel_area) and pixel_area>0): raise ValueError('Invalid pixel spacing')
    if prep_cube.dtype != np.float32: raise ValueError('Expected float32 AsLS+SG cache')
    if not (np.isfinite(wn).all() and (np.all(np.diff(wn)>0) or np.all(np.diff(wn)<0))): raise ValueError('Input or analysis invariant failed: np.isfinite(wn).all() and (np.all(np.diff(wn)>0) or np.all(np.diff(wn)<0))')

    require(np.isclose(float(r['hann_alpha']),EXPECTED_HANN_ALPHA,rtol=0,atol=1e-12),'Hann alpha mismatch.')
    require(np.isclose(float(r['hann_floor']),EXPECTED_HANN_FLOOR,rtol=0,atol=1e-12),'Hann floor mismatch.')
    require(tuple(sitk.GetArrayFromImage(ref).shape)==native_shape,'Native shape differs from W2 manifest.')
    require(np.allclose([sx,sy],float(m['pixel_size_um']),rtol=1e-5),'Pixel spacing differs from W2 manifest.')
    require(DERIV_WINDOW<=len(wn),'Derivative window exceeds spectral channels.')
    sampling=(float(sy),float(sx))
    RUN_TAG=(f'{SAMPLE}_Hann_alpha{tag(r["hann_alpha"])}_floor{tag(r["hann_floor"])}'
             f'_stride{m["stride"]}_P{tag(THRESHOLD*100)}_R{tag(INITIAL_RADIUS_UM)}um'
             f'_D{tag(DILATION_UM)}um_E{tag(EROSION_UM)}um_A{tag(FINAL_AREA_UM2)}um2_C{FOREGROUND_CONNECTIVITY}')
    print('W1 eligible:',int(w1_mask.sum()),'| valid W2 eligible:',int(covered.sum()),'| area mm²:',covered.sum()*pixel_area/1e6)
    print('Minimum initial pixels:',math.ceil(np.pi*INITIAL_RADIUS_UM**2/pixel_area))
    print('Minimum final pixels:',math.ceil(FINAL_AREA_UM2/pixel_area))
    return dict(required=required, m=m, r=r, manifest_hash=manifest_hash, RATIO_LIMITS=RATIO_LIMITS, RATIO_GAMMA=RATIO_GAMMA, w1=w1, ref=ref, H=H, W=W, native_shape=native_shape, w1_mask=w1_mask, covered=covered, context_valid=context_valid, sx=sx, sy=sy, pixel_area=pixel_area, prob=prob, ratio=ratio, wn=wn, cache_path=cache_path, prep_cube=prep_cube, sampling=sampling, RUN_TAG=RUN_TAG)

def compute_lmd_masks(cfg,data):
    """Threshold saved probabilities, physical morphology and final area filtering."""
    from scipy import ndimage as ndi
    THRESHOLD=cfg["extraction"]["threshold"]
    INITIAL_RADIUS_UM=cfg["extraction"]["initial_radius_um"]
    DILATION_UM=cfg["extraction"]["dilation_um"]
    EROSION_UM=cfg["extraction"]["erosion_um"]
    FINAL_AREA_UM2=cfg["extraction"]["final_area_um2"]
    FOREGROUND_CONNECTIVITY=cfg["extraction"]["foreground_connectivity"]
    covered=data["covered"]
    pixel_area=data["pixel_area"]
    prob=data["prob"]
    sampling=data["sampling"]
    FG=ndi.generate_binary_structure(2,1 if FOREGROUND_CONNECTIVITY==4 else 2)
    BG=ndi.generate_binary_structure(2,2 if FOREGROUND_CONNECTIVITY==4 else 1)
    def label(mask):return ndi.label(mask,structure=FG)
    def filter_area(mask,minimum_um2):
        lab,n=label(mask)
        sizes=np.bincount(lab.ravel(),minlength=n+1)
        keep=sizes*pixel_area>=minimum_um2
        keep[0]=False
        return keep[lab]
    def dilate_physical(mask,radius):
        if not mask.any() or radius==0:return mask.copy()
        return ndi.distance_transform_edt(~mask,sampling=sampling)<=radius
    def erode_physical(mask,radius):
        if not mask.any() or radius==0:return mask.copy()
        return (ndi.distance_transform_edt(np.pad(mask,1,constant_values=False),sampling=sampling)>radius)[1:-1,1:-1]
    def area_mm2(mask):return int(mask.sum())*pixel_area/1e6
    raw=covered&(prob>=THRESHOLD)
    filtered=filter_area(raw,np.pi*INITIAL_RADIUS_UM**2)
    dilated=dilate_physical(filtered,DILATION_UM)&covered
    filled=ndi.binary_fill_holes(dilated,structure=BG)&covered
    eroded=erode_physical(filled,EROSION_UM)&covered
    final=filter_area(eroded,FINAL_AREA_UM2)
    stage_masks={'threshold':raw,'filtered_plaques':filtered,'dilated':dilated,'filled':filled,'eroded':eroded,'final_LMD':final}
    require(all(not np.any(mask&~covered) for mask in stage_masks.values()),'A stage escaped the eligible mask.')
    require(not np.any(filtered&~raw) and not np.any(filtered&~dilated) and not np.any(dilated&~filled) and not np.any(eroded&~filled) and not np.any(final&~eroded),'Invalid morphological stage relationship.')
    stage_stats={name:{'pixels':int(mask.sum()),'objects':int(label(mask)[1]),'area_mm2':area_mm2(mask)} for name,mask in stage_masks.items()}
    print(f'{"Stage":<22} {"Objects":>10} {"Pixels":>12} {"Area (mm²)":>15}')
    for k,v in stage_stats.items():
        print(f'{k:<22} {v["objects"]:>10,d} {v["pixels"]:>12,d} {v["area_mm2"]:>15.6f}')
    if not final.any(): print('WARNING: No objects passed final LMD criteria. Empty output mask; do not use for extraction.')
    return dict(stage_masks=stage_masks, stage_stats=stage_stats, filtered=filtered, final=final)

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




def compute_normalized_derivative(cfg,data):
    """Targeted SG derivative map over W2 eligible tissue only."""
    DERIV_WINDOW=cfg["extraction"]["deriv_window"]
    DERIV_POLYORDER=cfg["extraction"]["deriv_polyorder"]
    NEG2_BANDS_CM1=cfg["extraction"]["neg2_bands_cm1"]
    AMIDE_I_LIMITS=cfg["extraction"]["amide_i_limits"]
    MIN_ABS_AMIDE_AREA=cfg["extraction"]["min_abs_amide_area"]
    POSITIVE_AMIDE_AREA_ONLY=cfg["extraction"]["positive_amide_area_only"]
    DERIV_DISPLAY_PERCENTILE=cfg["extraction"]["deriv_display_percentile"]
    DERIV_BLOCK_ROWS=cfg["extraction"]["deriv_block_rows"]
    H=data["H"]
    W=data["W"]
    covered=data["covered"]
    wn=data["wn"]
    prep_cube=data["prep_cube"]
    wave=np.sort(wn)
    delta=float(np.median(np.diff(wave)))
    np.testing.assert_allclose(np.diff(wave),delta,rtol=1e-3,atol=1e-4)
    indices=np.asarray([np.argmin(np.abs(wave-v)) for v in NEG2_BANDS_CM1],int)
    require(len(np.unique(indices))==3,'Three distinct measured bands are required.')
    lo,hi=sorted(int(np.argmin(np.abs(wave-v))) for v in AMIDE_I_LIMITS)
    require(wave[0]<=min(AMIDE_I_LIMITS)<max(AMIDE_I_LIMITS)<=wave[-1] and lo<hi,'Amide I interval not covered.')
    amide_x=wave[lo:hi+1]
    integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    plan=_sg_target_plan(len(wave),indices,DERIV_WINDOW,DERIV_POLYORDER,delta)
    Dnorm=np.full((H,W),np.nan,np.float32)
    neg_area_count=0
    for y0 in range(0,H,DERIV_BLOCK_ROWS):
        y1=min(H,y0+DERIV_BLOCK_ROWS)
        yy,xx=np.nonzero(covered[y0:y1])
        if not len(yy):continue
        spec=np.asarray(prep_cube[y0+yy,xx],np.float32)
        if wn[0]>wn[-1]:spec=spec[:,::-1]
        finite=np.isfinite(spec).all(axis=1)&np.any(spec!=0,axis=1)
        if not finite.any():continue
        valid_spec=spec[finite]
        num=-_sg_target_mean(valid_spec,plan)
        den=integrate(valid_spec[:,lo:hi+1],x=amide_x,axis=1)
        neg_area_count+=int(np.sum(den < -MIN_ABS_AMIDE_AREA))
        valid=np.isfinite(num)&np.isfinite(den)
        valid&=(den>MIN_ABS_AMIDE_AREA if POSITIVE_AMIDE_AREA_ONLY else np.abs(den)>MIN_ABS_AMIDE_AREA)
        result=np.full(len(valid_spec),np.nan,np.float32)
        np.divide(num,den,out=result,where=valid)
        result[~np.isfinite(result)]=np.nan
        Dnorm[y0+yy[finite],xx[finite]]=result
    finite=Dnorm[np.isfinite(Dnorm)]
    require(finite.size>0,'No finite normalized derivative values.')
    vlim=max(float(np.percentile(np.abs(finite),DERIV_DISPLAY_PERCENTILE)),1e-12)
    require(np.isfinite(vlim) and not np.isfinite(Dnorm[~covered]).any(),'Invalid derivative map.')
    print('Actual derivative bands:',wave[indices])
    print('Actual Amide I integration:',amide_x[[0,-1]])
    print('Negative integrated-area pixels:',neg_area_count)
    print('Eligible pixels without normalized derivative:',int((covered&~np.isfinite(Dnorm)).sum()))
    return dict(Dnorm=Dnorm, wave=wave, indices=indices, amide_x=amide_x, vlim=vlim, neg_area_count=neg_area_count)

def export_results(cfg,data,masks,derivative,OUT):
    """Save two native masks, derivative map and five figures, with provenance."""
    import SimpleITK as sitk
    import matplotlib.pyplot as plt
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
    THRESHOLD=cfg["extraction"]["threshold"]
    INITIAL_RADIUS_UM=cfg["extraction"]["initial_radius_um"]
    DILATION_UM=cfg["extraction"]["dilation_um"]
    EROSION_UM=cfg["extraction"]["erosion_um"]
    FINAL_AREA_UM2=cfg["extraction"]["final_area_um2"]
    FOREGROUND_CONNECTIVITY=cfg["extraction"]["foreground_connectivity"]
    DERIV_WINDOW=cfg["extraction"]["deriv_window"]
    DERIV_POLYORDER=cfg["extraction"]["deriv_polyorder"]
    NEG2_BANDS_CM1=cfg["extraction"]["neg2_bands_cm1"]
    POSITIVE_AMIDE_AREA_ONLY=cfg["extraction"]["positive_amide_area_only"]
    DERIV_DISPLAY_PERCENTILE=cfg["extraction"]["deriv_display_percentile"]
    ROTATION_K=cfg["extraction"]["rotation_k"]
    DPI=cfg["extraction"]["dpi"]
    CONTOUR_LINEWIDTH=cfg["extraction"]["contour_linewidth"]
    SAVE_PDF=cfg["extraction"]["save_pdf"]
    SAVE_PNG=cfg["extraction"]["save_png"]
    COPY_RATIO_NRRD=cfg["extraction"]["copy_ratio_nrrd"]
    SAVE_STAGE_MASKS=cfg["extraction"]["save_stage_masks"]
    SHOW=cfg["extraction"]["show_figures"]
    m=data["m"]
    r=data["r"]
    manifest_hash=data["manifest_hash"]
    RATIO_LIMITS=data["RATIO_LIMITS"]
    RATIO_GAMMA=data["RATIO_GAMMA"]
    ref=data["ref"]
    H=data["H"]
    W=data["W"]
    native_shape=data["native_shape"]
    covered=data["covered"]
    sx=data["sx"]
    sy=data["sy"]
    pixel_area=data["pixel_area"]
    ratio=data["ratio"]
    RUN_TAG=data["RUN_TAG"]
    stage_masks=masks["stage_masks"]
    stage_stats=masks["stage_stats"]
    filtered=masks["filtered"]
    final=masks["final"]
    Dnorm=derivative["Dnorm"]
    wave=derivative["wave"]
    indices=derivative["indices"]
    amide_x=derivative["amide_x"]
    vlim=derivative["vlim"]
    neg_area_count=derivative["neg_area_count"]
    settings_path=OUT/"settings.json"
    def area_mm2(mask):return int(mask.sum())*pixel_area/1e6
    def artifact(filename):return OUT/(RUN_TAG+'_'+filename)
    def native(stem,a,dtype):
        a=np.asarray(a,dtype=dtype)
        require(a.shape==(H,W),'Native output shape mismatch.')
        im=sitk.GetImageFromArray(a.reshape(native_shape));im.CopyInformation(ref)
        path=artifact(stem+'.nrrd')
        sitk.WriteImage(im,str(path),True)
        check=sitk.ReadImage(str(path))
        require(check.GetSize()==ref.GetSize(),'Export geometry mismatch.')
        for attr in ('GetOrigin','GetSpacing','GetDirection'):
            np.testing.assert_allclose(getattr(check,attr)(),getattr(ref,attr)(),rtol=0,atol=1e-8)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(check),a.reshape(native_shape))
        return path
    def export(fig,stem):
        try:
            for ext,enabled in (('pdf',SAVE_PDF),('png',SAVE_PNG)):
                if enabled:fig.savefig(artifact(stem+'.'+ext),dpi=DPI,bbox_inches='tight',pad_inches=.12,facecolor='white')
            if SHOW:plt.show()
        finally:plt.close(fig)
    filtered_file=native('Filtered_plaque_mask',filtered,np.uint8)
    final_file=native('Final_LMD_mask',final,np.uint8)
    deriv_tag='D1630' if tuple(NEG2_BANDS_CM1)==(1626.,1630.,1634.) else 'D'+('_'.join(tag(v) for v in wave[indices]))
    deriv_file=native(f'Neg2_{deriv_tag}_normalized',Dnorm,np.float32)
    ratio_file=native('MIR_ratio_display',ratio,np.float32) if COPY_RATIO_NRRD else RATIO_FILE
    if SAVE_STAGE_MASKS:
        for name in ('threshold','dilated','filled','eroded'):native('stage_'+name,stage_masks[name],np.uint8)
    gray=plt.get_cmap('gray').copy();gray.set_bad('#b5b5b5')
    div=plt.get_cmap('RdBu_r').copy();div.set_bad('#b5b5b5')
    def view(a):return np.rot90(a,ROTATION_K%4)
    def plot_mask_contours(ax,mask):
        mask=view(mask);h,w=mask.shape
        if mask.any():
            ax.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(mask.astype(float),1),levels=[.5],colors='cyan',linewidths=CONTOUR_LINEWIDTH)
        ax.set_xlim(-.5,w-.5);ax.set_ylim(h-.5,-.5);ax.axis('off')
    titles=[f'P ≥ {THRESHOLD:.2f}',f'Radius ≥ {INITIAL_RADIUS_UM:g} µm',f'Dilation {DILATION_UM:g} µm','Hole filling',f'Erosion {EROSION_UM:g} µm',f'Final ≥ {FINAL_AREA_UM2:g} µm²']
    fig,axs=plt.subplots(2,3,figsize=(15,10),layout='constrained')
    for ax,title,(name,mask) in zip(axs.ravel(),titles,stage_masks.items()):
        black=np.where(covered,1.-mask.astype(float),np.nan)
        ax.imshow(view(black),cmap=gray,vmin=0,vmax=1,interpolation='nearest')
        stats=stage_stats[name]
        ax.set_title(f'{title}\n{stats["area_mm2"]:.6f} mm² | {stats["objects"]:,} objects')
        ax.axis('off')
    fig.suptitle(f'{SAMPLE} | Hann α={r["hann_alpha"]:g} | LMD extraction stages')
    export(fig,'Combined_black_extraction_steps')
    def compare_cyan(a,stem,heading,cmap,norm,derivative=False):
        """Save one full-size figure per mask, with fixed shared image scaling."""
        image=view(np.where(np.isfinite(a),a,np.nan))
        h,w=image.shape
        labels=[
            ('filtered_plaques',f'Filtered plaques — R ≥ {INITIAL_RADIUS_UM:g} µm | A ≥ {np.pi*INITIAL_RADIUS_UM**2:.2f} µm²'),
            ('final_LMD',f'Final LMD — R ≥ {np.sqrt(FINAL_AREA_UM2/np.pi):.2f} µm | A ≥ {FINAL_AREA_UM2:g} µm²')
        ]
        for key,title in labels:
            height=max(5.5,11*h/w+(2.2 if derivative else 1.6))
            fig,ax=plt.subplots(figsize=(11,height),layout='constrained')
            im=ax.imshow(np.ma.masked_invalid(image),cmap=cmap,norm=norm,interpolation='nearest',origin='upper')
            plot_mask_contours(ax,stage_masks[key])
            stats=stage_stats[key]
            tissue_area=area_mm2(covered)
            percent=100*stats['area_mm2']/tissue_area
            region_word='predicted plaques' if key=='filtered_plaques' else 'LMD regions'
            area_word='Predicted plaque area' if key=='filtered_plaques' else 'Final LMD extraction area'
            ax.set_title(f'{SAMPLE} | Hann P ≥ {THRESHOLD:.2f}\n{heading}\n{title}\n'
                         f'{area_word}: {stats["area_mm2"]:.6f} mm² | {stats["objects"]:,} {region_word}\n'
                         f'{percent:.3f}% of eligible tissue ({tissue_area:.3f} mm²)',
                         fontsize=12,pad=12)
            if derivative:
                cb=fig.colorbar(im,ax=ax,orientation='horizontal',pad=.035,shrink=.65,aspect=35)
                cb.set_ticks([-vlim,0,vlim])
                cb.set_label('Normalized negative second derivative (red: positive; blue: negative)')
            export(fig,stem+'_'+key)

    ratio_bands=m.get('ratio_numerator_bands',[1626.,1630.,1634.])
    ratio_den=m.get('ratio_denominator_band',1466.)
    ratio_heading='W2 raw-offset ratio · mean('+', '.join(f'{v:g}' for v in ratio_bands)+f') / {ratio_den:g} cm⁻¹'
    compare_cyan(ratio,'MIR_ratio_Cyan',ratio_heading,gray,PowerNorm(RATIO_GAMMA,vmin=RATIO_LIMITS[0],vmax=RATIO_LIMITS[1],clip=True))
    compare_cyan(Dnorm,f'Neg2_{deriv_tag}_Cyan','Normalized negative second derivative / Amide I area\n'+r'$D_{1630}=-\frac{\sum_{k=1}^{3} A^{\prime\prime}_{\nu_k}}{3},\quad D_{\mathrm{norm}}=\frac{D_{1630}}{\int A(\tilde{\nu})\,d\tilde{\nu}}$',div,Normalize(vmin=-vlim,vmax=vlim,clip=True),True)
    print('Output:',OUT)

    settings={
        'status':'success','sample':SAMPLE,'model':m.get('model'),'stride':int(m['stride']),
        'source_manifest_sha256':manifest_hash,'source_files':{str(p):digest(p) for p in (W1_MASK,W1_JSON,PROB_FILE,RATIO_FILE,RECON_SETTINGS_FILE,RECON_STATUS_FILE,MANIFEST_FILE,STATUS_FILE,REFERENCE_FILE,ELIGIBLE_FILE,CONTEXT_VALID_FILE,WAVENUMBERS_FILE)},
        'preprocessed_cache':str(CACHE_FILE),'preprocessed_cache_sha256_if_archived':m.get('archive_sha256',{}).get('_preprocessed_context_cache.npy'),
        'hann_alpha':float(r['hann_alpha']),'hann_floor':float(r['hann_floor']),'threshold':THRESHOLD,
        'initial_radius_um':INITIAL_RADIUS_UM,'initial_minimum_pixels':math.ceil(np.pi*INITIAL_RADIUS_UM**2/pixel_area),
        'dilation_um':DILATION_UM,'erosion_um':EROSION_UM,'final_area_um2':FINAL_AREA_UM2,'final_minimum_pixels':math.ceil(FINAL_AREA_UM2/pixel_area),
        'foreground_connectivity':FOREGROUND_CONNECTIVITY,'background_connectivity':8 if FOREGROUND_CONNECTIVITY==4 else 4,
        'pixel_spacing_xy_um':[float(sx),float(sy)],'pixel_area_um2':pixel_area,'stage_statistics':stage_stats,
        'filtered_area_mm2':stage_stats['filtered_plaques']['area_mm2'],'final_area_mm2':stage_stats['final_LMD']['area_mm2'],
        'ratio_source':str(RATIO_FILE),'ratio_display_limits':list(RATIO_LIMITS),'ratio_gamma':RATIO_GAMMA,
        'negative_derivative_bands_cm1':wave[indices].tolist(),'sg_window':DERIV_WINDOW,'sg_polyorder':DERIV_POLYORDER,
        'amide_I_actual_limits_cm1':amide_x[[0,-1]].tolist(),'positive_amide_area_only':POSITIVE_AMIDE_AREA_ONLY,
        'negative_amide_area_pixels':neg_area_count,'derivative_vlim':vlim,'derivative_display_percentile':DERIV_DISPLAY_PERCENTILE,
        'rotation_display_only':ROTATION_K,'save_pdf':SAVE_PDF,'save_png':SAVE_PNG,'copy_ratio_nrrd':COPY_RATIO_NRRD,
        'outputs':{p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file() and p!=settings_path},
        'note':'Predicted extraction regions; material area is geometric only. Inspect native geometry, alignment, region suitability and the instrument import before physical LMD.'
    }
    settings['extraction_config']=cfg['extraction']
    settings['eligible_tissue_area_mm2']=area_mm2(covered)
    settings['final_mask_nonempty']=bool(final.any())
    settings['initial_area_cutoff_um2']=float(np.pi*INITIAL_RADIUS_UM**2)
    settings['final_equivalent_radius_cutoff_um']=float(np.sqrt(FINAL_AREA_UM2/np.pi))
    settings['derivative_implementation']='targeted_savgol_interp_coefficients'
    settings['artifacts']={'filtered_mask':str(filtered_file),'final_lmd_mask':str(final_file),'normalized_derivative':str(deriv_file),'ratio_source_or_copy':str(ratio_file)}
    save_json(settings_path,settings)
    print('Filtered plaque material:',f'{settings["filtered_area_mm2"]:.6f} mm²')
    print('Final LMD material:',f'{settings["final_area_mm2"]:.6f} mm²')
    print('Final native LMD mask:',final_file)
    print('W4 completed:',OUT)

    return {"output_dir":str(OUT),"filtered_mask":str(filtered_file),"final_lmd_mask":str(final_file),"normalized_derivative":str(deriv_file),"filtered_area_mm2":settings["filtered_area_mm2"],"final_area_mm2":settings["final_area_mm2"],"final_mask_nonempty":bool(final.any()),"stage_statistics":stage_stats}


class MIRLMDExtractionMask:
    """W4 public API. Input files are never modified."""

    @classmethod
    def RunFromConfig(cls, config_json):
        cfg=read_config(config_json)
        data=load_inputs(cfg)
        # Compute before publishing outputs, so invalid derivative settings fail early.
        masks=compute_lmd_masks(cfg,data)
        derivative=compute_normalized_derivative(cfg,data)
        out=cfg["paths"]["output_root"]/(data["RUN_TAG"]+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True,exist_ok=False)
        status=out/"settings.json"
        save_json(status,{"status":"running","sample":cfg["sample_name"],"source_manifest_sha256":data["manifest_hash"]})
        try:
            return export_results(cfg,data,masks,derivative,out)
        except (Exception,KeyboardInterrupt) as exc:
            save_json(status,{"status":"failed","sample":cfg["sample_name"],"source_manifest_sha256":data["manifest_hash"],"error":str(exc)})
            raise

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-json","--config",required=True)
    ap.add_argument("--check-inputs",action="store_true")
    args=ap.parse_args(argv)
    try:
        if args.check_inputs:
            cfg=read_config(args.config_json)
            data=load_inputs(cfg)
            print(f'W4 input checks passed: {cfg["sample_name"]} | {int(data["covered"].sum())} eligible pixels | {len(data["wn"])} spectral channels')
        else:
            result=MIRLMDExtractionMask.RunFromConfig(args.config_json)
            print(json.dumps(result,indent=2,allow_nan=False))
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
