"""W2: MIR-only inference from a trusted pretrained model and training preprocessing metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from datetime import datetime
from time import perf_counter
from contextlib import nullcontext

import numpy as np
from ..config_io import load_config

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if not expected or sha256(path) != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def json_converter(obj):
    """Serialize NumPy scalars/arrays and paths without relaxing finite-number checks."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=json_converter), encoding='utf-8')
    temp.replace(path)


DEFAULT_INFERENCE = dict(stride=8, batch_size=64, row_block=64, preprocess_batch=256,
    cpu_workers=8, preprocess_group=8192, max_read_pixels=32768, device="cuda:0",
    keep_preprocessed_cache=True, exclude_all_zero_spectra=True, patch_size=16,
    channels=213, expected_pixel_size_um=4.338395, model_class="CapsuleAttentionUNet",
    allow_reference_reencoding=False, parity_check=True, check_octavvs_parity=True,
    trusted_model_files=False)
DEFAULT_RECONSTRUCTION = dict(methods=["mean","hann","max"], threshold=.80,
    hann_alpha=.5, hann_floor=.001, min_plaque_radius_um=5.,
    max_order="ensemble_then_spatial", ratio_limits=[.734044,.934044],
    ratio_gamma=.75, ratio_domain="full_measured", contour_linewidth=.35,
    dpi=300, show_figures=False, verify_archive=True)
PATH_KEYS = {"mir_zarr","mir_info","mir_reference_nrrd","tissue_mask_nrrd",
    "tissue_metadata_json","model_definition_py","model_wavenumbers_npy",
    "checkpoints","preprocessing_metadata_json","output_root"}

def _settings(defaults, supplied):
    if not isinstance(supplied, dict) or set(supplied)-set(defaults):
        raise ValueError(f"Unknown settings: {set(supplied)-set(defaults)}")
    return {**defaults, **supplied}

def read_config(path, *, reconstruct_only=False):
    file=Path(path).expanduser().resolve()
    cfg=load_config(file)
    if cfg.get("$schema_version")!=1 or set(cfg)-{"$schema_version","sample_name","paths","inference","reconstruction"}:
        raise ValueError("Invalid W2 schema")
    r=_settings(DEFAULT_RECONSTRUCTION,cfg.get("reconstruction",{}))
    validate_reconstruction(r)
    if reconstruct_only:return {"reconstruction":r}
    sample=cfg.get("sample_name")
    if not isinstance(sample,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",sample):raise ValueError("Invalid sample_name")
    p=cfg.get("paths",{})
    if set(p)!=PATH_KEYS:raise ValueError(f"Expected explicit input paths: {sorted(PATH_KEYS)}")
    if not isinstance(p["checkpoints"],list) or not p["checkpoints"]:raise ValueError("Provide checkpoint files")
    def resolve(x):
        if not isinstance(x,str) or not x:raise ValueError("Expected nonempty path string")
        return (file.parent/Path(x).expanduser()).resolve()
    p={k:([resolve(x) for x in v] if k=="checkpoints" else resolve(v)) for k,v in p.items()}
    for k,v in p.items():
        if k=="output_root":continue
        for f in (v if isinstance(v,list) else [v]):
            if not (f.is_dir() if k=="mir_zarr" else f.is_file()):raise FileNotFoundError(f)
    if len(set(p["checkpoints"]))!=len(p["checkpoints"]):raise ValueError("Duplicate checkpoint paths")
    q=_settings(DEFAULT_INFERENCE,cfg.get("inference",{}))
    for k in ("stride","batch_size","row_block","preprocess_batch","cpu_workers","preprocess_group","max_read_pixels","patch_size","channels"):
        if type(q[k]) is not int or q[k]<1:raise ValueError(k)
    if q["stride"]>q["patch_size"] or q["channels"]<3:raise ValueError("Invalid stride/channels")
    for k in ("keep_preprocessed_cache","exclude_all_zero_spectra","allow_reference_reencoding","parity_check","check_octavvs_parity","trusted_model_files"):
        if type(q[k]) is not bool:raise ValueError(k)
    if not isinstance(q["model_class"],str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",q["model_class"]):raise ValueError("Invalid model_class")
    if not q["trusted_model_files"]:raise ValueError("Set trusted_model_files=true only for your own trusted model code/checkpoints")
    if not isinstance(q["expected_pixel_size_um"],(int,float)) or not np.isfinite(q["expected_pixel_size_um"]) or q["expected_pixel_size_um"]<=0:raise ValueError("Expected positive pixel size")
    prep=read_preprocessing(p["preprocessing_metadata_json"],q["channels"])
    return {"sample_name":sample,"paths":p,"inference":q,"reconstruction":r,"preprocessing":prep}

def validate_reconstruction(r):
    methods=r["methods"]
    if not isinstance(methods,list) or not methods or len(set(methods))!=len(methods) or not set(methods)<= {"mean","hann","max"}:raise ValueError("Invalid reconstruction methods")
    for k in ("threshold","hann_alpha","hann_floor","min_plaque_radius_um","ratio_gamma","contour_linewidth"):
        if not isinstance(r[k],(int,float)) or not np.isfinite(r[k]):raise ValueError(k)
    if not (0<=r["threshold"]<=1 and r["hann_alpha"]>=0 and 0<r["hann_floor"]<=1 and r["min_plaque_radius_um"]>=0 and r["ratio_gamma"]>0 and r["contour_linewidth"]>0):raise ValueError("Invalid reconstruction parameters")
    if r["max_order"] not in ("ensemble_then_spatial","spatial_then_ensemble") or r["ratio_domain"] not in ("full_measured","eligible"):raise ValueError("Invalid reconstruction policy")
    lo,hi=r["ratio_limits"]
    if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError("Invalid ratio limits")
    if type(r["dpi"]) is not int or r["dpi"]<=0:raise ValueError("Invalid dpi")
    for k in ("show_figures","verify_archive"):
        if type(r[k]) is not bool:raise ValueError(k)

def read_preprocessing(path, channels):
    """Use the W5 metadata used to train the model, not the new sample's settings."""
    d=read_json(path)
    if d.get("dtype")!="float32":raise ValueError("W2 currently supports float32 W5 intermediate spectra")
    b,s=d["baseline"],d["smoothing"]
    if b["method"] not in ("AsLS","None") or s["method"] not in ("SavitzkyGolay","None"):
        raise ValueError("Unsupported training preprocessing recipe; do not substitute a different method")
    bp=dict(b.get("parameters",{}));sp=dict(s.get("parameters",{}))
    if b["method"]=="AsLS":
        if set(bp)!={"lam","p","niter"} or not (np.isfinite(bp["lam"]) and bp["lam"]>0 and 0<bp["p"]<1 and type(bp["niter"]) is int and bp["niter"]>0):raise ValueError("Invalid training AsLS parameters")
    else:bp={}
    if s["method"]=="SavitzkyGolay":
        if not {"window_length","polyorder"}<=set(sp) or set(sp)-{"window_length","polyorder","mode"}:raise ValueError("Invalid training SG parameters")
        sp.setdefault("mode","interp")
        w,o=sp["window_length"],sp["polyorder"]
        if type(w) is not int or type(o) is not int or not (0<=o<w<=channels and w%2==1) or sp["mode"] not in ("interp","mirror","nearest","constant","wrap"):raise ValueError("Invalid training SG parameters")
    else:sp={}
    return dict(baseline_method=b["method"],smoothing_method=s["method"],baseline_parameters=bp,smoothing_parameters=sp,
                dtype=d["dtype"],metadata_path=str(path),metadata_sha256=sha256(path))

def tile_grid(mask, patch, stride):
    """Regular starts, bottom/right padding; only tiles intersecting mask."""
    h,w=mask.shape
    hp=max(patch,patch+int(np.ceil(max(0,h-patch)/stride))*stride)
    wp=max(patch,patch+int(np.ceil(max(0,w-patch)/stride))*stride)
    integral=np.pad(mask.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    coords=[]
    for y in range(0,hp-patch+1,stride):
        y1=min(y+patch,h)
        for x in range(0,wp-patch+1,stride):
            x1=min(x+patch,w)
            n=integral[y1,x1]-integral[y,x1]-integral[y1,x]+integral[y,x]
            if n>0: coords.append((y,x))
    return np.asarray(coords,dtype=np.int64).reshape(-1,2),(hp,wp)


def tile_footprint(coords,shape,patch):
    h,w=shape
    diff=np.zeros((h+1,w+1),np.int32)
    for y,x in coords:
        y1,x1=min(y+patch,h),min(x+patch,w)
        diff[y,x]+=1; diff[y1,x]-=1; diff[y,x1]-=1; diff[y1,x1]+=1
    return diff.cumsum(0).cumsum(1)[:-1,:-1]>0

def bounded_chunk_plan(wanted, y_chunks, x_chunks, row_limit, max_pixels):
    """Visit occupied Dask spatial chunks only; bound each materialized rectangle.
    Split oversized native chunks; all rectangles are disjoint in native indexing.
    """
    assert sum(y_chunks)==wanted.shape[0] and sum(x_chunks)==wanted.shape[1]
    result=[]; active=0; total=0
    y0=0
    for dy in y_chunks:
        y1=y0+int(dy);x0=0
        for dx in x_chunks:
            x1=x0+int(dx);total+=1
            if wanted[y0:y1,x0:x1].any():
                active+=1
                for ya in range(y0,y1,min(row_limit,max_pixels)):
                    yb=min(ya+min(row_limit,max_pixels),y1)
                    max_cols=max(1,max_pixels//(yb-ya))
                    for xa in range(x0,x1,max_cols):
                        xb=min(xa+max_cols,x1)
                        local=wanted[ya:yb,xa:xb]
                        if local.any():
                            ys=np.flatnonzero(local.any(axis=1));xs=np.flatnonzero(local.any(axis=0))
                            result.append((ya+int(ys[0]),ya+int(ys[-1])+1,xa+int(xs[0]),xa+int(xs[-1])+1))
            x0=x1
        y0=y1
    return result,active,total

def preprocess_worker(data, baseline_params, smoothing_params, baseline_method="AsLS", smoothing_method="SavitzkyGolay"):
    from spatialmirif.MIRprocessing import BaselineCorrection, SpectralSmoothing
    data=np.asarray(data,dtype=np.float32)
    corrected=np.asarray(BaselineCorrection.apply(data,strategy=baseline_method,**baseline_params),dtype=np.float32)
    return np.asarray(SpectralSmoothing.apply(corrected,strategy=smoothing_method,**smoothing_params),dtype=np.float32)

def preprocess_spectra(data, pool, batch_size, baseline_params, smoothing_params, baseline_method="AsLS", smoothing_method="SavitzkyGolay"):
    from joblib import delayed
    data=np.asarray(data,dtype=np.float32)
    assert data.ndim==2 and np.isfinite(data).all()
    if not len(data):return np.empty_like(data)
    batches=[data[i:i+batch_size] for i in range(0,len(data),batch_size)]
    if pool is None:
        parts=[preprocess_worker(b,baseline_params,smoothing_params,baseline_method,smoothing_method) for b in batches]
    else:
        parts=pool(delayed(preprocess_worker)(b,baseline_params,smoothing_params,baseline_method,smoothing_method) for b in batches)
    out=np.concatenate(parts,axis=0)
    assert out.shape==data.shape and out.dtype==np.float32 and np.isfinite(out).all()
    return out
def extract_batch(cache, context_valid, coords, patch, channels):
    h,w=context_valid.shape
    raw=np.zeros((len(coords),patch,patch,channels),dtype=np.float32)
    valid=np.zeros((len(coords),patch,patch),bool)
    for i,(y,x) in enumerate(coords):
        y1,x1=min(y+patch,h),min(x+patch,w)
        hh,ww=y1-y,x1-x
        v=context_valid[y:y1,x:x1]
        valid[i,:hh,:ww]=v
        # Unwritten cache pixels are never treated as measured context.
        raw[i,:hh,:ww][v]=cache[y:y1,x:x1][v]
    return raw,valid


def reconstruct(scores, coords, eligible, method, floor=1e-3, max_order='ensemble_then_spatial',alpha=.5):
    if method not in ('mean','hann','max'): raise ValueError(method)
    if max_order not in ('ensemble_then_spatial','spatial_then_ensemble'): raise ValueError(max_order)
    F,T,P,Q=scores.shape; H,W=eligible.shape
    assert P==Q and coords.shape==(T,2)
    assert 0<floor<=1 and alpha>=0
    weight=np.maximum(np.outer(np.hanning(P),np.hanning(P)),floor)**alpha if method=='hann' else np.ones((P,P))
    denom=np.zeros((H,W),np.float64)
    count=np.zeros((H,W),np.uint32)
    fold_maps=np.zeros((F,H,W),np.float64)
    ensemble_max=np.zeros((H,W),np.float32)
    for i,(y,x) in enumerate(coords):
        y,x=int(y),int(x); assert 0<=y<H and 0<=x<W
        h,w=min(P,H-y),min(P,W-x)
        v=eligible[y:y+h,x:x+w]; wt=weight[:h,:w]*v
        patch=np.asarray(scores[:,i,:h,:w],dtype=np.float32)
        assert np.isfinite(patch).all() and (patch>=0).all() and (patch<=1).all()
        count[y:y+h,x:x+w]+=v
        denom[y:y+h,x:x+w]+=wt
        if method=='max':
            target=fold_maps[:,y:y+h,x:x+w]
            np.maximum(target,patch*v,out=target)
            target2=ensemble_max[y:y+h,x:x+w]
            np.maximum(target2,patch.mean(axis=0)*v,out=target2)
        else:
            fold_maps[:,y:y+h,x:x+w]+=patch*wt
    assert np.array_equal(count>0,eligible) and (denom[eligible]>0).all()
    if method!='max': fold_maps[:,eligible]/=denom[eligible]
    result=fold_maps.mean(axis=0).astype(np.float32)
    if method=='max' and max_order=='ensemble_then_spatial': result=ensemble_max
    result[~eligible]=np.nan
    fold_maps[:,~eligible]=np.nan
    return result,fold_maps.astype(np.float32),count


def infer_from_config(config):
    """Generate a fresh immutable patch archive (no previous cache or IF data)."""
    import torch
    import SimpleITK as sitk
    import dask.array as da
    import matplotlib.pyplot as plt
    from scipy.signal import savgol_filter
    from tqdm.auto import tqdm
    from joblib import Parallel, parallel_config, cpu_count
    p=config["paths"];q=config["inference"];prep=config["preprocessing"]
    SAMPLE=config["sample_name"]
    MIR_ZARR=p["mir_zarr"];MIR_INFO=p["mir_info"];MIR_REF=p["mir_reference_nrrd"]
    TISSUE_MASK_FILE=p["tissue_mask_nrrd"];TISSUE_METADATA_FILE=p["tissue_metadata_json"]
    MODEL_SOURCE=p["model_definition_py"];MODEL_WAVENUMBERS=p["model_wavenumbers_npy"]
    CHECKPOINTS=p["checkpoints"];OUTPUT_ROOT=p["output_root"]
    STRIDE=q["stride"];BATCH_SIZE=q["batch_size"];ROW_BLOCK=q["row_block"]
    PREPROCESS_BATCH=q["preprocess_batch"];N_CPU_WORKERS=q["cpu_workers"]
    PREPROCESS_GROUP=q["preprocess_group"];MAX_READ_PIXELS=q["max_read_pixels"]
    CHECK_OCTAVVS_PARITY=q["check_octavvs_parity"];PARITY_CHECK=q["parity_check"]
    GPU_DEVICE=q["device"];KEEP_PREPROCESSED_CACHE=q["keep_preprocessed_cache"]
    EXCLUDE_ALL_ZERO_SPECTRA=q["exclude_all_zero_spectra"];ALLOW_REFERENCE_REENCODING=q["allow_reference_reencoding"]
    PATCH_SIZE=q["patch_size"];CHANNELS=q["channels"];EXPECTED_PIXEL_SIZE_UM=q["expected_pixel_size_um"]
    bp=prep["baseline_parameters"];sp=prep["smoothing_parameters"]
    bm=prep["baseline_method"];sm=prep["smoothing_method"]
    DEVICE=torch.device(GPU_DEVICE)
    if DEVICE.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; set device=cpu or select CUDA environment")
    N_WORKERS=max(1,min(N_CPU_WORKERS,cpu_count()))
    print(f"CPU workers: {N_WORKERS} | training preprocessing: {bm} / {sm}")
    for p in [MIR_ZARR,MIR_INFO,MIR_REF,TISSUE_MASK_FILE,TISSUE_METADATA_FILE,MODEL_SOURCE,MODEL_WAVENUMBERS,*CHECKPOINTS]:
        if not Path(p).exists():raise FileNotFoundError(p)
    mir_ref=sitk.ReadImage(str(MIR_REF))
    assert mir_ref.GetNumberOfComponentsPerPixel()==1
    native_shape=sitk.GetArrayViewFromImage(mir_ref).shape
    if len(native_shape)==3 and native_shape[0]==1:H,W=native_shape[1:]
    elif len(native_shape)==2:H,W=native_shape
    else:raise ValueError(native_shape)
    def on_grid(path):
        img=sitk.ReadImage(str(path))
        assert img.GetDimension()==mir_ref.GetDimension() and img.GetSize()==mir_ref.GetSize() and img.GetNumberOfComponentsPerPixel()==1
        for a,b in [(img.GetSpacing(),mir_ref.GetSpacing()),(img.GetOrigin(),mir_ref.GetOrigin()),(img.GetDirection(),mir_ref.GetDirection())]:
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-6,err_msg=str(path))
        return sitk.GetArrayFromImage(img).reshape(H,W)
    mask=on_grid(TISSUE_MASK_FILE)
    assert np.isin(mask,[0,1,255]).all()
    tissue=mask>0
    assert tissue.any()
    tissue_meta=read_json(TISSUE_METADATA_FILE)
    assert tissue_meta['status']=='success' and tissue_meta['sample']==SAMPLE
    g=tissue_meta['geometry']
    assert g['unit']=='mm' and g['shape_yx']==[H,W] and g['native_shape']==list(native_shape)
    for key,actual in [('spacing',mir_ref.GetSpacing()),('origin',mir_ref.GetOrigin()),('direction',mir_ref.GetDirection())]:
        np.testing.assert_allclose(actual,g[key],rtol=0,atol=1e-6,err_msg=f'W1 JSON {key} mismatch')
    verify(TISSUE_MASK_FILE,tissue_meta['mask_sha256'])
    assert int(tissue.sum())==int(tissue_meta['counts']['final']), 'W1 mask pixel count mismatch'
    reference_hash_matches=sha256(MIR_REF)==tissue_meta['source_image_sha256']
    if not reference_hash_matches:
        if not ALLOW_REFERENCE_REENCODING:
            raise ValueError('Linux MIR reference differs byte-for-byte from W1 Windows source. Verify the same file was copied. If only NRRD serialization differs and you know the image pixels/geometry are identical, set ALLOW_REFERENCE_REENCODING=True; raw Zarr alignment checks still run.')
        print('WARNING: reference file hash differs; explicit re-encoding override enabled. Raw Zarr pixel alignment will still be checked.')
    sx_um,sy_um=np.asarray(mir_ref.GetSpacing()[:2],float)*1000
    pixel_area_um2=float(sx_um*sy_um)
    np.testing.assert_allclose(tissue.sum()*pixel_area_um2/1e6,tissue_meta['final_tissue_area_mm2'],rtol=1e-6,atol=1e-8)
    print(f'W1 verified: {int(tissue.sum()):,} eligible pixels | {tissue.sum()*pixel_area_um2/1e6:.4f} mm² | border {tissue_meta["border_um"]} µm')
    print('W1 mask:',TISSUE_MASK_FILE)
    print('W1 SHA-256:',tissue_meta['mask_sha256'])

    # Inference-only model contract. No training splits, reports or evaluation protocol.
    P,C=PATCH_SIZE,CHANNELS
    WN=np.load(MODEL_WAVENUMBERS,allow_pickle=False)
    assert WN.shape==(C,) and np.isfinite(WN).all()
    assert np.all(np.diff(WN)>0) or np.all(np.diff(WN)<0)
    np.testing.assert_allclose([sx_um,sy_um],EXPECTED_PIXEL_SIZE_UM,rtol=1e-5,atol=1e-6)
    model_source_hash=sha256(MODEL_SOURCE)
    namespace={'__name__':'archived_model'}
    # Use only the trusted architecture file and checkpoint files from your trained model.
    exec(compile(MODEL_SOURCE.read_text(),str(MODEL_SOURCE),'exec'),namespace)
    models=[];means=[];stds=[];checkpoint_hashes=[];folds=[]
    model_class=None;model_kwargs=None;run_ids=set()
    for ckpath in CHECKPOINTS:
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        if ck.get('preprocessing_metadata_sha256') and ck['preprocessing_metadata_sha256']!=prep['metadata_sha256']:
            raise ValueError('Checkpoint preprocessing metadata hash differs')
        f=int(ck['fold'])
        if f in folds:raise ValueError(f'Duplicate model fold: {f}')
        folds.append(f)
        if ck.get('run_id') is not None:run_ids.add(str(ck['run_id']))
        if ck.get('model_source_sha256') and ck['model_source_sha256']!=model_source_hash:
            raise ValueError(f'Checkpoint architecture file does not match: {ckpath}')
        this_class=ck['model_class'];this_kwargs=ck['model_kwargs']
        assert this_class==q['model_class'], 'Checkpoint architecture does not match configured model class'
        if model_class is None:
            model_class=this_class;model_kwargs=this_kwargs
        else:
            assert this_class==model_class and this_kwargs==model_kwargs, 'Inconsistent model architecture among checkpoints'
        mean=np.asarray(ck['mean'],dtype=np.float32);std=np.asarray(ck['std'],dtype=np.float32)
        assert mean.shape==std.shape==(C,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()
        model=namespace[this_class](**this_kwargs)
        model.load_state_dict(ck['model'],strict=True);model=model.to(DEVICE).eval()
        with torch.inference_mode():dummy=model(torch.zeros(1,C,P,P,device=DEVICE))
        assert tuple(dummy.shape)==(1,P,P) and torch.isfinite(dummy).all()
        models.append(model);means.append(mean);stds.append(std);checkpoint_hashes.append(sha256(ckpath))
        print(f'Loaded fold {f} | {sum(p.numel() for p in model.parameters()):,} parameters | {ckpath.name}')
        del ck
    assert folds and len(run_ids)<=1,'Checkpoints belong to different runs'
    print('Model:',model_class,'| folds:',folds,'| device:',DEVICE,'| stride:',STRIDE)

    # Check model metadata JSON compatibility before any lengthy preprocessing.
    json.dumps(model_kwargs, default=json_converter, allow_nan=False)

    from spatialmirif.io.ZarrSpectrumReader import ZarrSpectrumReader
    from spatialmirif.MIRprocessing import BaselineCorrection, SpectralSmoothing
    reader_backend='spatialmirif.GetCube(lazy=True)'
    reader=ZarrSpectrumReader(MIR_ZARR,info_path=MIR_INFO,pz=10.0,normalization='None',pooling='None',image_normalization='None',spectral_selection='Nearest',tolerance=0.0)
    raw_cube=reader.GetCube(lazy=True)
    assert isinstance(raw_cube,da.Array), 'Expected a lazy Dask cube, not a loaded NumPy cube'
    if raw_cube.ndim==4 and raw_cube.shape[0]==1:
        raw_cube=raw_cube[0,:,:,:]  # Dask slice stays lazy
    print('Lazy cube:',raw_cube.shape,'| dtype:',raw_cube.dtype,'| chunk size:',raw_cube.chunksize)
    assert tuple(raw_cube.shape)==(H,W,C), f'Zarr/MIR mismatch: {raw_cube.shape}'
    raw_axis=np.asarray(reader.GetXAxis(),dtype=float).reshape(-1)
    np.testing.assert_allclose(raw_axis,WN,rtol=0,atol=1e-5)
    reader_mask=np.asarray(reader.GetMaskArray())
    if reader_mask.ndim==3 and reader_mask.shape[0]==1:reader_mask=reader_mask[0]
    assert reader_mask.shape==(H,W) and np.isin(reader_mask,[0,1,255]).all(), 'Reader measured mask must be binary on the native grid.'
    reader_measured=reader_mask.astype(bool)
    # The raw reader uses acquisition-local coordinates. The aligned NRRD can
    # carry an origin/direction in slide coordinates WITHOUT changing pixel order.
    # Match x/y pixel spacing, then prove same array indexing using the 1650 image.
    raw_spacing=np.asarray(reader.GetSpacing(),float)
    ref_spacing=np.asarray(mir_ref.GetSpacing(),float)
    np.testing.assert_allclose(raw_spacing[:2],ref_spacing[:2],rtol=0,atol=1e-6,
                               err_msg='MIR in-plane pixel spacing differs')
    raw_origin=np.asarray(reader.GetOrigin(),float)
    ref_origin=np.asarray(mir_ref.GetOrigin(),float)
    raw_direction=np.asarray(reader.GetDirection(),float)
    ref_direction=np.asarray(mir_ref.GetDirection(),float)
    def metadata_equal(a,b):
        return a.shape==b.shape and bool(np.allclose(a,b,rtol=0,atol=1e-6))
    raw_frame_matches=metadata_equal(raw_spacing,ref_spacing) and metadata_equal(raw_origin,ref_origin) and metadata_equal(raw_direction,ref_direction)
    print('Raw reader origin:',raw_origin.tolist(),'| aligned NRRD origin:',ref_origin.tolist())
    print('Raw direction:',raw_direction.tolist(),'| aligned NRRD direction:',ref_direction.tolist())
    measured=reader_measured
    idx1650=int(np.argmin(np.abs(WN-1650.)))
    raw1650=np.asarray(raw_cube[:,:,idx1650].compute(),np.float32)
    ref1650=np.asarray(sitk.GetArrayFromImage(mir_ref),np.float32).reshape(H,W)
    common=tissue&measured&np.isfinite(raw1650)&np.isfinite(ref1650)
    assert common.any(), 'No finite measured W1 pixels to compare'
    # Compare the actual absorbance at identical native pixel indices. A metadata
    # mismatch is accepted ONLY when this numerical check passes.
    raw_check=raw1650[common].astype(np.float64);ref_check=ref1650[common].astype(np.float64)
    assert np.ptp(ref_check)>1e-8, 'Reference has no usable intensity variation for pixel alignment verification'
    alignment_max_abs_error=float(np.max(np.abs(raw_check-ref_check)))
    alignment_pixels=int(common.sum())
    print(f'1650 native pixel check: {alignment_pixels:,} pixels | max abs error {alignment_max_abs_error:.6g}')
    np.testing.assert_allclose(raw_check,ref_check,rtol=1e-4,atol=2e-6,
        err_msg='Raw MIR and aligned NRRD pixel arrays differ. Do not infer: investigate image orientation, registration, band selection or scaling.')
    del raw_check,ref_check
    if not raw_frame_matches:
        print('Coordinate metadata differs, but 1650 native pixel values match. Using W1 NRRD physical geometry for all outputs; no registration, resampling or flipping applied.')
    else:
        print('Raw and aligned MIR metadata and pixel values match.')
    alignment_check=dict(raw_spacing=raw_spacing.tolist(),raw_origin=raw_origin.tolist(),
        raw_direction=raw_direction.tolist(),reference_spacing=ref_spacing.tolist(),
        reference_origin=ref_origin.tolist(),reference_direction=ref_direction.tolist(),
        metadata_equal=raw_frame_matches,compared_finite_measured_tissue_pixels=alignment_pixels,
        max_absolute_absorbance_error=alignment_max_abs_error,method='same-index 1650 absorbance check',
        output_geometry='W1 MIR reference NRRD',resampling=False)
    requested=tissue&measured
    assert requested.any()
    print('MIR shape:',(H,W,C),'| W1 eligible:',int(tissue.sum()),'| measured:',int(requested.sum()))

    # Same package kernels, parameters and intermediate float32 rounding as the
    # original W2 notebook. Every worker processes independent complete spectra.
    prep_backend=f'spatialmirif ({bm} + {sm}, intermediate float32)'


    coords,padded_shape=tile_grid(requested,P,STRIDE)
    assert len(coords)>0
    context=tile_footprint(coords,(H,W),P)
    assert np.all(context[requested])
    # Build the exact set of measured spectra required by the selected patches.
    wanted_mask=context & measured

    read_plan,active_chunks,total_chunks=bounded_chunk_plan(wanted_mask,raw_cube.chunks[0],raw_cube.chunks[1],ROW_BLOCK,MAX_READ_PIXELS)
    active_blocks=sum(bool(wanted_mask[y:min(y+ROW_BLOCK,H)].any()) for y in range(0,H,ROW_BLOCK))
    total_blocks=(H+ROW_BLOCK-1)//ROW_BLOCK
    candidate_count=int(wanted_mask.sum())
    assert candidate_count>0 and read_plan
    planned_count=sum(int(wanted_mask[ya:yb,x0:x1].sum()) for ya,yb,x0,x1 in read_plan)
    assert planned_count==candidate_count, 'Read plan must cover each required spectrum once'
    raw_read_pixels=sum((yb-ya)*(x1-x0) for ya,yb,x0,x1 in read_plan)
    print('W1 mask:',TISSUE_MASK_FILE)
    print(f'W1 eligible pixels: {int(tissue.sum()):,} | {tissue.sum()*pixel_area_um2/1e6:.4f} mm²')
    print(f'Measured eligible pixels: {int(requested.sum()):,}')
    print(f'Required measured context spectra: {candidate_count:,} (includes {int((wanted_mask&~requested).sum()):,} surrounding context pixels)')
    print(f'Occupied native Dask chunks: {active_chunks}/{total_chunks} | skipped: {total_chunks-active_chunks}')
    print(f'Active row blocks: {active_blocks}/{total_blocks} | skipped: {total_blocks-active_blocks}')
    print(f'Raw spectral read rectangles: {len(read_plan):,} | bounding-rectangle pixels: {raw_read_pixels:,}')
    print(f'Selected patches before spectral QC: {len(coords):,} | all folds: {len(coords)*len(models):,} model-patch predictions')
    # Preflight the workload metadata. Every count is a Python integer.
    json.dumps(dict(active_blocks=active_blocks, total_blocks=total_blocks, active_chunks=active_chunks, total_chunks=total_chunks, candidate_count=candidate_count, raw_read_pixels=raw_read_pixels), default=json_converter, allow_nan=False)

    OUT=OUTPUT_ROOT/(f'{SAMPLE}_{q["model_class"]}_LazyParallel_ROI_stride{STRIDE}_{datetime.now():%Y%m%d_%H%M%S_%f}')
    OUT.mkdir(parents=True,exist_ok=False)
    write_json(OUT/'run_status.json',{'status':'running','sample':SAMPLE})
    # Disk-backed array avoids holding a full hyperspectral cube in RAM.
    cache_bytes=H*W*C*4
    free=shutil.disk_usage(OUT).free
    print(f'Full-grid compatible cache (only needed spectra populated): {cache_bytes/2**30:.2f} GiB; free disk: {free/2**30:.2f} GiB')
    if free < cache_bytes + len(coords)*len(models)*P*P*4 + 100*H*W + 256*1024**2: raise OSError('Insufficient disk space for cache and outputs')
    cache_path=OUT/'_preprocessed_context_cache.npy'
    cache=np.lib.format.open_memmap(cache_path,mode='w+',dtype=np.float32,shape=(H,W,C))
    context_valid=np.zeros((H,W),bool)
    # Read bounded Dask rectangles on demand; group valid spectra across rectangles
    # so small disconnected ROIs do not starve CPU workers. Only the parent writes
    # the memmap, and the worker pool never receives CUDA tensors or model objects.
    from contextlib import nullcontext
    read_seconds=0.;process_seconds=0.;check_seconds=0.;checked=False;octavvs_checked=False
    pending_data=[];pending_y=[];pending_x=[];pending_n=0
    invalid_n=0
    def flush_pending(pool):
        nonlocal pending_n,read_seconds,process_seconds,check_seconds,checked,octavvs_checked
        if not pending_n:return 0
        data=np.concatenate(pending_data,axis=0)
        yy=np.concatenate(pending_y);xx=np.concatenate(pending_x)
        if PARITY_CHECK and not checked:
            t=perf_counter()
            sample=data[:min(len(data),PREPROCESS_BATCH*max(2,N_WORKERS))]
            serial=preprocess_spectra(sample,None,PREPROCESS_BATCH,bp,sp,bm,sm)
            parallel=preprocess_spectra(sample,pool,PREPROCESS_BATCH,bp,sp,bm,sm)
            np.testing.assert_allclose(parallel,serial,rtol=1e-6,atol=1e-7)
            print(f'Parallel vs serial spectral parity: {len(sample):,} spectra | max abs error {np.max(np.abs(parallel-serial)):.3g}')
            if CHECK_OCTAVVS_PARITY and bm=="AsLS" and sm=="SavitzkyGolay":
                try:
                    from octavvs.algorithms.baseline import asls as octavvs_asls
                except ImportError:
                    print('Octavvs unavailable; only serial-vs-parallel SpatialMIRIF parity verified.')
                else:
                    x=sample[:min(64,len(sample))].astype(np.float64)
                    baseline=octavvs_asls(x,lam=float(bp['lam']),p=float(bp['p']),niter=int(bp['niter']))
                    old=np.asarray(savgol_filter(np.asarray(x-baseline,dtype=np.float32),sp['window_length'],sp['polyorder'],axis=-1,mode=sp['mode']),dtype=np.float32)
                    np.testing.assert_allclose(serial[:len(x)],old,rtol=1e-4,atol=2e-6,
                        err_msg='Package preprocessing differs from previous Octavvs fallback; investigate before inference.')
                    octavvs_checked=True
                    print(f'Octavvs fallback parity: {len(x)} spectra passed')
            checked=True;check_seconds+=perf_counter()-t
        t=perf_counter()
        out=preprocess_spectra(data,pool,PREPROCESS_BATCH,bp,sp,bm,sm)
        process_seconds+=perf_counter()-t
        cache[yy,xx,:]=out
        context_valid[yy,xx]=True
        count=pending_n
        pending_data.clear();pending_y.clear();pending_x.clear();pending_n=0
        return count

    with parallel_config(backend='loky',inner_max_num_threads=1):
        pool_context=Parallel(n_jobs=N_WORKERS,batch_size=1,pre_dispatch='2*n_jobs') if N_WORKERS>1 else nullcontext(None)
        with pool_context as pool, tqdm(total=candidate_count,desc='AsLS–SG required context spectra',unit='px',unit_scale=True) as progress:
            for y0,y1,x0,x1 in read_plan:
                wanted=wanted_mask[y0:y1,x0:x1]
                t=perf_counter()
                raw=np.asarray(raw_cube[y0:y1,x0:x1,:].compute(scheduler='synchronous'),dtype=np.float32)
                read_seconds+=perf_counter()-t
                valid=wanted & np.isfinite(raw).all(axis=-1)
                if EXCLUDE_ALL_ZERO_SPECTRA:valid &= np.any(raw!=0,axis=-1)
                rejected=int(wanted.sum()-valid.sum());invalid_n+=rejected
                progress.update(rejected)
                if not valid.any():continue
                local_y,local_x=np.nonzero(valid)
                values=raw[valid]
                # Bounded batches even when a rectangle contains more than PREPROCESS_GROUP.
                offset=0
                while offset<len(values):
                    take=min(PREPROCESS_GROUP-pending_n,len(values)-offset)
                    stop=offset+take
                    pending_data.append(values[offset:stop])
                    pending_y.append(local_y[offset:stop]+y0);pending_x.append(local_x[offset:stop]+x0)
                    pending_n+=take;offset=stop
                    if pending_n==PREPROCESS_GROUP:
                        progress.update(flush_pending(pool))
            progress.update(flush_pending(pool))
    assert int(context_valid.sum())+invalid_n==candidate_count
    print(f'Lazy spectral reading: {read_seconds:.1f} s | AsLS–SG worker processing: {process_seconds:.1f} s | parity check: {check_seconds:.1f} s')
    assert not np.any(context_valid & ~wanted_mask)
    cache.flush()
    eligible=requested & context_valid
    assert eligible.any()
    coords,padded_shape=tile_grid(eligible,P,STRIDE)
    assert len(coords)>0
    assert np.all(tile_footprint(coords,(H,W),P)[eligible])
    print('Tiles:',len(coords),'| grid padded to:',padded_shape)
    print('Eligible measured pixels:',int(requested.sum()),'| finite and valid:',int(eligible.sum()),'| invalid spectra excluded:',int((requested & ~eligible).sum()))
    print('Context spectra processed:',int(context_valid.sum()))

    def infer_batch(model,raw,valid,mean,std,device):
        # Missing context becomes each fold's training mean, i.e. normalized zero.
        normalized=(raw-mean)/std
        normalized[~valid]=0.0
        assert np.isfinite(normalized).all()
        xb=torch.from_numpy(np.ascontiguousarray(normalized.transpose(0,3,1,2))).to(device)
        with torch.inference_mode():
            p=torch.sigmoid(model(xb)).cpu().numpy()
        assert p.shape==valid.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        return p


    # Archive unthresholded float32 probabilities separately for every model and tile.
    np.save(OUT/'tile_coords_yx.npy', coords)
    np.save(OUT/'eligible_tissue_mask_on_MIR.npy', eligible)
    np.save(OUT/'context_valid.npy', context_valid)
    np.save(OUT/'wavenumbers_cm1.npy', WN)
    score_path=OUT/'patch_probabilities.npy'
    scores=np.lib.format.open_memmap(score_path,mode='w+',dtype=np.float32,shape=(len(models),len(coords),P,P))
    for start in tqdm(range(0,len(coords),BATCH_SIZE),desc=f'{SAMPLE}: patch inference'):
        stop=min(start+BATCH_SIZE,len(coords))
        batch_raw,batch_valid=extract_batch(cache,context_valid,coords[start:stop],P,C)
        for f,(model,mean,std) in enumerate(zip(models,means,stds)):
            scores[f,start:stop]=infer_batch(model,batch_raw,batch_valid,mean,std,DEVICE)
        del batch_raw,batch_valid
    scores.flush(); del scores

    sitk.WriteImage(mir_ref,str(OUT/'native_reference.nrrd'),True)
    np.save(OUT/'raw_MIR_1650.npy',raw1650)
    def save_nrrd(path,a):
        im=sitk.GetImageFromArray(np.asarray(a).reshape(native_shape));im.CopyInformation(mir_ref)
        sitk.WriteImage(im,str(path),True)
    save_nrrd(OUT/'MIR_final_prediction_eligible.nrrd',eligible.astype(np.uint8))
    num_idx=[int(np.argmin(np.abs(WN-v))) for v in (1626.,1630.,1634.)]
    den_idx=int(np.argmin(np.abs(WN-1466.)))
    assert len(set(num_idx))==3
    num=np.mean(np.stack([np.asarray(raw_cube[:,:,i].compute(),float) for i in num_idx]),axis=0)
    den=np.asarray(raw_cube[:,:,den_idx].compute(),float)
    offset=float(np.nanmax(np.where(np.isfinite(num),num,np.nan)))
    ratio_full=np.full((H,W),np.nan,np.float32)
    ratio_valid=measured&np.isfinite(num)&np.isfinite(den)&(np.abs(den-offset)>1e-12)
    # Suppress all-zero spectra at these four bands from the display background.
    ratio_valid &= (num!=0)|(den!=0)
    np.divide(num-offset,den-offset,out=ratio_full,where=ratio_valid)
    ratio_full[~np.isfinite(ratio_full)]=np.nan
    # Legacy ROI map preserves the exact domain and formula used in notebook/W3.
    ratio=np.full((H,W),np.nan,np.float32)
    np.divide(num-offset,den-offset,out=ratio,where=eligible&np.isfinite(num)&np.isfinite(den)&(np.abs(den-offset)>1e-12))
    ratio[~np.isfinite(ratio)]=np.nan
    np.save(OUT/'MIR_ratio_raw_offset.npy',ratio)
    np.save(OUT/'MIR_ratio_full_section_raw_offset.npy',ratio_full)
    save_nrrd(OUT/'MIR_ratio_full_section_raw_offset.nrrd',ratio_full)

    manifest=dict(sample=SAMPLE,cohort='deployment_inference_not_evaluation',model=model_class,folds=folds,model_kwargs=model_kwargs,checkpoint_sha256=checkpoint_hashes,checkpoint_paths=[str(p) for p in CHECKPOINTS],model_definition_sha256=model_source_hash,stride=STRIDE,patch_size=P,channels=C,shape=[H,W],native_shape=list(native_shape),pixel_size_um=float(sx_um),score_dtype='float32',score_layout='fold,tile,y,x',tile_count=len(coords),source_zarr=str(MIR_ZARR),source_info=str(MIR_INFO),source_reference=str(MIR_REF),source_tissue_mask=str(TISSUE_MASK_FILE),tissue_mask_sha256=sha256(TISSUE_MASK_FILE),tissue_metadata_file=str(TISSUE_METADATA_FILE),tissue_metadata_sha256=sha256(TISSUE_METADATA_FILE),w1_border_um=tissue_meta['border_um'],w1_reference_hash_matches=reference_hash_matches,w1_reference_reencoding_override=ALLOW_REFERENCE_REENCODING,preprocessing=prep_backend,baseline_parameters=bp,smoothing_parameters=sp,reader=reader_backend,pixel_alignment=alignment_check,context_policy='measured valid spectra across tile footprint; missing context standardized zero',reporting_domain='W1 MIR-only mask intersect measured valid spectra',requested_tissue_pixels=int(tissue.sum()),final_eligible_pixels=int(eligible.sum()),ratio_numerator_bands=WN[num_idx].tolist(),ratio_denominator_band=float(WN[den_idx]),ratio_offset=offset,archive_sha256={name:sha256(OUT/name) for name in ['patch_probabilities.npy','tile_coords_yx.npy','eligible_tissue_mask_on_MIR.npy','context_valid.npy','native_reference.nrrd','MIR_ratio_raw_offset.npy','MIR_ratio_full_section_raw_offset.npy','MIR_ratio_full_section_raw_offset.nrrd']})
    manifest['selective_preprocessing']=dict(row_block=ROW_BLOCK,max_read_pixels=MAX_READ_PIXELS,
        native_dask_chunks_total=total_chunks,native_dask_chunks_active=active_chunks,
        cpu_workers=N_WORKERS,preprocess_group=PREPROCESS_GROUP,preprocess_batch=PREPROCESS_BATCH,
        lazy_read_seconds=read_seconds,parallel_preprocessing_seconds=process_seconds,parity_check_seconds=check_seconds,parallel_serial_parity_checked=checked,octavvs_fallback_parity_checked=octavvs_checked,
        total_row_blocks=total_blocks,active_row_blocks=active_blocks,skipped_row_blocks=total_blocks-active_blocks,
        read_rectangles=len(read_plan),required_measured_context_spectra=candidate_count,
        actual_preprocessed_spectra=int(context_valid.sum()),read_rectangle_pixels=raw_read_pixels,
        cache_layout='full native grid; only required valid context spectra populated')
    manifest['training_preprocessing']=prep
    manifest['ratio_full_section_domain']='measured finite selected bands; zero band pairs excluded; prediction domain unchanged'
    write_json(OUT/'patch_archive_manifest.json',manifest)
    cache.flush()
    del cache
    if not KEEP_PREPROCESSED_CACHE and cache_path.exists():
        cache_path.unlink()
    write_json(OUT/'run_status.json',{'status':'success','sample':SAMPLE,'manifest_sha256':sha256(OUT/'patch_archive_manifest.json')})
    print('Archive complete:',OUT)

    return OUT


def recover_full_ratio_from_raw(src, m, eligible, legacy_ratio, native):
    """Older notebook archives lack full-field ratio; read four bands only.
    Verify same-index archived ROI ratios and spectral axis before displaying.
    Return None if the original source paths are no longer available.
    """
    if not m.get("source_zarr") or not m.get("source_info") or not (src/"wavenumbers_cm1.npy").is_file():return None
    zarr_path=Path(m["source_zarr"]);info_path=Path(m["source_info"])
    if not zarr_path.is_dir() or not info_path.is_file():return None
    from spatialmirif.io.ZarrSpectrumReader import ZarrSpectrumReader
    reader=ZarrSpectrumReader(zarr_path,info_path=info_path,pz=10.0,normalization="None",
                              pooling="None",image_normalization="None",spectral_selection="Nearest",tolerance=0.0)
    cube=reader.GetCube(lazy=True)
    if cube.ndim==4 and cube.shape[0]==1:cube=cube[0]
    axis=np.asarray(reader.GetXAxis(),float).reshape(-1)
    old_axis=np.load(src/"wavenumbers_cm1.npy",allow_pickle=False)
    np.testing.assert_allclose(axis,old_axis,rtol=0,atol=1e-5)
    assert tuple(cube.shape)==(*eligible.shape,len(axis))
    np.testing.assert_allclose(reader.GetSpacing()[:2],native.GetSpacing()[:2],rtol=0,atol=1e-6)
    num_idx=[int(np.argmin(np.abs(axis-v))) for v in m["ratio_numerator_bands"]]
    den_idx=int(np.argmin(np.abs(axis-m["ratio_denominator_band"])))
    np.testing.assert_allclose(axis[num_idx],m["ratio_numerator_bands"],atol=1e-5,rtol=0)
    np.testing.assert_allclose(axis[den_idx],m["ratio_denominator_band"],atol=1e-5,rtol=0)
    num=np.mean(np.stack([np.asarray(cube[:,:,i].compute(),float) for i in num_idx]),axis=0)
    den=np.asarray(cube[:,:,den_idx].compute(),float)
    offset=float(m["ratio_offset"])
    valid=np.isfinite(num)&np.isfinite(den)&(np.abs(den-offset)>1e-12)
    out=np.full(eligible.shape,np.nan,np.float32)
    np.divide(num-offset,den-offset,out=out,where=valid)
    out[~np.isfinite(out)]=np.nan
    common=eligible&np.isfinite(legacy_ratio)
    if not common.any():raise ValueError("No archived finite ROI ratios to verify original raw source")
    np.testing.assert_allclose(out[eligible],legacy_ratio[eligible],rtol=1e-5,atol=1e-6,equal_nan=True,
        err_msg="Raw source no longer matches archived ROI ratio; do not generate full-field display")
    measured=np.asarray(reader.GetMaskArray())
    if measured.ndim==3 and measured.shape[0]==1:measured=measured[0]
    assert measured.shape==eligible.shape and np.isin(measured,[0,1,255]).all()
    out[~measured.astype(bool)|((num==0)&(den==0))]=np.nan
    return out


def reconstruct_archive(archive, settings=None):
    """Reconstruct any completed W2 archive without loading Torch or the raw cube."""
    import SimpleITK as sitk
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    from scipy import ndimage as ndi

    r=_settings(DEFAULT_RECONSTRUCTION,settings or {})
    validate_reconstruction(r)
    src=Path(archive).expanduser().resolve()
    m=read_json(src/'patch_archive_manifest.json')
    status=read_json(src/'run_status.json')
    if status.get('status')!='success' or status.get('manifest_sha256')!=sha256(src/'patch_archive_manifest.json'):
        raise ValueError('Prediction archive not finalized or manifest changed')
    if r['verify_archive']:
        for name,expected in m['archive_sha256'].items():verify(src/name,expected)
    scores=np.load(src/'patch_probabilities.npy',mmap_mode='r',allow_pickle=False)
    coords=np.load(src/'tile_coords_yx.npy',allow_pickle=False)
    eligible=np.load(src/'eligible_tissue_mask_on_MIR.npy',allow_pickle=False).astype(bool)
    full_name='MIR_ratio_full_section_raw_offset.npy'
    ratio_domain=r['ratio_domain']
    native=sitk.ReadImage(str(src/'native_reference.nrrd'))
    ratio_source="archived"
    if ratio_domain=='full_measured' and full_name not in m['archive_sha256']:
        legacy=np.load(src/'MIR_ratio_raw_offset.npy',allow_pickle=False)
        ratio=recover_full_ratio_from_raw(src,m,eligible,legacy,native)
        if ratio is None:
            print('Older W2 archive has only ROI ratio and original raw paths are unavailable; using ROI display.')
            ratio_domain='eligible';ratio=legacy
        else:
            print('Recovered full measured-field ratio from four raw bands; no inference or preprocessing.')
            ratio_source="recovered_from_verified_raw_roi_ratio"
    else:
        ratio=np.load(src/(full_name if ratio_domain=='full_measured' else 'MIR_ratio_raw_offset.npy'),allow_pickle=False)
    assert scores.shape==(len(m['folds']),m['tile_count'],m['patch_size'],m['patch_size'])
    assert list(eligible.shape)==m['shape'] and ratio.shape==eligible.shape and eligible.any()
    sx,sy=np.asarray(native.GetSpacing()[:2])*1000
    pixel_area=float(sx*sy)
    methods=r['methods'];threshold=r['threshold'];radius=r['min_plaque_radius_um']
    tag=f"P{threshold:g}_R{radius:g}um_alpha{r['hann_alpha']:g}_floor{r['hann_floor']:g}"
    dest=src/'reconstructions'/('_'.join(methods)+'_'+tag+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    dest.mkdir(parents=True,exist_ok=False)
    write_json(dest/'reconstruction_status.json',{'status':'running'})
    def save_map(name,a):
        im=sitk.GetImageFromArray(np.asarray(a).reshape(m['native_shape']));im.CopyInformation(native)
        sitk.WriteImage(im,str(dest/(name+'.nrrd')),True)
    gray=plt.get_cmap('gray').copy();gray.set_bad('#b5b5b5')
    norm=PowerNorm(r['ratio_gamma'],vmin=r['ratio_limits'][0],vmax=r['ratio_limits'][1])
    def ratio_panel(ax,mask=None,title=''):
        ax.imshow(ratio,cmap=gray,norm=norm,interpolation='nearest')
        if mask is not None and mask.any():
            ax.contour(np.arange(-1,mask.shape[1]+1),np.arange(-1,mask.shape[0]+1),
                np.pad(mask,1).astype(float),levels=[.5],colors='cyan',linewidths=r['contour_linewidth'])
        ax.set_xlim(-.5,ratio.shape[1]-.5);ax.set_ylim(ratio.shape[0]-.5,-.5)
        ax.axis('off');ax.set_title(title)
    def save(fig,name):
        try:
            for ext in ('pdf','png'):fig.savefig(dest/f'{name}.{ext}',dpi=r['dpi'],bbox_inches='tight',facecolor='white')
            if r['show_figures']:plt.show()
        finally:plt.close(fig)
    save_map('MIR_ratio_display',ratio.astype(np.float32))
    band_title='Mean(' + ', '.join(f'{v:g}' for v in m['ratio_numerator_bands']) + ') / ' + f"{m['ratio_denominator_band']:g} cm⁻¹ (raw-offset)"
    fig,ax=plt.subplots(figsize=(8,11),layout='constrained')
    ratio_panel(ax,title=f"{m['sample']} | {band_title}\n{ratio_domain} display")
    save(fig,'MIR_ratio_image')
    combined,axes=plt.subplots(2,len(methods),figsize=(6*len(methods),12),squeeze=False,layout='constrained')
    rows=[]
    try:
        for j,method in enumerate(methods):
            prob,fold_maps,count=reconstruct(scores,coords,eligible,method,r['hann_floor'],r['max_order'],r['hann_alpha'])
            raw=eligible&(prob>=threshold)
            labels,n=ndi.label(raw,structure=np.ones((3,3),bool))
            sizes=np.bincount(labels.ravel(),minlength=n+1)
            keep=np.sqrt(sizes*pixel_area/np.pi)>=radius;keep[0]=False
            final=keep[labels]
            save_map(method+'_probability',prob.astype(np.float32))
            save_map(method+'_threshold_mask',raw.astype(np.uint8))
            save_map(method+'_filtered_plaque_mask',final.astype(np.uint8))
            area=float(final.sum()*pixel_area/1e6)
            rows.append(dict(method=method,threshold=threshold,min_radius_um=radius,eligible_pixels=int(eligible.sum()),
                threshold_pixels=int(raw.sum()),retained_pixels=int(final.sum()),retained_objects=int(keep.sum()),area_mm2=area))
            title=f'{method.capitalize()} | {keep.sum()} plaques | {area:.4f} mm²'
            im=axes[0,j].imshow(prob,vmin=0,vmax=1,cmap='viridis');axes[0,j].set_title(method.capitalize()+' probability')
            combined.colorbar(im,ax=axes[0,j],shrink=.65)
            ratio_panel(axes[1,j],final,title)
            individual,ax=plt.subplots(figsize=(8,11),layout='constrained')
            ratio_panel(ax,final,f"{m['sample']} | {title}\nP ≥ {threshold:g}, r ≥ {radius:g} µm")
            save(individual,method+'_MIR_ratio_cyan_predictions')
            del fold_maps,count
        for ax in axes.ravel():ax.axis('off')
        combined.suptitle(f"{m['sample']} | {band_title}\nP ≥ {threshold:g}, r ≥ {radius:g} µm")
        save(combined,'whole_MIR_ratio_prediction_comparison')
    finally:plt.close(combined)
    pd.DataFrame(rows).to_csv(dest/'reconstruction_summary.csv',index=False)
    write_json(dest/'reconstruction_settings.json',dict(source=str(src),source_manifest_sha256=sha256(src/'patch_archive_manifest.json'),
        methods=methods,hann_floor=r['hann_floor'],hann_alpha=r['hann_alpha'],max_order=r['max_order'],threshold=threshold,
        min_radius_um=radius,connectivity=8,ratio_limits=r['ratio_limits'],ratio_gamma=r['ratio_gamma'],
        ratio_domain_requested=r['ratio_domain'],ratio_domain_used=ratio_domain,ratio_source=ratio_source,contour_linewidth=r['contour_linewidth']))
    write_json(dest/'reconstruction_status.json',{'status':'success'})
    print(pd.DataFrame(rows).to_string(index=False))
    print('Reconstruction:',dest)
    return {'archive_dir':str(src),'reconstruction_dir':str(dest),'summary':rows}


class MIRWholeTissuePrediction:
    @classmethod
    def RunFromConfig(cls, config_json, *, reconstruct=True):
        cfg=read_config(config_json)
        # Match notebook deterministic inference settings without changing other users' defaults.
        import torch
        old=(torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic,
             torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        try:
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            if str(cfg['inference']['device']).startswith('cuda'):
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cudnn.allow_tf32=False
            archive=infer_from_config(cfg)
        finally:
            (torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic,
             torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)=old
        return reconstruct_archive(archive,cfg['reconstruction']) if reconstruct else {'archive_dir':str(archive)}

    @classmethod
    def ReconstructFromConfig(cls, archive_dir, config_json):
        return reconstruct_archive(archive_dir,read_config(config_json,reconstruct_only=True)['reconstruction'])


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config-json','--config',required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--check-inputs',action='store_true')
    mode.add_argument('--inference-only',action='store_true')
    mode.add_argument('--reconstruct-archive')
    a=ap.parse_args(argv)
    try:
        if a.check_inputs:
            c=read_config(a.config_json);print(json.dumps(c,indent=2,default=json_converter,allow_nan=False))
        elif a.reconstruct_archive:MIRWholeTissuePrediction.ReconstructFromConfig(a.reconstruct_archive,a.config_json)
        else:MIRWholeTissuePrediction.RunFromConfig(a.config_json,reconstruct=not a.inference_only)
    except Exception as e:
        print(f'ERROR ({type(e).__name__}): {e}',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
