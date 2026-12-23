"""Whole-section IF-guided model inference and MIR–IF plaque correspondence.

The IF labels are references, not model inputs. The existing MIRPredictions
inference primitives are reused without running its MIR-only tissue workflow.
All reports are on the same registered display grid and use native MIR counts.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from datetime import datetime

from ..config_io import load_config

PATH_KEYS = ['mir_zarr', 'mir_info', 'mir_reference_nrrd', 'if_display_nrrd', 'if_native_ids_nrrd', 'if_native_tissue_nrrd', 'if_mir_ids_nrrd', 'if_mir_tissue_nrrd', 'measured_mask_nrrd', 'protected_regions_nrrd', 'model_definition_py', 'model_wavenumbers_npy', 'preprocessing_metadata_json', 'checkpoints', 'output_root']
REUSE_KEYS = {'manifest_json': 'PREDICTION_MANIFEST_FILE', 'status_json': 'PREDICTION_STATUS_FILE', 'native_reference_nrrd': 'NATIVE_REFERENCE_FILE', 'eligibility_npy': 'PREDICTION_ELIGIBILITY_FILE', 'context_valid_npy': 'CONTEXT_VALID_FILE', 'patch_probabilities_npy': 'PATCH_PROBABILITIES_FILE', 'patch_coordinates_npy': 'PATCH_COORDINATES_FILE', 'wavenumbers_npy': 'WAVENUMBERS_FILE', 'preprocessed_cache_npy': 'PREPROCESSED_CACHE_FILE', 'ratio_nrrd': 'RATIO_IMAGE_FILE'}
DEFAULTS = {'inference': {'model_class': 'CapsuleAttentionUNet', 'trusted_model_files': False, 'device': 'auto', 'patch_size': 16, 'channels': 213, 'expected_pixel_size_um': 4.338395, 'stride': 8, 'batch_size': 64, 'cpu_workers': 8, 'row_block': 64, 'preprocess_batch': 256, 'preprocess_group': 8192, 'max_read_pixels': 32768, 'parity_check': True, 'check_octavvs_parity': True}, 'reconstruction': {'method': 'hann', 'max_order': 'ensemble_then_spatial', 'hann_alpha': 0.5, 'hann_floor': 0.001, 'threshold': 0.7, 'min_plaque_radius_um': 5.0, 'connectivity': 4, 'verify_archive': True}, 'analysis': {'min_reference_recovery': 0.5, 'min_match_iou': 0.1, 'if_pixel_size_um': 4.863, 'background_score_max': 0.15, 'background_radius_px': 3, 'background_count': 10, 'background_min_distance_px': 5, 'background_center_separation_px': 11, 'derivative_window': 11, 'derivative_polyorder': 3, 'neg2_block_rows': 32, 'neg2_display_percentile': 99.0, 'neg2_vlim': None, 'neg2_min_amide_area': 1e-12}, 'reports': {'tile_selection': 'all', 'tile_size': 160, 'min_tissue_fraction': 0.05, 'tile_ids': [], 'random_seed': 42, 'objects_per_page': 8, 'format': 'pdf', 'save_detail_files': False, 'save_nrrd': True, 'show_figures': False, 'dpi': 300, 'ratio_limits': (0.734044, 0.934044), 'ratio_gamma': 0.75, 'if_contrast_percentiles': (1.0, 99.5), 'if_gamma': 1.0, 'if_fixed_limits': None}}

def read_config(config_json):
    """Validate schema and resolve individual paths without opening image data."""
    import math
    file = Path(config_json).expanduser().resolve()
    raw = load_config(file)
    allowed = {"$schema_version", "sample_name", "prediction_mode", "paths", "reuse", *DEFAULTS}
    if raw.get("$schema_version") != 1 or set(raw) - allowed:
        raise ValueError("Invalid MIRIFValidation schema")
    sample = raw.get("sample_name")
    if not isinstance(sample, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sample):
        raise ValueError("Invalid sample_name")
    mode = raw.get("prediction_mode", "new")
    if mode not in ("new", "reuse"):
        raise ValueError("prediction_mode must be new or reuse")
    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a nonempty individual file path")
        return (file.parent / Path(value).expanduser()).resolve()
    def existing(value, name, directory=False):
        path = resolve(value)
        if not (path.is_dir() if directory else path.is_file()):
            raise FileNotFoundError(f"{name}: {path}")
        return path
    p = raw.get("paths")
    if not isinstance(p, dict) or set(p) - set(PATH_KEYS):
        raise ValueError("Invalid paths section")
    required = {"mir_reference_nrrd","if_display_nrrd","if_mir_ids_nrrd","if_mir_tissue_nrrd","measured_mask_nrrd","output_root"}
    model = {"mir_zarr","mir_info","model_definition_py","model_wavenumbers_npy","preprocessing_metadata_json","checkpoints"}
    if mode == "new": required |= model
    missing = {k for k in required if p.get(k) is None}
    if missing: raise ValueError(f"Missing input paths: {sorted(missing)}")
    paths = {}
    for k in PATH_KEYS:
        v = p.get(k)
        if v is None or (mode == "reuse" and k in model): paths[k] = None
        elif k == "output_root": paths[k] = resolve(v)
        elif k == "checkpoints":
            if not isinstance(v, list) or not v: raise ValueError("Provide checkpoint files")
            paths[k] = [existing(x,k) for x in v]
            if len(set(paths[k])) != len(paths[k]): raise ValueError("Duplicate checkpoints")
        else: paths[k] = existing(v,k,k=="mir_zarr")
    cfg = {"sample_name":sample,"prediction_mode":mode,"paths":paths}
    for group,default in DEFAULTS.items():
        supplied = raw.get(group,{})
        if not isinstance(supplied,dict) or set(supplied)-set(default):
            raise ValueError(f"Unknown settings in {group}")
        cfg[group] = {**default,**supplied}
    q,r,a,f = (cfg[k] for k in ("inference","reconstruction","analysis","reports"))
    for d,keys in [(q,("patch_size","channels","stride","batch_size","cpu_workers","row_block","preprocess_batch","preprocess_group","max_read_pixels")),
                   (a,("background_radius_px","background_count","background_min_distance_px","background_center_separation_px","derivative_window","derivative_polyorder","neg2_block_rows")),
                   (f,("tile_size","objects_per_page","dpi"))]:
        for k in keys:
            if type(d[k]) is not int or d[k] < (0 if k=="background_count" else 1): raise ValueError(f"Invalid {k}")
    for d,keys in [(q,("trusted_model_files","parity_check","check_octavvs_parity")),
                   (r,("verify_archive",)),(f,("save_detail_files","save_nrrd","show_figures"))]:
        for k in keys:
            if type(d[k]) is not bool: raise ValueError(f"{k} must be Boolean")
    def number(x,lo=None,hi=None):
        return type(x) in (float,int) and math.isfinite(x) and (lo is None or x>=lo) and (hi is None or x<=hi)
    for d,keys in [(r,("threshold","hann_floor")),(a,("min_reference_recovery","min_match_iou","background_score_max")),(f,("min_tissue_fraction",))]:
        for k in keys:
            if not number(d[k],0,1): raise ValueError(k)
    for d,keys in [(q,("expected_pixel_size_um",)),(r,("hann_alpha","min_plaque_radius_um")),(a,("neg2_display_percentile","neg2_min_amide_area")),(f,("ratio_gamma","if_gamma"))]:
        for k in keys:
            if not number(d[k],0): raise ValueError(k)
    if not (q["expected_pixel_size_um"]>0 and q["stride"]<=q["patch_size"] and q["channels"]>=3): raise ValueError("Invalid geometry")
    if not isinstance(q["model_class"],str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*",q["model_class"]):raise ValueError("Invalid model_class")
    if not isinstance(q["device"],str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?",q["device"]):raise ValueError("Invalid device")
    if mode=="new" and not q["trusted_model_files"]:raise ValueError("Set trusted_model_files=true only for verified model/checkpoints")
    if r["method"] not in ("mean","hann","max") or r["max_order"] not in ("ensemble_then_spatial","spatial_then_ensemble") or r["connectivity"] not in (4,8):raise ValueError("Invalid reconstruction")
    if not 0<r["threshold"]<1 or not 0<r["hann_floor"]<=1:raise ValueError("Invalid threshold/floor")
    if not (a["derivative_window"]%2==1 and 2<=a["derivative_polyorder"]<a["derivative_window"]<=q["channels"] and 0<a["neg2_display_percentile"]<=100):raise ValueError("Invalid derivative settings")
    for k in ("if_pixel_size_um","neg2_vlim"):
        if a[k] is not None and (not number(a[k],0) or a[k]==0):raise ValueError(k)
    if f["format"] not in ("pdf","png","both") or f["tile_selection"] not in ("all","random","ids"):raise ValueError("Invalid reporting mode")
    if not isinstance(f["tile_ids"],list) or any(type(v) is not int or v<1 for v in f["tile_ids"]):raise ValueError("tile_ids must be positive integers")
    if f["tile_selection"]=="ids" and not f["tile_ids"]:raise ValueError("tile_ids required")
    if not 1<=f["objects_per_page"]<=10 or type(f["random_seed"]) is not int or f["random_seed"]<0:raise ValueError("Invalid report pagination/seed")
    for k in ("ratio_limits","if_contrast_percentiles","if_fixed_limits"):
        v=f[k]
        if v is None and k=="if_fixed_limits":continue
        if not isinstance(v,(list,tuple)) or len(v)!=2 or not all(number(x) for x in v) or v[0]>=v[1]:raise ValueError(k)
    if not 0<=f["if_contrast_percentiles"][0]<f["if_contrast_percentiles"][1]<=100 or min(f["if_gamma"],f["ratio_gamma"])<=0:raise ValueError("Invalid display contrast")
    supplied=raw.get("reuse",{})
    if not isinstance(supplied,dict) or set(supplied)-({"files_json"}|set(REUSE_KEYS)):raise ValueError("Invalid reuse section")
    archive = {k:None for k in REUSE_KEYS}
    if mode=="reuse":
        record={}
        if supplied.get("files_json") is not None:
            record=json.loads(existing(supplied["files_json"],"files_json").read_text(encoding="utf-8"))
            if not isinstance(record,dict):raise ValueError("Invalid reuse file list")
        for key,alias in REUSE_KEYS.items():
            value=supplied.get(key) or record.get(alias)
            if value is None:raise ValueError(f"Missing archive file: {key}")
            archive[key]=existing(value,key)
    cfg["reuse"]=archive
    return cfg


def _run_section(cfg, output_root):
    """Run the notebook's numerical and rendering pipeline using local state.

    The implementation deliberately uses the same shared lazy inference kernel.
    Imports of plotting and heavy dependencies are delayed until actual execution.
    """
    from pathlib import Path
    from datetime import datetime
    import json, hashlib, math, re
    import numpy as np
    import pandas as pd
    import matplotlib
    if not cfg["reports"]["show_figures"]: matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm, Normalize
    from matplotlib.lines import Line2D
    from scipy import ndimage as ndi
    from scipy.signal import savgol_filter
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import SimpleITK as sitk


    SAMPLE=cfg["sample_name"]
    PREDICTION_MODE=cfg["prediction_mode"]
    MIR_ZARR=cfg['paths']['mir_zarr']
    MIR_INFO_FILE=cfg['paths']['mir_info']
    MIR_REFERENCE_FILE=cfg['paths']['mir_reference_nrrd']
    IF_DISPLAY_FILE=cfg['paths']['if_display_nrrd']
    IF_NATIVE_IDS_FILE=cfg['paths']['if_native_ids_nrrd']
    IF_NATIVE_TISSUE_FILE=cfg['paths']['if_native_tissue_nrrd']
    IF_MIR_IDS_FILE=cfg['paths']['if_mir_ids_nrrd']
    IF_MIR_TISSUE_FILE=cfg['paths']['if_mir_tissue_nrrd']
    IF_MEASURED_FILE=cfg['paths']['measured_mask_nrrd']
    IF_UNCERTAIN_MASK_FILE=cfg['paths']['protected_regions_nrrd']
    MODEL_DEFINITION_FILE=cfg['paths']['model_definition_py']
    MODEL_WAVENUMBERS_FILE=cfg['paths']['model_wavenumbers_npy']
    TRAINING_PREPROCESSING_FILE=cfg['paths']['preprocessing_metadata_json']
    CHECKPOINT_FILES=cfg['paths']['checkpoints']
    PREDICTION_MANIFEST_FILE=cfg['reuse']['manifest_json']
    PREDICTION_STATUS_FILE=cfg['reuse']['status_json']
    NATIVE_REFERENCE_FILE=cfg['reuse']['native_reference_nrrd']
    PREDICTION_ELIGIBILITY_FILE=cfg['reuse']['eligibility_npy']
    CONTEXT_VALID_FILE=cfg['reuse']['context_valid_npy']
    PATCH_PROBABILITIES_FILE=cfg['reuse']['patch_probabilities_npy']
    PATCH_COORDINATES_FILE=cfg['reuse']['patch_coordinates_npy']
    WAVENUMBERS_FILE=cfg['reuse']['wavenumbers_npy']
    PREPROCESSED_CACHE_FILE=cfg['reuse']['preprocessed_cache_npy']
    RATIO_IMAGE_FILE=cfg['reuse']['ratio_nrrd']
    MODEL_CLASS=cfg['inference']['model_class']
    TRUST_MODEL_FILES=cfg['inference']['trusted_model_files']
    DEVICE=cfg['inference']['device']
    PATCH_SIZE=cfg['inference']['patch_size']
    CHANNELS=cfg['inference']['channels']
    PIXEL_SIZE_UM=cfg['inference']['expected_pixel_size_um']
    STRIDE=cfg['inference']['stride']
    BATCH_SIZE=cfg['inference']['batch_size']
    CPU_WORKERS=cfg['inference']['cpu_workers']
    ROW_BLOCK=cfg['inference']['row_block']
    PREPROCESS_BATCH=cfg['inference']['preprocess_batch']
    PREPROCESS_GROUP=cfg['inference']['preprocess_group']
    MAX_READ_PIXELS=cfg['inference']['max_read_pixels']
    PARITY_CHECK=cfg['inference']['parity_check']
    CHECK_OCTAVVS_PARITY=cfg['inference']['check_octavvs_parity']
    METHOD=cfg['reconstruction']['method']
    MAX_ORDER=cfg['reconstruction']['max_order']
    HANN_ALPHA=cfg['reconstruction']['hann_alpha']
    HANN_FLOOR=cfg['reconstruction']['hann_floor']
    THRESHOLD=cfg['reconstruction']['threshold']
    INITIAL_RADIUS_UM=cfg['reconstruction']['min_plaque_radius_um']
    CONNECTIVITY=cfg['reconstruction']['connectivity']
    VERIFY_ARCHIVE=cfg['reconstruction']['verify_archive']
    MIN_REFERENCE_RECOVERY=cfg['analysis']['min_reference_recovery']
    MIN_MATCH_IOU=cfg['analysis']['min_match_iou']
    IF_PIXEL_SIZE_UM=cfg['analysis']['if_pixel_size_um']
    BACKGROUND_SCORE_MAX=cfg['analysis']['background_score_max']
    BACKGROUND_RADIUS=cfg['analysis']['background_radius_px']
    BACKGROUND_COUNT=cfg['analysis']['background_count']
    BACKGROUND_MIN_DISTANCE=cfg['analysis']['background_min_distance_px']
    BACKGROUND_CENTER_SEPARATION=cfg['analysis']['background_center_separation_px']
    DERIV_WINDOW=cfg['analysis']['derivative_window']
    DERIV_POLYORDER=cfg['analysis']['derivative_polyorder']
    NEG2_BLOCK_ROWS=cfg['analysis']['neg2_block_rows']
    NEG2_DISPLAY_PERCENTILE=cfg['analysis']['neg2_display_percentile']
    NEG2_VLIM=cfg['analysis']['neg2_vlim']
    NEG2_MIN_AMIDE_AREA=cfg['analysis']['neg2_min_amide_area']
    TILE_SELECTION=cfg['reports']['tile_selection']
    TILE_SIZE=cfg['reports']['tile_size']
    MIN_TISSUE_FRACTION=cfg['reports']['min_tissue_fraction']
    TILES_TO_RUN=cfg['reports']['tile_ids']
    RANDOM_SEED=cfg['reports']['random_seed']
    OBJECTS_PER_PAGE=cfg['reports']['objects_per_page']
    REPORT_FORMAT=cfg['reports']['format']
    SAVE_DETAIL_FILES=cfg['reports']['save_detail_files']
    SAVE_NRRD=cfg['reports']['save_nrrd']
    SHOW=cfg['reports']['show_figures']
    DPI=cfg['reports']['dpi']
    RATIO_LIMITS=cfg['reports']['ratio_limits']
    RATIO_GAMMA=cfg['reports']['ratio_gamma']
    IF_CONTRAST_PERCENTILES=cfg['reports']['if_contrast_percentiles']
    IF_GAMMA=cfg['reports']['if_gamma']
    IF_FIXED_LIMITS=cfg['reports']['if_fixed_limits']
    EVALUATION_COHORT='descriptive_not_independent'
    RATIO_FORMULA='raw_offset'
    RATIO_MODE='mean_1626_1634'
    RATIO_DENOMINATOR=(1466.0,)
    NEG2_BANDS_CM1=(1626.0, 1630.0, 1634.0)
    NEG2_AMIDE_I=(1600.0, 1700.0)
    SKIP_EMPTY_SMALL_REPORT=True
    SAVE_PDF=REPORT_FORMAT in ("pdf","both")
    SAVE_PNG=REPORT_FORMAT in ("png","both")
    def tag(x): return np.format_float_positional(float(x),precision=12,trim='-').replace('.','p')
    METHOD_LABEL=METHOD.capitalize() + (f' α={HANN_ALPHA:g}, floor={HANN_FLOOR:g}' if METHOD=='hann' else (f' ({MAX_ORDER})' if METHOD=='max' else ''))
    METHOD_TAG=METHOD+(f'_alpha{tag(HANN_ALPHA)}_floor{tag(HANN_FLOOR)}' if METHOD=='hann' else (f'_{MAX_ORDER}' if METHOD=='max' else ''))
    RUN_TAG=f'{MODEL_CLASS}_{METHOD_TAG}_P{tag(THRESHOLD*100)}_R{tag(INITIAL_RADIUS_UM)}um_IFtile{TILE_SIZE}_C{CONNECTIVITY}_WholeRatioCrops_Neg2Norm'
    OUT=output_root

    print("Output:", OUT)

    def digest(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()
    def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
    def save_json(path,obj):
        tmp=Path(path).with_suffix(Path(path).suffix+'.tmp')
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
    def need(path,name,folder=False):
        if path is None or not (Path(path).is_dir() if folder else Path(path).is_file()):
            raise FileNotFoundError(f'{name}: provide the exact input path: {path}')
        return Path(path).resolve()
    source_inputs={'MIR_reference':MIR_REFERENCE_FILE,'IF_MIR_IDs':IF_MIR_IDS_FILE,'IF_MIR_tissue':IF_MIR_TISSUE_FILE,
                   'IF_W3_measured':IF_MEASURED_FILE,'IF_display':IF_DISPLAY_FILE}
    for k,v in [('IF_original_IDs',IF_NATIVE_IDS_FILE),('IF_native_tissue',IF_NATIVE_TISSUE_FILE),('IF_uncertain',IF_UNCERTAIN_MASK_FILE)]:
        if v is not None:source_inputs[k]=v
    source_inputs={k:need(v,k) for k,v in source_inputs.items()}
    if PREDICTION_MODE=='new':
        need(MIR_ZARR,'raw Zarr',True)
        for k,v in [('MIR_INFO',MIR_INFO_FILE),('model_definition',MODEL_DEFINITION_FILE),
                    ('training_wavenumbers',MODEL_WAVENUMBERS_FILE),('training_preprocessing',TRAINING_PREPROCESSING_FILE),
                    *[(f'checkpoint_{i+1}',p) for i,p in enumerate(CHECKPOINT_FILES)]]:source_inputs[k]=need(v,k)
        if not TRUST_MODEL_FILES:raise ValueError('Verify your own architecture and checkpoints before setting TRUST_MODEL_FILES=True')
        import torch
        if DEVICE=='auto': DEVICE='cuda:0' if torch.cuda.is_available() else 'cpu'
        if DEVICE.startswith('cuda') and not torch.cuda.is_available():
            print('CUDA unavailable; falling back to CPU.'); DEVICE='cpu'
        print('Inference device:',DEVICE)
    source_hashes={k:digest(v) for k,v in source_inputs.items()}
    source_ref=sitk.ReadImage(str(MIR_REFERENCE_FILE))
    native_shape=list(sitk.GetArrayViewFromImage(source_ref).shape)
    if len(native_shape)==3 and native_shape[0]==1:H,W=native_shape[1:]
    elif len(native_shape)==2:H,W=native_shape
    else:raise ValueError('MIR reference must be 2D/singleton-z')
    def on_source_grid(path):
        im=sitk.ReadImage(str(path))
        if im.GetSize()!=source_ref.GetSize() or im.GetDimension()!=source_ref.GetDimension():raise ValueError(f'Native grid size mismatch: {path}')
        for getter in ('GetSpacing','GetOrigin','GetDirection'):
            np.testing.assert_allclose(getattr(im,getter)(),getattr(source_ref,getter)(),rtol=0,atol=1e-6,err_msg=str(path))
        a=sitk.GetArrayFromImage(im).reshape(H,W)
        if not np.isin(a,[0,1,255]).all():raise ValueError(f'Expected binary mask: {path}')
        return a>0
    projected_tissue=on_source_grid(IF_MIR_TISSUE_FILE)
    w3_measured=on_source_grid(IF_MEASURED_FILE)
    requested=projected_tissue&w3_measured
    assert requested.any()
    sx_um,sy_um=np.asarray(source_ref.GetSpacing()[:2],float)*1000
    np.testing.assert_allclose([sx_um,sy_um],PIXEL_SIZE_UM,rtol=1e-5,atol=1e-6)
    print(f'IF-derived tissue: {projected_tissue.sum():,} pixels | requested measured tissue: {requested.sum():,} pixels | area {requested.sum()*sx_um*sy_um/1e6:.4f} mm²')
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'run_status.json').write_text(json.dumps({'status':'running'}))
    TILE_DIR=OUT/'tile_reports';TILE_DIR.mkdir()

    # Internal inference functions only, not a separate workflow execution or pre-existing W2 outputs.
    from spatialmirif.workflows.MIRPredictions.MIRWholeTissuePrediction import (
        infer_from_config,read_config as read_engine_config,reconstruct,write_json
    )
    if PREDICTION_MODE=='new':
        contract=OUT/'input_contract';contract.mkdir()
        requested_file=contract/'IF_projected_measured_tissue.nrrd'
        im=sitk.GetImageFromArray(requested.astype(np.uint8).reshape(native_shape));im.CopyInformation(source_ref)
        sitk.WriteImage(im,str(requested_file),True)
        meta_file=contract/'IF_tissue_input_contract.json'
        meta=dict(status='success',sample=SAMPLE,source_image=str(MIR_REFERENCE_FILE),
            source_image_sha256=source_hashes['MIR_reference'],
            geometry=dict(unit='mm',shape_yx=[H,W],native_shape=native_shape,spacing=list(source_ref.GetSpacing()),
                          origin=list(source_ref.GetOrigin()),direction=list(source_ref.GetDirection())),
            mask_sha256=digest(requested_file),counts={'final':int(requested.sum())},
            final_tissue_area_mm2=float(requested.sum()*sx_um*sy_um/1e6),
            border_um=None, # no new erosion; existing W3 IF tissue already curated
            tissue_source='MIRIFDatasetPreparation/MIRPatchDataset',
            input_IF_projected_tissue=str(IF_MIR_TISSUE_FILE),input_IF_projected_tissue_sha256=source_hashes['IF_MIR_tissue'],
            input_W3_measured=str(IF_MEASURED_FILE),input_W3_measured_sha256=source_hashes['IF_W3_measured'],
            additional_border_applied=False)
        save_json(meta_file,meta)
        cfg=dict(sample_name=SAMPLE,paths=dict(mir_zarr=str(Path(MIR_ZARR).resolve()),mir_info=str(source_inputs['MIR_INFO']),
            mir_reference_nrrd=str(source_inputs['MIR_reference']),tissue_mask_nrrd=str(requested_file.resolve()),
            tissue_metadata_json=str(meta_file.resolve()),model_definition_py=str(source_inputs['model_definition']),
            model_wavenumbers_npy=str(source_inputs['training_wavenumbers']),preprocessing_metadata_json=str(source_inputs['training_preprocessing']),
            checkpoints=[str(Path(f).resolve()) for f in CHECKPOINT_FILES],output_root=str((OUT/'prediction_archive').resolve())),
            inference=dict(model_class=MODEL_CLASS,trusted_model_files=TRUST_MODEL_FILES,patch_size=PATCH_SIZE,channels=CHANNELS,
            expected_pixel_size_um=PIXEL_SIZE_UM,stride=STRIDE,device=DEVICE,batch_size=BATCH_SIZE,row_block=ROW_BLOCK,
            preprocess_batch=PREPROCESS_BATCH,cpu_workers=CPU_WORKERS,preprocess_group=PREPROCESS_GROUP,max_read_pixels=MAX_READ_PIXELS,
            keep_preprocessed_cache=True,exclude_all_zero_spectra=True,allow_reference_reencoding=False,
            parity_check=PARITY_CHECK,check_octavvs_parity=CHECK_OCTAVVS_PARITY),
            reconstruction=dict(methods=[METHOD],threshold=THRESHOLD,hann_alpha=HANN_ALPHA,hann_floor=HANN_FLOOR,
            max_order=MAX_ORDER,min_plaque_radius_um=INITIAL_RADIUS_UM,ratio_limits=list(RATIO_LIMITS),ratio_gamma=RATIO_GAMMA,
            show_figures=False,dpi=DPI))
        cfg['$schema_version']=1
        config_file=contract/'inference_engine_config.json';save_json(config_file,cfg)
        engine_cfg=read_engine_config(config_file)
        if engine_cfg['preprocessing']['baseline_method']!='AsLS' or engine_cfg['preprocessing']['smoothing_method']!='SavitzkyGolay':
            raise ValueError('This validation report requires training AsLS + Savitzky–Golay preprocessing.')
        import torch
        old=(torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic,torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        try:
            torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            if DEVICE.startswith('cuda'):
                torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            archive=Path(infer_from_config(engine_cfg))
        finally:
            torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic,torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=old
        PREDICTION_MANIFEST_FILE=archive/'patch_archive_manifest.json'
        PREDICTION_STATUS_FILE=archive/'run_status.json'
        NATIVE_REFERENCE_FILE=archive/'native_reference.nrrd'
        PREDICTION_ELIGIBILITY_FILE=archive/'eligible_tissue_mask_on_MIR.npy'
        CONTEXT_VALID_FILE=archive/'context_valid.npy'
        PATCH_PROBABILITIES_FILE=archive/'patch_probabilities.npy'
        PATCH_COORDINATES_FILE=archive/'tile_coords_yx.npy'
        WAVENUMBERS_FILE=archive/'wavenumbers_cm1.npy'
        PREPROCESSED_CACHE_FILE=archive/'_preprocessed_context_cache.npy'
        RATIO_IMAGE_FILE=archive/'MIR_ratio_full_section_raw_offset.nrrd'
        # Shared backend currently hardcodes MIR-only provenance. Replace it for this
        # NEW archive before publication/reuse; never edit a previously completed archive.
        m=load_json(PREDICTION_MANIFEST_FILE)
        write_json(PREDICTION_STATUS_FILE,{'status':'finalizing_IF_provenance','sample':SAMPLE})
        m['cohort']='IF_guided_section_correspondence'
        m['reporting_domain']='IF-derived projected tissue AND W3 measured mask AND raw-reader measured/finite spectra'
        m['tissue_source']='MIRIFDatasetPreparation/MIRPatchDataset'
        m['IF_source_hashes']={k:source_hashes[k] for k in ('MIR_reference','IF_MIR_tissue','IF_W3_measured')}
        m['validation_inference_contract']=str(meta_file)
        m['additional_border_applied']=False
        m['requested_IF_pixels']=int(requested.sum())
        for k in ('w1_border_um','w1_reference_hash_matches','w1_reference_reencoding_override'):m.pop(k,None)
        for key in ('wavenumbers_cm1.npy','_preprocessed_context_cache.npy'):
            m['archive_sha256'][key]=digest(archive/key)
        write_json(PREDICTION_MANIFEST_FILE,m)
        write_json(PREDICTION_STATUS_FILE,{'status':'success','sample':SAMPLE,'manifest_sha256':digest(PREDICTION_MANIFEST_FILE)})
    # In both modes verify the individual archive inputs, regardless of their location.
    archive_inputs={'manifest':PREDICTION_MANIFEST_FILE,'status':PREDICTION_STATUS_FILE,
        'native_reference.nrrd':NATIVE_REFERENCE_FILE,'eligible_tissue_mask_on_MIR.npy':PREDICTION_ELIGIBILITY_FILE,
        'context_valid.npy':CONTEXT_VALID_FILE,'patch_probabilities.npy':PATCH_PROBABILITIES_FILE,
        'tile_coords_yx.npy':PATCH_COORDINATES_FILE,'wavenumbers_cm1.npy':WAVENUMBERS_FILE,
        '_preprocessed_context_cache.npy':PREPROCESSED_CACHE_FILE,'MIR_ratio_full_section_raw_offset.nrrd':RATIO_IMAGE_FILE}
    archive_inputs={k:need(v,k) for k,v in archive_inputs.items()}
    m=load_json(PREDICTION_MANIFEST_FILE);status=load_json(PREDICTION_STATUS_FILE);manifest_hash=digest(PREDICTION_MANIFEST_FILE)
    assert status['status']=='success' and status['manifest_sha256']==manifest_hash and m['sample']==SAMPLE
    assert m['cohort']=='IF_guided_section_correspondence', 'Supply this notebook\'s IF-derived archive, not MIR-only W2'
    assert m['model']==MODEL_CLASS and int(m['stride'])==STRIDE and int(m['patch_size'])==PATCH_SIZE and int(m['channels'])==CHANNELS
    for k in ('MIR_reference','IF_MIR_tissue','IF_W3_measured'):
        if m['IF_source_hashes'][k]!=source_hashes[k]:raise ValueError(f'Changed section/domain input: {k}; use new prediction')
    if VERIFY_ARCHIVE:
        for key,path in archive_inputs.items():
            if key in ('manifest','status'):continue
            if digest(path)!=m['archive_sha256'].get(key):raise ValueError(f'Archive hash mismatch: {key}')
    reuse_config={k:str(v) for k,v in zip(
        ['PREDICTION_MANIFEST_FILE','PREDICTION_STATUS_FILE','NATIVE_REFERENCE_FILE','PREDICTION_ELIGIBILITY_FILE',
         'CONTEXT_VALID_FILE','PATCH_PROBABILITIES_FILE','PATCH_COORDINATES_FILE','WAVENUMBERS_FILE','PREPROCESSED_CACHE_FILE','RATIO_IMAGE_FILE'],
        [PREDICTION_MANIFEST_FILE,PREDICTION_STATUS_FILE,NATIVE_REFERENCE_FILE,PREDICTION_ELIGIBILITY_FILE,
         CONTEXT_VALID_FILE,PATCH_PROBABILITIES_FILE,PATCH_COORDINATES_FILE,WAVENUMBERS_FILE,PREPROCESSED_CACHE_FILE,RATIO_IMAGE_FILE])}
    save_json(OUT/'reuse_individual_files.json',reuse_config)
    print('Archive ready. For reuse, set prediction_mode="reuse" and reuse.files_json to:',OUT/'reuse_individual_files.json')

    def load_registered_2d(path, label):
        """Read 2D image or collapse a singleton spatial axis from a 3D NRRD.

        SITK Extract retains the remaining physical origin/spacing/direction;
        never squeeze a non-singleton axis or interpret a spectral cube as 2D.
        """
        img = sitk.ReadImage(str(path))
        print(f'{label}: dimension={img.GetDimension()}, size={img.GetSize()}, '
              f'components={img.GetNumberOfComponentsPerPixel()}')
        if img.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError(f'{label}: multi-component image is not a grayscale reference')
        if img.GetDimension() == 2:
            return img
        if img.GetDimension() == 3:
            singleton_axes = [i for i, sz in enumerate(img.GetSize()) if sz == 1]
            if len(singleton_axes) != 1:
                raise ValueError(
                    f'{label} is a 3D image with size {img.GetSize()} and no unique '
                    'singleton axis. This could be a true volume or hyperspectral cube; '
                    'do not arbitrarily select a plane. Inspect its axes first.')
            axis = singleton_axes[0]
            extract_size = list(img.GetSize())
            extract_size[axis] = 0  # SimpleITK removes this spatial dimension
            extract_index = [0, 0, 0]
            img2 = sitk.Extract(img, extract_size, extract_index,
                                sitk.ExtractImageFilter.DIRECTIONCOLLAPSETOSUBMATRIX)
            print(f'  -> collapsed singleton axis {axis}; 2D size={img2.GetSize()}')
            return img2
        raise ValueError(f'{label}: expected 2D or singleton 3D image, got {img.GetDimension()}D')



    def grid_equal(a,b):
        return a.GetSize()==b.GetSize() and all(np.allclose(getattr(a,k)(),getattr(b,k)(),rtol=0,atol=1e-6) for k in ('GetSpacing','GetOrigin','GetDirection'))
    ref=sitk.ReadImage(str(NATIVE_REFERENCE_FILE));mir_ref=load_registered_2d(NATIVE_REFERENCE_FILE,'native MIR grid')
    H,W=tuple(reversed(mir_ref.GetSize()))
    sx,sy=np.asarray(mir_ref.GetSpacing())*1000
    assert np.allclose([sx,sy],float(m['pixel_size_um']),rtol=1e-5), 'Expected physical units mm'
    pixel_area=float(sx*sy)
    def native_read(path):
        im=load_registered_2d(path,str(path))
        if not grid_equal(im,mir_ref):raise ValueError(f'MIR grid mismatch: {path}')
        return sitk.GetArrayFromImage(im)
    def binary_native(path):
        a=native_read(path)
        if not np.isin(a,[0,1,255]).all():raise ValueError(f'Nonbinary: {path}')
        return a>0
    def read_bool(path):
        a=np.load(path,allow_pickle=False)
        if a.shape!=(H,W) or not np.isin(a,[0,1]).all():raise ValueError(str(path))
        return a.astype(bool)
    eligible=read_bool(PREDICTION_ELIGIBILITY_FILE);context=read_bool(CONTEXT_VALID_FILE)
    assert eligible.any() and np.all(context[eligible])
    assert np.all(~eligible|requested), 'Archive exceeds the original IF-derived inference domain'
    scores=np.load(PATCH_PROBABILITIES_FILE,mmap_mode='r',allow_pickle=False)
    coords=np.load(PATCH_COORDINATES_FILE,allow_pickle=False)
    assert tuple(scores.shape)==(len(m['folds']),int(m['tile_count']),PATCH_SIZE,PATCH_SIZE)
    assert coords.shape==(scores.shape[1],2)
    prob,fold_maps,overlap_count=reconstruct(scores,coords,eligible,METHOD,HANN_FLOOR,MAX_ORDER,HANN_ALPHA)
    del scores,fold_maps,overlap_count
    assert np.isfinite(prob[eligible]).all() and np.isnan(prob[~eligible]).all()
    assert ((prob[eligible]>=0)&(prob[eligible]<=1)).all()
    probability_source=str(OUT/f'{METHOD}_probability.nrrd')
    pim=sitk.GetImageFromArray(prob.reshape(tuple(reversed(ref.GetSize()))));pim.CopyInformation(ref)
    if SAVE_NRRD: sitk.WriteImage(pim,probability_source,True)
    else: probability_source=None
    print('Selected method:',METHOD_LABEL,'| threshold:',THRESHOLD)
    ratio=native_read(RATIO_IMAGE_FILE).astype(np.float32)
    ids_native_full=native_read(IF_MIR_IDS_FILE)
    assert np.issubdtype(ids_native_full.dtype,np.integer) and (ids_native_full>=0).all()
    ids_native_full=ids_native_full.astype(np.int64)
    if_tissue_mir=binary_native(IF_MIR_TISSUE_FILE)
    uncertain=binary_native(IF_UNCERTAIN_MASK_FILE) if IF_UNCERTAIN_MASK_FILE else np.zeros((H,W),bool)
    covered=eligible&if_tissue_mir
    assert covered.any()
    IF_COVERAGE=float(covered.sum()/if_tissue_mir.sum())
    print(f'IF tissue covered by MIR prediction: {IF_COVERAGE:.1%}')
    if IF_COVERAGE<.95:print('WARNING: incomplete measured coverage; analyses exclude unmeasured/invalid regions and report partial plaques.')
    if_ref=load_registered_2d(IF_DISPLAY_FILE,'aligned IF display')
    if_image=sitk.GetArrayFromImage(if_ref).astype(np.float32)
    if IF_PIXEL_SIZE_UM is not None:
        assert np.allclose(np.array(if_ref.GetSpacing())*1000,IF_PIXEL_SIZE_UM,rtol=.1), 'Verify IF spacing or set expected IF_PIXEL_SIZE_UM'
    ident=sitk.Transform(2,sitk.sitkIdentity)
    def project_image(img,target,pixel_type=sitk.sitkFloat32,default=0):
        return sitk.GetArrayFromImage(sitk.Resample(img,target,ident,sitk.sitkNearestNeighbor,float(default),pixel_type))
    def mir_array_image(a):
        im=sitk.GetImageFromArray(np.asarray(a));im.CopyInformation(mir_ref);return im
    if IF_NATIVE_IDS_FILE is not None:
        ir=load_registered_2d(IF_NATIVE_IDS_FILE,'original accepted IF IDs')
        if not grid_equal(ir,if_ref):raise ValueError('Native IF IDs do not share the IF display grid')
        ia=sitk.GetArrayFromImage(ir)
        if not np.issubdtype(ia.dtype,np.integer) or (ia<0).any():raise ValueError('IF IDs must be integer labels')
        projected=project_image(ir,mir_ref,sitk.sitkUInt32)
        if np.any((projected!=ids_native_full)&covered):raise ValueError('Original IF IDs disagree with supplied projected MIR IDs in common tissue; verify corresponding run/registration')
        if_ids_display=ia
    else:
        if_ids_display=project_image(mir_array_image(ids_native_full.astype(np.uint32)),if_ref,sitk.sitkUInt32)
        print('Using back-projected W3 IDs for green contours (supply original IF IDs for exact native contours).')
    accepted_if=if_ids_display>0
    if IF_NATIVE_TISSUE_FILE is not None:
        ti=load_registered_2d(IF_NATIVE_TISSUE_FILE,'native IF tissue')
        if not grid_equal(ti,if_ref):raise ValueError('Native IF tissue does not share the IF display grid')
        ta=sitk.GetArrayFromImage(ti)
        if not np.isin(ta,[0,1,255]).all():raise ValueError('IF tissue must be binary')
        tissue_if=ta>0
    else:tissue_if=project_image(mir_array_image(if_tissue_mir.astype(np.uint8)),if_ref)>0.5
    raw_pred=eligible&(prob>=THRESHOLD)
    component_ids,_=ndi.label(raw_pred,structure=ndi.generate_binary_structure(2,1 if CONNECTIVITY==4 else 2))
    counts=np.bincount(component_ids.ravel())
    keep=counts*pixel_area>=np.pi*INITIAL_RADIUS_UM**2;keep[0]=False
    pred_mir=keep[component_ids];small_mir=raw_pred&~pred_mir
    coverage_if=project_image(mir_array_image(covered.astype(np.uint8)),if_ref)>0.5
    pred_if=(project_image(mir_array_image(pred_mir.astype(np.uint8)),if_ref)>0.5)&coverage_if
    assert coverage_if.any()
    prep_cube=np.load(PREPROCESSED_CACHE_FILE,mmap_mode='r',allow_pickle=False)
    wn=np.load(WAVENUMBERS_FILE,allow_pickle=False).astype(float)
    assert prep_cube.shape==(H,W,len(wn))
    num_idx=np.array([np.argmin(abs(wn-v)) for v in m['ratio_numerator_bands']])
    den_idx=np.array([np.argmin(abs(wn-m['ratio_denominator_band']))])
    offset=float(m['ratio_offset'])
    print('Ratio actual bands:',wn[num_idx],wn[den_idx],'| common pixels:',covered.sum())
    def native_nrrd(a,name,dtype):
        im=sitk.GetImageFromArray(np.asarray(a,dtype=dtype).reshape(tuple(reversed(ref.GetSize()))));im.CopyInformation(ref)
        if SAVE_NRRD: sitk.WriteImage(im,str(OUT/f'{RUN_TAG}_{name}.nrrd'),True)
    if SAVE_DETAIL_FILES: native_nrrd(ratio,'MIR_ratio',np.float32)
    native_nrrd(pred_mir,'Retained_plaque_mask',np.uint8)
    native_nrrd(small_mir,'Rejected_small_plaque_mask',np.uint8)
    if SAVE_DETAIL_FILES: native_nrrd(covered,'Common_IF_MIR_evaluation_mask',np.uint8)

    common=covered;ids=ids_native_full;retained=pred_mir;small=small_mir
    n=int(component_ids.max());radii=np.sqrt(counts*pixel_area/np.pi)
    def positive_counts(a,mask=None):
        v=a.ravel() if mask is None else a[mask]
        k,c=np.unique(v[v>0],return_counts=True)
        return {int(i):int(j) for i,j in zip(k,c)}
    R=positive_counts(ids);RC=positive_counts(ids,common)
    PC=np.bincount(component_ids[common],minlength=n+1)
    ref_records=[dict(if_id=i,pixels_full=k,pixels_covered=RC.get(i,0),coverage=RC.get(i,0)/k,
                      radius_um=np.sqrt(k*pixel_area/np.pi),area_um2=k*pixel_area,
                      coverage_status='complete' if RC.get(i,0)==k else ('partial' if RC.get(i,0) else 'outside'))
                 for i,k in R.items()]
    pred_records=[dict(pred_id=j,pixels_full=int(counts[j]),pixels_covered=int(PC[j]),coverage=float(PC[j]/counts[j]),
                       radius_um=float(radii[j]),area_um2=float(counts[j]*pixel_area),kind='retained' if keep[j] else 'small',
                       coverage_status='complete' if PC[j]==counts[j] else ('partial' if PC[j] else 'outside'))
                  for j in range(1,n+1)]
    rf=pd.DataFrame(ref_records,columns=['if_id','pixels_full','pixels_covered','coverage','radius_um','area_um2','coverage_status'])
    pf=pd.DataFrame(pred_records,columns=['pred_id','pixels_full','pixels_covered','coverage','radius_um','area_um2','kind','coverage_status'])
    rf=rf.astype({'if_id':'int64','pixels_full':'int64','pixels_covered':'int64','radius_um':'float64'})
    pf=pf.astype({'pred_id':'int64','pixels_full':'int64','pixels_covered':'int64','radius_um':'float64'})
    ov=common&(ids>0)&raw_pred
    pairs,overlap_counts=np.unique(np.column_stack([ids[ov],component_ids[ov]]),axis=0,return_counts=True)
    edges=[]
    for (i,j),k in zip(pairs,overlap_counts):
        i,j,k=int(i),int(j),int(k)
        rec=k/RC[i];pur=k/PC[j];iou=k/(RC[i]+PC[j]-k)
        complete=RC[i]==R[i] and PC[j]==counts[j]
        edges.append(dict(if_id=i,pred_id=j,overlap_pixels=k,reference_recovery=rec,prediction_overlap_fraction=pur,
                          iou=iou,kind='retained' if keep[j] else 'small',complete_both=complete,
                          eligible_pair=bool(keep[j] and complete and rec>=MIN_REFERENCE_RECOVERY and iou>=MIN_MATCH_IOU)))
    ef=pd.DataFrame(edges,columns=['if_id','pred_id','overlap_pixels','reference_recovery','prediction_overlap_fraction','iou','kind','complete_both','eligible_pair'])
    ef=ef.astype({'if_id':'int64','pred_id':'int64','eligible_pair':'bool','iou':'float64','overlap_pixels':'int64','reference_recovery':'float64'})
    def one_to_one(edges):
        # Sparse connected subgraphs: cardinality first, then total IoU.
        q=edges.loc[edges.eligible_pair]
        if q.empty:return set()
        rr=np.sort(q.if_id.unique());pp=np.sort(q.pred_id.unique())
        ri={v:i for i,v in enumerate(rr)};pi={v:i+len(rr) for i,v in enumerate(pp)}
        a=np.array([ri[v] for v in q.if_id]);b=np.array([pi[v] for v in q.pred_id])
        g=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(rr)+len(pp),)*2).tocsr()
        _,labels=connected_components(g,directed=False)
        out=set()
        for c in np.unique(labels[a]):
            sub=q.loc[labels[a]==c];r=np.sort(sub.if_id.unique());p=np.sort(sub.pred_id.unique())
            ix={v:i for i,v in enumerate(r)};jx={v:i for i,v in enumerate(p)}
            score=np.zeros((len(r),len(p)))
            for v in sub.itertuples():score[ix[v.if_id],jx[v.pred_id]]=min(len(r),len(p))+1+v.iou
            ii,jj=linear_sum_assignment(score,maximize=True)
            out.update((int(r[i]),int(p[j])) for i,j in zip(ii,jj) if score[i,j]>0)
        return out
    matched=one_to_one(ef)
    ef['matched']=np.asarray([(i,j) in matched for i,j in zip(ef.if_id,ef.pred_id)],dtype=bool)
    pairs_df=ef.loc[ef.matched].copy()
    ref_match={i:j for i,j in matched};pred_match={j:i for i,j in matched}
    rf['matched_pred_id']=rf.if_id.map(ref_match).astype('Int64')
    pf['matched_if_id']=pf.pred_id.map(pred_match).astype('Int64')
    rf['status']=np.where(rf.coverage_status.ne('complete'),rf.coverage_status,np.where(rf.matched_pred_id.notna(),'matched','unmatched_IF'))
    pf['status']=np.where(pf.kind.eq('small'),'small',np.where(pf.coverage_status.ne('complete'),pf.coverage_status,np.where(pf.matched_if_id.notna(),'matched','unmatched_MIR')))
    # Summed positive pixel recovery and largest single component recovery are independent of assignment.
    ret_edges=ef.loc[ef.kind.eq('retained')]
    recovered=ret_edges.groupby('if_id').overlap_pixels.sum().to_dict()
    max_recovered=ret_edges.groupby('if_id').reference_recovery.max().to_dict()
    rf['pixel_recovery']=np.asarray([recovered.get(i,0)/k if k else np.nan for i,k in zip(rf.if_id,rf.pixels_covered)],dtype=float)
    rf['largest_connected_recovery']=rf.if_id.map(max_recovered).fillna(0.).where(rf.pixels_covered.gt(0))
    rf['n_overlapping_retained']=rf.if_id.map(ret_edges.groupby('if_id').pred_id.nunique()).fillna(0).astype(int)
    pf['n_overlapping_IF']=pf.pred_id.map(ef.groupby('pred_id').if_id.nunique()).fillna(0).astype(int)
    score_sums=np.bincount(component_ids[raw_pred],weights=prob[raw_pred],minlength=n+1)
    pf['mean_probability']=pf.pred_id.map({j:float(score_sums[j]/counts[j]) for j in range(1,n+1)})
    if SAVE_DETAIL_FILES:
        for df,name in [(rf,'IF_reference_objects.csv'),(pf,'MIR_prediction_objects.csv'),(ef,'all_overlap_edges.csv'),(pairs_df,'one_to_one_matches.csv')]:df.to_csv(OUT/name,index=False)
    def div(a,b):return float(a/b) if b else np.nan
    ifpos=common&(ids>0)
    pred_eval=common&retained
    tp=int((ifpos&pred_eval).sum())
    complete_refs=rf.coverage_status.eq('complete');complete_preds=pf.kind.eq('retained')&pf.coverage_status.eq('complete')
    summary=dict(sample=SAMPLE,cohort=EVALUATION_COHORT,common_area_mm2=float(common.sum()*pixel_area/1e6),
                 IF_tissue_coverage=IF_COVERAGE,IF_projected_objects=len(rf),IF_complete=int(complete_refs.sum()),
                 IF_partial=int(rf.coverage_status.eq('partial').sum()),IF_outside=int(rf.coverage_status.eq('outside').sum()),
                 retained_predictions=int(keep.sum()),retained_complete=int(complete_preds.sum()),small_predictions=int((~keep[1:]).sum()),
                 matched_pairs=len(matched),strict_IF_match_rate=div(len(matched),complete_refs.sum()),
                 strict_MIR_match_fraction=div(len(matched),complete_preds.sum()),IF_pixel_recovery=div(tp,ifpos.sum()),
                 MIR_pixel_IF_overlap=div(tp,pred_eval.sum()),pixel_Dice_agreement=div(2*tp,ifpos.sum()+pred_eval.sum()),
                 IF_positive_area_mm2=float(ifpos.sum()*pixel_area/1e6),MIR_retained_area_mm2=float(retained.sum()*pixel_area/1e6),
                 MIR_retained_common_area_mm2=float(pred_eval.sum()*pixel_area/1e6))
    pd.DataFrame([summary]).to_csv(OUT/'section_summary.csv',index=False)
    print(pd.DataFrame([summary]).T.to_string())

    def limits(a):
        z=np.asarray(a)[np.isfinite(a)]
        if not len(z): return 0.,1.
        lo,hi=np.percentile(z,[2,98]);return float(lo),float(max(hi,lo+1e-6))
    def if_display_norm(a):
        if IF_FIXED_LIMITS is not None:
            lo,hi=IF_FIXED_LIMITS
        else:
            z=np.asarray(a)[np.isfinite(a)]
            lo,hi=np.percentile(z,IF_CONTRAST_PERCENTILES) if z.size else (0.,1.)
            hi=max(hi,lo+1e-6)
        return PowerNorm(gamma=IF_GAMMA,vmin=float(lo),vmax=float(hi),clip=True)
    def frac(a,b): return float(a/b) if b else np.nan
    def native_to_if_coords(mir_ref,if_ref,H,W):
        # Vectorized affine mapping native MIR pixel centers to continuous IF indices.
        M=np.asarray(mir_ref.GetDirection()).reshape(2,2)@np.diag(mir_ref.GetSpacing())
        I=np.asarray(if_ref.GetDirection()).reshape(2,2)@np.diag(if_ref.GetSpacing())
        T=np.linalg.solve(I,M)
        v=np.linalg.solve(I,np.asarray(mir_ref.GetOrigin())-np.asarray(if_ref.GetOrigin()))
        yy,xx=np.ogrid[:H,:W]
        return T[0,0]*xx+T[0,1]*yy+v[0],T[1,0]*xx+T[1,1]*yy+v[1]
    def make_tiles(tissue,size,min_fraction):
        hi,wi=tissue.shape; tiles=[]; tile_grid=np.zeros((hi,wi),np.int32)
        for y in range(0,hi,size):
            for x in range(0,wi,size):
                h=min(size,hi-y);w=min(size,wi-x); f=float(tissue[y:y+h,x:x+w].mean())
                if f<min_fraction: continue
                k=len(tiles)+1;tiles.append(dict(tile=k,x=x,y=y,w=w,h=h,tissue_fraction=f))
                tile_grid[y:y+h,x:x+w]=k
        return tiles,tile_grid
    tiles,tile_grid=make_tiles(tissue_if,TILE_SIZE,MIN_TISSUE_FRACTION)
    assert tiles,'No retained tissue tiles'
    ix,iy=native_to_if_coords(mir_ref,if_ref,H,W)
    jx=np.floor(ix+.5).astype(np.int64);jy=np.floor(iy+.5).astype(np.int64)
    within=(jx>=0)&(jx<if_image.shape[1])&(jy>=0)&(jy<if_image.shape[0])
    native_tile=np.zeros((H,W),np.int32)
    native_tile[within]=tile_grid[jy[within],jx[within]]
    del ix,iy,jx,jy
    # One tile per physical center; use native counts, not display-grid upsampled counts.
    K=len(tiles)+1
    def per_tile(mask): return np.bincount(native_tile[mask],minlength=K)
    eligible_counts=per_tile(covered); if_counts=per_tile(covered&(ids_native_full>0))
    pred_counts=per_tile(pred_mir&covered); overlap_counts=per_tile(pred_mir&covered&(ids_native_full>0))
    rows=[]
    for t in tiles:
        k=t['tile']; y,x,h,w=(t[j] for j in ('y','x','h','w'))
        sl=np.s_[y:y+h,x:x+w]
        rows.append(dict(**t,IF_grid_coverage_fraction=float(coverage_if[sl].mean()),
                         eligible_MIR_pixels=int(eligible_counts[k]),IF_positive_MIR_pixels=int(if_counts[k]),
                         predicted_MIR_pixels=int(pred_counts[k]),overlap_MIR_pixels=int(overlap_counts[k]),
                         IF_positive_pixel_recovery=frac(overlap_counts[k],if_counts[k]),
                         predicted_fraction_of_eligible=frac(pred_counts[k],eligible_counts[k]),
                         predicted_agreement_with_IF=frac(overlap_counts[k],pred_counts[k]),
                         predicted_area_mm2=float(pred_counts[k]*pixel_area/1e6)))
    metrics=pd.DataFrame(rows)
    if SAVE_DETAIL_FILES: metrics.to_csv(OUT/'tile_metrics_native_MIR.csv',index=False)
    pd.DataFrame(tiles).to_csv(OUT/'tile_coordinates.csv',index=False)
    print('Retained tiles:',len(tiles),'| native eligible pixels assigned:',eligible_counts[1:].sum(),'of',covered.sum())
    print(metrics.head().to_string(index=False))
    gray=plt.get_cmap('gray').copy();gray.set_bad('#b5b5b5')
    if RATIO_LIMITS is not None:
        ratio_limits=tuple(RATIO_LIMITS)
    elif RATIO_FORMULA=='raw_offset':
        ratio_limits=(.734044,.934044) if RATIO_MODE=='mean_1626_1634' else (.50,1.00)
    else:
        ratio_limits=limits(ratio)
    ratio_norm=PowerNorm(RATIO_GAMMA,vmin=ratio_limits[0],vmax=ratio_limits[1])
    ratio_label='mean('+', '.join(f'{v:g}' for v in m['ratio_numerator_bands'])+') / '+f'{m["ratio_denominator_band"]:g}'

    # Render the entire native MIR ratio once using the already approved global
    # contrast. Freeze those exact grayscale RGB bytes before extracting any tile.
    ratio_rgb_native=gray(ratio_norm(np.ma.masked_invalid(ratio)),bytes=True)[...,:3].copy()

    # Register the rendered image, not its scalar ratio values, to the IF grid.
    # Because the colormap is grayscale, a single byte channel is sufficient;
    # nearest-neighbor sampling retains the original byte values exactly.
    def register_rendered_rgb(native_rgb,mir_ref,if_ref,if_shape):
        M=np.asarray(mir_ref.GetDirection()).reshape(2,2)@np.diag(mir_ref.GetSpacing())
        I=np.asarray(if_ref.GetDirection()).reshape(2,2)@np.diag(if_ref.GetSpacing())
        T=np.linalg.solve(M,I)
        v=np.linalg.solve(M,np.asarray(if_ref.GetOrigin())-np.asarray(mir_ref.GetOrigin()))
        yy,xx=np.ogrid[:if_shape[0],:if_shape[1]]
        jx=np.floor(T[0,0]*xx+T[0,1]*yy+v[0]+.5).astype(np.int64)
        jy=np.floor(T[1,0]*xx+T[1,1]*yy+v[1]+.5).astype(np.int64)
        h,w=native_rgb.shape[:2]
        valid=(jx>=0)&(jx<w)&(jy>=0)&(jy<h)
        out=np.full((*if_shape,3),181,np.uint8)
        out[valid]=native_rgb[jy[valid],jx[valid]]
        return out

    ratio_rgb_if=register_rendered_rgb(ratio_rgb_native,mir_ref,if_ref,if_image.shape)
    assert ratio_rgb_if.shape==(*if_image.shape,3) and ratio_rgb_native.shape==(*ratio.shape,3)

    # Two lossless image-only exports, without contours, axes, titles or padding.
    # The IF-grid PNG is literally the source of every tile background.
    if SAVE_DETAIL_FILES and SAVE_PNG:
        plt.imsave(OUT/f'{RUN_TAG}_Whole_MIR_ratio_display_native.png',ratio_rgb_native)
        plt.imsave(OUT/f'{RUN_TAG}_Whole_MIR_ratio_display_IF_grid.png',ratio_rgb_if)
    print('Whole ratio display range:',ratio_limits,'| gamma:',RATIO_GAMMA)
    print('All MIR tile backgrounds are exact RGB crops from the registered whole-section display.')
    if SAVE_DETAIL_FILES: pd.DataFrame([dict(tile=t['tile'],ratio_display_mode='whole_image_crop',
                       ratio_vmin=ratio_limits[0],ratio_vmax=ratio_limits[1],ratio_gamma=RATIO_GAMMA)
                  for t in tiles]).to_csv(OUT/'tile_ratio_display_limits.csv',index=False)
    def export(fig,folder,stem,pdf=True,show=SHOW):
        if SAVE_PNG: fig.savefig(folder/f'{RUN_TAG}_{stem}.png',dpi=DPI,bbox_inches='tight',facecolor='white')
        if pdf and SAVE_PDF: fig.savefig(folder/f'{RUN_TAG}_{stem}.pdf',bbox_inches='tight',facecolor='white')
        if show: plt.show()
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(15,10))
    axs[0].imshow(if_image,cmap=gray,norm=if_display_norm(if_image),interpolation='nearest')
    axs[1].imshow(ratio_rgb_if,interpolation='nearest')
    for ax,title in zip(axs,['Aligned IF','MIR ratio projected to IF grid']):
        for t in tiles:
            ax.add_patch(plt.Rectangle((t['x']-.5,t['y']-.5),t['w'],t['h'],fill=False,edgecolor='yellow',linewidth=.4))
            ax.text(t['x']+3,t['y']+12,str(t['tile']),color='yellow',fontsize=5)
        ax.set_title(title);ax.axis('off')
    fig.suptitle(f'{SAMPLE} | {len(tiles)} tissue tiles | {TILE_SIZE} × {TILE_SIZE} IF pixels')
    export(fig,OUT,'Whole_section_tile_overview')

    # Whole-section MIR ratio image with final retained model plaque outlines.
    # Uses native MIR pixels, not the resampled IF grid or selected tile subset.
    WHOLE_CYAN_LINEWIDTH = 0.35
    WHOLE_DPI = 400
    WHOLE_SHOW = SHOW

    whole_mask = np.asarray(pred_mir, dtype=bool)
    assert ratio.shape == whole_mask.shape == covered.shape
    assert not np.any(whole_mask & ~eligible)
    whole_h, whole_w = whole_mask.shape
    whole_area_mm2 = float(whole_mask.sum() * pixel_area / 1e6)
    whole_n_objects = int(np.unique(component_ids[whole_mask]).size)

    # Same ratio contrast and colormap as the tile reports.
    whole_cmap = plt.get_cmap('gray').copy()
    whole_cmap.set_bad('#b5b5b5')
    whole_fig, whole_ax = plt.subplots(
        figsize=(12, 12 * whole_h / whole_w + 0.8), layout='constrained'
    )
    whole_ax.imshow(ratio_rgb_native, interpolation='nearest', origin='upper')
    if whole_mask.any():
        # Padding closes contours even at the edges of the native image.
        whole_ax.contour(np.arange(-1, whole_w + 1),
                         np.arange(-1, whole_h + 1),
                         np.pad(whole_mask, 1, constant_values=False),
                         levels=[0.5], colors=['cyan'],
                         linewidths=WHOLE_CYAN_LINEWIDTH)
    whole_ax.set_xlim(-0.5, whole_w - 0.5)
    whole_ax.set_ylim(whole_h - 0.5, -0.5)
    whole_ax.set_aspect('equal')
    whole_ax.axis('off')
    whole_ax.set_title(
        f'{SAMPLE} | {MODEL_CLASS} | {METHOD_LABEL} | P ≥ {THRESHOLD:.2f} | R ≥ {INITIAL_RADIUS_UM:g} µm\n'
        f'MIR ratio: {ratio_label} cm⁻¹ ({RATIO_FORMULA})\n'
        f'Retained plaques: {whole_n_objects:,} | Predicted material: {whole_area_mm2:.5f} mm²',
        fontsize=12, pad=10
    )
    whole_stem = OUT / f'{RUN_TAG}_Whole_MIR_ratio_Cyan_Retained'
    if SAVE_PNG: whole_fig.savefig(whole_stem.with_suffix('.png'), dpi=WHOLE_DPI,
                      bbox_inches='tight', facecolor='white')
    if SAVE_PDF:
        whole_fig.savefig(whole_stem.with_suffix('.pdf'),
                          bbox_inches='tight', facecolor='white')
    if WHOLE_SHOW:
        plt.show()
    plt.close(whole_fig)
    print('Whole-section overlay:', whole_stem)

    # Normalized negative second derivative image, from cached AsLS+SG spectra.
    # Numerator: -mean(A''1626, A''1630, A''1634).
    # Denominator: integral of AsLS+SG absorbance from 1600 to 1700 cm^-1.
    # Use the same derivative parameters and spectral spacing as all tile plots.
    def compute_neg2_map(prep_cube,wn,covered,block_rows=32):
        order=np.argsort(wn)
        wave=np.asarray(wn,dtype=float)[order]
        step=float(np.median(np.diff(wave)))
        assert step>0 and DERIV_WINDOW<=len(wave)
        np.testing.assert_allclose(np.diff(wave),step,rtol=1e-3,atol=1e-4)
        indices=np.array([np.argmin(np.abs(wave-u)) for u in NEG2_BANDS_CM1])
        assert len(np.unique(indices))==3,'Three distinct measured derivative channels are required.'
        lo,hi=NEG2_AMIDE_I
        assert wave[0]<=lo<hi<=wave[-1]
        inner=np.flatnonzero((wave>lo)&(wave<hi))
        x=np.r_[lo,wave[inner],hi]
        def endpoint(spectra,target):
            j=int(np.searchsorted(wave,target))
            if j<len(wave) and wave[j]==target: return spectra[:,j]
            assert 0<j<len(wave)
            f=(target-wave[j-1])/(wave[j]-wave[j-1])
            return (1-f)*spectra[:,j-1]+f*spectra[:,j]
        integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
        out=np.full(covered.shape,np.nan,np.float32)
        assert prep_cube.shape==(*covered.shape,len(wave))
        invalid=0
        for y0 in range(0,covered.shape[0],block_rows):
            y1=min(covered.shape[0],y0+block_rows)
            mask=covered[y0:y1]
            if not mask.any():continue
            spectra=np.asarray(prep_cube[y0:y1],dtype=np.float32)[mask][:,order]
            finite=np.isfinite(spectra).all(axis=1)&np.any(spectra!=0,axis=1)
            out_values=np.full(len(spectra),np.nan,np.float32)
            if finite.any():
                spec=spectra[finite]
                d2=savgol_filter(spec,DERIV_WINDOW,DERIV_POLYORDER,deriv=2,delta=step,axis=1)
                numerator=-np.mean(d2[:,indices],axis=1,dtype=np.float64)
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

    print('Calculating normalized negative second derivative from the saved AsLS+SG cache...')
    Dnorm,neg2_actual_bands,neg2_invalid=compute_neg2_map(prep_cube,wn,eligible,NEG2_BLOCK_ROWS)
    finite=Dnorm[np.isfinite(Dnorm)]
    if not len(finite): raise ValueError('No valid normalized negative-second-derivative values; check spectra and Amide I areas.')
    neg2_vlim=float(NEG2_VLIM) if NEG2_VLIM is not None else float(np.percentile(np.abs(finite),NEG2_DISPLAY_PERCENTILE))
    if not np.isfinite(neg2_vlim) or neg2_vlim<=0: neg2_vlim=1e-12
    neg2_cmap=plt.get_cmap('RdBu_r').copy();neg2_cmap.set_bad('#b5b5b5')
    neg2_norm=Normalize(vmin=-neg2_vlim,vmax=neg2_vlim,clip=True)
    neg2_mappable=plt.cm.ScalarMappable(norm=neg2_norm,cmap=neg2_cmap)
    neg2_rgb_native=neg2_cmap(neg2_norm(np.ma.masked_invalid(Dnorm)),bytes=True)[...,:3].copy()
    neg2_rgb_if=register_rendered_rgb(neg2_rgb_native,mir_ref,if_ref,if_image.shape)
    native_nrrd(Dnorm,'Neg2_D1630_normalized',np.float32)
    if SAVE_DETAIL_FILES and SAVE_PNG:
        plt.imsave(OUT/f'{RUN_TAG}_Whole_Neg2_D1630_display_native.png',neg2_rgb_native)
        plt.imsave(OUT/f'{RUN_TAG}_Whole_Neg2_D1630_display_IF_grid.png',neg2_rgb_if)
    print('Derivative channels:',neg2_actual_bands,'| valid pixels:',len(finite),'| invalid eligible pixels:',neg2_invalid)
    print('Global symmetric color limits:',-neg2_vlim,neg2_vlim)

    fig,ax=plt.subplots(figsize=(12,12*whole_h/whole_w+1.3),layout='constrained')
    ax.imshow(neg2_rgb_native,interpolation='nearest',origin='upper')
    if whole_mask.any():
        ax.contour(np.arange(-1,whole_w+1),np.arange(-1,whole_h+1),
                   np.pad(whole_mask,1,constant_values=False),levels=[.5],
                   colors=['cyan'],linewidths=WHOLE_CYAN_LINEWIDTH)
    ax.set_xlim(-.5,whole_w-.5);ax.set_ylim(whole_h-.5,-.5);ax.axis('off')
    ax.set_title(f'{SAMPLE} | Normalized negative second derivative (mean 1626, 1630, 1634 cm⁻¹)\n'
                 f'AsLS + SG / integrated Amide I (1600–1700 cm⁻¹) | {METHOD_LABEL} | P ≥ {THRESHOLD:.2f} | R ≥ {INITIAL_RADIUS_UM:g} µm\n'
                 f'Retained plaques: {whole_n_objects:,} | Predicted material: {whole_area_mm2:.5f} mm²',fontsize=11)
    cb=fig.colorbar(neg2_mappable,ax=ax,orientation='horizontal',pad=.035,shrink=.65,aspect=40)
    cb.set_label('Normalized negative second derivative')
    cb.set_ticks([-neg2_vlim,0,neg2_vlim])
    stem=OUT/f'{RUN_TAG}_Whole_Neg2_D1630_Normalized_Cyan_Retained'
    if SAVE_PNG: fig.savefig(stem.with_suffix('.png'),dpi=WHOLE_DPI,bbox_inches='tight',facecolor='white')
    if SAVE_PDF:fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight',facecolor='white')
    if WHOLE_SHOW:plt.show()
    plt.close(fig)
    print('Whole normalized derivative figure:',stem)

    cache=prep_cube;order=np.argsort(wn);w=wn[order];delta=float(np.median(np.diff(w)))
    amid=(w>1600)&(w<1700)
    def spectrum_derivative(a):
        if np.size(a)==0:return np.empty_like(a)
        return savgol_filter(a,DERIV_WINDOW,DERIV_POLYORDER,deriv=2,delta=delta,axis=-1)
    def object_mean_spectra(labelmap, object_ids):
        requested=np.asarray(object_ids,dtype=np.int64)
        keys,inv=np.unique(requested,return_inverse=True)
        total=np.zeros((len(keys),len(w)),np.float64);num=np.zeros(len(keys),np.int64)
        if len(keys):
            for y in range(0,H,32):
                stop=min(y+32,H);lab=labelmap[y:stop];mask=common[y:stop]&np.isin(lab,keys)
                if not mask.any():continue
                a=np.asarray(cache[y:stop][mask],np.float32)[:,order];idx=np.searchsorted(keys,lab[mask])
                good=np.isfinite(a).all(1)&np.any(a!=0,axis=1)
                np.add.at(total,idx[good],a[good]);np.add.at(num,idx[good],1)
        means=np.full_like(total,np.nan)
        np.divide(total,num[:,None],out=means,where=num[:,None]>0)
        return means[inv],num[inv]
    if_mean,if_n=object_mean_spectra(ids,pairs_df.if_id)
    mir_mean,mir_n=object_mean_spectra(component_ids,pairs_df.pred_id)
    if_d2=spectrum_derivative(if_mean);mir_d2=spectrum_derivative(mir_mean)
    if SAVE_DETAIL_FILES: np.savez_compressed(OUT/'whole_matched_pair_spectra.npz',wavenumbers=w,IF_ID=pairs_df.if_id.to_numpy(),
        MIR_ID=pairs_df.pred_id.to_numpy(),IF_mean=if_mean,MIR_mean=mir_mean,IF_second_derivative=if_d2,
        MIR_second_derivative=mir_d2,IF_usable_pixels=if_n,MIR_usable_pixels=mir_n)
    pair_spectra=pairs_df.copy()
    def corr(a,b):
        if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.std(a)==0 or np.std(b)==0:return np.nan
        return float(np.corrcoef(a,b)[0,1])
    pair_spectra['IF_usable_pixels']=if_n;pair_spectra['MIR_usable_pixels']=mir_n
    pair_spectra['absorbance_correlation']=[corr(a,b) for a,b in zip(if_mean,mir_mean)]
    pair_spectra['amide_I_second_derivative_correlation']=[corr(a[amid],b[amid]) for a,b in zip(if_d2,mir_d2)]
    pair_spectra.to_csv(OUT/'matched_pair_spectral_metrics.csv',index=False)

    fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    rf.coverage_status.value_counts().reindex(['complete','partial','outside'],fill_value=0).plot.bar(ax=ax[0,0],color=['#2a9d8f','#e9c46a','#999999'])
    ax[0,0].set_title('Projected IF reference coverage');ax[0,0].set_ylabel('IF plaques')
    ax[0,0].set_xlabel('');ax[0,0].tick_params(axis='x',rotation=0)
    for bar in ax[0,0].patches:
        ax[0,0].annotate(f'{int(bar.get_height()):,}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
    ax[0,0].margins(y=.12)
    r=rf.loc[complete_refs]
    for key,col,label in [('pixel_recovery','#0072B2','Total pixel recovery'),('largest_connected_recovery','#D55E00','Largest connected recovery')]:
        a=r[key].dropna()
        if len(a):ax[0,1].hist(a,bins=np.linspace(0,1,11),histtype='step',lw=2,color=col,linestyle='--' if key=='largest_connected_recovery' else '-',label=label)
    ax[0,1].set(xlabel='Reference recovery fraction',ylabel='Complete IF plaques',title='Recovery distributions');
    if ax[0,1].get_legend_handles_labels()[0]:ax[0,1].legend()
    bins=[0,5,12,15,20,np.inf];labels=['<5','5–<12','12–<15','15–<20','≥20']
    q=r.assign(radius_bin=pd.cut(r.radius_um,bins,labels=labels,right=False))
    b=q.groupby('radius_bin',observed=False).agg(n=('if_id','size'),match=('matched_pred_id','count'),mean_recovery=('pixel_recovery','mean'))
    b['match_rate']=b['match']/b.n.replace(0,np.nan)
    b.to_csv(OUT/'radius_stratified_IF_recovery.csv')
    xx=np.arange(len(b));ax[1,0].bar(xx-.18,b.match_rate.to_numpy(dtype=float,na_value=np.nan)*100,.36,label='Strict match rate');ax[1,0].bar(xx+.18,b.mean_recovery.to_numpy(dtype=float,na_value=np.nan)*100,.36,label='Mean pixel recovery')
    ax[1,0].set(xticks=xx,xticklabels=[f'{a}\nn={n}' for a,n in zip(b.index,b.n)],ylim=(0,105),ylabel='%',xlabel='IF equivalent radius (µm)',title='Recovery by IF plaque size');ax[1,0].legend(fontsize=8)
    for bars in ax[1,0].containers:
        ax[1,0].bar_label(bars,fmt='%.0f%%',fontsize=8,padding=2)
    ax[1,0].set_ylim(0,112)
    matched_sizes=pairs_df.merge(rf[['if_id','radius_um']],on='if_id').merge(pf[['pred_id','radius_um']],on='pred_id',suffixes=('_IF','_MIR'))
    if len(matched_sizes):
        a=matched_sizes.radius_um_IF;b2=matched_sizes.radius_um_MIR;mx=max(a.max(),b2.max())
        scatter=ax[1,1].scatter(a,b2,c=matched_sizes.iou,cmap='viridis',vmin=0,vmax=1,s=14)
        fig.colorbar(scatter,ax=ax[1,1],label='IoU (spatial overlap)')
        ax[1,1].set(xlim=(0,mx*1.05),ylim=(0,mx*1.05),aspect='equal')
        ax[1,1].plot([0,mx],[0,mx],'--',color='gray')
    ax[1,1].set(xlabel='IF radius (µm)',ylabel='MIR radius (µm)',title=f'One-to-one matched radii (n={len(matched_sizes)})')
    export(fig,OUT,'section_correspondence_diagnostics')

    tile_boxes=ndi.find_objects(native_tile,max_label=len(tiles))
    full_counts=np.bincount(component_ids.ravel())
    full_radii=np.sqrt(full_counts*pixel_area/np.pi)
    full_forbidden=(ids_native_full>0)|raw_pred|uncertain|~covered
    full_dist=ndi.distance_transform_edt(~full_forbidden)
    spectral_order=np.argsort(wn); w=wn[spectral_order]
    delta=float(np.median(np.diff(w)))
    np.testing.assert_allclose(np.diff(w),delta,rtol=1e-3,atol=1e-4)
    group_colors={'Model retained':'#00a6b8','IF annotated':'#228b22','Missed IF':'#d62728',
                  'Predicted outside IF':'#315bc9','Background reference':'#ed8b00'}
    bgcolor='#ed8b00'
    obj_colors=list(plt.get_cmap('tab10').colors)
    def fraction(n,d):return float(n/d) if d else np.nan
    def format_pct(v):return f'{100*v:.1f}%' if np.isfinite(v) else 'N/A'

    def extract_tile(t):
        k=int(t['tile']); box=tile_boxes[k-1]
        if box is None:
            return None
        sy,sx=box
        inside=native_tile[box]==k
        valid=inside&covered[box]
        q=prob[box]; ids=ids_native_full[box]; labels=component_ids[box]
        retained=valid&pred_mir[box]; small=valid&small_mir[box]; ifpos=valid&(ids>0)
        allowed=valid&(q<=BACKGROUND_SCORE_MAX)&(ids==0)&~raw_pred[box]&(full_dist[box]>=BACKGROUND_MIN_DISTANCE)
        r=BACKGROUND_RADIUS;dy,dx=np.mgrid[-r:r+1,-r:r+1];disk=dy*dy+dx*dx<=r*r
        centers=np.argwhere(ndi.binary_erosion(allowed,structure=disk,border_value=0))
        np.random.default_rng(RANDOM_SEED+k).shuffle(centers)
        bg=np.zeros_like(valid);chosen=[]
        for cy,cx in centers:
            if len(chosen)>=BACKGROUND_COUNT:break
            if any((cy-y)**2+(cx-x)**2<BACKGROUND_CENTER_SEPARATION**2 for y,x in chosen):continue
            region=bg[cy-r:cy+r+1,cx-r:cx+r+1]
            if region.shape!=disk.shape or np.any(region&disk):continue
            region[disk]=True;chosen.append((int(cy),int(cx)))
        groups={'Model retained':retained,'IF annotated':ifpos,'Missed IF':ifpos&~retained,
                'Predicted outside IF':retained&~ifpos,'Background reference':bg}
        union=np.logical_or.reduce(list(groups.values())+[small])
        ly,lx=np.where(union)
        spectra=np.asarray(prep_cube[box[0],box[1],:],np.float32)[ly,lx,:][:,spectral_order]
        usable=np.isfinite(spectra).all(axis=1)&np.any(spectra!=0,axis=1)
        d2=np.full_like(spectra,np.nan)
        if usable.any():
            d2[usable]=savgol_filter(spectra[usable],DERIV_WINDOW,DERIV_POLYORDER,deriv=2,delta=delta,axis=1)
        member={name:mask[ly,lx]&usable for name,mask in groups.items()}
        row_ids=labels[ly,lx]
        objects=[]
        for source,mask in [('retained',retained),('small',small)]:
            for oid in np.unique(labels[mask]):
                oid=int(oid);loc=mask&(labels==oid);take=loc[ly,lx]&usable
                n=int(loc.sum());ov=int((loc&ifpos).sum())
                objects.append(dict(kind=source,object_id=oid,radius_um=float(full_radii[oid]),
                                    whole_pixels=int(full_counts[oid]),tile_pixels=n,mean_score=float(q[loc].mean()),
                                    overlap_pixels=ov,IF_overlap_fraction=fraction(ov,n),usable=int(take.sum()),
                                    crosses_tile=n<int(full_counts[oid]),matched_IF_ID=pred_match.get(oid),mask=loc,take=take,
                                    absorbance=spectra[take].mean(axis=0) if take.any() else None,
                                    derivative=d2[take].mean(axis=0) if take.any() else None))
        # Tile-level IF object recall: fraction of accepted IDs with >=50% of their valid
        # within-tile MIR pixels overlapped by the retained prediction. Also report any-overlap.
        references=[]
        for pid in np.unique(ids[ifpos]):
            loc=ifpos&(ids==pid);n=int(loc.sum());ov=int((loc&retained).sum())
            references.append(dict(IF_ID=int(pid),valid_tile_pixels=n,overlap_pixels=ov,recovery=ov/n,
                                   detected_any=ov>0,detected_50pct=ov/n>=.5))
        return dict(box=box,inside=inside,valid=valid,ifpos=ifpos,retained=retained,small=small,bg=bg,
                    centers=chosen,groups=groups,member=member,spectra=spectra,d2=d2,usable=usable,
                    objects=objects,references=references,
                    pixel_recall=fraction((ifpos&retained).sum(),ifpos.sum()),
                    object_recall=fraction(sum(r['detected_50pct'] for r in references),len(references)),
                    object_recall_any=fraction(sum(r['detected_any'] for r in references),len(references)),
                    retained_area_mm2=float(retained.sum()*pixel_area/1e6),
                    small_area_mm2=float(small.sum()*pixel_area/1e6))

    def project_local_mask_to_if(mask,box,t):
        # Map IF tile-center physical coordinates back to native MIR centers without
        # allocating an entire image per disk or changing the clinical sampling grid.
        I=np.asarray(if_ref.GetDirection()).reshape(2,2)@np.diag(if_ref.GetSpacing())
        M=np.asarray(mir_ref.GetDirection()).reshape(2,2)@np.diag(mir_ref.GetSpacing())
        T=np.linalg.solve(M,I)
        v=np.linalg.solve(M,np.asarray(if_ref.GetOrigin())-np.asarray(mir_ref.GetOrigin()))
        yy,xx=np.ogrid[t['y']:t['y']+t['h'],t['x']:t['x']+t['w']]
        jx=np.floor(T[0,0]*xx+T[0,1]*yy+v[0]+.5).astype(int)-box[1].start
        jy=np.floor(T[1,0]*xx+T[1,1]*yy+v[1]+.5).astype(int)-box[0].start
        good=(jx>=0)&(jx<mask.shape[1])&(jy>=0)&(jy<mask.shape[0])
        out=np.zeros(good.shape,bool);out[good]=mask[jy[good],jx[good]]
        return out

    def contours(ax,mask,color,lw=.8):
        if mask.any():
            h,w=mask.shape
            ax.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(mask.astype(float),1),
                       levels=[.5],colors=[color],linewidths=lw)
    def spatial_panel(ax,image,title,is_ratio=False):
        if is_ratio:
            # RGB bytes: imshow does not apply any colormap or normalization.
            assert image.ndim==3 and image.shape[2]==3 and image.dtype==np.uint8
            ax.imshow(image,interpolation='nearest',origin='upper')
            title+=f'\n{ratio_label} | whole-section crop'
        else:
            ax.imshow(np.ma.masked_invalid(image),cmap=gray,norm=if_display_norm(image),interpolation='nearest')
        ax.set_title(title,fontsize=11);ax.set_xlim(-.5,image.shape[1]-.5);ax.set_ylim(image.shape[0]-.5,-.5);ax.axis('off')
    def draw_native_object_on_if(ax,mask,box,t,color):
        # Transform native MIR contour vertices and a real object pixel into IF tile
        # coordinates. Unlike nearest-neighbour masks, this preserves tiny objects
        # even when none of the IF pixel centers lands inside a native MIR object.
        if not mask.any(): return None
        I=np.asarray(if_ref.GetDirection()).reshape(2,2)@np.diag(if_ref.GetSpacing())
        M=np.asarray(mir_ref.GetDirection()).reshape(2,2)@np.diag(mir_ref.GetSpacing())
        T=np.linalg.solve(I,M)
        v=np.linalg.solve(I,np.asarray(mir_ref.GetOrigin())-np.asarray(if_ref.GetOrigin()))
        v=v+T@np.array([box[1].start,box[0].start])-np.array([t['x'],t['y']])
        h,ww=mask.shape
        yy,xx=np.meshgrid(np.arange(-1,h+1),np.arange(-1,ww+1),indexing='ij')
        X=T[0,0]*xx+T[0,1]*yy+v[0];Y=T[1,0]*xx+T[1,1]*yy+v[1]
        ax.contour(X,Y,np.pad(mask.astype(float),1),levels=[.5],colors=[color],linewidths=1.)
        ax.set_xlim(-.5,t['w']-.5);ax.set_ylim(t['h']-.5,-.5)
        y,x=np.where(mask);j=np.argmin((y-y.mean())**2+(x-x.mean())**2)
        return tuple(T@np.array([x[j],y[j]])+v)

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
    def make_layout():
        fig=plt.figure(figsize=(19,12),facecolor='white')
        gs=fig.add_gridspec(3,4,height_ratios=[1.05,1,1],wspace=.37,hspace=.32,left=.06,right=.98,top=.89,bottom=.06)
        return fig,gs
    # Each selected tile has its own folder and up to three reports. Open PDFs
    # lazily, so absent small/retained plaques never produce empty PDFs.
    from matplotlib.backends.backend_pdf import PdfPages
    report_pdfs={}
    def save_report(fig,folder,stem):
        try:
            if SAVE_PNG:
                folder.mkdir(parents=True,exist_ok=True)
                fig.savefig(folder/f'{RUN_TAG}_{stem}.png',dpi=DPI,bbox_inches='tight',facecolor='white')
            if SAVE_PDF:
                folder.mkdir(parents=True,exist_ok=True)
                category=stem.split('_')[0]
                filename={'Figure1':'01_Tile_group_spectra.pdf','Figure2':'02_Individual_retained_plaques.pdf','Figure3':'03_Individual_small_plaques.pdf'}[category]
                key=folder/filename
                if key not in report_pdfs:report_pdfs[key]=PdfPages(key)
                report_pdfs[key].savefig(fig,bbox_inches='tight',facecolor='white',dpi=DPI)
            if SHOW:plt.show()
        finally:plt.close(fig)

    def figure1(t,d,folder):
        k=t['tile']; y,x,h,ww=(t[j] for j in ('y','x','h','w')); slif=np.s_[y:y+h,x:x+ww]
        fig,gs=make_layout()
        bg_if=project_local_mask_to_if(d['bg'],d['box'],t) if d is not None else np.zeros((h,ww),bool)
        for j,(img,title,isratio,mask,col) in enumerate([
            (if_image[slif],'IF + accepted IF labels',False,accepted_if[slif],'lime'),
            (ratio_rgb_if[slif],'MIR ratio + accepted IF labels',True,accepted_if[slif],'lime'),
            (if_image[slif],f'IF + retained R ≥ {INITIAL_RADIUS_UM:g} µm',False,pred_if[slif],'cyan'),
            (ratio_rgb_if[slif],f'MIR ratio + retained R ≥ {INITIAL_RADIUS_UM:g} µm',True,pred_if[slif],'cyan')]):
            ax=fig.add_subplot(gs[0,j]);spatial_panel(ax,img,title,isratio);contours(ax,mask,col);contours(ax,bg_if,bgcolor)
        retained=[o for o in d['objects'] if o['kind']=='retained'] if d is not None else []
        for row in [1,2]:
            key='absorbance' if row==1 else 'derivative'
            arr=(d['spectra'] if row==1 else d['d2']) if d is not None else None
            for col in [0,1]:
                ax=fig.add_subplot(gs[row,col*2:col*2+2]);spectral_axis(ax,col,row)
                ylim=shared_tile_ylim(d,col,row)
                if ylim is not None: ax.set_ylim(*ylim)
                if d is not None:
                    for o in retained:
                        if o[key] is not None:ax.plot(w,o[key],color='#aaaaaa',lw=.65,alpha=.55,zorder=1)
                    for name,take in d['member'].items():
                        if take.any():ax.plot(w,arr[take].mean(axis=0),color=group_colors[name],lw=1.5,label=f'{name} ({take.sum()} px)')
                    if retained: ax.plot([],[],color='#aaaaaa',lw=.75,label=f'Individual retained objects (n={len(retained)})')
                if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False,ncol=2,loc='best')
                else:ax.text(.5,.5,'No usable native spectra',ha='center',va='center',transform=ax.transAxes,color='#555555')
        rec=format_pct(d['pixel_recall']) if d else 'N/A'; obj=format_pct(d['object_recall']) if d else 'N/A'
        area=d['retained_area_mm2'] if d else 0.; nbg=len(d['centers']) if d else 0
        fig.suptitle(f'{SAMPLE} | Tile {k:03d} | {MODEL_CLASS} {METHOD_LABEL} | P ≥ {THRESHOLD:.2f} | R ≥ {INITIAL_RADIUS_UM:g} µm\n'
                     f'IF-positive pixel recovery {rec} | IF object recovery (≥50% within tile) {obj} | material {area:.6f} mm²\n'
                     f'{len(retained)} retained whole-section objects intersect tile | Background reference (n={nbg})',fontsize=14,y=.98)
        save_report(fig,folder,'Figure1_spatial_group_spectra')

    def figure_objects(t,d,folder,kind):
        k=t['tile']; objects=[o for o in d['objects'] if o['kind']==kind] if d is not None else []
        if not objects:
            return
        pages=[objects[i:i+OBJECTS_PER_PAGE] for i in range(0,len(objects),OBJECTS_PER_PAGE)] or [[]]
        category=f'Retained (R ≥ {INITIAL_RADIUS_UM:g} µm)' if kind=='retained' else f'Small / rejected (R < {INITIAL_RADIUS_UM:g} µm)'
        prefix='Figure2_retained' if kind=='retained' else 'Figure3_small_rejected'
        for page_num,page in enumerate(pages,1):
            fig=plt.figure(figsize=(21,12),facecolor='white')
            gs=fig.add_gridspec(3,10,height_ratios=[1.10,1,1],wspace=.50,hspace=.38,left=.055,right=.98,top=.89,bottom=.06)
            axif=fig.add_subplot(gs[0,0:2]);axmir=fig.add_subplot(gs[0,2:4])
            axneg=fig.add_subplot(gs[0,4:6]);axtext=fig.add_subplot(gs[0,6:10]);axtext.axis('off')
            # Match Figure 1: the identical IF crop and registered ratio crop.
            y,x,h,ww=(t[j] for j in ('y','x','h','w'));slif=np.s_[y:y+h,x:x+ww]
            spatial_panel(axif,if_image[slif],'IF + accepted IF labels')
            spatial_panel(axmir,ratio_rgb_if[slif],'MIR ratio + global model IDs',True)
            axneg.imshow(neg2_rgb_if[slif],interpolation='nearest',origin='upper')
            axneg.set_title('Normalized negative second derivative\nD1630 / Amide I area',fontsize=11)
            axneg.set_xlim(-.5,ww-.5);axneg.set_ylim(h-.5,-.5);axneg.axis('off')
            cax=axneg.inset_axes([.12,-.12,.76,.045])
            cb=fig.colorbar(neg2_mappable,cax=cax,orientation='horizontal')
            cb.set_ticks([-neg2_vlim,0,neg2_vlim]);cb.ax.tick_params(labelsize=7)
            contours(axif,accepted_if[slif],'lime')
            if d is not None:
                box=d['box']
                bg_if=project_local_mask_to_if(d['bg'],box,t)
                for ax in (axif,axmir,axneg):contours(ax,bg_if,bgcolor,.85)
            axtext.text(.01,.98,'Solid: IF overlap • Dashed: no IF overlap (within tile)\nOrange dotted: background reference regions',va='top',fontsize=11,transform=axtext.transAxes)
            if not page:axtext.text(.01,.63,'No objects in this category in the tile.',transform=axtext.transAxes,fontsize=12,color='#555555')
            for j,o in enumerate(page):
                color=obj_colors[j];ls='-' if o['overlap_pixels']>0 else '--'
                for aximg in (axmir,axneg):
                    pt=draw_native_object_on_if(aximg,o['mask'],box,t,color)
                    if pt is not None:
                        # Identical ID and contour colors in ratio and derivative maps.
                        pt=(np.clip(pt[0],0,t['w']-1),np.clip(pt[1],0,t['h']-1))
                        aximg.annotate(str(o['object_id']),pt,xytext=(3,3),textcoords='offset points',fontsize=8,color=color,
                                       bbox=dict(facecolor='white',edgecolor='none',alpha=.84,pad=.5),clip_on=True)
                axtext.text(.01,.76-j*.085,f"ID {o['object_id']} | r={o['radius_um']:.2f} µm | score={o['mean_score']:.3f} | IF overlap={100*o['IF_overlap_fraction']:.0f}% | match IF={o['matched_IF_ID'] or '—'} | usable={o['usable']}",
                            color=color,transform=axtext.transAxes,fontsize=10,va='top')
            for row in (1,2):
                key='absorbance' if row==1 else 'derivative'
                for col in (0,1):
                    ax=fig.add_subplot(gs[row,col*5:col*5+5]);spectral_axis(ax,col,row)
                    ylim=shared_tile_ylim(d,col,row)
                    if ylim is not None: ax.set_ylim(*ylim)
                    for j,o in enumerate(page):
                        if o[key] is not None:ax.plot(w,o[key],color=obj_colors[j],ls='-' if o['overlap_pixels'] else '--',lw=1.4,label=str(o['object_id']))
                    if d is not None:
                        take=d['member']['Background reference']
                        if take.any():ax.plot(w,(d['spectra'] if row==1 else d['d2'])[take].mean(axis=0),color=bgcolor,ls=':',lw=1.8,label='Background reference mean')
                    if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,ncol=3,frameon=False,loc='best')
                    else:ax.text(.5,.5,'No usable spectra',ha='center',va='center',transform=ax.transAxes,color='#555555')
            area=(d['retained_area_mm2'] if kind=='retained' else d['small_area_mm2']) if d else 0.
            fig.suptitle(f'{SAMPLE} | Tile {k:03d} | {MODEL_CLASS} {METHOD} P ≥ {THRESHOLD:.2f} | {category} | page {page_num}/{len(pages)}\n'
                         f'Within-tile spectra; radii from full objects | {len(objects)} objects | area {area:.6f} mm²',fontsize=15,y=.98)
            save_report(fig,folder,f'{prefix}_page{page_num:02d}')

    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(items, **kwargs): return items
    if TILE_SELECTION=='all':
        selected=tiles
    elif TILE_SELECTION=='ids':
        selected=[t for t in tiles if t['tile'] in set(TILES_TO_RUN)]
        if set(TILES_TO_RUN)!={t['tile'] for t in selected}:raise ValueError('Some requested tile IDs are absent; inspect tile_coordinates.csv')
    else:
        rng=np.random.default_rng(RANDOM_SEED);selected=[]
        for group in range(3):
            q=[t for t in tiles if min(2,int(3*(t['x']+t['w']/2)/if_image.shape[1]))==group and eligible_counts[t['tile']]>0]
            if q:selected.append(q[int(rng.integers(len(q)))])
    if not selected:raise ValueError('No selected tiles contain eligible measured tissue or valid requested IDs.')
    print('Selected tiles:',[t['tile'] for t in selected])
    summary=[]; object_rows=[]; reference_rows=[]
    try:
        for t in tqdm(selected,desc='Three reports per tile'):
            k=t['tile'];folder=TILE_DIR/f'Tile_{k:03d}';folder.mkdir(parents=True,exist_ok=True)
            d=extract_tile(t)
            figure1(t,d,folder);figure_objects(t,d,folder,'retained');figure_objects(t,d,folder,'small')
            # All pages for this tile are now written; close its PDF handles.
            for pdf in report_pdfs.values():pdf.close()
            report_pdfs.clear()
            if d is None:
                summary.append(dict(tile=k,retained_objects=0,small_objects=0,pixel_recovery=np.nan,object_recovery_50pct=np.nan,object_recovery_any=np.nan,retained_area_mm2=0.,small_area_mm2=0.,background_reference_regions=0))
                continue
            if SAVE_DETAIL_FILES:
                for o in d['objects']:
                    object_rows.append(dict(tile=k,**{a:b for a,b in o.items() if a not in ('mask','take','absorbance','derivative')}))
                for r in d['references']:reference_rows.append(dict(tile=k,**r))
            summary.append(dict(tile=k,retained_objects=sum(o['kind']=='retained' for o in d['objects']),
                                small_objects=sum(o['kind']=='small' for o in d['objects']),
                                pixel_recovery=d['pixel_recall'],object_recovery_50pct=d['object_recall'],
                                object_recovery_any=d['object_recall_any'],retained_area_mm2=d['retained_area_mm2'],
                                small_area_mm2=d['small_area_mm2'],background_reference_regions=len(d['centers'])))
            if SAVE_DETAIL_FILES:
                folder.mkdir(parents=True,exist_ok=True)
                pd.DataFrame([dict(region=i+1,MIR_y=y+d['box'][0].start,MIR_x=x+d['box'][1].start) for i,(y,x) in enumerate(d['centers'])],columns=['region','MIR_y','MIR_x']).to_csv(folder/'background_centers.csv',index=False)
                # Individual and group spectral means saved as one compact NPY archive per tile.
                usable_objects=[o for o in d['objects'] if o['absorbance'] is not None]
                np.savez_compressed(folder/'spectral_means.npz',wavenumbers=w,object_ids=np.asarray([o['object_id'] for o in usable_objects],int),
                                    object_kind=np.asarray([o['kind'] for o in usable_objects],dtype='U8'),
                                    object_AsLS_SG=np.asarray([o['absorbance'] for o in usable_objects]).reshape(-1,len(w)),
                                    object_second_derivative=np.asarray([o['derivative'] for o in usable_objects]).reshape(-1,len(w)),
                                    group_names=np.asarray(list(d['member'])),
                                    group_AsLS_SG=np.asarray([d['spectra'][m].mean(axis=0) if m.any() else np.full(len(w),np.nan) for m in d['member'].values()]),
                                    group_second_derivative=np.asarray([d['d2'][m].mean(axis=0) if m.any() else np.full(len(w),np.nan) for m in d['member'].values()]))
    finally:
        for pdf in report_pdfs.values():pdf.close()
        report_pdfs.clear()
    pd.DataFrame(summary).to_csv(OUT/'three_report_tile_summary.csv',index=False)
    if SAVE_DETAIL_FILES: pd.DataFrame(object_rows,columns=['tile','kind','object_id','radius_um','whole_pixels','tile_pixels','mean_score','overlap_pixels','IF_overlap_fraction','usable','crosses_tile','matched_IF_ID']).to_csv(OUT/'individual_object_report_metrics.csv',index=False)
    if SAVE_DETAIL_FILES: pd.DataFrame(reference_rows,columns=['tile','IF_ID','valid_tile_pixels','overlap_pixels','recovery','detected_any','detected_50pct']).to_csv(OUT/'IF_reference_tile_metrics.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))

    settings=dict(sample=SAMPLE,prediction_mode=PREDICTION_MODE,inference_device=DEVICE if PREDICTION_MODE=='new' else None,model=m['model'],input_files={k:str(v) for k,v in source_inputs.items()},archive_files={k:str(v) for k,v in archive_inputs.items()},manifest_sha256=manifest_hash,
                  probability_source=probability_source,probability_sha256=digest(probability_source) if probability_source else None,method=METHOD,max_order=MAX_ORDER,hann_alpha=HANN_ALPHA,hann_floor=HANN_FLOOR,threshold=THRESHOLD,
                  initial_radius_um=INITIAL_RADIUS_UM,minimum_connected_pixels=math.ceil(np.pi*INITIAL_RADIUS_UM**2/pixel_area),
                  connectivity=CONNECTIVITY,ratio_formula=RATIO_FORMULA,numerator_bands=wn[num_idx].tolist(),denominator_bands=wn[den_idx].tolist(),
                  ratio_offset=offset,ratio_mode=RATIO_MODE,ratio_limits=list(ratio_limits),ratio_gamma=RATIO_GAMMA,
                  ratio_tile_contrast='whole_image_crop',ratio_tile_display_source='registered uint8 RGB of rendered whole-section ratio',IF_display=str(IF_DISPLAY_FILE),IF_IDs=str(IF_MIR_IDS_FILE),
                  IF_tissue=str(IF_MIR_TISSUE_FILE),tile_size_IF_pixels=TILE_SIZE,min_tissue_fraction=MIN_TISSUE_FRACTION,
                  report_format=REPORT_FORMAT,save_detail_files=SAVE_DETAIL_FILES,save_nrrd=SAVE_NRRD,tile_selection=TILE_SELECTION,random_seed=RANDOM_SEED,n_tiles=len(tiles),selected_tiles=[int(t['tile']) for t in selected],objects_per_page=OBJECTS_PER_PAGE,small_object_policy='P threshold unchanged; whole-object radius below initial cutoff',native_MIR_pixel_area_um2=pixel_area,
                  IF_contrast_percentiles=list(IF_CONTRAST_PERCENTILES),IF_gamma=IF_GAMMA,IF_fixed_limits=IF_FIXED_LIMITS,
                  shared_tile_display_grid='IF',shared_tile_spectral_y_limits=True,
                  neg2_bands_cm1=neg2_actual_bands.tolist(),neg2_amide_I_bounds=list(NEG2_AMIDE_I),
                  neg2_normalization='negative mean SG second derivative / trapezoidal area of AsLS+SG Amide I, exact interpolated endpoints; nonpositive areas excluded',
                  neg2_invalid_eligible_pixels=neg2_invalid,neg2_global_vlim=neg2_vlim,neg2_display_percentile=NEG2_DISPLAY_PERCENTILE,
                  skip_empty_small_report=SKIP_EMPTY_SMALL_REPORT,
                  derivative_window=DERIV_WINDOW,derivative_polyorder=DERIV_POLYORDER,
                  IF_tissue_coverage=IF_COVERAGE,cohort=EVALUATION_COHORT,minimum_reference_recovery=MIN_REFERENCE_RECOVERY,minimum_match_iou=MIN_MATCH_IOU,
                  input_hashes=source_hashes,archive_manifest_sha256=manifest_hash,
                  note='Descriptive correspondence, not exhaustive IF truth or model tuning.')
    write_json(OUT/'settings.json',settings)
    write_json(OUT/'run_status.json',{'status':'success','settings_sha256':digest(OUT/'settings.json')})
    print('Completed:',OUT)
    return {'output_dir':str(OUT),'reuse_files_json':str(OUT/'reuse_individual_files.json'),'selected_tiles':[int(t['tile']) for t in selected]}

def run_section(config_json):
    """Execute one method and create a fresh, settings-tagged result directory."""
    cfg=read_config(config_json)
    r,f=cfg["reconstruction"],cfg["reports"]
    tag=lambda x:format(x,".12g").replace(".","p")
    method=r["method"]
    suffix=(f"_alpha{tag(r['hann_alpha'])}_floor{tag(r['hann_floor'])}" if method=="hann" else f"_{r['max_order']}" if method=="max" else "")
    out=cfg["paths"]["output_root"] / (f"{cfg['sample_name']}_{cfg['inference']['model_class']}_{method}{suffix}_P{tag(r['threshold']*100)}_R{tag(r['min_plaque_radius_um'])}um_IFtile{f['tile_size']}_{f['format']}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    try:
        return _run_section(cfg,out)
    except Exception as exc:
        if out.is_dir():
            (out/"run_status.json").write_text(json.dumps({"status":"failed","error":f"{type(exc).__name__}: {exc}"}),encoding="utf-8")
        raise


class MIRIFPlaqueCorrespondence:
    """Pretrained model validation on an aligned MIR–IF section."""

    @classmethod
    def RunFromConfig(cls, config_json):
        return run_section(config_json)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-json","--config",required=True)
    parser.add_argument("--check-inputs",action="store_true",help="Validate configuration and paths without running inference")
    args=parser.parse_args(argv)
    try:
        if args.check_inputs:
            print(json.dumps(read_config(args.config_json),indent=2,default=str))
        else:
            print(json.dumps(run_section(args.config_json),indent=2))
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
