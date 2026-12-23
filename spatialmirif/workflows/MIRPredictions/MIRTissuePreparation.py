"""MIR-only tissue image preparation, independent of IF and model prediction."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
from scipy import ndimage as ndi
from ..config_io import load_config
from ...segmentation._stage import as_2d, mask_image, check_same_grid
from ...segmentation.annotations import edit_spatial_exclusions

PARAMETER_DEFAULTS = {
    'tissue_method':'otsu', 'tissue_polarity':'high',
    'normalization_percentiles':[1.,99.5], 'smooth_sigma_um':8.,
    'manual_normalized_threshold':.15, 'min_component_area_um2':10000.,
    'closing_radius_um':20., 'max_hole_area_um2':10000.,
    'keep_largest_tissue_component':False, 'border_exclusion_um':30.,
}
OPTION_DEFAULTS = {
    'manual_additions':False, 'manual_exclusions':True,
    'manual_mode':'opencv', 'processing_mode':'new', 'save_intermediate_files':False,
    'show_figures':True, 'dpi':300,
}
PATH_NAMES={'mir_reference_nrrd','output_dir','manual_additions_nrrd','manual_exclusions_nrrd','existing_tissue_mask_nrrd','existing_tissue_metadata_json'}

def read_config(config_json):
    path=Path(config_json).expanduser().resolve()
    c=load_config(path)
    if c.get('$schema_version')!=1:raise ValueError('Expected schema version 1')
    if set(c)-{'$schema_version','sample_name','paths','parameters','options'}:raise ValueError('Unknown configuration keys')
    sample=c.get('sample_name')
    if not isinstance(sample,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',sample):raise ValueError('Invalid sample_name')
    raw=c['paths']
    if set(raw)-PATH_NAMES:raise ValueError('Unknown paths')
    for k in ('mir_reference_nrrd','output_dir'):
        if not raw.get(k):raise ValueError(f'Missing path: {k}')
    paths={k:((path.parent/Path(v).expanduser()).resolve() if v else None) for k,v in raw.items()}
    for k in ('manual_additions_nrrd','manual_exclusions_nrrd','existing_tissue_mask_nrrd','existing_tissue_metadata_json'):paths.setdefault(k,None)
    p=c.get('parameters',{});o=c.get('options',{})
    if set(p)-set(PARAMETER_DEFAULTS) or set(o)-set(OPTION_DEFAULTS):raise ValueError('Unknown parameters/options')
    p={**PARAMETER_DEFAULTS,**p};o={**OPTION_DEFAULTS,**o}
    if p['tissue_method'] not in ('otsu','manual_normalized_threshold') or p['tissue_polarity'] not in ('high','low'):raise ValueError('Invalid tissue detection method/polarity')
    lo,hi=p['normalization_percentiles']
    if not 0<=lo<hi<=100:raise ValueError('Invalid normalization percentiles')
    if not 0<=p['manual_normalized_threshold']<=1:raise ValueError('Invalid manual threshold')
    for k in ('smooth_sigma_um','min_component_area_um2','closing_radius_um','max_hole_area_um2','border_exclusion_um'):
        if not np.isfinite(p[k]) or p[k]<0:raise ValueError(f'Invalid parameter: {k}')
    if not isinstance(p['keep_largest_tissue_component'],bool):raise ValueError('keep_largest_tissue_component must be boolean')
    for k in ('manual_additions','manual_exclusions','save_intermediate_files','show_figures'):
        if not isinstance(o[k],bool):raise ValueError(f'{k} must be boolean')
    if o['processing_mode'] not in ('new','edit_existing'):raise ValueError('Invalid processing_mode')
    for key in ('existing_tissue_mask_nrrd','existing_tissue_metadata_json'):
        if o['processing_mode']=='edit_existing' and paths[key] is None:raise ValueError(f'edit_existing requires {key}')
        if o['processing_mode']=='new' and paths[key] is not None:raise ValueError(f'{key} is only supported in edit_existing mode')
    if o['manual_mode'] not in ('opencv','load','none'):raise ValueError('Invalid manual_mode')
    if not isinstance(o['dpi'],int) or o['dpi']<=0:raise ValueError('Invalid dpi')
    if o['manual_mode']=='load':
        for name in ('manual_additions','manual_exclusions'):
            if o[name] and paths[name+'_nrrd'] is None:raise ValueError(f'Load mode requires {name}_nrrd')
    return {'sample_name':sample,'paths':paths,'parameters':p,'options':o}

def check_inputs(config):
    paths=config['paths']
    for k,v in paths.items():
        if k!='output_dir' and v is not None and not v.is_file():raise FileNotFoundError(v)
    if paths['output_dir'].exists():raise FileExistsError(f'Output directory already exists; choose a fresh directory: {paths["output_dir"]}')
    return {k:str(v) if v is not None else None for k,v in paths.items()}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def normalize_mir(a,percentiles):
    valid=np.isfinite(a)
    values=a[valid]
    if not values.size:raise ValueError('No finite MIR intensity')
    lo,hi=np.percentile(values,percentiles)
    if not hi>lo:
        lo,hi=float(values.min()),float(values.max())
    if not hi>lo:
        raise ValueError('Constant MIR image: check input.')
    b=np.zeros(a.shape,np.float32)
    b[valid]=np.clip((a[valid]-lo)/(hi-lo),0.,1.)
    return b,valid,(float(lo),float(hi))
def otsu_01(values,bins=256):
    h,e=np.histogram(values,bins=bins,range=(0,1));x=(e[1:]+e[:-1])/2
    p=h.astype(float)/h.sum()
    w=np.cumsum(p);mu=np.cumsum(p*x)
    den=w*(1-w)
    discr=np.full_like(den,-np.inf)
    valid=den>0
    discr[valid]=(mu[-1]*w[valid]-mu[valid])**2/den[valid]
    if not valid.any():raise ValueError('No intensity contrast for Otsu.')
    return float(x[np.argmax(discr)])
def remove_small(mask,min_pixels):
    if min_pixels<=1:return mask.copy()
    lab,n=ndi.label(mask,ndi.generate_binary_structure(2,2))
    keep=np.bincount(lab.ravel(),minlength=n+1)>=min_pixels;keep[0]=False
    return keep[lab]
def fill_small_interior_holes(mask,max_px):
    if max_px<=0:return mask.copy()
    lab,n=ndi.label(~mask,ndi.generate_binary_structure(2,1))
    cnt=np.bincount(lab.ravel(),minlength=n+1)
    fill=(cnt<=max_px);fill[0]=False
    border_ids=np.unique(np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]])
    fill[border_ids]=False
    return mask|fill[lab]
def physical_disk(radius,sx,sy):
    yy,xx=np.ogrid[-math.ceil(radius/sy):math.ceil(radius/sy)+1,-math.ceil(radius/sx):math.ceil(radius/sx)+1]
    return (yy*sy)**2+(xx*sx)**2<=radius**2
def automatic_tissue(raw,sx,sy,params):
    """Preserve the validated W1 notebook detection algorithm."""
    ROBUST_NORMALIZATION_PERCENTILES=params["normalization_percentiles"]
    SMOOTH_SIGMA_UM=params["smooth_sigma_um"]
    TISSUE_METHOD=params["tissue_method"]
    TISSUE_POLARITY=params["tissue_polarity"]
    MANUAL_NORMALIZED_THRESHOLD=params["manual_normalized_threshold"]
    MIN_TISSUE_COMPONENT_AREA_UM2=params["min_component_area_um2"]
    CLOSING_RADIUS_UM=params["closing_radius_um"]
    MAX_HOLE_AREA_UM2=params["max_hole_area_um2"]
    KEEP_LARGEST_TISSUE_COMPONENT=params["keep_largest_tissue_component"]
    norm,finite,limits=normalize_mir(raw,ROBUST_NORMALIZATION_PERCENTILES)
    if SMOOTH_SIGMA_UM>0:
        sigma=(SMOOTH_SIGMA_UM/sy,SMOOTH_SIGMA_UM/sx)
        den=ndi.gaussian_filter(finite.astype(np.float32),sigma)
        sm=np.divide(ndi.gaussian_filter(norm,sigma),den,out=np.zeros_like(norm),where=den>1e-6)
    else:sm=norm
    at=otsu_01(sm[finite]) if TISSUE_METHOD=='otsu' else MANUAL_NORMALIZED_THRESHOLD
    thresholded=finite&((sm>at) if TISSUE_POLARITY=='high' else (sm<at))
    cleaned=remove_small(thresholded,math.ceil(MIN_TISSUE_COMPONENT_AREA_UM2/(sx*sy)))
    if CLOSING_RADIUS_UM>0:
        # Padding prevents closing from removing tissue that touches an image edge.
        disk=physical_disk(CLOSING_RADIUS_UM,sx,sy)
        ry,rx=np.array(disk.shape)//2
        padded=np.pad(cleaned,((ry,ry),(rx,rx)),mode='edge')
        cleaned=ndi.binary_closing(padded,structure=disk)[ry:ry+cleaned.shape[0],rx:rx+cleaned.shape[1]]
    cleaned=fill_small_interior_holes(cleaned,math.floor(MAX_HOLE_AREA_UM2/(sx*sy)))
    if KEEP_LARGEST_TISSUE_COMPONENT:
        lab,n=ndi.label(cleaned,ndi.generate_binary_structure(2,2))
        if n:
            counts=np.bincount(lab.ravel());counts[0]=0;cleaned=lab==np.argmax(counts)
    if not cleaned.any():raise ValueError('Automatic tissue mask is empty. Review detection polarity and thresholds.')
    return norm,sm,thresholded,cleaned,at,limits


def remove_border(mask, margin_um, sx_um, sy_um):
    """Physical EDT with explicit background outside all image edges."""
    mask=np.asarray(mask,bool)
    d=ndi.distance_transform_edt(np.pad(mask,1,constant_values=False),sampling=(sy_um,sx_um))[1:-1,1:-1]
    excluded=mask&(d<=margin_um) if margin_um>0 else np.zeros_like(mask)
    return mask&~excluded,excluded

def _read_mask(path, reference, shape):
    import SimpleITK as sitk
    if path is None:return np.zeros(shape,bool)
    im=sitk.ReadImage(str(path))
    if not check_same_grid(im,reference,atol=1e-6):raise ValueError(f'Mask grid mismatch: {path}')
    a=as_2d(im)
    if not np.isin(a,[0,1,255]).all():raise ValueError(f'Nonbinary manual mask: {path}')
    return a>0

def _panel(ax,image,title,limits=None):
    ax.imshow(image,cmap='gray',vmin=limits[0] if limits else 0,vmax=limits[1] if limits else 1,interpolation='nearest')
    ax.set_title(title);ax.axis('off')

def _contour(ax,mask,color):
    if mask.any():
        h,w=mask.shape
        ax.contour(np.arange(-1,w+1),np.arange(-1,h+1),np.pad(mask,1).astype(float),levels=[.5],colors=color,linewidths=.6)
    ax.set_xlim(-.5,mask.shape[1]-.5);ax.set_ylim(mask.shape[0]-.5,-.5)

def _edit(image, boundary, initial, *, sample, kind, display_limits, selectable_domain=None):
    if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('OpenCV requires a desktop display. Run locally or use manual_mode=load/none.')
    return edit_spatial_exclusions(image,starting_mask=initial,return_shapes=True,
        selectable_mask=selectable_domain if selectable_domain is not None else (boundary if kind=='exclude' else None),boundary_mask=boundary,
        display_limits=display_limits,edit_color=(0,0,255) if kind=='exclude' else (0,255,255),
        undo_limit=20,allow_start_outside=True,title=f'{sample} — MIR 1650 {kind}')

# Keys in both legacy notebook and package W1 metadata.
_RECIPE_KEYS = {
    'tissue_method':'method','tissue_polarity':'polarity',
    'normalization_percentiles':'normalization_percentiles',
    'smooth_sigma_um':'smooth_sigma_um','min_component_area_um2':'min_component_area_um2',
    'closing_radius_um':'closing_radius_um','max_hole_area_um2':'max_hole_area_um2',
    'keep_largest_tissue_component':'keep_largest','border_exclusion_um':'border_um',
}


def _revision_inputs(c, ref, image, source_hash):
    """Check that the parent mask and metadata really belong to this MIR image."""
    paths=c['paths']; old_path=paths['existing_tissue_mask_nrrd']
    meta_path=paths['existing_tissue_metadata_json']
    mask_hash=sha256(old_path); meta_hash=sha256(meta_path)
    old=json.loads(meta_path.read_text(encoding='utf-8'))
    if old.get('status')!='success' or old.get('sample')!=c['sample_name']:
        raise ValueError('Previous W1 metadata status/sample mismatch')
    if old.get('source_image_sha256')!=source_hash:
        raise ValueError('Previous W1 source image hash mismatch; use the original NRRD')
    if old.get('mask_sha256')!=mask_hash:
        raise ValueError('Previous W1 mask hash mismatch')
    if old.get('geometry',{}).get('unit')!='mm':
        raise ValueError('Previous W1 metadata must use mm geometry')
    g=old['geometry']
    if tuple(g['shape_yx'])!=image.shape or tuple(g['native_shape'])!=tuple(reversed(ref.GetSize())):
        raise ValueError('Previous W1 geometry shape mismatch')
    for key,actual in [('spacing',ref.GetSpacing()),('origin',ref.GetOrigin()),('direction',ref.GetDirection())]:
        np.testing.assert_allclose(g[key],actual,rtol=0,atol=1e-6,err_msg=f'Previous W1 {key} mismatch')
    previous=_read_mask(old_path,ref,image.shape)
    if not previous.any() or int(previous.sum())!=old['counts']['final']:
        raise ValueError('Previous W1 mask is empty or pixel count mismatch')
    if np.any(previous&~np.isfinite(image)):
        raise ValueError('Previous W1 contains nonfinite reference pixels')
    p={key:old[field] for key,field in _RECIPE_KEYS.items()}
    p['manual_normalized_threshold']=float(old['normalized_threshold'])
    if not np.isfinite(p['border_exclusion_um']) or p['border_exclusion_um']<0:
        raise ValueError('Invalid previous border')
    return previous,old,p,mask_hash,meta_hash


def _revision_masks(c, ref, image, previous, old, p, sx, sy):
    """Keep prior decisions. Recover a conservative restoration domain only if needed."""
    o=c['options'];paths=c['paths'];sample=c['sample_name'];mode=o['manual_mode']
    _,finite,limits=normalize_mir(image,p['normalization_percentiles'])
    domain=previous.copy();shapes={}
    additions=np.zeros_like(previous)
    if mode!='none' and o['manual_additions']:
        _,_,_,automatic,threshold,_=automatic_tissue(image,sx,sy,p)
        # Recomputed automatic tissue must agree with the original detection.
        original_count=old.get('original_automatic_pixels',old['counts'].get('automatic'))
        if original_count is None or int(automatic.sum())!=int(original_count) or not np.isclose(threshold,old['normalized_threshold'],atol=1e-10,rtol=0):
            raise ValueError('Cannot verify original automatic tissue; disable manual_additions to edit exclusions only')
        permitted,_=remove_border(automatic,p['border_exclusion_um'],sx,sy)
        # Erosion of automatic tissue is a subset of erosion after original manual
        # additions. Never erode the curated previous mask (would grow all holes).
        domain=(permitted|previous)&finite
        restore_domain=domain&~previous
        additions=_read_mask(paths['manual_additions_nrrd'],ref,image.shape)&restore_domain
        if mode=='opencv' and restore_domain.any():
            additions,shapes['add']=_edit(image,previous,additions,sample=sample,kind='add',
                                          display_limits=limits,selectable_domain=domain)
        additions=np.asarray(additions,bool)&restore_domain
    augmented=previous|additions
    exclusions=np.zeros_like(previous)
    if mode!='none' and o['manual_exclusions']:
        exclusions=_read_mask(paths['manual_exclusions_nrrd'],ref,image.shape)&augmented
        if mode=='opencv':
            exclusions,shapes['exclude']=_edit(image,augmented,exclusions,sample=sample,kind='exclude',display_limits=limits)
    exclusions=np.asarray(exclusions,bool)&augmented
    eligible=augmented&~exclusions&finite
    if not eligible.any():raise ValueError('No finite tissue remains after manual exclusion')
    added=eligible&~previous;removed=previous&~eligible
    return eligible,added,removed,domain,shapes,limits


def _run_revision(c, ref, image, source_hash, sx, sy):
    import SimpleITK as sitk
    from PIL import Image
    import matplotlib.pyplot as plt
    paths=c['paths'];out=paths['output_dir'];o=c['options'];sample=c['sample_name']
    previous,old,p,mask_hash,meta_hash=_revision_inputs(c,ref,image,source_hash)
    eligible,added,removed,domain,shapes,limits=_revision_masks(c,ref,image,previous,old,p,sx,sy)
    # Reject concurrent changes, including changes made while an editor was open.
    for path,expected in [(paths['mir_reference_nrrd'],source_hash),(paths['existing_tissue_mask_nrrd'],mask_hash),
                          (paths['existing_tissue_metadata_json'],meta_hash)]:
        if sha256(path)!=expected:raise RuntimeError(f'Input changed during revision: {path}')
    pixel_area=float(sx*sy)
    counts={'previous':int(previous.sum()),'additional':int(added.sum()),
            'manual_removed':int(removed.sum()),'final':int(eligible.sum())}
    assert counts['previous']+counts['additional']-counts['manual_removed']==counts['final']
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{out.name}_pending_',dir=out.parent))
    try:
        name='MIR_final_eligible_tissue.nrrd'
        sitk.WriteImage(mask_image(eligible,ref),str(tmp/name),True)
        Image.fromarray(eligible.astype(np.uint8)*255).save(tmp/'MIR_final_eligible_tissue.png')
        if o['save_intermediate_files']:
            for key,mask in {'previous_tissue':previous,'manual_additions':added,
                             'manual_exclusions':removed,'revision_allowed_domain':domain}.items():
                sitk.WriteImage(mask_image(mask,ref),str(tmp/f'MIR_{key}.nrrd'),True)
        fig,axs=plt.subplots(2,3,figsize=(15,10),layout='constrained')
        _panel(axs[0,0],image,'A  MIR 1650 cm⁻¹',limits)
        _panel(axs[0,1],image,f'B  Previous tissue | {previous.sum()*pixel_area/1e6:.4f} mm²',limits);_contour(axs[0,1],previous,'cyan')
        _panel(axs[0,2],image,'C  Allowed editing domain',limits);_contour(axs[0,2],domain,'lime')
        _panel(axs[1,0],image,f'D  Restored tissue | {added.sum()*pixel_area/1e6:.4f} mm²',limits);_contour(axs[1,0],added,'gold')
        _panel(axs[1,1],image,f'E  Removed tissue | {removed.sum()*pixel_area/1e6:.4f} mm²',limits);_contour(axs[1,1],removed,'red')
        _panel(axs[1,2],image,f'F  Final tissue (cyan) | {eligible.sum()*pixel_area/1e6:.4f} mm²',limits);_contour(axs[1,2],eligible,'cyan')
        fig.suptitle(f'{sample} | MIR-only tissue revision')
        try:
            fig.savefig(tmp/'MIR_tissue_QC.png',dpi=o['dpi'],bbox_inches='tight',facecolor='white')
            if o['show_figures']:plt.show()
        finally:plt.close(fig)
        meta={'status':'success','sample':sample,'source_image':str(paths['mir_reference_nrrd']),
              'source_image_sha256':source_hash,'geometry':old['geometry'],
              **{field:p[key] for key,field in _RECIPE_KEYS.items()},
              'normalized_threshold':old['normalized_threshold'],
              'original_automatic_pixels':old.get('original_automatic_pixels',old['counts'].get('automatic')),
              'processing_mode':'edit_existing','manual_mode':o['manual_mode'],
              'draw_additions':o['manual_additions'],'draw_exclusions':o['manual_exclusions'],
              'opencv_shapes':shapes,'processing_order':['previous_final_mask','restore_within_verified_original_interior','manual_exclusion','finite_image_check'],
              'border_include_manual_exclusions':False,'manual_exclusions_clipped_to_after_border':True,
              'previous_mask_file':str(paths['existing_tissue_mask_nrrd']),'previous_mask_sha256':mask_hash,
              'previous_metadata_file':str(paths['existing_tissue_metadata_json']),'previous_metadata_sha256':meta_hash,
              'loaded_additions_file':str(paths['manual_additions_nrrd']) if paths['manual_additions_nrrd'] else None,
              'loaded_exclusions_file':str(paths['manual_exclusions_nrrd']) if paths['manual_exclusions_nrrd'] else None,
              'counts':counts,'final_tissue_area_mm2':counts['final']*pixel_area/1e6,
              'mask_file':str(out/name),'mask_sha256':sha256(tmp/name),'spectral_validity_checked':False}
        (tmp/'tissue_preparation.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(f'{sample}: {counts["previous"]:,} previous | +{counts["additional"]:,} restored | -{counts["manual_removed"]:,} removed | {counts["final"]:,} final pixels')
    print(f'Final tissue: {meta["final_tissue_area_mm2"]:.4f} mm² | Output: {out}')
    return {'output_dir':str(out),**meta}


def run_section(config_json):
    import SimpleITK as sitk
    from PIL import Image
    import matplotlib.pyplot as plt
    c=read_config(config_json);check_inputs(c)
    sample=c['sample_name'];p=c['parameters'];o=c['options'];paths=c['paths']
    source=paths['mir_reference_nrrd'];out=paths['output_dir']
    source_hash=sha256(source)
    ref=sitk.ReadImage(str(source))
    image=as_2d(ref).astype(np.float32)
    native_shape=tuple(reversed(ref.GetSize()))
    spacing=np.asarray(ref.GetSpacing(),float);origin=np.asarray(ref.GetOrigin(),float);direction=np.asarray(ref.GetDirection(),float)
    if not np.isfinite(spacing).all() or np.any(spacing<=0) or not np.isfinite(origin).all():raise ValueError('Invalid NRRD geometry')
    D=direction.reshape(ref.GetDimension(),ref.GetDimension())
    np.testing.assert_allclose(D.T@D,np.eye(ref.GetDimension()),rtol=0,atol=1e-5)
    sx,sy=spacing[:2]*1000.;pixel_area=float(sx*sy)
    if o['processing_mode']=='edit_existing':
        return _run_revision(c,ref,image,source_hash,sx,sy)
    _,_,thresholded,automatic,threshold_value,limits=automatic_tissue(image,sx,sy,p)
    if o['show_figures']:
        fig,axes=plt.subplots(1,2,figsize=(10,7),layout='constrained')
        _panel(axes[0],image,'MIR 1650',limits)
        _panel(axes[1],image,'Automatic tissue — review before editing',limits);_contour(axes[1],automatic,'lime')
        plt.show();plt.close(fig)
    additions=np.zeros_like(automatic);exclusions=np.zeros_like(automatic);shapes={}
    mode=o['manual_mode']
    if mode!='none' and o['manual_additions']:
        additions=_read_mask(paths['manual_additions_nrrd'],ref,image.shape)
        if mode=='opencv':additions,shapes['add']=_edit(image,automatic,additions,sample=sample,kind='add',display_limits=limits)
    augmented=automatic|additions
    after_border,border=remove_border(augmented,p['border_exclusion_um'],sx,sy)
    if not after_border.any():raise ValueError('No tissue remains after border exclusion')
    if mode!='none' and o['manual_exclusions']:
        exclusions=_read_mask(paths['manual_exclusions_nrrd'],ref,image.shape)&after_border
        if mode=='opencv':exclusions,shapes['exclude']=_edit(image,after_border,exclusions,sample=sample,kind='exclude',display_limits=limits)
    exclusions=np.asarray(exclusions,bool)&after_border
    curated=after_border&~exclusions
    eligible=curated&np.isfinite(image)
    if not eligible.any():raise ValueError('No finite tissue remains after manual exclusion')
    if sha256(source)!=source_hash:raise RuntimeError('Source image changed during processing')
    counts={'automatic':int(automatic.sum()),'additional':int((additions&~automatic).sum()),'border_removed':int(border.sum()),'manual_removed':int(exclusions.sum()),'nonfinite_image_removed':int((curated&~eligible).sum()),'final':int(eligible.sum())}
    assert counts['automatic']+counts['additional']-counts['border_removed']-counts['manual_removed']-counts['nonfinite_image_removed']==counts['final']
    # Commit outputs only after all manual edits have been saved and checks pass.
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=f'.{out.name}_pending_',dir=out.parent))
    try:
        mask_name='MIR_final_eligible_tissue.nrrd'
        sitk.WriteImage(mask_image(eligible,ref),str(tmp/mask_name),True)
        Image.fromarray(eligible.astype(np.uint8)*255).save(tmp/'MIR_final_eligible_tissue.png')
        if o['save_intermediate_files']:
            for name,a in {'automatic_tissue':automatic,'manual_additions':additions,'manual_exclusions':exclusions,'excluded_border':border}.items():
                sitk.WriteImage(mask_image(a,ref),str(tmp/f'MIR_{name}.nrrd'),True)
        fig,axs=plt.subplots(2,3,figsize=(15,10),layout='constrained')
        _panel(axs[0,0],image,'A  MIR 1650 cm⁻¹',limits)
        _panel(axs[0,1],thresholded,'B  Automatic threshold')
        _panel(axs[0,2],image,'C  Cleaned automatic tissue',limits);_contour(axs[0,2],automatic,'lime')
        _panel(axs[1,0],image,f'D  Border exclusion ({p["border_exclusion_um"]:g} µm)',limits);_contour(axs[1,0],border,'orange');_contour(axs[1,0],after_border,'lime')
        _panel(axs[1,1],image,'E  Manual exclusions (red)',limits);_contour(axs[1,1],after_border,'lime');_contour(axs[1,1],exclusions,'red')
        _panel(axs[1,2],image,f'F  Final tissue (cyan) | {eligible.sum()*pixel_area/1e6:.4f} mm²',limits);_contour(axs[1,2],eligible,'cyan')
        fig.suptitle(f'{sample} | MIR-only tissue image preparation')
        try:
            fig.savefig(tmp/'MIR_tissue_QC.png',dpi=o['dpi'],bbox_inches='tight',facecolor='white')
            if o['show_figures']:plt.show()
        finally:plt.close(fig)
        meta={'status':'success','processing_mode':'new','sample':sample,'source_image':str(source),'source_image_sha256':source_hash,
              'geometry':{'shape_yx':list(image.shape),'native_shape':list(native_shape),'spacing':spacing.tolist(),'origin':origin.tolist(),'direction':direction.tolist(),'unit':'mm','spacing_xy_um':[float(sx),float(sy)]},
              'method':p['tissue_method'],'polarity':p['tissue_polarity'],'normalization_percentiles':p['normalization_percentiles'],'normalized_threshold':threshold_value,
              'smooth_sigma_um':p['smooth_sigma_um'],'min_component_area_um2':p['min_component_area_um2'],'closing_radius_um':p['closing_radius_um'],'max_hole_area_um2':p['max_hole_area_um2'],'keep_largest':p['keep_largest_tissue_component'],'manual_mode':mode,'draw_additions':o['manual_additions'],'draw_exclusions':o['manual_exclusions'],'opencv_shapes':shapes,'loaded_additions_file':str(paths['manual_additions_nrrd']) if paths['manual_additions_nrrd'] else None,'loaded_exclusions_file':str(paths['manual_exclusions_nrrd']) if paths['manual_exclusions_nrrd'] else None,
              'border_um':p['border_exclusion_um'],'processing_order':['automatic','manual_additions','border_exclusion','manual_exclusion','finite_image_check'],'border_include_manual_exclusions':False,'manual_exclusions_clipped_to_after_border':True,
              'counts':counts,'final_tissue_area_mm2':counts['final']*pixel_area/1e6,'mask_file':str(out/mask_name),'mask_sha256':sha256(tmp/mask_name),'spectral_validity_checked':False}
        (tmp/'tissue_preparation.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf-8')
        if out.exists():raise FileExistsError(out)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(f'{sample}: {counts["final"]:,} eligible pixels | {meta["final_tissue_area_mm2"]:.4f} mm²')
    print('Output:',out)
    return {'output_dir':str(out),**meta}

class MIRTissuePreparation:
    """MIR-only tissue preparation workflow."""
    @classmethod
    def RunFromConfig(cls,config_json):
        return run_section(config_json)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config-json','--config',required=True)
    ap.add_argument('--check-inputs',action='store_true')
    args=ap.parse_args(argv)
    try:
        if args.check_inputs:print(json.dumps(check_inputs(read_config(args.config_json)),indent=2))
        else:run_section(args.config_json)
    except Exception as exc:
        print(f'ERROR ({type(exc).__name__}): {exc}',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':
    raise SystemExit(main())
