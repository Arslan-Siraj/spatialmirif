"""Tests for the MIR-only tissue workflow and shared editor domain logic."""
import hashlib
import json
import numpy as np
import pytest
import SimpleITK as sitk

from spatialmirif.workflows.MIRPredictions.MIRTissuePreparation import (
    MIRTissuePreparation, remove_border, read_config,
)

def test_border_includes_image_edges_and_does_not_erode_manual_holes():
    auto=np.ones((20,20),bool)
    after,border=remove_border(auto,2.,1.,1.)
    assert after.sum()==16*16
    assert border.sum()==20*20-16*16
    manual=np.zeros_like(auto);manual[10,10]=True
    final=after&~manual
    assert final[10,9] and not final[10,10]

def test_w1_load_mode_geometry_outputs_and_exclusion_order(tmp_path,monkeypatch):
    monkeypatch.setenv('MPLBACKEND','Agg')
    yy,xx=np.ogrid[:80,:100]
    tissue=((yy-40)/30)**2+((xx-50)/40)**2<=1
    image=(.02+.8*tissue+.01*np.random.default_rng(42).random(tissue.shape)).astype(np.float32)
    image[42,50]=np.nan
    ref=sitk.GetImageFromArray(image[None]);ref.SetSpacing((.004338395,.004338395,.01))
    ref.SetOrigin((14.83,3.49,0.));ref.SetDirection((-1.,0.,0.,0.,1.,0.,0.,0.,1.))
    sitk.WriteImage(ref,str(tmp_path/'mir.nrrd'))
    exclusion=np.zeros(tissue.shape,np.uint8);exclusion[30:37,30:37]=1;exclusion[:4,:4]=1
    ex=sitk.GetImageFromArray(exclusion[None]);ex.CopyInformation(ref);sitk.WriteImage(ex,str(tmp_path/'exclude.nrrd'))
    cfg={'$schema_version':1,'sample_name':'synthetic','paths':{'mir_reference_nrrd':'mir.nrrd','output_dir':'out','manual_exclusions_nrrd':'exclude.nrrd'},
         'parameters':{'border_exclusion_um':10.,'min_component_area_um2':200.},
         'options':{'manual_mode':'load','show_figures':False,'dpi':50}}
    p=tmp_path/'config.json';p.write_text(json.dumps(cfg))
    result=MIRTissuePreparation.RunFromConfig(p)
    out=tmp_path/'out'
    assert set(x.name for x in out.iterdir())=={'MIR_final_eligible_tissue.nrrd','MIR_final_eligible_tissue.png','MIR_tissue_QC.png','tissue_preparation.json'}
    im=sitk.ReadImage(str(out/'MIR_final_eligible_tissue.nrrd'))
    assert im.GetSize()==ref.GetSize()
    np.testing.assert_allclose(im.GetOrigin(),ref.GetOrigin())
    np.testing.assert_allclose(im.GetSpacing(),ref.GetSpacing())
    np.testing.assert_allclose(im.GetDirection(),ref.GetDirection())
    mask=sitk.GetArrayFromImage(im)[0].astype(bool)
    assert not mask[42,50] and not mask[33,33] and mask[33,29]
    assert not np.any(mask&exclusion)
    assert result['counts']['manual_removed']==49
    assert int(mask.sum())==result['counts']['final']
    assert hashlib.sha256((out/'MIR_final_eligible_tissue.nrrd').read_bytes()).hexdigest()==result['mask_sha256']
    with pytest.raises(FileExistsError):MIRTissuePreparation.RunFromConfig(p)

def test_editor_locks_outside_and_clips_crossing_shapes(monkeypatch):
    """Exercise editor callbacks without opening an actual desktop window."""
    import sys
    from types import SimpleNamespace
    from spatialmirif.segmentation.annotations import edit_spatial_exclusions
    cv=SimpleNamespace(EVENT_MOUSEWHEEL=10,EVENT_MBUTTONDOWN=3,EVENT_MBUTTONUP=6,
        EVENT_MOUSEMOVE=0,EVENT_LBUTTONDOWN=1,EVENT_LBUTTONUP=4,EVENT_RBUTTONDOWN=2,
        WINDOW_AUTOSIZE=1,INTER_LINEAR=1,INTER_NEAREST=0,BORDER_CONSTANT=0,
        COLOR_GRAY2BGR=8,FONT_HERSHEY_SIMPLEX=0,WND_PROP_VISIBLE=0,error=RuntimeError)
    for name in ('namedWindow','putText','imshow','destroyWindow','polylines','line'):
        setattr(cv,name,lambda *a,**k:None)
    cv.setMouseCallback=lambda _,f:setattr(cv,'callback',f)
    cv.warpAffine=lambda a,*args,**kwargs:a.copy()
    cv.cvtColor=lambda a,mode:np.repeat(a[...,None],3,axis=-1)
    cv.addWeighted=lambda a,x,b,y,z:(a*x+b*y).astype(np.uint8)
    cv.getWindowProperty=lambda *a:1
    def rectangle(a,p0,p1,v,width):
        if width==-1:
            x0,x1=sorted([p0[0],p1[0]]);y0,y1=sorted([p0[1],p1[1]])
            a[y0:y1+1,x0:x1+1]=v
    cv.rectangle=rectangle
    def wait_key(_):
        event=cv.events.pop(0)
        if isinstance(event,str):return ord(event)
        for e,x,y in event:cv.callback(e,x,y,0,None)
        return -1
    cv.waitKey=wait_key
    monkeypatch.setitem(sys.modules,'cv2',cv)
    image=np.full((20,20),.5,np.float32)
    domain=np.zeros_like(image,bool);domain[5:15,5:15]=True
    cv.events=['r','b',[(1,1,1),(4,9,9)],[(1,10,10),(4,18,18)],'s']
    mask,shapes=edit_spatial_exclusions(image,starting_mask=np.ones_like(domain),
        selectable_mask=domain,boundary_mask=domain,display_limits=(0.,1.),
        return_shapes=True,undo_limit=20)
    assert not (mask&~domain).any() and mask.sum()==25
    assert mask[14,14] and not mask[5,5] and len(shapes)==1
    cv.events=['b',[(1,10,10),(4,18,18)],'u','s']
    mask=edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.))
    assert not mask.any()
    # MIR enables unrestricted geometry, but the committed mask stays locked.
    cv.events=['b',[(1,1,1),(4,9,9)],'s']
    mask=edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.),
                                 allow_start_outside=True)
    expected=np.zeros_like(domain);expected[5:10,5:10]=True
    np.testing.assert_array_equal(mask,expected)
    cv.events=['b',[(1,1,1),(4,3,3)],'s']
    mask=edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.),
                                 allow_start_outside=True)
    assert not mask.any()
    # Use an axis-aligned polygon with all vertices outside the eligible island.
    # This deterministic mock implements fillPoly for the rectangle used here.
    def fill_poly(a,vertices,value):
        v=np.asarray(vertices[0]);lo=v.min(0);hi=v.max(0)
        a[lo[1]:hi[1]+1,lo[0]:hi[0]+1]=value
    cv.fillPoly=fill_poly
    cv.events=['p',[(1,1,1),(1,18,1),(1,18,18),(1,1,18)],'\r','s']
    mask,shapes=edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.),
                                         allow_start_outside=True,return_shapes=True)
    np.testing.assert_array_equal(mask,domain)
    assert len(shapes)==1 and shapes[0]['points_xy'][0]==[1,1]
    # Freehand also starts outside and clips to the same eligible island.
    cv.events=['f',[(1,1,1),(0,18,1),(0,18,18),(4,1,18)],'s']
    mask=edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.),
                                 allow_start_outside=True)
    np.testing.assert_array_equal(mask,domain)
    cv.events=['q']
    with pytest.raises(RuntimeError):
        edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.))


def test_revision_without_intermediates_preserves_parent_and_border(tmp_path,monkeypatch):
    from importlib import import_module
    w1=import_module('spatialmirif.workflows.MIRPredictions.MIRTissuePreparation')
    monkeypatch.setenv('MPLBACKEND','Agg')
    yy,xx=np.ogrid[:60,:80]
    tissue=((yy-30)/23)**2+((xx-40)/30)**2<=1
    image=(.02+.8*tissue+.01*np.random.default_rng(42).random(tissue.shape)).astype(np.float32)
    ref=sitk.GetImageFromArray(image[None]);ref.SetSpacing((.004,.004,.01))
    ref.SetOrigin((14.,3.,0.))
    sitk.WriteImage(ref,str(tmp_path/'mir.nrrd'))
    def save_mask(name,mask):
        im=sitk.GetImageFromArray(mask[None].astype(np.uint8));im.CopyInformation(ref)
        sitk.WriteImage(im,str(tmp_path/name))
    def run(cfg):
        p=tmp_path/'config.json';p.write_text(json.dumps(cfg));return w1.run_section(p)
    hole=np.zeros_like(tissue);hole[27:33,37:43]=True
    save_mask('hole.nrrd',hole)
    cfg={'$schema_version':1,'sample_name':'synthetic',
         'paths':{'mir_reference_nrrd':'mir.nrrd','output_dir':'original','manual_exclusions_nrrd':'hole.nrrd'},
         'parameters':{'border_exclusion_um':12.,'min_component_area_um2':100.},
         'options':{'manual_mode':'load','show_figures':False,'dpi':50}}
    parent=run(cfg)
    previous=sitk.GetArrayFromImage(sitk.ReadImage(parent['mask_file']))[0].astype(bool)
    old_hash=parent['mask_sha256']
    removal=np.zeros_like(tissue);removal[35:38,40:44]=True
    save_mask('remove.nrrd',removal)
    cfg['paths']={'mir_reference_nrrd':'mir.nrrd','output_dir':'revision',
                   'existing_tissue_mask_nrrd':'original/MIR_final_eligible_tissue.nrrd',
                   'existing_tissue_metadata_json':'original/tissue_preparation.json',
                   'manual_exclusions_nrrd':'remove.nrrd'}
    cfg['options']['processing_mode']='edit_existing'
    cfg['parameters']['border_exclusion_um']=999. # ignored deliberately
    original_auto=w1.automatic_tissue
    def forbidden(*args):raise AssertionError('Exclusion-only revision must not rerun detection')
    monkeypatch.setattr(w1,'automatic_tissue',forbidden)
    revised=run(cfg)
    actual=sitk.GetArrayFromImage(sitk.ReadImage(revised['mask_file']))[0].astype(bool)
    np.testing.assert_array_equal(actual,previous&~removal)
    assert revised['border_um']==12.
    assert w1.sha256(parent['mask_file'])==old_hash
    assert len(list((tmp_path/'revision').iterdir()))==4
    # Second revision: restore a hole, while a full-image seed cannot add background.
    monkeypatch.setattr(w1,'automatic_tissue',original_auto)
    save_mask('restore.nrrd',np.ones_like(tissue))
    cfg['paths'].update(output_dir='restored',existing_tissue_mask_nrrd='revision/MIR_final_eligible_tissue.nrrd',
        existing_tissue_metadata_json='revision/tissue_preparation.json',manual_exclusions_nrrd=None,
        manual_additions_nrrd='restore.nrrd')
    cfg['options'].update(manual_additions=True,manual_exclusions=False)
    final=run(cfg)
    restored=sitk.GetArrayFromImage(sitk.ReadImage(final['mask_file']))[0].astype(bool)
    p={**w1.PARAMETER_DEFAULTS,'border_exclusion_um':12.,'min_component_area_um2':100.}
    allowed,_=w1.remove_border(original_auto(image,4.,4.,p)[3],12.,4.,4.)
    np.testing.assert_array_equal(restored,allowed|actual)
    assert restored[30,40] and not restored[0,0]
    assert final['counts']['previous']+final['counts']['additional']-final['counts']['manual_removed']==final['counts']['final']
    # Incorrect previous mask hash must stop before creating output.
    cfg['paths']['output_dir']='bad'
    cfg['paths']['existing_tissue_mask_nrrd']='original/MIR_final_eligible_tissue.nrrd'
    with pytest.raises(ValueError,match='hash mismatch'):run(cfg)
    assert not (tmp_path/'bad').exists()
