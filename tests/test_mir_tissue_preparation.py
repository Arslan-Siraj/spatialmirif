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
    cv.events=['q']
    with pytest.raises(RuntimeError):
        edit_spatial_exclusions(image,selectable_mask=domain,display_limits=(0.,1.))
