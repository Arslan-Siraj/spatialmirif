"""Small synthetic W4 tests including actual native NRRD roundtrip when installed."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
try:
    import SimpleITK as sitk
except ImportError:
    sitk=None
from spatialmirif.workflows.MIRPredictions.MIRLMDExtractionMask import (
    MIRLMDExtractionMask, read_config, load_inputs, digest, validate_extraction,
    DEFAULT_EXTRACTION, compute_lmd_masks, compute_normalized_derivative,
    _sg_target_plan, _sg_target_mean,
)

def save_json(path,value):
    path.write_text(json.dumps(value),encoding="utf-8")

class TestW4Numerics(unittest.TestCase):
    def test_derivative_kernel(self):
        from scipy.signal import savgol_filter
        x=np.random.default_rng(42).random((100,213),dtype=np.float32)
        for indices in ([169,170,171],[0,1,212]):
            expected=savgol_filter(x,9,3,deriv=2,delta=4,axis=1)[:,indices].mean(axis=1,dtype=np.float64)
            actual=_sg_target_mean(x,_sg_target_plan(213,indices,9,3,4))
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=2e-10)
    def test_invalid_configuration(self):
        for change in (dict(threshold=1.5),dict(foreground_connectivity=5),dict(dilation_um=-1),dict(save_pdf=False,save_png=False)):
            with self.assertRaises(ValueError):
                validate_extraction(dict(DEFAULT_EXTRACTION,**change))

@unittest.skipIf(sitk is None,"SimpleITK required for native NRRD integration test")
class TestW4Workflow(unittest.TestCase):
    def test_synthetic_w4(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            H,W,C=40,60,213
            wn=np.arange(950,1802,4,dtype=float);pixel=4.338395
            mask=np.ones((H,W),bool);mask[:2]=False;mask[-2:]=False
            mask[18:23,26:33]=False
            eligible=mask.copy();eligible[2,0]=False
            prob=np.where(eligible,.1,np.nan).astype(np.float32)
            for x in (9,29,49):
                prob[9:12,x:x+3]=.9
                prob[15,x]=.8
            rng=np.random.default_rng(42)
            ratio=(.8+.04*rng.random((H,W))).astype(np.float32)
            base=.015+.40*np.exp(-((wn-1655)/28)**2)+.16*np.exp(-((wn-1545)/22)**2)+.09*np.exp(-((wn-1450)/30)**2)
            cube=(base[None,None,:]*(1+.02*rng.random((H,W,1)))).astype(np.float32)
            def nrrd(name,a):
                im=sitk.GetImageFromArray(a[None])
                im.SetSpacing((.004338395,.004338395,.01))
                im.SetOrigin((14.83,3.49,0.))
                im.SetDirection((-1.,0.,0.,0.,1.,0.,0.,0.,1.))
                sitk.WriteImage(im,str(root/name),True)
            nrrd("MIR_final_eligible_tissue.nrrd",mask.astype(np.uint8))
            nrrd("native_reference.nrrd",np.zeros_like(mask,np.float32))
            nrrd("hann_probability.nrrd",prob)
            nrrd("MIR_ratio_display.nrrd",ratio)
            np.save(root/"eligible_tissue_mask_on_MIR.npy",eligible)
            np.save(root/"context_valid.npy",eligible)
            np.save(root/"wavenumbers_cm1.npy",wn)
            np.save(root/"_preprocessed_context_cache.npy",cube)
            mask_hash=digest(root/"MIR_final_eligible_tissue.nrrd")
            save_json(root/"tissue_preparation.json",dict(sample="S3_N3",status="success",mask_sha256=mask_hash,geometry={"unit":"mm"},counts={"final":int(mask.sum())}))
            names=["eligible_tissue_mask_on_MIR.npy","context_valid.npy","native_reference.nrrd"]
            save_json(root/"patch_archive_manifest.json",dict(sample="S3_N3",shape=[H,W],native_shape=[1,H,W],tissue_mask_sha256=mask_hash,final_eligible_pixels=int(eligible.sum()),channels=C,stride=8,pixel_size_um=pixel,archive_sha256={k:digest(root/k) for k in names}))
            mh=digest(root/"patch_archive_manifest.json")
            save_json(root/"run_status.json",dict(status="success",manifest_sha256=mh))
            save_json(root/"reconstruction_status.json",dict(status="success"))
            save_json(root/"reconstruction_settings.json",dict(methods=["hann"],source_manifest_sha256=mh,hann_alpha=.5,hann_floor=.001,ratio_limits=[.734044,.934044],ratio_gamma=.75))
            paths=dict(tissue_mask_nrrd="MIR_final_eligible_tissue.nrrd",tissue_metadata_json="tissue_preparation.json",
                       probability_nrrd="hann_probability.nrrd",ratio_display_nrrd="MIR_ratio_display.nrrd",
                       reconstruction_settings_json="reconstruction_settings.json",reconstruction_status_json="reconstruction_status.json",
                       prediction_manifest_json="patch_archive_manifest.json",prediction_status_json="run_status.json",
                       native_reference_nrrd="native_reference.nrrd",eligible_mask_npy="eligible_tissue_mask_on_MIR.npy",
                       context_valid_npy="context_valid.npy",wavenumbers_npy="wavenumbers_cm1.npy",
                       preprocessed_cache_npy="_preprocessed_context_cache.npy",output_root="outputs")
            cfg={"$schema_version":1,"sample_name":"S3_N3","paths":paths,"extraction":{"dpi":50}}
            f=root/"config.jsonc";f.write_text("// W4 test\n"+json.dumps(cfg))
            c=read_config(f);data=load_inputs(c)
            self.assertIsInstance(data["prep_cube"],np.memmap)
            masks=compute_lmd_masks(c,data)
            self.assertEqual(int(masks["filtered"].sum()),27)
            self.assertEqual(int(masks["final"].sum()),63)
            for m in masks["stage_masks"].values():self.assertFalse(np.any(m&~eligible))
            deriv=compute_normalized_derivative(c,data)
            from scipy.signal import savgol_filter
            idx=[np.argmin(abs(wn-v)) for v in (1626.,1630.,1634.)]
            a,b=sorted(np.argmin(abs(wn-v)) for v in (1600.,1700.))
            integrate=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
            expected=-savgol_filter(cube,9,3,deriv=2,delta=4,axis=2)[:,:,idx].mean(axis=2,dtype=np.float64)/integrate(cube[:,:,a:b+1],x=wn[a:b+1],axis=2)
            np.testing.assert_allclose(deriv["Dnorm"][eligible],expected[eligible],rtol=2e-6,atol=1e-10)
            result=MIRLMDExtractionMask.RunFromConfig(f)
            out=Path(result["output_dir"])
            self.assertTrue(result["final_mask_nonempty"])
            self.assertEqual(len(list(out.glob("*.pdf"))),5)
            self.assertEqual(len(list(out.glob("*.nrrd"))),3)
            self.assertEqual(len(list(out.glob("*.png"))),0)
            for k,expected_mask in (("filtered_mask",masks["filtered"]),("final_lmd_mask",masks["final"])):
                im=sitk.ReadImage(result[k])
                np.testing.assert_array_equal(sitk.GetArrayFromImage(im)[0],expected_mask)
                np.testing.assert_allclose(im.GetSpacing(),(.004338395,.004338395,.01))
                np.testing.assert_allclose(im.GetOrigin(),(14.83,3.49,0.))
            settings=json.loads((out/"settings.json").read_text())
            self.assertEqual(settings["status"],"success")
            self.assertEqual(settings["stage_statistics"]["final_LMD"]["pixels"],63)
            # Mismatched Hann settings do not silently produce a new extraction.
            cfg["extraction"]["expected_hann_alpha"]=1.0;save_json(f,cfg)
            with self.assertRaises(ValueError):load_inputs(read_config(f))

if __name__=="__main__":
    unittest.main()
