"""Small synthetic test of W3 including native geometry and all three report types."""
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
    sitk = None
from spatialmirif.workflows.MIRPredictions.MIRPlaqueTileAnalysis import (
    MIRPlaqueTileAnalysis, read_config, load_inputs, digest, validate_analysis, DEFAULT_ANALYSIS,
    _sg_target_plan, _sg_target_mean,
)

def save_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")

class TestConfig(unittest.TestCase):
    def test_targeted_derivative_matches_full_sg(self):
        from scipy.signal import savgol_filter
        rng=np.random.default_rng(42)
        for indices in ([169,170,171],[0,1,212],[5,106,207]):
            spec=rng.uniform(0,1,(200,213)).astype(np.float32)
            expected=savgol_filter(spec,11,3,deriv=2,delta=4,axis=1)[:,indices].mean(axis=1,dtype=np.float64)
            actual=_sg_target_mean(spec,_sg_target_plan(213,indices,11,3,4))
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=2e-10)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            validate_analysis(dict(DEFAULT_ANALYSIS, threshold=1.5))

@unittest.skipIf(sitk is None, "SimpleITK required for native NRRD integration test")
class TestWorkflow(unittest.TestCase):
    def test_synthetic_w3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            H,W,C=40,60,213
            wn=np.arange(950,1802,4,dtype=float)
            mask=np.ones((H,W),bool);mask[:2]=False;mask[-2:]=False
            eligible=mask.copy();eligible[2,0]=False
            prob=np.where(eligible,.1,np.nan).astype(np.float32)
            for x in (9,29,49):
                prob[9:12,x:x+3]=.9
                prob[15,x]=.8
            rng=np.random.default_rng(42)
            # Full section display includes finite values outside eligible prediction domain.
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
            save_json(root/"patch_archive_manifest.json",dict(sample="S3_N3",shape=[H,W],native_shape=[1,H,W],tissue_mask_sha256=mask_hash,final_eligible_pixels=int(eligible.sum()),channels=C,stride=8,archive_sha256={k:digest(root/k) for k in names}))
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
            cfg={"$schema_version":1,"sample_name":"S3_N3","paths":paths,"analysis":{"tile_size":20,"dpi":50,"save_pdf":True}}
            f=root/"config.jsonc"
            f.write_text("// W3 test\n"+json.dumps(cfg))
            data=load_inputs(read_config(f))
            self.assertIsInstance(data["prep_cube"],np.memmap)
            np.testing.assert_array_equal(data["ratio"],ratio)
            result=MIRPlaqueTileAnalysis.RunFromConfig(f)
            self.assertEqual(result["retained_objects"],3)
            self.assertEqual(result["small_objects"],3)
            self.assertEqual(result["selected_tile_ids"],[1,2,3])
            out=Path(result["output_dir"])
            self.assertEqual(json.loads((out/"run_status.json").read_text())["status"],"success")
            self.assertEqual(len(list(out.rglob("*Figure3*.pdf"))),3)
            self.assertEqual(len(list(out.rglob("*.png"))),0)
            self.assertFalse(any(out.glob("*_threshold_mask.nrrd")))
            self.assertFalse(any(out.glob("*_MIR_ratio_raw_offset.nrrd")))
            self.assertTrue((out/"background_centers.csv").is_file())
            self.assertEqual(len(list(out.rglob("spectral_means.npz"))),3)
            self.assertTrue((out/"whole_section_objects.csv").is_file())
            filtered=next(out.glob("*_retained_plaque_mask.nrrd"))
            self.assertEqual(int(sitk.GetArrayFromImage(sitk.ReadImage(str(filtered))).sum()),27)
            # Check invalid metadata before any output is created.
            save_json(root/"reconstruction_status.json",dict(status="failed"))
            with self.assertRaises(ValueError):
                load_inputs(read_config(f))

if __name__=="__main__":
    unittest.main()
