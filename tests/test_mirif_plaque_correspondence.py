"""Regression tests for the MIRIFValidation workflow (reuse without training)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from spatialmirif.workflows.MIRIFValidation.MIRIFPlaqueCorrespondence import (
    MIRIFPlaqueCorrespondence, read_config, REUSE_KEYS,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_archive(tmp_path):
    """Four IF tiles, a matched plaque and a small rejected prediction."""
    H = W = 32
    spacing = .004338395
    def image(name, array):
        path = tmp_path / name
        im = sitk.GetImageFromArray(array)
        im.SetSpacing((spacing, spacing))
        sitk.WriteImage(im, str(path))
        return str(path)
    def array(name, values):
        path = tmp_path / name
        np.save(path, values)
        return str(path)
    tissue = np.ones((H,W), np.uint8)
    labels = np.zeros((H,W), np.uint32)
    labels[3:7,3:7] = 1
    score = np.full((H,W), .05, np.float32)
    score[3:7,3:7] = .94
    score[20:21,20:22] = .92
    rng=np.random.default_rng(42)
    ratio=(.78+.1*rng.random((H,W))).astype(np.float32)
    ref=image("mir.nrrd",ratio)
    ids=image("ids.nrrd",labels)
    mask=image("tissue.nrrd",tissue)
    measured=image("measured.nrrd",tissue)
    wn=950+np.arange(213)*4.
    cache=np.broadcast_to(1+np.exp(-((wn-1630)/20)**2),(H,W,213)).astype(np.float32)
    coords=np.array([(y,x) for y in range(0,17,8) for x in range(0,17,8)],np.int64)
    patches=np.stack([score[y:y+16,x:x+16] for y,x in coords])[None]
    reuse=dict(native_reference_nrrd=ref,eligibility_npy=array("eligible_tissue_mask_on_MIR.npy",tissue.astype(bool)),
               context_valid_npy=array("context_valid.npy",tissue.astype(bool)),patch_probabilities_npy=array("patch_probabilities.npy",patches),
               patch_coordinates_npy=array("tile_coords_yx.npy",coords),wavenumbers_npy=array("wavenumbers_cm1.npy",wn),
               preprocessed_cache_npy=array("_preprocessed_context_cache.npy",cache),ratio_nrrd=image("MIR_ratio_full_section_raw_offset.nrrd",ratio))
    manifest=tmp_path/"patch_archive_manifest.json"
    status=tmp_path/"run_status.json"
    hashes={Path(v).name:digest(v) for v in reuse.values()}
    # Native reference hash key is the archive's canonical name, not the input filename.
    hashes["native_reference.nrrd"]=digest(ref)
    manifest.write_text(json.dumps(dict(sample="synthetic",cohort="IF_guided_section_correspondence",model="CapsuleAttentionUNet",
        folds=[1],stride=8,patch_size=16,channels=213,tile_count=len(coords),pixel_size_um=spacing*1000,
        ratio_numerator_bands=[1626.,1630.,1634.],ratio_denominator_band=1466.,ratio_offset=1.,
        IF_source_hashes={"MIR_reference":digest(ref),"IF_MIR_tissue":digest(mask),"IF_W3_measured":digest(measured)},archive_sha256=hashes)))
    status.write_text(json.dumps({"status":"success","manifest_sha256":digest(manifest)}))
    reuse.update(manifest_json=str(manifest),status_json=str(status))
    record=tmp_path/"reuse_individual_files.json"
    record.write_text(json.dumps({alias:reuse[k] for k,alias in REUSE_KEYS.items()}))
    cfg={"$schema_version":1,"sample_name":"synthetic","prediction_mode":"reuse",
         "paths":{"mir_reference_nrrd":ref,"if_display_nrrd":ref,"if_native_ids_nrrd":ids,"if_native_tissue_nrrd":mask,
             "if_mir_ids_nrrd":ids,"if_mir_tissue_nrrd":mask,"measured_mask_nrrd":measured,"output_root":str(tmp_path/"out")},
         "reuse":{"files_json":str(record)},"analysis":{"if_pixel_size_um":spacing*1000},
         "reports":{"format":"pdf","tile_selection":"ids","tile_ids":[1,4],"tile_size":16,"dpi":40,"save_nrrd":False}}
    config=tmp_path/"config.json"
    config.write_text(json.dumps(cfg))
    return config,cfg


def test_reuse_config_requires_individual_archives(tmp_path):
    path,cfg=make_archive(tmp_path)
    checked=read_config(path)
    assert checked["paths"]["mir_zarr"] is None
    assert checked["reuse"]["patch_probabilities_npy"].is_file()
    cfg["reconstruction"]={"method":"invalid"}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError): read_config(path)


def test_reuse_per_tile_pdf_and_global_matching(tmp_path):
    path,cfg=make_archive(tmp_path)
    res=MIRIFPlaqueCorrespondence.RunFromConfig(path)
    out=Path(res["output_dir"])
    assert res["selected_tiles"]==[1,4]
    assert (out/"tile_reports/Tile_001/01_Tile_group_spectra.pdf").is_file()
    assert (out/"tile_reports/Tile_001/02_Individual_retained_plaques.pdf").is_file()
    assert not (out/"tile_reports/Tile_001/03_Individual_small_plaques.pdf").exists()
    assert (out/"tile_reports/Tile_004/03_Individual_small_plaques.pdf").is_file()
    assert not list((out/"tile_reports").glob("*.pdf"))
    assert not list((out/"tile_reports").rglob("*.png"))
    assert not (out/"prediction_archive").exists()
    assert pd.read_csv(out/"section_summary.csv").iloc[0].matched_pairs==1
    assert json.loads((out/"run_status.json").read_text())["status"]=="success"
