"""Offline tests for COCO multi-structural geometry, GT comparator, gap sharding, and split builder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from qwen_symbolic_thinking import chain
from qwen_symbolic_thinking.tools.coco_gap_build_split import build_from_jsonl_files
from qwen_symbolic_thinking.tools.coco_gap_dual_extract import (
    build_pass1_prompt,
    build_pass2_prompt,
    pick_depth_for_image,
    select_coco_gap_ids,
)
from qwen_symbolic_thinking.tools.coco_gt_comparator import (
    aggregate_gt_comparisons,
    compare_output_to_coco_gt,
    extract_coco_categories,
    extract_explicit_counts,
    format_gt_audit_markdown,
)
from qwen_symbolic_thinking.tools.coco_gt_geometry import (
    MASK_GRID,
    analyze_person_keypoints,
    build_multi_structural_gt,
    compute_surface_normals_from_depth,
    decode_coco_rle_counts,
    format_geometry_helper,
    load_coco_split_gt,
    mask_sdf_stats,
    outline_polygon,
    rasterize_coco_segmentation,
)


def _sample_coco_rec() -> dict:
    # 640x480 synthetic scene: person standing on left holding umbrella, dog sitting on right
    kp = [0] * 51
    # nose, l_eye, r_eye, l_ear, r_ear
    kp[0:3] = [160, 110, 2]
    kp[3:6] = [170, 100, 2]
    kp[6:9] = [150, 100, 2]
    # shoulders (5,6), wrists (9,10), hips (11,12), knees (13,14), ankles (15,16)
    kp[15:18] = [185, 160, 2]
    kp[18:21] = [135, 160, 2]
    kp[27:30] = [235, 225, 2]  # left wrist right next to umbrella!
    kp[30:33] = [120, 230, 2]
    kp[33:36] = [180, 280, 2]
    kp[36:39] = [140, 280, 2]
    kp[39:42] = [180, 360, 2]
    kp[42:45] = [140, 360, 2]
    kp[45:48] = [180, 440, 2]
    kp[48:51] = [140, 440, 2]

    return {
        "image_id": 424242,
        "coco_split": "val2017",
        "file_name": "000000424242.jpg",
        "width": 640,
        "height": 480,
        "coco_url": "http://images.cocodataset.org/val2017/000000424242.jpg",
        "flickr_url": "",
        "license": 1,
        "captions": [
            "A woman in a red raincoat holding a blue umbrella on the left beside a brown dog.",
            "A standing person with a blue umbrella and a small dog on a wet sidewalk.",
        ],
        "instances": [
            {
                "ann_id": 1001,
                "label": "person",
                "supercategory": "person",
                "bbox_xyxy": [100.0, 70.0, 240.0, 450.0],
                "area": 53200.0,
                "iscrowd": 0,
                "segmentation": [[100, 70, 240, 70, 240, 450, 100, 450]],
            },
            {
                "ann_id": 1002,
                "label": "umbrella",
                "supercategory": "accessory",
                "bbox_xyxy": [210.0, 140.0, 330.0, 270.0],
                "area": 15600.0,
                "iscrowd": 0,
                "segmentation": [[210, 140, 330, 140, 330, 270, 210, 270]],
            },
            {
                "ann_id": 1003,
                "label": "dog",
                "supercategory": "animal",
                "bbox_xyxy": [420.0, 290.0, 560.0, 440.0],
                "area": 21000.0,
                "iscrowd": 0,
                "segmentation": [[420, 290, 560, 290, 560, 440, 420, 440]],
            },
        ],
        "keypoints": {1001: {"keypoints": kp, "num_keypoints": 13}},
    }


def test_rle_polygon_normals_and_multi_structural_gt():
    # Polygon mask + outline + SDF stats
    poly_mask = rasterize_coco_segmentation([[100, 70, 240, 70, 240, 450, 100, 450]], 640, 480)
    assert poly_mask is not None and poly_mask.shape == (MASK_GRID, MASK_GRID)
    stats = mask_sdf_stats(poly_mask)
    assert 0.10 < stats["mask_area_frac"] < 0.25
    assert stats["sdf_peak_norm"] > 0.05
    poly = outline_polygon(poly_mask, max_points=32)
    assert 8 <= len(poly) <= 32

    # Uncompressed RLE mask (10x10 with 20 foreground pixels)
    rle_mask = rasterize_coco_segmentation({"size": [10, 10], "counts": [10, 20, 70]}, 10, 10, grid=20)
    assert rle_mask is not None and abs(float(rle_mask.mean()) - 0.20) < 0.05

    # Compressed COCO LEB128 RLE sanity check ("04" -> [0, 4] etc.)
    assert decode_coco_rle_counts("44") == [4, 4]

    # Synthetic depth: left foreground (person+umbrella near=0.85), right background (dog far=0.25)
    depth = np.full((MASK_GRID, MASK_GRID), 0.25, dtype=np.float32)
    depth[:, :90] = 0.85
    normals = compute_surface_normals_from_depth(depth)
    assert normals.shape == (MASK_GRID, MASK_GRID, 3)
    norms = np.linalg.norm(normals, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert float(normals[..., 2].min()) > 0.0

    rec = _sample_coco_rec()
    img = Image.fromarray(np.full((120, 160, 3), 140, dtype=np.uint8))
    ms = build_multi_structural_gt(rec, image=img, depth_01=depth, normals=normals)

    assert ms["category_counts"] == {"dog": 1, "person": 1, "umbrella": 1}
    assert ms["primary_subject"] == "person"
    assert ms["depth_order"][0] in ("person", "umbrella")
    assert ms["depth_order"][-1] == "dog"
    # Person keypoints -> face box, standing pose, front facing
    p_ent = next(e for e in ms["entities"] if e["entity_id"] == "person")
    assert p_ent["keypoints"]["pose_class"] == "standing"
    assert p_ent["keypoints"]["facing"] == "front"
    assert "face_box_norm" in p_ent["keypoints"]
    assert p_ent["keypoints"]["eye_dist_512px"] > 10.0

    # Object<->subject association: person holding/wearing umbrella
    assocs = ms["object_subject_associations"]
    assert any(a["subject"] == "person" and a["object_label"] == "umbrella" for a in assocs)
    # 2D & 3D spatial relations
    rels = {(r["subject"], r["predicate"], r["object"]) for r in ms["spatial_relations"]}
    assert ("person", "left_of", "dog") in rels
    assert ("person", "in_front_of", "dog") in rels

    helper_txt = format_geometry_helper(ms)
    assert "COCO objects:" in helper_txt and "umbrella" in helper_txt


def test_coco_gt_comparator_hard_proxy_structural_and_orange_guard():
    # Guard color "orange" from firing fruit "orange"
    assert "orange" not in extract_coco_categories("A skier wearing an orange jacket and red helmet.")
    assert "orange" in extract_coco_categories("A bowl containing an orange and two bananas on the table.")
    assert extract_coco_categories("Two women holding umbrellas beside a dog.") == {"person", "umbrella", "dog"}

    rec = _sample_coco_rec()
    depth = np.full((MASK_GRID, MASK_GRID), 0.25, dtype=np.float32)
    depth[:, :90] = 0.85
    normals = compute_surface_normals_from_depth(depth)
    ms = build_multi_structural_gt(rec, depth_01=depth, normals=normals)

    pass1 = (
        "A woman wearing a bright red raincoat stands on the left in the foreground holding a blue umbrella. "
        "A brown dog sits on the right behind her on wet gray asphalt under overcast daylight."
    )
    pass2 = (
        "see: A woman in a red raincoat stands on the left holding a blue umbrella, with a brown dog on the right.\n"
        "count: One person, one umbrella, and one dog.\n"
        "place: The woman is on the left in the foreground; the dog is on the right in the background.\n"
        "relate: The woman is left of the dog and in front of the dog while carrying the blue umbrella.\n"
        "light: Soft overcast daylight creates muted reflections on the wet gray pavement.\n"
        "colour: Bright red raincoat and blue umbrella contrast against brown fur and gray stone.\n"
        "caption: A standing woman in a red raincoat holds a blue umbrella on the left beside a brown dog.\n"
        "prompt: photograph, woman in bright red raincoat standing on the left holding blue umbrella, brown dog on the right in background, wet gray pavement, soft overcast light\n"
        "tags: woman, red raincoat, blue umbrella, brown dog, wet sidewalk, overcast\n"
        "critique: Clean foreground separation anchors the woman and umbrella ahead of the smaller dog on the right.\n"
        "question: person count -> 1 [record]\n"
        "question: dog breed -> unknown [unknown]"
    )
    parsed = chain.parse(pass2)
    scores = chain.score(parsed, {"depth": "deep", "spec": {}, "thoughts": [], "hint": " ".join(rec["captions"])}, "v1.1")

    g1 = compare_output_to_coco_gt(pass1, ms)
    g2 = compare_output_to_coco_gt(pass2, ms, parsed=parsed, chain_scores=scores, rejected=None, pass1_text=pass1, expected_depth="deep")

    assert g2["hard"]["coco_object_recall"] == 1.0
    assert g2["hard"]["coco_object_precision"] == 1.0
    assert g2["hard"]["coco_hallucination_rate"] == 0.0
    assert g2["hard"]["person_count_exact"] is True
    assert g2["hard"]["spatial_2d_agreement"] == 1.0
    assert g2["hard"]["depth_3d_agreement"] == 1.0
    assert g2["hard"]["primary_subject_matched"] is True
    assert g2["hard"]["assoc_recall"] == 1.0
    assert g2["hard"]["pose_agreement"] == 1.0
    assert g2["proxy"]["color_count_prompt"] >= 4
    assert g2["proxy"]["color_retention_vs_pass1"] == 1.0
    assert g2["proxy"]["t2i_vocab_clean"] is True
    assert g2["structural"]["has_prompt"] is True
    assert g2["structural"]["has_critique"] is True

    agg = aggregate_gt_comparisons([{"gt_comparison": {"pass1_qwen": g1, "pass2_lucia": g2}}])
    md = format_gt_audit_markdown(agg)
    assert "HARD Ground-Truth Metrics" in md
    assert "PROXY / Richness Metrics" in md
    assert "STRUCTURAL Invariants" in md
    assert "100.00%" in md


def test_gap_selection_prompts_and_split_builder_zero_leakage(tmp_path: Path):
    # Exact non-overlapping shard partitioning across 100 IDs with 10 covered -> 90 gap IDs
    all_ids = list(range(1, 101))
    covered = set(range(1, 11))
    shards = [select_coco_gap_ids(all_ids, covered, shard_idx=i, num_shards=4) for i in range(4)]
    flat = [x for s in shards for x in s]
    assert len(flat) == 90
    assert len(set(flat)) == 90
    assert set(flat).isdisjoint(covered)
    assert pick_depth_for_image(10, "deep") == "deep"
    assert pick_depth_for_image(10, "mixed") == "deep"
    assert pick_depth_for_image(11, "mixed") == "medium"

    # Prompt builders: default Pass 2 omits Helper geometry (no false "inside"), blocks Pass-1 errors
    rec = _sample_coco_rec()
    ms = build_multi_structural_gt(rec)
    p1_ask = build_pass1_prompt(ms)
    assert "Verified objects present:" in p1_ask
    p1_blind = build_pass1_prompt(ms, include_object_counts=False)
    assert "Verified objects present:" not in p1_blind

    p2_ask, helpers = build_pass2_prompt("deep", "Red coat, blue umbrella.", ms)
    assert "Helper visual notes:" in p2_ask
    assert "Helper caption:" in p2_ask
    assert "Helper geometry:" not in p2_ask
    assert set(helpers.keys()) == {"visual_notes", "caption"}

    # Pass-1 error text must NEVER leak into Pass-2 Helper visual notes
    p2_err, helpers_err = build_pass2_prompt("deep", "<error RuntimeError: boom>", ms)
    assert "Helper visual notes:" not in p2_err
    assert "visual_notes" not in helpers_err

    # Opt-in geometry helper omits numbered IDs and false "inside"; crowd count uses "many person"
    crowd_rec = _sample_coco_rec()
    crowd_rec["instances"].append({
        "ann_id": 1004,
        "label": "cell phone",
        "supercategory": "electronic",
        "bbox_xyxy": [140.0, 180.0, 180.0, 230.0],  # completely inside person's box!
        "area": 2000.0,
        "iscrowd": 0,
        "segmentation": [[140, 180, 180, 180, 180, 230, 140, 230]],
    })
    crowd_rec["instances"].append({
        "ann_id": 1005,
        "label": "person",
        "supercategory": "person",
        "bbox_xyxy": [300.0, 100.0, 600.0, 400.0],
        "area": 90000.0,
        "iscrowd": 1,
        "segmentation": None,
    })
    ms_crowd = build_multi_structural_gt(crowd_rec)
    assert "person" in ms_crowd["crowd_categories"]
    assert not any(
        r["predicate"] == "inside" and r["object"].startswith("person")
        for r in ms_crowd["spatial_relations"]
    )
    assert "many person" in build_pass1_prompt(ms_crowd)
    p2_geom, _ = build_pass2_prompt("deep", "Notes.", ms_crowd, include_geometry_helper=True)
    assert "inside" not in p2_geom and "person_1" not in p2_geom

    # load_coco_split_gt on synthetic COCO annotation JSONs
    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    (ann_dir / "instances_val2017.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
        "images": [{"id": 7, "file_name": "000000000007.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 99, "image_id": 7, "category_id": 1, "bbox": [10, 10, 40, 60], "area": 2400, "iscrowd": 0, "segmentation": [[10, 10, 50, 10, 50, 70, 10, 70]]}],
    }))
    (ann_dir / "captions_val2017.json").write_text(json.dumps({
        "annotations": [{"image_id": 7, "caption": "A person standing centered."}],
    }))
    (ann_dir / "person_keypoints_val2017.json").write_text(json.dumps({"annotations": []}))
    loaded = load_coco_split_gt(str(ann_dir), "val2017")
    assert 7 in loaded and loaded[7]["captions"] == ["A person standing centered."]

    # Split builder produces separate train2017 & val2017 parquets with 0 overlap
    shard_train = tmp_path / "shard_train.jsonl"
    shard_val = tmp_path / "shard_val.jsonl"
    row_base = {
        "sample_id": "coco-000000000001",
        "source": "coco",
        "depth": "deep",
        "rejected": None,
        "text": "see: one person.\ncaption: A person.\nprompt: photograph, person",
        "pass1_qwen_text": "One person in blue.",
        "wordings": {"caption": "A person.", "prompt": "photograph, person", "tags": "person", "critique": "Clean."},
        "thoughts": [{"step": "see", "text": "one person."}],
        "questions": [],
        "image": {"kind": "url", "urls": ["http://example.com/1.jpg"]},
        "multi_structural": ms,
        "gt_comparison": {
            "pass1_qwen": compare_output_to_coco_gt("One person.", ms),
            "pass2_lucia": compare_output_to_coco_gt("One person.", ms, expected_depth="deep"),
        },
    }
    shard_train.write_text(json.dumps({**row_base, "image_id": 101, "coco_split": "train2017"}) + "\n")
    shard_val.write_text(json.dumps({**row_base, "image_id": 202, "coco_split": "val2017"}) + "\n")

    out_dir = tmp_path / "split_out"
    summary = build_from_jsonl_files([str(shard_train), str(shard_val)], str(out_dir))
    assert summary["train2017_kept"] == 1
    assert summary["val2017_total"] == 1
    assert summary["train_val_overlap"] == 0
    assert (out_dir / "train2017_rows.parquet").is_file()
    assert (out_dir / "val2017_rows.parquet").is_file()
    assert (out_dir / "coco_gap_gt_audit.md").is_file()

    # Overlap assertion catches leakage hard
    bad_val = tmp_path / "bad_val.jsonl"
    bad_val.write_text(json.dumps({**row_base, "image_id": 101, "coco_split": "val2017"}) + "\n")
    with pytest.raises(AssertionError, match="leakage"):
        build_from_jsonl_files([str(shard_train), str(bad_val)], str(tmp_path / "bad_out"))


def test_depth_estimator_mixed_aspect_bucketing():
    """Regression test: mixed-aspect images ([3, 350, 518] vs [3, 560, 518]) must bucket cleanly."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from qwen_symbolic_thinking.tools.coco_gt_geometry import DepthNormalEstimator

    est = DepthNormalEstimator.__new__(DepthNormalEstimator)
    est.device = "cpu"

    class _MixedAspectProc:
        def __call__(self, images, return_tensors=None):
            if return_tensors == "pt":
                raise ValueError("stack expects each tensor to be equal size")
            # Mimic DPTImageProcessor keep_aspect_ratio=True returning different (3, H, W) shapes
            arrs = []
            for idx, im in enumerate(images):
                w, h = im.size
                # Encode distinct spatial ramp per image index so we verify exact output ordering
                grid = np.linspace(0.0, float(idx + 1), h * w, dtype=np.float32).reshape(h, w)
                arrs.append(np.stack([grid, grid, grid], axis=0))
            return {"pixel_values": arrs}

    class _FakeDepthModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
            self.seen_batch_shapes = []

        def forward(self, pixel_values):
            self.seen_batch_shapes.append(tuple(pixel_values.shape))
            # Return mean over channel dim -> (B, H, W)
            return SimpleNamespace(predicted_depth=pixel_values.mean(dim=1) * self.scale)

    est.processor = _MixedAspectProc()
    est.model = _FakeDepthModel()

    # Mixed aspect batch: idx 0 & 2 share (350, 518) -> batched together; idx 1 is (560, 518); idx 3 is (420, 518)
    imgs = [
        Image.new("RGB", (518, 350)),
        Image.new("RGB", (518, 560)),
        Image.new("RGB", (518, 350)),
        Image.new("RGB", (518, 420)),
    ]
    res = est.predict_batch(imgs, out_grid=MASK_GRID)
    assert len(res) == 4
    # Must have batched idx 0 and 2 into one (2, 3, 350, 518) forward pass
    assert (2, 3, 350, 518) in est.model.seen_batch_shapes
    assert (1, 3, 560, 518) in est.model.seen_batch_shapes
    assert (1, 3, 420, 518) in est.model.seen_batch_shapes
    for d01, nrm in res:
        assert d01.shape == (MASK_GRID, MASK_GRID)
        assert nrm.shape == (MASK_GRID, MASK_GRID, 3)
        assert float(d01.min()) >= 0.0 and float(d01.max()) <= 1.0
        assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-4)


def test_queue_resumes_checkpointed_tool_spec():
    """queue.resumes() must re-enter a cut tool shard whose marker says 'started'."""
    from qwen_symbolic_thinking.queue import resumes

    resumable_tool = {
        "name": "CG12_train_00",
        "kind": "tool",
        "tool": {"module": "coco_gap_dual_extract", "args": {"resume_from_hub": True, "checkpoint_every": 1024}},
    }
    plain_tool = {"name": "BuildCocoGapSplit_v1_2", "kind": "tool", "tool": {"module": "coco_gap_build_split", "args": {}}}

    assert resumes(resumable_tool, "repo", read=lambda p, r: {"status": "started"}) is True
    assert resumes(resumable_tool, "repo", read=lambda p, r: {"status": "done"}) is False
    assert resumes(resumable_tool, "repo", read=lambda p, r: {"status": "failed"}) is False
    assert resumes(plain_tool, "repo", read=lambda p, r: {"status": "started"}) is False


