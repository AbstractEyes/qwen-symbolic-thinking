"""Offline unit tests for commercial_highres_v1 loaders, edit-diff geometry, split builder, queue DAG, and Colab notebook."""
from __future__ import annotations

import ast
import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from qwen_symbolic_thinking import EXTRACTION_REPO, __version__
from qwen_symbolic_thinking.tools.commercial_highres_build_split import build_from_jsonl_files
from qwen_symbolic_thinking.tools.commercial_highres_dual_extract import (
    build_chv1_pass1_prompt,
    build_commercial_highres_queue,
)
from qwen_symbolic_thinking.tools.commercial_highres_specs import (
    CHV1_DATASET_SPECS,
    COMMERCIAL_CLEAN_TIERS,
    PINNED_SHARDS,
    SUPPORTED_CHV1_DATASETS,
    build_apply_texture_triplet_specs,
    compute_edit_diff_geometry,
    is_commercial_license_name,
    iter_abo_parquet,
    iter_commoncatalog_parquet,
    iter_fashionpedia_parquet,
    iter_flickr2k_zip,
    iter_nhr_edit_parquet,
    iter_omniedit_parquet,
    iter_openimages_bbox_parquet,
    iter_pd12m_tar,
    normalize_fashionpedia_objects,
    normalize_openimages_objects,
    passes_resolution_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _img_bytes(size: tuple[int, int] = (1024, 1024), color: tuple[int, int, int] = (100, 120, 140), fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def _edited_pair_images(size: tuple[int, int] = (1024, 1024)) -> tuple[Image.Image, Image.Image]:
    src = Image.new("RGB", size, color=(80, 90, 100))
    dst = src.copy()
    # Localized central 25% edit patch (exact red square)
    w, h = size
    for x in range(w // 4, (3 * w) // 4):
        for y in range(h // 4, (3 * h) // 4):
            dst.putpixel((x, y), (220, 40, 40))
    return src, dst


def test_commercial_license_and_resolution_gates():
    assert is_commercial_license_name("Attribution License")
    assert is_commercial_license_name("CC BY 4.0")
    assert not is_commercial_license_name("Attribution-NonCommercial License")
    assert not is_commercial_license_name("CC BY-NC-SA 4.0")
    assert not is_commercial_license_name("CC BY-ND 2.0")

    assert passes_resolution_gate(1024, 1024, min_short_edge=1024)
    assert not passes_resolution_gate(1024, 768, min_short_edge=1024)
    assert passes_resolution_gate(1024, 768, min_short_edge=768)
    assert not passes_resolution_gate(3000, 1024, min_short_edge=1024, max_aspect=2.2)

    # Every registered dataset must be commercial-clean
    assert set(SUPPORTED_CHV1_DATASETS) == set(CHV1_DATASET_SPECS.keys())
    for ds, sp in CHV1_DATASET_SPECS.items():
        assert sp["license_tier"] in COMMERCIAL_CLEAN_TIERS, ds


def test_edit_diff_geometry_localized_and_depth_delta():
    src, dst = _edited_pair_images((512, 512))
    d_src = np.full((64, 64), 0.3, dtype=np.float32)
    d_dst = d_src.copy()
    d_dst[16:48, 16:48] = 0.85

    g = compute_edit_diff_geometry(src, dst, depth_src=d_src, depth_dst=d_dst)
    assert g["same_size"] is True
    assert 0.20 <= g["diff_area_frac"] <= 0.30
    assert g["is_localized_edit"] is True
    assert g["scale_band"] in ("medium", "large")
    assert g["bg_stability_l1"] < 0.01
    assert g["depth_delta_in_mask"] > 0.45
    assert g["depth_delta_out_mask"] < 0.05

    # No-op edit returns tiny_or_noop
    g0 = compute_edit_diff_geometry(src, src)
    assert g0["diff_area_frac"] == 0.0
    assert g0["scale_band"] == "tiny_or_noop"
    assert g0["is_localized_edit"] is False


def test_commoncatalog_and_abo_and_flickr2k_and_pd12m_loaders(tmp_path):
    # 1. CommonCatalog CC-BY (1 valid, 1 NC rejected, 1 minor rejected, 1 low-res rejected)
    cc_pq = tmp_path / "cc.parquet"
    good_b = _img_bytes((1024, 1024))
    small_b = _img_bytes((512, 512))
    pq.write_table(
        pa.Table.from_pylist([
            {"photoid": 101, "width": 1024, "height": 1024, "licensename": "Attribution License", "blip2_caption": "a stone bridge over a quiet river", "title": "Bridge", "usertags": "river", "description": "", "status": "success", "sha256": "abc101", "jpg": good_b},
            {"photoid": 102, "width": 1024, "height": 1024, "licensename": "Attribution-NonCommercial License", "blip2_caption": "red chair", "title": "", "usertags": "", "description": "", "status": "success", "sha256": "abc102", "jpg": good_b},
            {"photoid": 103, "width": 1024, "height": 1024, "licensename": "Attribution License", "blip2_caption": "a young child playing", "title": "", "usertags": "", "description": "", "status": "success", "sha256": "abc103", "jpg": good_b},
            {"photoid": 104, "width": 512, "height": 512, "licensename": "Attribution License", "blip2_caption": "wooden bench", "title": "", "usertags": "", "description": "", "status": "success", "sha256": "abc104", "jpg": small_b},
        ]),
        cc_pq,
    )
    cc_out = list(iter_commoncatalog_parquet("0/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part.parquet", str(cc_pq), dataset="commoncatalog_sq"))
    assert [it["sample_id"] for it, _ in cc_out] == ["ccby-101"]

    # 2. ABO studio objects
    abo_pq = tmp_path / "abo.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {"image": {"bytes": _img_bytes((1200, 1200))}, "image_id": "A001", "width": 1200, "height": 1200, "path": "a/A001.jpg"},
            {"image": {"bytes": _img_bytes((600, 600))}, "image_id": "A002", "width": 600, "height": 600, "path": "a/A002.jpg"},
        ]),
        abo_pq,
    )
    abo_out = list(iter_abo_parquet("images_original/train-00000.parquet", str(abo_pq)))
    assert [it["sample_id"] for it, _ in abo_out] == ["abo-A001"]

    # 3. PD12M tar
    pd_tar = tmp_path / "00155.tar"
    with tarfile.open(pd_tar, "w") as tf:
        for stem, sz, cap in [("001550001", (1024, 1280), "green moss on dark basalt rock"), ("001550002", (1024, 1024), "toddler on beach")]:
            jb = _img_bytes(sz)
            ti = tarfile.TarInfo(f"{stem}.jpg")
            ti.size = len(jb)
            tf.addfile(ti, io.BytesIO(jb))
            tb = cap.encode("utf-8")
            tt = tarfile.TarInfo(f"{stem}.txt")
            tt.size = len(tb)
            tf.addfile(tt, io.BytesIO(tb))
    pd_out = list(iter_pd12m_tar("00155.tar", str(pd_tar)))
    assert [it["sample_id"] for it, _ in pd_out] == ["pd12m-001550001"]
    assert pd_out[0][0]["license_tier"] == "cc0_cdla"

    # 4. Flickr2K zip
    fl_zip = tmp_path / "Flickr2K.zip"
    with zipfile.ZipFile(fl_zip, "w") as zf:
        zf.writestr("Flickr2K_HR/000001.png", _img_bytes((1400, 1080), fmt="PNG"))
        zf.writestr("Flickr2K_HR/000002.png", _img_bytes((640, 480), fmt="PNG"))
    fl_out = list(iter_flickr2k_zip("Flickr2K.zip", str(fl_zip)))
    assert [it["sample_id"] for it, _ in fl_out] == ["flickr2k-000001"]
    assert fl_out[0][0]["license_tier"] == "apache_2_0"


def test_openimages_and_fashionpedia_gt_box_loaders(tmp_path):
    # OpenImages-bbox: 1 clean multi-object row, 1 minor-labeled row rejected
    oi_pq = tmp_path / "validation-00000-of-00024.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "image": {"bytes": _img_bytes((1024, 768))},
                "objects": [
                    {"label": "Chair", "xmin": 0.1, "ymin": 0.2, "xmax": 0.45, "ymax": 0.8, "is_depiction": False},
                    {"label": "Table", "xmin": 0.5, "ymin": 0.3, "xmax": 0.9, "ymax": 0.85, "is_depiction": False},
                ],
            },
            {
                "image": {"bytes": _img_bytes((1024, 768))},
                "objects": [
                    {"label": "Boy", "xmin": 0.1, "ymin": 0.2, "xmax": 0.5, "ymax": 0.9, "is_depiction": False},
                    {"label": "Bicycle", "xmin": 0.4, "ymin": 0.4, "xmax": 0.9, "ymax": 0.9, "is_depiction": False},
                ],
            },
        ]),
        oi_pq,
    )
    oi_out = list(iter_openimages_bbox_parquet("data/validation-00000-of-00024.parquet", str(oi_pq)))
    assert len(oi_out) == 1
    assert oi_out[0][0]["split"] == "val"
    assert oi_out[0][0]["metadata"]["gt_labels"] == ["Chair", "Table"]

    # Fashionpedia
    fp_pq = tmp_path / "val-00000.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "image_id": 555,
                "image": {"bytes": _img_bytes((682, 1024))},
                "width": 682,
                "height": 1024,
                "objects": {
                    "bbox_id": [1, 2],
                    "category": [4, 6],  # jacket, pants
                    "bbox": [[100.0, 120.0, 500.0, 520.0], [150.0, 500.0, 480.0, 960.0]],
                    "area": [160000, 151800],
                },
            }
        ]),
        fp_pq,
    )
    fp_out = list(iter_fashionpedia_parquet("data/val-00000-of-00001.parquet", str(fp_pq)))
    assert len(fp_out) == 1
    assert fp_out[0][0]["sample_id"] == "fashionpedia-555"
    assert fp_out[0][0]["split"] == "val"
    assert set(fp_out[0][0]["metadata"]["gt_labels"]) == {"jacket", "pants"}


def test_nhr_edit_and_omniedit_and_apply_texture_loaders(tmp_path):
    src_im, dst_im = _edited_pair_images((896, 1024))
    sb, db = io.BytesIO(), io.BytesIO()
    src_im.save(sb, format="PNG")
    dst_im.save(db, format="PNG")
    s_bytes, d_bytes = sb.getvalue(), db.getvalue()

    # NHR-Edit: 1 clean localized pair, 1 no-op pair skipped
    nhr_pq = tmp_path / "nhr.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "sample_id": 9001, "source_image": {"bytes": s_bytes}, "edited_image": {"bytes": d_bytes},
                "edit_instruction": "Replace the wooden box with a red ceramic vase.", "category": "Change object",
                "kind": "forward", "style": "photo", "original_prompt": "A studio table with a wooden box.",
                "composite_group_id": 42, "img_width": 896, "img_height": 1024,
            },
            {
                "sample_id": 9002, "source_image": {"bytes": s_bytes}, "edited_image": {"bytes": s_bytes},
                "edit_instruction": "Add a red box", "category": "Add object",
                "kind": "forward", "style": "photo", "original_prompt": "A studio table.",
                "composite_group_id": 43, "img_width": 896, "img_height": 1024,
            },
        ]),
        nhr_pq,
    )
    nhr_pairs = list(iter_nhr_edit_parquet("iitolstykh/NHR-Edit", "data-00000-of-00036.parquet", "p1s00", str(nhr_pq)))
    assert len(nhr_pairs) == 1
    s_it, _, d_it, _ = nhr_pairs[0]
    assert s_it["sample_id"] == "nhredit-p1s00-9001-src"
    assert d_it["sample_id"] == "nhredit-p1s00-9001-dst"
    assert s_it["split"] == d_it["split"]
    assert s_it["metadata"]["pair_id"] == d_it["metadata"]["pair_id"]
    assert s_it["metadata"]["edit_diff_geometry"]["is_localized_edit"] is True

    # OmniEdit: keeps swap o_score>=8, drops style and low o_score
    om_pq = tmp_path / "train-00213-of-00571.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "omni_edit_id": "swap_77", "task": "swap", "src_img": {"bytes": s_bytes}, "edited_img": {"bytes": d_bytes},
                "edited_prompt_list": ["Swap the gray cube for a crimson vase."], "width": 896, "height": 1024,
                "sc_score_1": 9, "sc_score_2": 9, "pq_score": 9, "o_score": 9.1,
            },
            {
                "omni_edit_id": "style_88", "task": "style", "src_img": {"bytes": s_bytes}, "edited_img": {"bytes": d_bytes},
                "edited_prompt_list": ["Turn into oil painting."], "width": 896, "height": 1024,
                "sc_score_1": 9, "sc_score_2": 9, "pq_score": 9, "o_score": 9.5,
            },
            {
                "omni_edit_id": "swap_low", "task": "swap", "src_img": {"bytes": s_bytes}, "edited_img": {"bytes": d_bytes},
                "edited_prompt_list": ["Swap cup."], "width": 896, "height": 1024,
                "sc_score_1": 5, "sc_score_2": 5, "pq_score": 6, "o_score": 5.5,
            },
        ]),
        om_pq,
    )
    om_pairs = list(iter_omniedit_parquet("data/train-00213-of-00571.parquet", str(om_pq)))
    assert len(om_pairs) == 1
    assert om_pairs[0][0]["sample_id"] == "omniedit-swap_77-src"
    assert om_pairs[0][2]["sample_id"] == "omniedit-swap_77-dst"

    # Apply texture triplet matcher
    trips = build_apply_texture_triplet_specs([
        "dataset/control_object/Vase___Brushed_Brass.png",
        "dataset/control_texture/Vase___Brushed_Brass.png",
        "dataset/output/Vase___Brushed_Brass.png",
        "dataset/output/Vase___Brushed_Brass.txt",
    ])
    assert len(trips) == 1
    assert "Brushed Brass" in trips[0]["edit_instruction"]
    assert "Vase" in trips[0]["edit_instruction"]


def test_commercial_split_builder_joins_edit_pairs_and_rejects_nc(tmp_path):
    jpath = tmp_path / "rows.jsonl"
    base_row = {
        "source": "nhr_edit",
        "dataset": "nhr_edit",
        "upstream_split": "train",
        "group": "edit_3d",
        "depth": "deep",
        "photo_only": False,
        "text": "see: A sunlit table.\ncaption: A sunlit oak table.\nprompt: photo of sunlit oak table",
        "thoughts": [],
        "wordings": {"caption": "A sunlit oak table.", "prompt": "photo of sunlit oak table", "tags": "table, oak"},
        "questions": [],
        "rejected": None,
        "image": {"kind": "hf_parquet"},
        "geometry": {"composition": {"width": 1024, "height": 1024}},
        "quality_audit": {},
        "license": "Apache-2.0",
        "license_tier": "apache_2_0",
    }
    rows = [
        {**base_row, "sample_id": "nhredit-p1-1-src", "source_id": "p1/1/src", "split": "train", "metadata": {"pair_id": "nhredit-p1-1", "pair_role": "source", "edit_instruction": "Add red apple.", "edit_diff_geometry": {"diff_area_frac": 0.12}}},
        {**base_row, "sample_id": "nhredit-p1-1-dst", "source_id": "p1/1/dst", "split": "train", "metadata": {"pair_id": "nhredit-p1-1", "pair_role": "edited", "edit_instruction": "Add red apple.", "edit_diff_geometry": {"diff_area_frac": 0.12}}},
        {**base_row, "sample_id": "ccby-999", "dataset": "commoncatalog_sq", "source": "commoncatalog_sq", "source_id": "999", "split": "val", "license_tier": "cc_by", "metadata": {}},
    ]
    jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "split_out"
    res = build_from_jsonl_files([str(jpath)], out_dir=str(out_dir))
    assert res["train_kept"] == 2
    assert res["val_total"] == 1
    assert res["apache_mit_cc0_train_kept"] == 2
    assert res["complete_edit_pairs"] == 1
    assert res["pair_split_leakage"] == 0
    pairs_tbl = pq.read_table(out_dir / "edit_pairs.parquet").to_pylist()
    assert len(pairs_tbl) == 1
    assert pairs_tbl[0]["pair_id"] == "nhredit-p1-1"
    assert pairs_tbl[0]["edit_instruction"] == "Add red apple."

    # NC row must hard-fail!
    bad_j = tmp_path / "bad.jsonl"
    bad_j.write_text(json.dumps({**base_row, "sample_id": "ffhq-1", "source_id": "1", "split": "train", "license_tier": "non_commercial", "metadata": {}}) + "\n")
    with pytest.raises(AssertionError, match="non-commercial"):
        build_from_jsonl_files([str(bad_j)], out_dir=str(tmp_path / "bad_out"))


def test_commercial_queue_dag_and_colab_notebook_syntax():
    specs = build_commercial_highres_queue()
    names = [s["name"] for s in specs]
    assert len(names) == len(set(names)), "duplicate queue step names"
    assert names[0] == "CHV1_smoke_nhr_32"
    assert "BuildApacheBaseSplit_v1" in names
    assert names[-1] == "BuildCommercialHighResSplit_v1"
    apache_split_idx = names.index("BuildApacheBaseSplit_v1")
    # Every step before BuildApacheBaseSplit_v1 must be pure Apache-2.0 / MIT / CC0-CDLA!
    for s in specs[:apache_split_idx]:
        assert s["tool"]["module"] == "commercial_highres_dual_extract"
        ds = s["tool"]["args"]["dataset"]
        assert CHV1_DATASET_SPECS[ds]["license_tier"] in {"apache_2_0", "mit", "cc0_cdla"}
    assert set(specs[apache_split_idx]["waits_for_runs"]) == set(names[:apache_split_idx])
    extract_specs = [s for s in specs if s["tool"]["module"] == "commercial_highres_dual_extract"]
    for s in extract_specs:
        assert s["tool"]["args"]["out_repo"] == EXTRACTION_REPO
        assert s["tool"]["args"]["repo_type"] == "dataset"
        assert build_chv1_pass1_prompt(s["tool"]["args"]["dataset"])
    assert set(specs[-1]["waits_for_runs"]) == {s["name"] for s in extract_specs}

    # Verify notebook exists, targets current version + dataset repo, and every code cell compiles cleanly
    nb_path = REPO_ROOT / "notebooks" / "commercial_highres_dual_lucia_v12_9b.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c.get("source") or []) for c in nb["cells"])
    assert f"qwen-symbolic-thinking@v{__version__}" in all_src
    assert 'LANE = "commercial_highres_v1"' in all_src
    assert "EXTRACTION_REPO" in all_src
    assert 'QUEUE_REPO_TYPE = "dataset"' in all_src
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source") or []), filename=f"cell_{idx}")


def test_apply_texture_stream_regression(monkeypatch, tmp_path):
    """Regression test for v0.1.86: _iter_dataset_stream('apply_texture_qwen') runs without NameError."""
    from qwen_symbolic_thinking.tools import commercial_highres_dual_extract as mod

    src_im, dst_im = _edited_pair_images((1280, 720))
    p_src = tmp_path / "Vase___Brass_src.png"
    p_dst = tmp_path / "Vase___Brass_dst.png"
    src_im.save(p_src)
    dst_im.save(p_dst)

    class FakeApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id, repo_type="dataset"):
            return [
                "dataset/control_object/Vase___Brass.png",
                "dataset/control_texture/Vase___Brass.png",
                "dataset/output/Vase___Brass.png",
            ]

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(
        mod,
        "_download_ephemeral",
        lambda repo, rf, cd, cleanup_after=True: (str(p_src if "control_object" in rf else p_dst), False),
    )

    units = list(mod._iter_dataset_stream("apply_texture_qwen", cache_dir=str(tmp_path)))
    assert len(units) == 1
    (s_it, _), (d_it, _) = units[0]
    assert s_it["sample_id"] == "qwentex-Vase___Brass-src"
    assert d_it["sample_id"] == "qwentex-Vase___Brass-dst"
    assert s_it["split"] == d_it["split"]
    assert s_it["metadata"]["edit_diff_geometry"]["is_localized_edit"] is True


def test_omniedit_aspect_matched_multires_pair_alignment(tmp_path):
    """Regression test for v0.1.87: OmniEdit addition/removal/swap pairs at 1152x768 vs 1600x1034 align cleanly."""
    s_im, d_im = _edited_pair_images((1152, 768))
    d_big = d_im.resize((1600, 1034), Image.LANCZOS)  # 3.1% aspect ratio diff, exact OmniEdit addition case
    sb, db = io.BytesIO(), io.BytesIO()
    s_im.save(sb, format="JPEG", quality=95)
    d_big.save(db, format="JPEG", quality=95)

    om_pq = tmp_path / "train-00000-of-00571.parquet"
    pq.write_table(
        pa.Table.from_pylist([
            {
                "omni_edit_id": "task_obj_add_123", "task": "addition",
                "src_img": {"bytes": sb.getvalue()}, "edited_img": {"bytes": db.getvalue()},
                "edited_prompt_list": ["Add a crimson square in the center."],
                "width": 1152, "height": 768, "sc_score_1": 9, "sc_score_2": 9, "pq_score": 9, "o_score": 9.0,
            },
        ]),
        om_pq,
    )
    pairs = list(iter_omniedit_parquet("data/train-00000-of-00571.parquet", str(om_pq), max_side=None))
    assert len(pairs) == 1
    s_it, s_out, d_it, d_out = pairs[0]
    assert s_out.size == d_out.size == (1152, 768)
    assert s_it["metadata"]["edit_diff_geometry"]["is_localized_edit"] is True


def test_wave2_apache_contracts_and_pd12m_modern_color_gate(tmp_path):
    """v0.1.88: Wave-2 Apache/MIT/CC0 shards are disjoint from Wave-1 and modern PD12M gate drops vintage/B&W/coins."""
    from qwen_symbolic_thinking.tools.commercial_highres_specs import (
        PINNED_SHARDS,
        passes_pd12m_modern_color_gate,
    )

    assert set(PINNED_SHARDS["nhr_edit"]).isdisjoint(set(PINNED_SHARDS["nhr_edit_w2"]))
    assert set(PINNED_SHARDS["omniedit_3d"]).isdisjoint(set(PINNED_SHARDS["omniedit_w2"]))
    assert set(PINNED_SHARDS["pd12m_highres"]).isdisjoint(set(PINNED_SHARDS["pd12m_modern_w2"]))
    for ds in ("nhr_edit_w2", "omniedit_w2", "pd12m_modern_w2"):
        assert CHV1_DATASET_SPECS[ds]["license_tier"] in {"apache_2_0", "mit", "cc0_cdla"}

    # Vibrant modern color scene passes
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:64, :, :] = (40, 120, 220)   # bright blue sky
    arr[64:, :, :] = (50, 150, 60)    # green meadow
    arr[48:88, 48:88, :] = (210, 65, 45)  # red barn
    modern_im = Image.fromarray(arr)
    assert passes_pd12m_modern_color_gate(modern_im, caption="A red barn in a sunlit green meadow under a blue sky.", meta={"source": "Wikimedia Commons"}) is True

    # Grayscale photo rejected
    gray_im = modern_im.convert("L").convert("RGB")
    assert passes_pd12m_modern_color_gate(gray_im, caption="A sunlit meadow.") is False

    # Monochrome sepia scan rejected
    g = np.asarray(modern_im.convert("L"), dtype=np.float32)
    sepia = np.stack([np.clip(g * 1.05, 0, 255), np.clip(g * 0.90, 0, 255), np.clip(g * 0.72, 0, 255)], axis=-1).astype(np.uint8)
    assert passes_pd12m_modern_color_gate(Image.fromarray(sepia), caption="A meadow scene.") is False

    # White-card isolated coin / specimen rejected even if colorful in center
    coin = np.full((128, 128, 3), 252, dtype=np.uint8)
    coin[40:88, 40:88, :] = (215, 170, 40)
    assert passes_pd12m_modern_color_gate(Image.fromarray(coin), caption="A golden object on white.") is False

    # Vintage caption or museum source rejected even if colorful
    assert passes_pd12m_modern_color_gate(modern_im, caption="A silver coin with a crown on it.") is False
    assert passes_pd12m_modern_color_gate(modern_im, caption="A bright landscape.", meta={"source": "Rijksmuseum"}) is False


def test_build_split_emits_pure_apache_val_and_edit_pairs(tmp_path):
    """v0.1.88: split builder writes pure zero-attribution train/val/edit_pairs Parquets with zero CC-BY leakage."""
    base = {
        "text": "T",
        "wordings": {"caption": "c", "prompt": "p"},
        "image": {"kind": "hf_parquet"},
        "geometry": {"depth": {}},
        "rejected": None,
    }
    rows = [
        {**base, "sample_id": "nhredit-p1s01-1-src", "dataset": "nhr_edit_w2", "source_id": "1/src", "split": "train", "license": "Apache-2.0", "license_tier": "apache_2_0", "metadata": {"pair_id": "nhredit-p1s01-1", "pair_role": "source", "edit_instruction": "Add lamp."}},
        {**base, "sample_id": "nhredit-p1s01-1-dst", "dataset": "nhr_edit_w2", "source_id": "1/dst", "split": "train", "license": "Apache-2.0", "license_tier": "apache_2_0", "metadata": {"pair_id": "nhredit-p1s01-1", "pair_role": "edited", "edit_instruction": "Add lamp."}},
        {**base, "sample_id": "pd12m-val-1", "dataset": "pd12m_modern_w2", "source_id": "v1", "split": "val", "license": "CDLA-Permissive-2.0", "license_tier": "cc0_cdla", "metadata": {}},
        {**base, "sample_id": "ccby-train-1", "dataset": "commoncatalog_sq", "source_id": "c1", "split": "train", "license": "CC BY 4.0", "license_tier": "cc_by", "metadata": {}},
        {**base, "sample_id": "ccby-val-1", "dataset": "commoncatalog_sq", "source_id": "c2", "split": "val", "license": "CC BY 4.0", "license_tier": "cc_by", "metadata": {}},
    ]
    jpath = tmp_path / "rows.jsonl"
    jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "split_out"
    res = build_from_jsonl_files([str(jpath)], out_dir=str(out_dir))
    assert res["train_kept"] == 3
    assert res["val_total"] == 2
    assert res["apache_mit_cc0_train_kept"] == 2
    assert res["apache_mit_cc0_val_total"] == 1
    assert res["apache_mit_cc0_edit_pairs"] == 1
    az_tr = pq.read_table(out_dir / "apache_mit_cc0_train_rows.parquet").to_pylist()
    az_va = pq.read_table(out_dir / "apache_mit_cc0_val_rows.parquet").to_pylist()
    az_pr = pq.read_table(out_dir / "apache_mit_cc0_edit_pairs.parquet").to_pylist()
    assert all(r["license_tier"] in {"apache_2_0", "mit", "cc0_cdla"} for r in az_tr + az_va + az_pr)
    assert len(az_tr) == 2 and len(az_va) == 1 and len(az_pr) == 1


def test_wave3_omniedit_humans_contract_and_queue_priority():
    """v0.1.89: omniedit_humans_w3 uses 20 disjoint MIT shards, prompt-only human anatomy gate, and precedes nhr_edit_w2."""
    from qwen_symbolic_thinking.tools.commercial_highres_dual_extract import build_commercial_highres_queue
    from qwen_symbolic_thinking.tools.commercial_highres_specs import (
        PINNED_SHARDS,
        passes_omniedit_human_anatomy_gate,
    )

    h_shards = set(PINNED_SHARDS["omniedit_humans_w3"])
    assert len(h_shards) == 20
    assert h_shards.isdisjoint(set(PINNED_SHARDS["omniedit_3d"]))
    assert h_shards.isdisjoint(set(PINNED_SHARDS["omniedit_w2"]))
    assert CHV1_DATASET_SPECS["omniedit_humans_w3"]["license_tier"] == "mit"

    # Prompt-only adult human anatomy gate accepts adult humans/portraits/clothing, rejects objects/minors/anime
    assert passes_omniedit_human_anatomy_gate("make the man smile") is True
    assert passes_omniedit_human_anatomy_gate("Replace the baker wearing apron with chef") is True
    assert passes_omniedit_human_anatomy_gate("Add black suit to the woman") is True
    assert passes_omniedit_human_anatomy_gate("Remove laundry basket") is False
    assert passes_omniedit_human_anatomy_gate("Add large moon over the village") is False
    assert passes_omniedit_human_anatomy_gate("Make the anime girl smile") is False
    assert passes_omniedit_human_anatomy_gate("Add a hat to the child") is False

    # Queue priority: omniedit_humans_w3 runs BEFORE BuildApacheBaseSplit_v1, and nhr_edit_w2 is completely halted/removed
    q = build_commercial_highres_queue()
    names = [s["name"] for s in q]
    assert names.index("CHV1_omniedit_humans_00") < names.index("BuildApacheBaseSplit_v1")
    assert all(not n.startswith("CHV1_nhr_w2_") for n in names)


def test_wave3bc_qwen_fused_datasets_and_fast_pass1_notes(tmp_path):
    """v0.1.90: qwen_deepfashion_fused & qwen_synth_characters_fused enforce age_audit, clean AnimeTIMM tags, and feed Pass-2 directly."""
    from qwen_symbolic_thinking.tools.commercial_highres_dual_extract import build_commercial_highres_queue
    from qwen_symbolic_thinking.tools.commercial_highres_specs import (
        PINNED_SHARDS,
        clean_animetimm_visual_tags,
        iter_qwen_fused_parquet,
    )

    assert len(PINNED_SHARDS["qwen_deepfashion_fused"]) == 80
    assert len(PINNED_SHARDS["qwen_synth_characters_fused"]) == 80
    assert CHV1_DATASET_SPECS["qwen_deepfashion_fused"]["license_tier"] == "apache_2_0"
    assert CHV1_DATASET_SPECS["qwen_synth_characters_fused"]["license_tier"] == "apache_2_0"

    # AnimeTIMM tag cleaner strips booru rating/meta tokens while keeping concrete visual tags
    cleaned = clean_animetimm_visual_tags("1girl, solo, sensitive, denim, black shirt, standing, realistic, earrings")
    assert "denim" in cleaned and "black shirt" in cleaned and "earrings" in cleaned
    for bad in ("1girl", "solo", "sensitive", "realistic"):
        assert bad not in cleaned.lower()

    # Parquet reader keeps age_audit=pass (>=23), drops minor/rejected age_audit, extracts gt_boxes & prebuilt_pass1_text
    im = Image.new("RGB", (832, 1216), (110, 120, 140))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    img_bytes = buf.getvalue()
    rows = [
        {
            "id": "deepfashion_1",
            "image": {"bytes": img_bytes},
            "image_width": "832",
            "image_height": "1216",
            "gender": "woman",
            "age_band": "25-35",
            "race": "pacific_islander",
            "caption_qwen35_4b": "A woman in a black button-down shirt and blue jeans stands in a sunlit pottery studio.",
            "caption_animetimm": "1girl, solo, sensitive, black shirt, blue jeans, pottery studio, standing",
            "prompt_fused": "one person in a pottery studio",
            "age_audit": json.dumps({"decision": "pass", "expected_age": 30.2, "minor_mass": 0.05}),
            "tasks_json": json.dumps({"bbox_grounding": {"detections": [{"label": "person", "box": [200, 80, 780, 990], "score": 0.91}]}}),
            "fusion_confidence": "0.82",
        },
        {
            "id": "deepfashion_young",
            "image": {"bytes": img_bytes},
            "image_width": "832",
            "image_height": "1216",
            "gender": "woman",
            "age_band": "18-24",
            "race": "asian",
            "caption_qwen35_4b": "A young adult standing outdoors.",
            "caption_animetimm": "1girl, outdoors",
            "prompt_fused": "",
            "age_audit": json.dumps({"decision": "pass", "expected_age": 20.5, "minor_mass": 0.35}),
            "tasks_json": "{}",
            "fusion_confidence": "0.75",
        },
    ]
    pq_path = tmp_path / "shard_r0_00000.part00.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)
    out = list(iter_qwen_fused_parquet("data/shard_r0_00000.part00.parquet", str(pq_path), dataset="qwen_deepfashion_fused"))
    assert len(out) == 1
    it, out_im = out[0]
    assert it["sample_id"] == "qdf-deepfashion_1"
    assert it["license_tier"] == "apache_2_0"
    assert "pottery studio" in it["prebuilt_pass1_text"]
    assert "Visual tags (AnimeTIMM):" in it["prebuilt_pass1_text"]
    assert "sensitive" not in it["prebuilt_pass1_text"].lower()
    assert it["metadata"]["num_gt_boxes"] == 1
    assert out_im.size[0] >= 512

    q = build_commercial_highres_queue()
    names = [s["name"] for s in q]
    assert names.index("CHV1_deepfashion_00") < names.index("CHV1_synthchars_00") < names.index("CHV1_omniedit_humans_00") < names.index("BuildApacheBaseSplit_v1")


def test_wave3d_sdxl_qwen_phase0_and_nhr_halted(tmp_path):
    """v0.1.91: sdxl_qwen_phase0 adds 72 Apache-2.0 1024px shards with Age-23+ safety gating; nhr_edit_w2 is completely halted."""
    from qwen_symbolic_thinking.tools.commercial_highres_dual_extract import build_commercial_highres_queue
    from qwen_symbolic_thinking.tools.commercial_highres_specs import (
        PINNED_SHARDS,
        iter_sdxl_qwen_phase0_parquet,
    )

    assert len(PINNED_SHARDS["sdxl_qwen_phase0"]) == 72
    assert len(set(PINNED_SHARDS["sdxl_qwen_phase0"])) == 72
    assert CHV1_DATASET_SPECS["sdxl_qwen_phase0"]["license_tier"] == "apache_2_0"
    assert CHV1_DATASET_SPECS["sdxl_qwen_phase0"]["use_helper_caption"] is False

    im = Image.new("RGB", (1024, 1024), (90, 130, 170))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    img_bytes = buf.getvalue()
    rows = [
        {"image": {"bytes": img_bytes}, "caption": "red brick lighthouse overlooking rocky ocean waves at sunset"},
        {"image": {"bytes": img_bytes}, "caption": "a happy child building a sandcastle on the beach"},
        {"image": {"bytes": img_bytes}, "caption": "wooden sailboat docked beside stone harbor pier in afternoon sun"},
    ]
    pq_path = tmp_path / "train-shard_0-050e3d21bbaf.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)
    out = list(iter_sdxl_qwen_phase0_parquet("data/train-shard_0-050e3d21bbaf.parquet", str(pq_path)))
    assert len(out) == 2
    assert out[0][0]["sample_id"] == "sqp0-train-shard_0-050e3d21bbaf_0"
    assert out[1][0]["sample_id"] == "sqp0-train-shard_0-050e3d21bbaf_2"
    assert out[0][0]["license_tier"] == "apache_2_0"
    assert out[0][0]["metadata"]["requires_post_caption_safety_gate"] is True

    q = build_commercial_highres_queue()
    names = [s["name"] for s in q]
    assert names.index("CHV1_omniedit_humans_00") < names.index("CHV1_phase0_00") < names.index("BuildApacheBaseSplit_v1")
    assert all(s["tool"]["args"].get("dataset") != "nhr_edit_w2" for s in q)




