"""Offline unit tests for multi-domain dual-pass Lucia 9B v1.2 loaders, safety gates, split builder, queue, and Colab notebook."""
from __future__ import annotations

import ast
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from qwen_symbolic_thinking import __version__, chain, queue
from qwen_symbolic_thinking.tools.coco_gt_geometry import compute_surface_normals_from_depth
from qwen_symbolic_thinking.tools.multi_domain_build_split import build_from_jsonl_files
from qwen_symbolic_thinking.tools.multi_domain_dual_extract import (
    FORBIDDEN_COLUMNS,
    FT1_SAFE_COLUMNS,
    assign_deterministic_split,
    build_docci_gap_items,
    build_generic_geometry_summary,
    build_mega_liminal_items,
    build_multi_domain_queue,
    build_openimages_ln_items,
    build_pass1_prompt,
    build_pass2_prompt,
    iter_archdaily_zip_items,
    iter_ft1_parquet_items,
    load_covered_source_ids,
    passes_age23_gate,
    score_multi_domain_row,
    slice_shard,
    text_safety_reason,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _png_bytes(color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _sample_lucia_deep_text() -> str:
    return (
        "see: A warm sunlit concrete courtyard opens onto dark timber eaves and a shallow blue pool.\n"
        "count: One courtyard, one reflective pool, and three arched openings along the left wall.\n"
        "place: The stone basin sits in the foreground; the concrete facade spans the midground and background.\n"
        "relate: The timber overhang projects above the arched colonnade beside the pool.\n"
        "light: Crisp afternoon sunlight casts sharp diagonal shadows across the pale gray concrete.\n"
        "colour: Pale gray concrete and dark cedar wood contrast against deep cobalt water and green moss.\n"
        "caption: A sunlit minimalist concrete courtyard with dark timber eaves borders a cobalt reflecting pool.\n"
        "prompt: architectural photograph, sunlit pale gray concrete courtyard with three arched openings, brown cedar timber overhang, deep blue reflecting pool with green moss in foreground, crisp diagonal shadows, natural daylight\n"
        "tags: architecture, courtyard, concrete, timber, arches, reflecting pool, sunlight, shadows\n"
        "critique: Clean geometric framing anchors the foreground pool against the rhythmic shadows of the colonnade.\n"
        "question: material of overhang -> dark timber [record]\n"
        "question: colour of pool water -> deep cobalt [record]\n"
        "question: number of arched openings -> three [record]\n"
        "question: lighting direction -> afternoon sunlight casting diagonal shadows [record]\n"
        "question: exact city -> unknown [unknown]"
    )


def test_age23_gate_and_text_safety_screen():
    assert text_safety_reason("A sunlit brick courtyard with steel windows.") is None
    assert text_safety_reason("A portrait of a smiling 30-year-old woman in a red coat.") is None
    assert text_safety_reason("A child holding a blue balloon in a park.") == "minor_lexicon"
    assert text_safety_reason("A schoolgirl standing near a classroom desk.") == "minor_lexicon"
    assert text_safety_reason("A woman wearing white lingerie on a bed.") == "nsfw_lexicon"

    base = {
        "audit": "approved",
        "age_classifier_pass": True,
        "age_classifier_score": 23.0,
        "age_flag_pre_json": json.dumps({"high": [], "ambig": [], "booru": []}),
        "captions_source_json": json.dumps({"llava": "A smiling adult woman with glasses in soft daylight."}),
    }
    assert passes_age23_gate(base) == (True, None)

    # Boundary: 22.99 strictly rejected under Age-23 house rule
    assert passes_age23_gate({**base, "age_classifier_score": 22.99}) == (False, "age_below_23")
    assert passes_age23_gate({**base, "age_classifier_score": float("nan")}) == (False, "age_below_23")
    assert passes_age23_gate({**base, "age_classifier_pass": False}) == (False, "age_classifier_not_passed")
    assert passes_age23_gate({**base, "audit": "rejected"}) == (False, "audit_not_approved")
    assert passes_age23_gate({**base, "age_flag_pre_json": json.dumps({"high": ["child"]})}) == (False, "age_flag_pre_high")
    assert passes_age23_gate(
        {**base, "captions_source_json": json.dumps({"llava": "A young boy smiling outdoors."})}
    ) == (False, "minor_lexicon")

    # Architectural guarantee: extra_json / celeb_name_raw are never in FT1_SAFE_COLUMNS
    assert not (set(FT1_SAFE_COLUMNS) & FORBIDDEN_COLUMNS)
    assert "extra_json" not in FT1_SAFE_COLUMNS
    assert "celeb_name_raw" not in FT1_SAFE_COLUMNS


def test_mega_liminal_dedup_watermark_and_stratified_val():
    recs = []
    # Duplicate sha256 filed under both generic "mega liminal" and specific "cityscape"
    recs.append({
        "file_name": "mega_liminal/a.jpg", "class": "mega liminal", "sha256": "aaa111" * 10,
        "watermark": False, "text": "liminal, neon street", "width": 1024, "height": 1024, "medium": "photograph",
    })
    recs.append({
        "file_name": "cityscape/a.jpg", "class": "cityscape", "sha256": "aaa111" * 10,
        "watermark": False, "text": "liminal, cityscape, neon street", "width": 1024, "height": 1024, "medium": "photograph",
    })
    # Watermarked image -> must be dropped
    recs.append({
        "file_name": "landscape/wm.jpg", "class": "landscape", "sha256": "bbb222" * 10,
        "watermark": True, "text": "stock watermark", "width": 800, "height": 600, "medium": "photograph",
    })
    # 10 clean landscape images so stratified 10% val picks >= 1 val and 9 train
    import hashlib
    for i in range(10):
        recs.append({
            "file_name": f"landscape/img_{i}.jpg", "class": "landscape",
            "sha256": hashlib.sha256(f"landscape_img_{i}".encode("utf-8")).hexdigest(),
            "watermark": False, "text": f"misty empty field {i}", "width": 1024, "height": 768, "medium": "photograph",
        })

    items = build_mega_liminal_items(recs, val_fraction=0.10)
    assert len(items) == 11  # 1 deduped cityscape + 10 landscape (watermark excluded)
    dup_item = next(it for it in items if it["source_id"] == "aaa111" * 10)
    assert dup_item["metadata"]["class"] == "cityscape"
    assert dup_item["image_spec"]["path"] == "data/cityscape/a.jpg"

    train_ids = {it["sample_id"] for it in items if it["split"] == "train"}
    val_ids = {it["sample_id"] for it in items if it["split"] == "val"}
    assert len(val_ids) >= 1
    assert not (train_ids & val_ids)


def test_docci_gap_dedup_and_official_holdout_splits():
    recs = [
        {"example_id": "train_00001", "split": "train", "image_file": "train_00001.jpg", "description": "A red ceramic mug on an oak desk."},
        {"example_id": "train_00002", "split": "train", "image_file": "train_00002.jpg", "description": "Already covered in manifest."},
        {"example_id": "train_00003", "split": "train", "image_file": "train_00003.jpg", "description": "A young girl riding a green scooter."},
        {"example_id": "test_00001", "split": "test", "image_file": "test_00001.jpg", "description": "A brass lamp beside a green glass vase."},
        {"example_id": "qual_dev_00000", "split": "qual_dev", "image_file": "qual_dev_00000.jpg", "description": "Two stuffed animals on a gray carpet."},
        {"example_id": "qual_test_00000", "split": "qual_test", "image_file": "qual_test_00000.jpg", "description": "Sunlight through dusty blinds on a wooden floor."},
    ]
    covered = {"train_00002"}
    all_items = build_docci_gap_items(recs, covered, docci_split_group="all")
    assert {it["source_id"] for it in all_items} == {"train_00001", "test_00001", "qual_dev_00000", "qual_test_00000"}
    assert all(it["license_tier"] == "cc_by" for it in all_items)

    val_items = build_docci_gap_items(recs, covered, docci_split_group="val")
    tr_items = build_docci_gap_items(recs, covered, docci_split_group="train")
    assert {it["source_id"] for it in tr_items} == {"train_00001"}
    assert {it["source_id"] for it in val_items} == {"test_00001", "qual_dev_00000", "qual_test_00000"}
    assert not ({it["sample_id"] for it in tr_items} & {it["sample_id"] for it in val_items})

    # Verify smoke + remainder offset slicing has zero overlap and 100% coverage
    s0 = slice_shard(val_items, offset=0, limit=1)
    s1 = slice_shard(val_items, offset=1, limit=None)
    assert len(s0) + len(s1) == len(val_items)
    assert not ({x["sample_id"] for x in s0} & {x["sample_id"] for x in s1})


def test_openimages_ln_dedup_and_safety():
    ln_recs = [
        {"dataset_id": "open_image", "image_id": "abc123", "annotator_id": 1, "caption": "A blue bicycle leans against a brick wall."},
        {"dataset_id": "open_image", "image_id": "abc123", "annotator_id": 2, "caption": "On the right there is a silver mailbox."},
        {"dataset_id": "open_image", "image_id": "def456", "annotator_id": 3, "caption": "Two children playing soccer in a green field."},
        {"dataset_id": "open_image", "image_id": "ghi789", "annotator_id": 4, "caption": "A black cat sits on a sunlit stone wall."},
    ]
    items = build_openimages_ln_items(ln_recs, val_fraction=0.5)
    assert [it["source_id"] for it in items] == ["abc123", "ghi789"]
    assert len(items[0]["human_captions"]) == 2
    assert items[0]["license_tier"] == "cc_by"
    assert items[0]["image_spec"]["urls"][0].endswith("/validation/abc123.jpg")


def test_ft1_parquet_loader_enforces_age23_dedup_and_forbids_extra_json(tmp_path: Path):
    pq_path = tmp_path / "ffhq_0000.parquet"
    img_b = _png_bytes((200, 150, 120), (128, 128))
    rows = [
        {
            "id": "ffhq____100", "source": "ffhq", "source_id": "100",
            "image": {"bytes": img_b, "path": None}, "image_width": 512, "image_height": 512,
            "captions_source_json": json.dumps({"llava": "An adult man with a beard and dark jacket."}),
            "age_classifier_score": 28.5, "age_classifier_pass": True, "audit": "approved",
            "age_flag_pre_json": json.dumps({"high": []}),
            # Forbidden columns present in upstream parquet — must NEVER be read or leaked!
            "extra_json": json.dumps({"celeb_name_raw": "SECRET_NAME_DO_NOT_LEAK"}),
            "celeb_name_raw": "SECRET_NAME_DO_NOT_LEAK",
        },
        {
            "id": "ffhq____101", "source": "ffhq", "source_id": "101",
            "image": {"bytes": img_b, "path": None}, "image_width": 512, "image_height": 512,
            "captions_source_json": json.dumps({"llava": "Already in manifest_v1.5."}),
            "age_classifier_score": 35.0, "age_classifier_pass": True, "audit": "approved",
            "age_flag_pre_json": json.dumps({"high": []}),
            "extra_json": "{}", "celeb_name_raw": "",
        },
        {
            "id": "ffhq____102", "source": "ffhq", "source_id": "102",
            "image": {"bytes": img_b, "path": None}, "image_width": 512, "image_height": 512,
            "captions_source_json": json.dumps({"llava": "Young person smiling."}),
            "age_classifier_score": 21.8, "age_classifier_pass": True, "audit": "approved",
            "age_flag_pre_json": json.dumps({"high": []}),
            "extra_json": "{}", "celeb_name_raw": "",
        },
        {
            "id": "ffhq____103", "source": "ffhq", "source_id": "103",
            "image": {"bytes": img_b, "path": None}, "image_width": 512, "image_height": 512,
            "captions_source_json": json.dumps({"llava": "A toddler laughing in a hat."}),
            "age_classifier_score": 25.0, "age_classifier_pass": True, "audit": "approved",
            "age_flag_pre_json": json.dumps({"high": []}),
            "extra_json": "{}", "celeb_name_raw": "",
        },
    ]
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    loaded = list(
        iter_ft1_parquet_items(
            [("data/ffhq/ffhq_0000.parquet", str(pq_path))],
            dataset="ffhq_adult_gap",
            covered_source_ids={"101"},
            min_age=23.0,
        )
    )
    assert len(loaded) == 1
    item, im = loaded[0]
    assert item["sample_id"] == "ffhqpos-100"
    assert item["metadata"]["age_classifier_score"] == 28.5
    assert im.size == (128, 128)
    blob = json.dumps(item)
    assert "SECRET_NAME_DO_NOT_LEAK" not in blob
    assert "extra_json" not in blob
    assert "celeb_name_raw" not in blob

    # Also verify raw binary image column (non-struct) for deepfashion_adult_gap
    df_pq = tmp_path / "deepfashion_0000.parquet"
    pq.write_table(
        pa.Table.from_pylist([{
            "id": "deepfashion____000999", "source": "deepfashion", "source_id": "000999",
            "image": img_b, "image_width": 512, "image_height": 512,
            "captions_source_json": json.dumps({"deepfashion_caption": "A woman in a navy blazer and white trousers."}),
            "age_classifier_score": 26.4, "age_classifier_pass": True, "audit": "approved",
            "age_flag_pre_json": json.dumps({"high": []}),
            "extra_json": json.dumps({"celeb_name_raw": "SHOULD_NEVER_APPEAR"}),
        }]),
        df_pq,
    )
    df_loaded = list(
        iter_ft1_parquet_items(
            [("data/deepfashion/deepfashion_0000.parquet", str(df_pq))],
            dataset="deepfashion_adult_gap",
            covered_source_ids=set(),
            min_age=23.0,
        )
    )
    assert len(df_loaded) == 1
    df_item, df_im = df_loaded[0]
    assert df_item["sample_id"] == "deepfashion-000999"
    assert df_im.size == (128, 128)
    assert "SHOULD_NEVER_APPEAR" not in json.dumps(df_item)


def test_archdaily_zip_loader_photo_only_and_safety_screen(tmp_path: Path):
    zpath = tmp_path / "train-000001.zip"
    img_b = _png_bytes((180, 180, 180), (96, 96))
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("0001.jpg", img_b)
        zf.writestr("0001.txt", "brick, brick, brick, concrete, concrete noisy raw caption")
        zf.writestr("0002.jpg", img_b)
        zf.writestr("0002.txt", "a playground with children next to a concrete pavilion")

    loaded = list(iter_archdaily_zip_items([("train-000001.zip", str(zpath))]))
    assert len(loaded) == 1
    item, im = loaded[0]
    assert item["sample_id"] == "archdaily-train-000001-0001"
    assert item["human_captions"] == []
    assert item["use_helper_caption"] is False
    assert im.size == (96, 96)

    ask, helpers = build_pass2_prompt("deep", "A sunlit brick building.", item)
    assert "noisy raw caption" not in ask
    assert "caption" not in helpers
    assert helpers["visual_notes"] == "A sunlit brick building."
    assert "architectural photograph" in build_pass1_prompt("archdaily_30k")


def test_geometry_scoring_and_split_builder_with_leak_and_safety_guards(tmp_path: Path):
    img = Image.new("RGB", (64, 64), color=(140, 150, 160))
    depth = np.linspace(0.2, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    normals = compute_surface_normals_from_depth(depth)
    geom = build_generic_geometry_summary(img, depth_01=depth, normals=normals)
    assert len(geom["depth_grid_3x3"]) == 3
    assert len(geom["depth_grid_3x3"][0]) == 3
    assert geom["depth_summary"] is not None
    assert geom["normal_summary"] is not None

    p1 = "A sunlit pale gray concrete courtyard with dark timber eaves and a deep cobalt reflecting pool."
    p2 = _sample_lucia_deep_text()
    parsed = chain.parse(p2)
    scores = chain.score(parsed, {"depth": "deep", "spec": {}, "thoughts": [], "hint": ""}, "v1.1")
    qa_p1 = score_multi_domain_row(p1, ["A gray concrete courtyard with a blue pool."], expected_depth=None)
    qa_p2 = score_multi_domain_row(p2, ["A gray concrete courtyard with a blue pool."], parsed=parsed, chain_scores=scores, rejected=None, pass1_text=p1, expected_depth="deep")
    assert qa_p2["structural"]["schema_ok"] is True
    assert qa_p2["proxy"]["color_count_prompt"] >= 2
    assert qa_p2["proxy"]["t2i_vocab_clean"] is True

    def _make_row(sid: str, dataset: str, source: str, source_id: str, split: str, tier: str, meta: dict) -> dict:
        return {
            "sample_id": sid, "dataset": dataset, "source": source, "source_id": source_id,
            "split": split, "upstream_split": split, "group": "photo", "depth": "deep",
            "photo_only": False, "text": p2, "thoughts": parsed["thoughts"], "wordings": parsed["wordings"],
            "questions": parsed["questions"], "scores": scores, "rejected": None, "hinted": True,
            "pass1_qwen_text": p1, "helpers": {"visual_notes": p1}, "human_captions": ["A concrete courtyard."],
            "image": {"kind": "url", "urls": ["https://example.com/a.jpg"]},
            "metadata": meta, "geometry": geom,
            "quality_audit": {"pass1_qwen": qa_p1, "pass2_lucia": qa_p2},
            "license": "CC BY 4.0" if tier == "cc_by" else "CC BY-NC-SA 4.0",
            "license_tier": tier,
        }

    shard_a = tmp_path / "shard_a.jsonl"
    shard_b = tmp_path / "shard_b.jsonl"
    rows_a = [
        _make_row("docci-train_00001", "docci_gap", "docci", "train_00001", "train", "cc_by", {}),
        _make_row("docci-test_00001", "docci_gap", "docci", "test_00001", "val", "cc_by", {}),
    ]
    rows_b = [
        _make_row("ffhqpos-100", "ffhq_adult_gap", "ffhq", "100", "train", "non_commercial", {"age_classifier_score": 29.0, "age_classifier_pass": True}),
        _make_row("ffhqpos-101", "ffhq_adult_gap", "ffhq", "101", "val", "non_commercial", {"age_classifier_score": 31.2, "age_classifier_pass": True}),
    ]
    shard_a.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
    shard_b.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

    out_dir = tmp_path / "split_out"
    res = build_from_jsonl_files(
        [str(shard_a), str(shard_b)],
        str(out_dir),
        held_out_probe_ids={"qti-051165"},
        covered_by_src={"docci": {"train_99999"}, "ffhq": {"999"}},
    )
    assert res["train_kept"] == 2
    assert res["val_total"] == 2
    assert res["cc_by_train_kept"] == 1
    assert res["cc_by_val_total"] == 1
    assert res["train_val_overlap"] == 0
    assert res["held_out_probe_overlap"] == 0
    assert (out_dir / "train_rows.parquet").is_file()
    assert (out_dir / "val_rows.parquet").is_file()
    assert (out_dir / "cc_by_train_rows.parquet").is_file()
    assert (out_dir / "cc_by_val_rows.parquet").is_file()
    assert (out_dir / "held_out_val_ids.json").is_file()
    assert (out_dir / "multi_domain_audit.md").is_file()

    # Negative guards: (1) train/val leakage
    bad_leak = tmp_path / "bad_leak.jsonl"
    bad_leak.write_text(
        json.dumps(_make_row("docci-train_00001", "docci_gap", "docci", "train_00001", "val", "cc_by", {})) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="train/val leakage"):
        build_from_jsonl_files([str(shard_a), str(bad_leak)], str(tmp_path / "o1"))

    # Negative guard: (2) held-out probe leakage
    with pytest.raises(AssertionError, match="held-out probe leakage"):
        build_from_jsonl_files([str(shard_a)], str(tmp_path / "o2"), held_out_probe_ids={"docci-train_00001"})

    # Negative guard: (3) manifest_v1.5 duplicate
    with pytest.raises(AssertionError, match="manifest_v1.5 duplicate"):
        build_from_jsonl_files([str(shard_a)], str(tmp_path / "o3"), covered_by_src={"docci": {"train_00001"}})

    # Negative guard: (4) Age-23 violation
    bad_age = tmp_path / "bad_age.jsonl"
    bad_age.write_text(
        json.dumps(_make_row("ffhqpos-200", "ffhq_adult_gap", "ffhq", "200", "train", "non_commercial", {"age_classifier_score": 21.5, "age_classifier_pass": True})) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Age-23 gate violated"):
        build_from_jsonl_files([str(bad_age)], str(tmp_path / "o4"))

    # Negative guard: (5) forbidden extra_json / celeb_name_raw column
    bad_extra = tmp_path / "bad_extra.jsonl"
    bad_row = _make_row("ffhqpos-201", "ffhq_adult_gap", "ffhq", "201", "train", "non_commercial", {"age_classifier_score": 30.0, "age_classifier_pass": True, "celeb_name_raw": "nope"})
    bad_extra.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="forbidden audit column"):
        build_from_jsonl_files([str(bad_extra)], str(tmp_path / "o5"))


def test_queue_json_and_resumes_compatibility():
    fixture_path = REPO_ROOT / "tests" / "fixtures" / "v12_lanes" / "queue_multi_domain_dual_v12.json"
    assert fixture_path.is_file()
    disk_q = json.loads(fixture_path.read_text(encoding="utf-8"))
    gen_q = build_multi_domain_queue()
    assert disk_q == gen_q
    assert len(disk_q) == 19

    names = [s["name"] for s in disk_q]
    assert len(names) == len(set(names)), "duplicate spec names in queue"
    assert names[0] == "MD12_smoke_64"
    assert names[-1] == "BuildMultiDomainSplit_v1_2"

    # Every extract shard must satisfy queue.resumes() when its Hub marker says started
    extract_specs = disk_q[:-1]
    for s in extract_specs:
        assert s["kind"] == "tool"
        assert s["tool"]["module"] == "multi_domain_dual_extract"
        assert queue.resumes(s, "dummy/repo", read=lambda _p, _r: {"status": "started"}) is True
        assert queue.runnable_here(s) is True
        if s["name"] != "MD12_smoke_64":
            assert "MD12_smoke_64" in (s.get("waits_for_runs") or [])

    final_spec = disk_q[-1]
    assert final_spec["tool"]["module"] == "multi_domain_build_split"
    assert set(final_spec["waits_for_runs"]) == set(names[:-1])


def test_colab_notebook_json_and_python_syntax():
    nb_path = REPO_ROOT / "notebooks" / "multi_domain_dual_lucia_v12_9b.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) == 4
    assert cells[0]["cell_type"] == "markdown"

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    for i, c in enumerate(code_cells):
        src = "".join(c["source"])
        ast.parse(src, filename=f"{nb_path.name}:cell_{i+1}")

    c1_src = "".join(code_cells[0]["source"])
    assert f"@v{__version__}" in c1_src
    assert "wheels.astral.sh/simple/cu" in c1_src
    assert "causal-conv1d==1.7.0+cu." in c1_src
    assert "flash-linear-attention" in c1_src
    assert "arch=compute_{sm},code=sm_{sm}" in c1_src
    assert "run_stream(" in c1_src

    c2_src = "".join(code_cells[1]["source"])
    assert 'LANE = "multi_domain_dual_v12"' in c2_src
    assert "run_queue(LANE" in c2_src
    assert "ensure_docci_assets" in c2_src
