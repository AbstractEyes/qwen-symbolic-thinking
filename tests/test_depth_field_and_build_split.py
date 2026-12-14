"""Tests for extract.row_depth / depth_field, sort_by_depth queue forwarding, and tools.build_split offline assembly & README update."""
import json
import os
import pyarrow.parquet as pq
import pytest

from qwen_symbolic_thinking import chain, extract, prompts, queue
from qwen_symbolic_thinking.tools import build_split, mix


SAMPLE_README = """---
license: other
configs:
- config_name: default
  data_files: manifest_v1.5.parquet
- config_name: rows
  data_files:
  - split: original
    path: rows/v1/extracted_rows.parquet
  - split: lucia_v1
    path: rows/v2/extracted_rows.parquet
  - split: agreement
    path: rows/agreement/extracted_rows.parquet
- config_name: mixed
  data_files: mixed/v1/mixed.parquet
---

# qwen-thinking-images

Body prose stays intact.
"""


def test_row_depth_and_ask_for_with_depth_plan_v1():
    row_long = {"depth_plan": "closer", "depth_plan_v1": "long"}
    row_quick = {"depth_plan": "quick", "depth_plan_v1": "quick"}
    row_fallback = {"depth_plan": "closer"}

    assert extract.row_depth(row_long) == "medium"
    assert extract.row_depth(row_long, "depth_plan_v1") == "deep"
    assert extract.row_depth(row_quick, "depth_plan_v1") == "simple"
    assert extract.row_depth(row_fallback, "depth_plan_v1") == "medium"

    assert extract.ask_for(row_long) == prompts.full("medium")
    assert extract.ask_for(row_long, depth_field="depth_plan_v1") == prompts.full("deep")
    assert "a long look" in extract.ask_for(row_long, depth_field="depth_plan_v1")
    assert "critique" in extract.ask_for(row_long, depth_field="depth_plan_v1")


def test_queue_passes_depth_field_and_sort_by_depth(monkeypatch):
    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        return {"rows": 10}

    monkeypatch.setattr(extract, "run", fake_run)
    monkeypatch.setattr(queue, "_mark", lambda *a, **k: None)
    spec = {
        "name": "XL12_coco",
        "kind": "extract",
        "extract": {
            "manifest": "m.jsonl",
            "wordings": "v1.1",
            "depth_field": "depth_plan_v1",
            "sort_by_depth": True,
            "max_new_tokens": 640,
        },
    }
    res = queue.run_spec(spec, "lucia_v12_9b_reextract", "repo", "/tmp/out")
    assert res["status"] == "done"
    assert seen["depth_field"] == "depth_plan_v1"
    assert seen["sort_by_depth"] is True
    assert seen["wordings"] == "v1.1"
    assert seen["max_new_tokens"] == 640


def test_register_split_in_readme_inserts_once_and_preserves_rest():
    updated = build_split.register_split_in_readme(
        SAMPLE_README, "lucia_v1_2", "rows/lucia_v1_2/extracted_rows.parquet"
    )
    assert "  - split: lucia_v1_2\n    path: rows/lucia_v1_2/extracted_rows.parquet\n- config_name: mixed" in updated
    assert "  - split: lucia_v1\n    path: rows/v2/extracted_rows.parquet" in updated
    assert "Body prose stays intact." in updated
    # Idempotent on second call
    assert build_split.register_split_in_readme(updated, "lucia_v1_2", "rows/lucia_v1_2/extracted_rows.parquet") == updated


def test_build_split_offline_end_to_end_and_duplicate_guard(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    (data_dir / "runs" / "done").mkdir(parents=True)
    (data_dir / "extractions" / "20261214_XL12_coco").mkdir(parents=True)
    (data_dir / "extractions" / "20261214_XL12_probe").mkdir(parents=True)
    (data_dir / "rows" / "v2").mkdir(parents=True)

    # Manifest with one deep COCO photo and one held-out NGA probe painting
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_rows = [
        {"sample_id": "qti-1", "split": "main", "source": "coco", "group": "photo", "depth_plan": "closer", "depth_plan_v1": "long"},
        {"sample_id": "qti-2", "split": "probe", "source": "nga", "group": "art", "depth_plan": "closer", "depth_plan_v1": "closer",
         "labels": {"genre": "Painting"}},
    ]
    manifest_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    # Reference lucia_v1 parquet (rows/v2)
    ref_records = [
        mix.rows_record({
            "sample_id": "qti-1", "source": "coco", "group": "photo", "depth": "medium",
            "text": "see: dog\ncaption: a dog\nprompt: photograph of a dog",
            "thoughts": [{"step": "see", "text": "dog"}],
            "wordings": {"caption": "a dog", "prompt": "photograph of a dog"},
            "questions": [], "rejected": None, "hinted": True,
            "scores": {"full_ok": 1, "hint_said": 0.20, "hint_backed": 0.25},
        }, "XL_coco"),
        mix.rows_record({
            "sample_id": "qti-2", "source": "nga", "group": "art", "depth": "medium",
            "text": "see: canvas\ncaption: oil scene\nprompt: oil painting of a boat",
            "thoughts": [{"step": "see", "text": "canvas"}],
            "wordings": {"caption": "oil scene", "prompt": "oil painting of a boat"},
            "questions": [], "rejected": None, "hinted": True,
            "scores": {"full_ok": 1, "hint_said": 0.15, "hint_backed": 0.20},
        }, "XL_probe"),
    ]
    pq.write_table(mix.rows_table(ref_records), data_dir / "rows" / "v2" / "extracted_rows.parquet")

    # Extracted parts for lucia_v1_2
    long_row = {
        "sample_id": "qti-1", "source": "coco", "group": "photo", "depth": "deep",
        "text": "see: dog running\ncaption: a brown dog running on grass\nprompt: photograph of a brown dog\ntags: dog, grass\ncritique: sharp outdoor light",
        "thoughts": [{"step": "see", "text": "dog running"}],
        "wordings": {"caption": "a brown dog running on grass", "prompt": "photograph of a brown dog", "tags": "dog, grass", "critique": "sharp outdoor light"},
        "questions": [], "rejected": None, "hinted": True,
        "scores": {"full_ok": 1, "in_range": 1, "wordings_ok": 1, "questions_in_range": 1, "n_thoughts": 6,
                   "questions_n": 3, "gloss_hits": 0, "remark_hits": 0, "stray_lines": 0, "chars": 320,
                   "hint_said": 0.28, "hint_backed": 0.30},
    }
    probe_row = {
        "sample_id": "qti-2", "source": "nga", "group": "art", "depth": "medium",
        "text": "see: canvas\ncaption: oil boat\nprompt: painting of a wooden boat",
        "thoughts": [{"step": "see", "text": "canvas"}],
        "wordings": {"caption": "oil boat", "prompt": "painting of a wooden boat"},
        "questions": [], "rejected": None, "hinted": True,
        "scores": {"full_ok": 1, "in_range": 1, "wordings_ok": 1, "questions_in_range": 1, "n_thoughts": 4,
                   "questions_n": 2, "gloss_hits": 0, "remark_hits": 0, "stray_lines": 0, "chars": 150,
                   "hint_said": 0.18, "hint_backed": 0.22},
    }
    (data_dir / "extractions" / "20261214_XL12_coco" / "rows.jsonl").write_text(json.dumps(long_row) + "\n", encoding="utf-8")
    (data_dir / "extractions" / "20261214_XL12_probe" / "rows.jsonl").write_text(json.dumps(probe_row) + "\n", encoding="utf-8")

    (data_dir / "runs" / "done" / "XL12_coco.json").write_text(json.dumps({
        "status": "done", "extract": {"path_in_repo": "extractions/20261214_XL12_coco", "s_per_row": 0.24},
    }), encoding="utf-8")
    (data_dir / "runs" / "done" / "XL12_probe.json").write_text(json.dumps({
        "status": "done", "extract": {"path_in_repo": "extractions/20261214_XL12_probe", "s_per_row": 0.19},
    }), encoding="utf-8")

    summary = build_split.run(
        parts=["XL12_coco", "XL12_probe"],
        split_name="lucia_v1_2",
        probe_name="XL12_probe",
        manifest=str(manifest_path),
        data=str(data_dir),
        out_dir=str(out_dir),
        offline=True,
        ship=False,
    )
    assert summary["rows"] == 2
    assert summary["train_candidate_rows"] == 1
    assert summary["held_out_probe_rows"] == 1
    assert summary["accepted_long_with_critique"] == 1
    assert summary["planned_long_rows"] == 1
    assert summary["columns"] == len(mix.ROWS_COLUMNS)
    assert summary["by_depth"]["deep"]["accepted_with_critique"] == 1
    assert summary["by_depth"]["deep"]["critique_rate"] == 1.0
    assert summary["by_depth"]["deep"]["said"] == pytest.approx(0.28)
    assert (out_dir / "extracted_rows.parquet").exists()
    assert (out_dir / "train_candidates.parquet").exists()
    assert (out_dir / "held_out_probe.parquet").exists()
    assert (out_dir / "held_out_probe_ids.json").exists()
    assert (out_dir / "audit_vs_lucia_v1.md").exists()

    tbl = pq.read_table(out_dir / "extracted_rows.parquet")
    assert tbl.column_names == mix.ROWS_COLUMNS
    assert tbl.num_rows == 2

    train_tbl = pq.read_table(out_dir / "train_candidates.parquet")
    probe_tbl = pq.read_table(out_dir / "held_out_probe.parquet")
    probe_ids = set(json.loads((out_dir / "held_out_probe_ids.json").read_text(encoding="utf-8")))
    assert set(train_tbl.column("sample_id").to_pylist()) == {"qti-1"}
    assert set(probe_tbl.column("sample_id").to_pylist()) == {"qti-2"}
    assert probe_ids == {"qti-2"}
    assert not (set(train_tbl.column("sample_id").to_pylist()) & probe_ids)

    # Duplicate sample_id guard must raise loudly
    with pytest.raises(RuntimeError, match="duplicate sample_ids"):
        build_split.run(
            parts=["XL12_coco", "XL12_coco"],
            split_name="lucia_v1_2",
            manifest=str(manifest_path),
            data=str(data_dir),
            out_dir=str(out_dir),
            offline=True,
            ship=False,
        )
