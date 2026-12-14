"""Assemble completed COCO-2017 dual-pass GT shards into clean train/val Parquet splits.

Reads finished shards under `extractions/coco_gap_dual_v1_2/` in
`AbstractPhil/qwen-thinking-images`, deduplicates by `image_id` (latest shard wins),
hard-asserts zero `train2017` / `val2017` overlap, emits:

  - `rows/coco_gap_lucia_v1_2/train2017_rows.parquet`  (accepted train2017 rows, 0 val2017 IDs)
  - `rows/coco_gap_lucia_v1_2/val2017_rows.parquet`    (strictly held-out val2017 rows)
  - `rows/coco_gap_lucia_v1_2/coco_gap_gt_audit.md`    (full HARD / PROXY / STRUCTURAL report)
  - `rows/coco_gap_lucia_v1_2/coco_gap_gt_audit.json`  (machine-readable aggregate audit)

Never modifies `manifest_v1.5`, `rows/v1`, `rows/v2`, or `rows/lucia_v1_2`.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional, Sequence

from .. import REPO, __version__, hub
from .coco_gt_comparator import aggregate_gt_comparisons, format_gt_audit_markdown

DEFAULT_DATASET_REPO = "AbstractPhil/qwen-thinking-images"
DEFAULT_PREFIX = "extractions/coco_gap_dual_v1_2/"


def _row_to_parquet_dict(r: dict[str, Any]) -> dict[str, Any]:
    w = r.get("wordings") or {}
    p2 = (r.get("gt_comparison") or {}).get("pass2_lucia") or {}
    h2 = p2.get("hard") or {}
    px2 = p2.get("proxy") or {}
    s2 = p2.get("structural") or {}
    ms = r.get("multi_structural") or {}
    return {
        "sample_id": str(r.get("sample_id") or ""),
        "image_id": int(r["image_id"]),
        "coco_split": str(r.get("coco_split") or ""),
        "source": str(r.get("source") or "coco"),
        "depth": str(r.get("depth") or ""),
        "rejected": str(r["rejected"]) if r.get("rejected") is not None else "",
        "schema_ok": bool(s2.get("schema_ok", r.get("rejected") is None)),
        "text": str(r.get("text") or ""),
        "pass1_qwen_text": str(r.get("pass1_qwen_text") or ""),
        "caption": str(w.get("caption") or ""),
        "prompt": str(w.get("prompt") or ""),
        "tags": str(w.get("tags") or ""),
        "critique": str(w.get("critique") or ""),
        "human_captions_json": json.dumps(ms.get("human_captions") or [], ensure_ascii=False),
        "thoughts_json": json.dumps(r.get("thoughts") or [], ensure_ascii=False),
        "questions_json": json.dumps(r.get("questions") or [], ensure_ascii=False),
        "image_urls_json": json.dumps((r.get("image") or {}).get("urls") or [], ensure_ascii=False),
        "multi_structural_json": json.dumps(ms, ensure_ascii=False),
        "gt_comparison_json": json.dumps(r.get("gt_comparison") or {}, ensure_ascii=False),
        "coco_object_recall": h2.get("coco_object_recall"),
        "coco_object_precision": h2.get("coco_object_precision"),
        "coco_object_f1": h2.get("coco_object_f1"),
        "coco_hallucination_rate": h2.get("coco_hallucination_rate"),
        "person_count_exact": h2.get("person_count_exact"),
        "spatial_2d_agreement": h2.get("spatial_2d_agreement"),
        "depth_3d_agreement": h2.get("depth_3d_agreement"),
        "primary_subject_matched": h2.get("primary_subject_matched"),
        "assoc_recall": h2.get("assoc_recall"),
        "color_count_prompt": px2.get("color_count_prompt"),
        "color_retention_vs_pass1": px2.get("color_retention_vs_pass1"),
        "t2i_vocab_clean": px2.get("t2i_vocab_clean"),
        "license": str(r.get("license") or "CC BY-NC-SA 4.0"),
    }


def build_from_jsonl_files(
    jsonl_paths: Sequence[str],
    out_dir: str,
    *,
    only_accepted_train: bool = True,
) -> dict[str, Any]:
    """Assemble local shard JSONLs into separated train2017 / val2017 Parquets + GT audit."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(out_dir, exist_ok=True)
    by_split: dict[str, dict[int, dict[str, Any]]] = {"train2017": {}, "val2017": {}}

    # Process paths in sorted order so newer timestamps win on duplicate image_id
    for path in sorted(jsonl_paths):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                sp = str(r.get("coco_split") or "")
                if sp not in by_split:
                    continue
                by_split[sp][int(r["image_id"])] = r

    train_ids = set(by_split["train2017"].keys())
    val_ids = set(by_split["val2017"].keys())
    overlap = train_ids & val_ids
    if overlap:
        raise AssertionError(f"train2017/val2017 leakage detected: {len(overlap)} overlapping IDs")

    train_rows = [by_split["train2017"][i] for i in sorted(train_ids)]
    if only_accepted_train:
        train_rows_kept = [r for r in train_rows if r.get("rejected") is None]
    else:
        train_rows_kept = train_rows
    val_rows = [by_split["val2017"][i] for i in sorted(val_ids)]

    def _write_pq(rows: list[dict[str, Any]], path: str) -> None:
        if rows:
            tbl = pa.Table.from_pylist([_row_to_parquet_dict(r) for r in rows])
            pq.write_table(tbl, path, compression="zstd")

    train_pq = os.path.join(out_dir, "train2017_rows.parquet")
    val_pq = os.path.join(out_dir, "val2017_rows.parquet")
    _write_pq(train_rows_kept, train_pq)
    _write_pq(val_rows, val_pq)

    audit_train = aggregate_gt_comparisons(train_rows)
    audit_val = aggregate_gt_comparisons(val_rows)
    audit_all = aggregate_gt_comparisons(train_rows + val_rows)

    report_md = "\n\n---\n\n".join([
        format_gt_audit_markdown(audit_all, title="COCO-2017 Dual-Pass GT Comparator Audit (All Shards)"),
        format_gt_audit_markdown(audit_val, title="Held-Out `val2017` Ground-Truth Comparator Audit"),
        format_gt_audit_markdown(audit_train, title="`train2017` Ground-Truth Comparator Audit"),
    ])
    summary = {
        "package": __version__,
        "shards_read": len(jsonl_paths),
        "train2017_total": len(train_rows),
        "train2017_kept": len(train_rows_kept),
        "val2017_total": len(val_rows),
        "val2017_kept": sum(1 for r in val_rows if r.get("rejected") is None),
        "train_val_overlap": 0,
        "audit_all": audit_all,
        "audit_val2017": audit_val,
        "audit_train2017": audit_train,
    }
    with open(os.path.join(out_dir, "coco_gap_gt_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out_dir, "coco_gap_gt_audit.md"), "w", encoding="utf-8") as fh:
        fh.write(report_md)
    return summary


def run(
    *,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    prefix: str = DEFAULT_PREFIX,
    split_folder: str = "rows/coco_gap_lucia_v1_2",
    out_dir: str = "coco_gap_split_build",
    ship: bool = True,
    tag: str = "BuildCocoGapSplit",
    repo: str = REPO,
) -> dict[str, Any]:
    """Download all shipped COCO gap shards from Hub, assemble Parquets + audit, and ship."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = hub.token()
    api = HfApi(token=tok)
    files = sorted(
        f for f in api.list_repo_files(dataset_repo, repo_type="dataset")
        if f.startswith(prefix) and f.endswith("/rows.jsonl")
    )
    if not files:
        raise RuntimeError(f"no shard rows.jsonl files found under {dataset_repo}/{prefix}")

    local_paths = [
        hf_hub_download(dataset_repo, f, repo_type="dataset", token=tok)
        for f in files
    ]
    summary = build_from_jsonl_files(local_paths, out_dir)
    if ship:
        commit_url = hub.ship(
            out_dir,
            split_folder,
            f"COCO dual-pass Lucia 9B v1.2 split ({summary['train2017_kept']:,} train, {summary['val2017_total']:,} val)",
            repo=dataset_repo,
            repo_type="dataset",
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship assembled COCO gap split to {dataset_repo}/{split_folder}")
        print(f"  shipped assembled split: {dataset_repo}/{split_folder}", flush=True)
    return summary
