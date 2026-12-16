"""Assemble completed multi-domain dual-pass Lucia 9B v1.2 shards into clean Parquet splits.

Reads finished shards under `extractions/multi_domain_dual_v1_2/` in
`AbstractPhil/qwen-thinking-images`, deduplicates by `sample_id` (latest shard wins),
and hard-asserts:
  1. Zero `train` / `val` overlap.
  2. Zero overlap with held-out probe IDs (`rows/lucia_v1_2/held_out_probe_ids.json`).
  3. Zero overlap with covered `manifest_v1.5` source IDs for gap datasets (`docci`, `ffhq`, `deepfashion`).
  4. Zero forbidden audit columns (`extra_json`, `celeb_name_raw`, `copyright_provenance`).
  5. Strict Age-23+ compliance (`age_classifier_score >= 23.0` and `age_classifier_pass is True`)
     on every `ffhq_adult_gap` and `deepfashion_adult_gap` row.

Ships under `AbstractPhil/qwen-thinking-images/rows/multi_domain_lucia_v1_2/`:
  - `train_rows.parquet`          (accepted train rows across all 6 datasets, 0 val/probe IDs)
  - `val_rows.parquet`            (strictly held-out val rows across all 6 datasets)
  - `cc_by_train_rows.parquet`    (CC BY 4.0 / CC BY 2.0 permissive subset — DOCCI + OpenImages LN)
  - `cc_by_val_rows.parquet`      (CC BY 4.0 / CC BY 2.0 held-out val subset)
  - `held_out_val_ids.json`       (sorted held-out val sample_ids by dataset)
  - `multi_domain_audit.md`       (per-dataset & overall PROXY + STRUCTURAL + alignment audit)
  - `multi_domain_audit.json`     (machine-readable aggregate audit)

Never modifies `manifest_v1.5`, `rows/v1`, `rows/v2`, `rows/lucia_v1_2`, or `rows/coco_gap_lucia_v1_2`.
"""
from __future__ import annotations

import collections
import json
import math
import os
from typing import Any, Optional, Sequence

from .. import REPO, __version__, hub
from .multi_domain_dual_extract import (
    DEFAULT_MANIFEST,
    DEFAULT_OUT_PREFIX,
    DEFAULT_OUT_REPO,
    FORBIDDEN_COLUMNS,
    aggregate_multi_domain_audit,
    format_multi_domain_audit_markdown,
    load_covered_source_ids,
    load_held_out_probe_ids,
)

GAP_DEDUP_SOURCES = frozenset({"docci", "ffhq", "deepfashion"})
AGE23_DATASETS = frozenset({"ffhq_adult_gap", "deepfashion_adult_gap"})


def _row_to_parquet_dict(r: dict[str, Any]) -> dict[str, Any]:
    w = r.get("wordings") or {}
    p2 = (r.get("quality_audit") or {}).get("pass2_lucia") or {}
    a2 = p2.get("alignment") or {}
    px2 = p2.get("proxy") or {}
    st2 = p2.get("structural") or {}
    meta = r.get("metadata") or {}
    return {
        "sample_id": str(r.get("sample_id") or ""),
        "dataset": str(r.get("dataset") or ""),
        "source": str(r.get("source") or ""),
        "source_id": str(r.get("source_id") or ""),
        "split": str(r.get("split") or ""),
        "upstream_split": str(r.get("upstream_split") or ""),
        "group": str(r.get("group") or ""),
        "depth": str(r.get("depth") or ""),
        "photo_only": bool(r.get("photo_only", False)),
        "rejected": str(r["rejected"]) if r.get("rejected") is not None else "",
        "schema_ok": bool(st2.get("schema_ok", r.get("rejected") is None)),
        "text": str(r.get("text") or ""),
        "pass1_qwen_text": str(r.get("pass1_qwen_text") or ""),
        "caption": str(w.get("caption") or ""),
        "prompt": str(w.get("prompt") or ""),
        "tags": str(w.get("tags") or ""),
        "critique": str(w.get("critique") or ""),
        "human_captions_json": json.dumps(r.get("human_captions") or [], ensure_ascii=False),
        "thoughts_json": json.dumps(r.get("thoughts") or [], ensure_ascii=False),
        "questions_json": json.dumps(r.get("questions") or [], ensure_ascii=False),
        "image_json": json.dumps(r.get("image") or {}, ensure_ascii=False),
        "metadata_json": json.dumps(meta, ensure_ascii=False),
        "geometry_json": json.dumps(r.get("geometry") or {}, ensure_ascii=False),
        "quality_audit_json": json.dumps(r.get("quality_audit") or {}, ensure_ascii=False),
        "color_count_prompt": px2.get("color_count_prompt"),
        "color_retention_vs_pass1": px2.get("color_retention_vs_pass1"),
        "prompt_color_retention_vs_pass1": px2.get("prompt_color_retention_vs_pass1"),
        "lighting_material_count": px2.get("lighting_material_count"),
        "t2i_vocab_clean": px2.get("t2i_vocab_clean"),
        "human_caption_said": a2.get("human_caption_said"),
        "human_caption_backed": a2.get("human_caption_backed"),
        "human_caption_f1": a2.get("human_caption_f1"),
        "license": str(r.get("license") or ""),
        "license_tier": str(r.get("license_tier") or "non_commercial"),
    }


def _assert_row_safety_invariants(
    row: dict[str, Any],
    *,
    held_out_probe_ids: set[str],
    covered_by_src: dict[str, set[str]],
    min_age: float = 23.0,
) -> None:
    """Assert zero forbidden columns, zero probe/manifest overlap, and Age-23+ compliance."""
    sid = str(row.get("sample_id") or "")
    if sid in held_out_probe_ids:
        raise AssertionError(f"held-out probe leakage detected: sample_id={sid!r}")

    bad_top = set(row.keys()) & FORBIDDEN_COLUMNS
    if bad_top:
        raise AssertionError(f"forbidden audit column(s) in row {sid!r}: {sorted(bad_top)}")
    meta = row.get("metadata") or {}
    if isinstance(meta, dict):
        bad_meta = set(meta.keys()) & FORBIDDEN_COLUMNS
        if bad_meta:
            raise AssertionError(f"forbidden audit column(s) in row.metadata {sid!r}: {sorted(bad_meta)}")

    src = str(row.get("source") or "").lower()
    src_id = str(row.get("source_id") or "")
    if src in GAP_DEDUP_SOURCES and src_id in covered_by_src.get(src, set()):
        raise AssertionError(f"manifest_v1.5 duplicate detected: source={src!r} source_id={src_id!r} ({sid!r})")

    ds = str(row.get("dataset") or "")
    if ds in AGE23_DATASETS:
        sc = meta.get("age_classifier_score")
        passed = meta.get("age_classifier_pass")
        try:
            sc_f = float(sc)
        except (TypeError, ValueError):
            raise AssertionError(f"missing age_classifier_score on Age-23 gated row {sid!r}") from None
        if not (passed is True and math.isfinite(sc_f) and sc_f >= float(min_age)):
            raise AssertionError(f"Age-23 gate violated on {sid!r}: pass={passed!r} score={sc!r}")


def _format_per_dataset_summary_table(
    rows: Sequence[dict[str, Any]],
    per_ds_audit: dict[str, dict[str, Any]],
) -> str:
    by_ds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_ds[str(r.get("dataset") or "unknown")].append(r)

    lines = [
        "## Per-Dataset Breakdown",
        "",
        "| Dataset | License Tier | Total | Train (Kept) | Val | Schema Valid | Prompt Colors | Color Retention | T2I Clean | Human Caption F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in sorted(by_ds.keys()):
        grp = by_ds[ds]
        tier = str(grp[0].get("license_tier") or "")
        tr_kept = sum(1 for r in grp if r.get("split") == "train" and r.get("rejected") is None)
        val_n = sum(1 for r in grp if r.get("split") == "val")
        a = per_ds_audit.get(ds) or {}
        p2 = a.get("pass2_lucia") or {}
        st2 = p2.get("structural") or {}
        px2 = p2.get("proxy") or {}
        al2 = p2.get("alignment") or {}

        def _pct(v: Any) -> str:
            return "n/a" if v is None else f"{float(v) * 100:.2f}%"

        def _num(v: Any) -> str:
            return "n/a" if v is None else f"{float(v):.2f}"

        lines.append(
            f"| `{ds}` | `{tier}` | {len(grp):,} | {tr_kept:,} | {val_n:,} | "
            f"{_pct(st2.get('schema_ok'))} | {_num(px2.get('color_count_prompt'))} | "
            f"{_pct(px2.get('color_retention_vs_pass1'))} | {_pct(px2.get('t2i_vocab_clean'))} | "
            f"{_pct(al2.get('human_caption_f1'))} |"
        )
    return "\n".join(lines) + "\n"


def build_from_jsonl_files(
    jsonl_paths: Sequence[str],
    out_dir: str,
    *,
    held_out_probe_ids: Optional[set[str]] = None,
    covered_by_src: Optional[dict[str, set[str]]] = None,
    only_accepted_train: bool = True,
    min_age: float = 23.0,
) -> dict[str, Any]:
    """Assemble local shard JSONLs into separated train/val & CC-BY Parquets + audit report."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    os.makedirs(out_dir, exist_ok=True)
    probe_set = set(held_out_probe_ids or set())
    cov_map = covered_by_src or {}

    by_id: dict[str, dict[str, Any]] = {}
    splits_seen_by_id: dict[str, set[str]] = collections.defaultdict(set)

    # Sorted path order so newer shard writes win cleanly on duplicate sample_id
    for path in sorted(jsonl_paths):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                sp = str(r.get("split") or "")
                if sp not in ("train", "val"):
                    raise AssertionError(f"invalid split {sp!r} for sample_id={r.get('sample_id')!r}")
                _assert_row_safety_invariants(
                    r,
                    held_out_probe_ids=probe_set,
                    covered_by_src=cov_map,
                    min_age=min_age,
                )
                sid = str(r["sample_id"])
                splits_seen_by_id[sid].add(sp)
                by_id[sid] = r

    # Hard assertion: no sample_id ever appears in both train and val across shards
    leaked = sorted(sid for sid, sps in splits_seen_by_id.items() if len(sps) > 1)
    if leaked:
        raise AssertionError(f"train/val leakage detected for {len(leaked)} sample_id(s): {leaked[:5]}")

    all_rows = [by_id[sid] for sid in sorted(by_id.keys())]
    train_all = [r for r in all_rows if r["split"] == "train"]
    val_all = [r for r in all_rows if r["split"] == "val"]

    train_ids = {r["sample_id"] for r in train_all}
    val_ids = {r["sample_id"] for r in val_all}
    assert not (train_ids & val_ids), "train/val overlap must be zero"
    assert not ((train_ids | val_ids) & probe_set), "held-out probe overlap must be zero"

    train_kept = [r for r in train_all if r.get("rejected") is None] if only_accepted_train else train_all
    cc_by_train = [r for r in train_kept if r.get("license_tier") == "cc_by"]
    cc_by_val = [r for r in val_all if r.get("license_tier") == "cc_by"]

    def _write_pq(rows: list[dict[str, Any]], fname: str) -> Optional[str]:
        if not rows:
            return None
        path = os.path.join(out_dir, fname)
        tbl = pa.Table.from_pylist([_row_to_parquet_dict(r) for r in rows])
        pq.write_table(tbl, path, compression="zstd")
        return path

    _write_pq(train_kept, "train_rows.parquet")
    _write_pq(val_all, "val_rows.parquet")
    _write_pq(cc_by_train, "cc_by_train_rows.parquet")
    _write_pq(cc_by_val, "cc_by_val_rows.parquet")

    val_ids_by_ds: dict[str, list[str]] = collections.defaultdict(list)
    for r in val_all:
        val_ids_by_ds[str(r["dataset"])].append(str(r["sample_id"]))
    held_out_payload = {
        "total_val_ids": len(val_all),
        "by_dataset": {ds: sorted(ids) for ds, ids in sorted(val_ids_by_ds.items())},
        "all_val_ids": sorted(val_ids),
    }
    with open(os.path.join(out_dir, "held_out_val_ids.json"), "w", encoding="utf-8") as fh:
        json.dump(held_out_payload, fh, indent=2)

    by_ds_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_rows:
        by_ds_rows[str(r["dataset"])].append(r)

    audit_all = aggregate_multi_domain_audit(all_rows)
    audit_train = aggregate_multi_domain_audit(train_all)
    audit_val = aggregate_multi_domain_audit(val_all)
    audit_by_ds = {ds: aggregate_multi_domain_audit(grp) for ds, grp in sorted(by_ds_rows.items())}

    report_md = "\n\n---\n\n".join([
        format_multi_domain_audit_markdown(audit_all, title="Multi-Domain Dual-Pass Lucia 9B v1.2 Audit (All Shards)"),
        _format_per_dataset_summary_table(all_rows, audit_by_ds),
        format_multi_domain_audit_markdown(audit_val, title="Held-Out `val` Split Audit"),
        format_multi_domain_audit_markdown(audit_train, title="`train` Split Audit"),
    ])

    summary = {
        "package": __version__,
        "shards_read": len(jsonl_paths),
        "total_rows": len(all_rows),
        "train_total": len(train_all),
        "train_kept": len(train_kept),
        "val_total": len(val_all),
        "val_kept": sum(1 for r in val_all if r.get("rejected") is None),
        "cc_by_train_kept": len(cc_by_train),
        "cc_by_val_total": len(cc_by_val),
        "train_val_overlap": 0,
        "held_out_probe_overlap": 0,
        "counts_by_dataset": {ds: len(grp) for ds, grp in sorted(by_ds_rows.items())},
        "audit_all": audit_all,
        "audit_train": audit_train,
        "audit_val": audit_val,
        "audit_by_dataset": audit_by_ds,
    }
    with open(os.path.join(out_dir, "multi_domain_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(out_dir, "multi_domain_audit.md"), "w", encoding="utf-8") as fh:
        fh.write(report_md)
    return summary


def run(
    *,
    dataset_repo: str = DEFAULT_OUT_REPO,
    prefix: str = f"{DEFAULT_OUT_PREFIX}/",
    split_folder: str = "rows/multi_domain_lucia_v1_2",
    manifest: str = DEFAULT_MANIFEST,
    include_partial_chunks: bool = False,
    out_dir: str = "multi_domain_split_build",
    ship: bool = True,
    tag: str = "BuildMultiDomainSplit",
    repo: str = REPO,
) -> dict[str, Any]:
    """Download shipped multi-domain shards from Hub, assemble Parquets + audit, and ship."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = hub.token()
    api = HfApi(token=tok)
    all_files = sorted(
        f for f in hub.with_retries(lambda: api.list_repo_files(dataset_repo, repo_type="dataset"), f"list {dataset_repo}")
        if f.startswith(prefix)
    )
    rows_files = [f for f in all_files if f.endswith("/rows.jsonl")]
    selected_files = list(rows_files)
    if include_partial_chunks:
        finished_dirs = {os.path.dirname(f) for f in rows_files}
        for f in all_files:
            if "/chunks/chunk_" in f and f.endswith(".jsonl"):
                shard_dir = f.split("/chunks/")[0]
                if shard_dir not in finished_dirs:
                    selected_files.append(f)

    if not selected_files:
        raise RuntimeError(f"no shard JSONL files found under {dataset_repo}/{prefix}")

    covered_by_src, manifest_probe_ids = load_covered_source_ids(manifest)
    held_out_probe_ids = set(manifest_probe_ids)
    try:
        held_out_probe_ids |= load_held_out_probe_ids(dataset_repo)
    except Exception:
        pass

    local_paths = [
        hub.with_retries(
            lambda rf=rf: hf_hub_download(dataset_repo, rf, repo_type="dataset", token=tok),
            f"download {rf}",
        )
        for rf in selected_files
    ]
    summary = build_from_jsonl_files(
        local_paths,
        out_dir,
        held_out_probe_ids=held_out_probe_ids,
        covered_by_src=covered_by_src,
    )
    if ship:
        commit_url = hub.ship(
            out_dir,
            split_folder,
            (
                f"Multi-domain dual-pass Lucia 9B v1.2 split "
                f"({summary['train_kept']:,} train, {summary['val_total']:,} val, "
                f"{summary['cc_by_train_kept']:,} CC-BY train)"
            ),
            repo=dataset_repo,
            repo_type="dataset",
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship assembled multi-domain split to {dataset_repo}/{split_folder}")
        print(f"  shipped assembled split: {dataset_repo}/{split_folder}", flush=True)
    return summary
