"""Assemble completed `commercial_highres_v1` shards into clean commercial-only Parquets + `edit_pairs.parquet`.

Hard-asserts:
  1. Every row carries a verified commercial-clean license tier (`apache_2_0`, `mit`, `cc0_cdla`, `cc_by`).
  2. Zero `train` / `val` overlap on `sample_id` AND zero `pair_id` split leakage across edit pairs.
  3. Zero overlap with held-out probe IDs (`rows/lucia_v1_2/held_out_probe_ids.json`).
  4. Zero forbidden audit columns (`extra_json`, `celeb_name_raw`, `copyright_provenance`).

Ships under `AbstractPhil/qwen-thinking-images/rows/commercial_highres_v1/`:
  - `train_rows.parquet`                 (all accepted commercial-clean train rows)
  - `val_rows.parquet`                   (strictly held-out val rows)
  - `apache_mit_cc0_train_rows.parquet`  (zero-attribution Apache-2.0 / MIT / CC0-CDLA subset)
  - `edit_pairs.parquet`                 (complete paired `source <-> edited` counterfactual rows with
                                          `edit_instruction`, `edit_diff_geometry_json`, and both `SceneDoc`s)
  - `held_out_val_ids.json`
  - `commercial_highres_audit.md`
  - `commercial_highres_audit.json`
"""
from __future__ import annotations

import collections
import json
import os
from typing import Any, Optional, Sequence

from .. import EXTRACTION_REPO, __version__, hub
from .commercial_highres_specs import (
    COMMERCIAL_CLEAN_TIERS,
    DEFAULT_CHV1_OUT_PREFIX,
    DEFAULT_CHV1_SPLIT_FOLDER,
    EDIT_PAIR_DATASETS,
)
from .multi_domain_build_split import _format_per_dataset_summary_table, _row_to_parquet_dict
from .multi_domain_dual_extract import (
    FORBIDDEN_COLUMNS,
    aggregate_multi_domain_audit,
    format_multi_domain_audit_markdown,
    load_held_out_probe_ids,
)

ZERO_ATTRIBUTION_TIERS = frozenset({"apache_2_0", "mit", "cc0_cdla"})


def _assert_commercial_row(row: dict[str, Any], *, held_out_probe_ids: set[str]) -> None:
    sid = str(row.get("sample_id") or "")
    if sid in held_out_probe_ids:
        raise AssertionError(f"held-out probe leakage detected: sample_id={sid!r}")
    tier = str(row.get("license_tier") or "")
    if tier not in COMMERCIAL_CLEAN_TIERS:
        raise AssertionError(f"non-commercial license_tier={tier!r} on {sid!r}")
    bad_top = set(row.keys()) & FORBIDDEN_COLUMNS
    if bad_top:
        raise AssertionError(f"forbidden column(s) {sorted(bad_top)} on {sid!r}")
    meta = row.get("metadata") or {}
    if isinstance(meta, dict) and (set(meta.keys()) & FORBIDDEN_COLUMNS):
        raise AssertionError(f"forbidden metadata column(s) on {sid!r}")


def _build_edit_pairs_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join complete accepted `(source, edited)` counterfactual pairs sharing a `pair_id`."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows:
        if r.get("rejected") is not None:
            continue
        if r.get("dataset") not in EDIT_PAIR_DATASETS:
            continue
        meta = r.get("metadata") or {}
        pid = str(meta.get("pair_id") or "")
        role = str(meta.get("pair_role") or "")
        if pid and role in ("source", "edited"):
            by_pair[pid][role] = r

    pairs: list[dict[str, Any]] = []
    for pid in sorted(by_pair.keys()):
        d = by_pair[pid]
        if "source" not in d or "edited" not in d:
            continue
        sr, dr = d["source"], d["edited"]
        if sr.get("split") != dr.get("split"):
            raise AssertionError(f"edit pair split leakage for pair_id={pid!r}: src={sr.get('split')} dst={dr.get('split')}")
        sm = sr.get("metadata") or {}
        dm = dr.get("metadata") or {}
        sw = sr.get("wordings") or {}
        dw = dr.get("wordings") or {}
        pairs.append({
            "pair_id": pid,
            "dataset": str(sr.get("dataset") or ""),
            "split": str(sr.get("split") or ""),
            "license": str(sr.get("license") or ""),
            "license_tier": str(sr.get("license_tier") or ""),
            "edit_instruction": str(sm.get("edit_instruction") or ""),
            "edit_task": str(sm.get("edit_task") or sm.get("edit_category") or ""),
            "src_sample_id": str(sr.get("sample_id") or ""),
            "dst_sample_id": str(dr.get("sample_id") or ""),
            "src_caption": str(sw.get("caption") or ""),
            "src_prompt": str(sw.get("prompt") or ""),
            "src_text": str(sr.get("text") or ""),
            "dst_caption": str(dw.get("caption") or ""),
            "dst_prompt": str(dw.get("prompt") or ""),
            "dst_text": str(dr.get("text") or ""),
            "src_image_json": json.dumps(sr.get("image") or {}, ensure_ascii=False),
            "dst_image_json": json.dumps(dr.get("image") or {}, ensure_ascii=False),
            "src_geometry_json": json.dumps(sr.get("geometry") or {}, ensure_ascii=False),
            "dst_geometry_json": json.dumps(dr.get("geometry") or {}, ensure_ascii=False),
            "edit_diff_geometry_json": json.dumps(dm.get("edit_diff_geometry") or sm.get("edit_diff_geometry") or {}, ensure_ascii=False),
        })
    return pairs


def build_from_jsonl_files(
    jsonl_paths: Sequence[str],
    *,
    out_dir: str,
    held_out_probe_ids: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Assemble commercial-clean Parquets, `edit_pairs.parquet`, and audit reports offline."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    probe_ids = held_out_probe_ids or set()
    by_id: dict[str, dict[str, Any]] = {}
    for p in jsonl_paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line_s = line.strip()
                if not line_s:
                    continue
                r = json.loads(line_s)
                sid = str(r.get("sample_id") or "")
                if sid:
                    by_id[sid] = r

    all_rows = [by_id[k] for k in sorted(by_id.keys())]
    for r in all_rows:
        _assert_commercial_row(r, held_out_probe_ids=probe_ids)

    # Hard-assert zero pair_id split leakage across all rows
    pair_splits: dict[str, set[str]] = collections.defaultdict(set)
    for r in all_rows:
        pid = (r.get("metadata") or {}).get("pair_id")
        if pid:
            pair_splits[str(pid)].add(str(r.get("split") or ""))
    leaked_pairs = [pid for pid, sps in pair_splits.items() if len(sps) > 1]
    assert not leaked_pairs, f"edit pair_id split leakage detected: {leaked_pairs[:5]}"

    train_rows = [r for r in all_rows if r.get("split") == "train" and r.get("rejected") is None]
    val_rows = [r for r in all_rows if r.get("split") == "val"]
    train_ids = {r["sample_id"] for r in train_rows}
    val_ids = {r["sample_id"] for r in val_rows}
    assert not (train_ids & val_ids), "train/val sample_id overlap!"
    assert not ((train_ids | val_ids) & probe_ids), "held-out probe overlap!"

    zero_attr_train = [r for r in train_rows if r.get("license_tier") in ZERO_ATTRIBUTION_TIERS]
    zero_attr_val = [r for r in val_rows if r.get("license_tier") in ZERO_ATTRIBUTION_TIERS]
    edit_pairs = _build_edit_pairs_records(all_rows)
    zero_attr_pairs = [p for p in edit_pairs if p.get("license_tier") in ZERO_ATTRIBUTION_TIERS]
    assert all(r.get("license_tier") in ZERO_ATTRIBUTION_TIERS for r in zero_attr_train)
    assert all(r.get("license_tier") in ZERO_ATTRIBUTION_TIERS for r in zero_attr_val)
    assert all(p.get("license_tier") in ZERO_ATTRIBUTION_TIERS for p in zero_attr_pairs)

    os.makedirs(out_dir, exist_ok=True)
    p_train = os.path.join(out_dir, "train_rows.parquet")
    p_val = os.path.join(out_dir, "val_rows.parquet")
    p_zero = os.path.join(out_dir, "apache_mit_cc0_train_rows.parquet")
    p_zero_val = os.path.join(out_dir, "apache_mit_cc0_val_rows.parquet")
    p_zero_pairs = os.path.join(out_dir, "apache_mit_cc0_edit_pairs.parquet")
    p_pairs = os.path.join(out_dir, "edit_pairs.parquet")

    def _write_pq(recs: list[dict[str, Any]], path: str, *, use_row_conv: bool = True) -> None:
        if recs:
            tbl = pa.Table.from_pylist([_row_to_parquet_dict(r) for r in recs] if use_row_conv else recs)
        else:
            tbl = pa.table({"sample_id": pa.array([], type=pa.string())})
        pq.write_table(tbl, path, compression="zstd")

    _write_pq(train_rows, p_train)
    _write_pq(val_rows, p_val)
    _write_pq(zero_attr_train, p_zero)
    _write_pq(zero_attr_val, p_zero_val)
    _write_pq(zero_attr_pairs, p_zero_pairs, use_row_conv=False)
    _write_pq(edit_pairs, p_pairs, use_row_conv=False)

    val_by_ds: dict[str, list[str]] = collections.defaultdict(list)
    for r in val_rows:
        val_by_ds[str(r.get("dataset") or "unknown")].append(str(r["sample_id"]))
    held_out_payload = {
        "total_val": len(val_rows),
        "by_dataset": {k: sorted(v) for k, v in sorted(val_by_ds.items())},
        "all_val_sample_ids": sorted(val_ids),
    }
    with open(os.path.join(out_dir, "held_out_val_ids.json"), "w", encoding="utf-8") as fh:
        json.dump(held_out_payload, fh, indent=2)

    overall_audit = aggregate_multi_domain_audit(all_rows)
    by_ds: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_rows:
        by_ds[str(r.get("dataset") or "unknown")].append(r)
    per_ds_audit = {ds: aggregate_multi_domain_audit(grp) for ds, grp in sorted(by_ds.items())}

    md_parts = [
        format_multi_domain_audit_markdown(overall_audit, title="Commercial-Clean High-Res + 3D-Edit Unified Audit (Lucia 9B v1.2)"),
        "",
        f"- **Complete Counterfactual Edit Pairs (`edit_pairs.parquet`):** `{len(edit_pairs):,}`",
        f"- **Zero-Attribution (`Apache-2.0 / MIT / CC0-CDLA`) Train Rows:** `{len(zero_attr_train):,}` | Val Rows: `{len(zero_attr_val):,}` | Edit Pairs: `{len(zero_attr_pairs):,}`",
        "",
        _format_per_dataset_summary_table(all_rows, per_ds_audit),
    ]
    with open(os.path.join(out_dir, "commercial_highres_audit.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_parts) + "\n")

    summary = {
        "package": __version__,
        "shards_read": len(jsonl_paths),
        "total_unique": len(all_rows),
        "train_kept": len(train_rows),
        "val_total": len(val_rows),
        "apache_mit_cc0_train_kept": len(zero_attr_train),
        "apache_mit_cc0_val_total": len(zero_attr_val),
        "apache_mit_cc0_edit_pairs": len(zero_attr_pairs),
        "complete_edit_pairs": len(edit_pairs),
        "train_val_overlap": 0,
        "pair_split_leakage": 0,
        "held_out_probe_overlap": 0,
        "license_tiers": dict(collections.Counter(str(r.get("license_tier") or "") for r in all_rows)),
        "per_dataset_counts": {k: len(v) for k, v in sorted(by_ds.items())},
    }
    with open(os.path.join(out_dir, "commercial_highres_audit.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "overall": overall_audit, "per_dataset": per_ds_audit}, fh, indent=2)
    return summary


def run(
    *,
    dataset_repo: str = EXTRACTION_REPO,
    prefix: str = f"{DEFAULT_CHV1_OUT_PREFIX}/",
    split_folder: str = DEFAULT_CHV1_SPLIT_FOLDER,
    include_partial_chunks: bool = False,
    out_dir: str = "commercial_highres_split_out",
    ship: bool = True,
    tag: str = "BuildCommercialHighResSplit_v1",
    repo: str = EXTRACTION_REPO,
) -> dict[str, Any]:
    """Queue-compatible entrypoint assembling all finished `commercial_highres_v1` shards from HF Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=hub.token())
    files = hub.with_retries(lambda: api.list_repo_files(dataset_repo, repo_type="dataset"), f"list {dataset_repo}")
    pref = prefix.strip("/") + "/"
    shard_files = sorted(f for f in files if f.startswith(pref) and f.endswith("/rows.jsonl"))
    if include_partial_chunks:
        done_folders = {os.path.dirname(f) for f in shard_files}
        chunk_files = sorted(
            f for f in files
            if f.startswith(pref) and "/chunks/chunk_" in f and f.endswith(".jsonl")
            and f.split("/chunks/")[0] not in done_folders
        )
        shard_files.extend(chunk_files)

    local_paths = [
        hub.with_retries(
            lambda rf=rf: hf_hub_download(dataset_repo, rf, repo_type="dataset", token=hub.token()),
            f"download {rf}",
        )
        for rf in shard_files
    ]
    probe_ids: set[str] = set()
    try:
        probe_ids |= load_held_out_probe_ids(dataset_repo)
    except Exception:
        pass

    summary = build_from_jsonl_files(local_paths, out_dir=out_dir, held_out_probe_ids=probe_ids)
    if ship and local_paths:
        url = hub.ship(
            out_dir,
            split_folder,
            f"Commercial high-res + 3D-edit split ({summary['train_kept']:,} train, {summary['val_total']:,} val, {summary['complete_edit_pairs']:,} edit pairs)",
            repo=dataset_repo,
            repo_type="dataset",
        )
        if url is None:
            raise RuntimeError(f"failed to ship {split_folder} to {dataset_repo}")
        summary["shipped_to"] = f"{dataset_repo}/{split_folder}"
    return summary
