"""Build a single looker's dataset split (rows/<split_name>/extracted_rows.parquet) from finished queue extraction parts,
audit it against a reference split (by default lucia_v1 at rows/v2/extracted_rows.parquet) on the exact same pictures, and
optionally ship the parquet, audit report, and updated dataset README config to the Hub in one atomic commit.

    python -m qwen_symbolic_thinking.tools.build_split \\
        --parts XL12_coco XL12_docci_ln ... XL12_probe \\
        --split-name lucia_v1_2 --probe XL12_probe --ship
    from qwen_symbolic_thinking.tools import build_split
    build_split.run(parts=[...], split_name="lucia_v1_2", probe_name="XL12_probe", ship=True)   (the queue's tool kind)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re

from .. import REPO
from ..hub import token, with_retries
from . import medium, mix, store


def register_split_in_readme(readme: str, split_name: str, rel_path: str) -> str:
    """Insert `- split: <split_name>\\n    path: <rel_path>` into the `rows` config of a Hugging Face dataset README YAML
    frontmatter if it is not already listed. Leaves all existing splits and prose untouched."""
    if not readme.startswith("---"):
        return readme
    parts = readme.split("---", 2)
    if len(parts) < 3:
        return readme
    front, body = parts[1], parts[2]
    if re.search(rf"^\s*-\s*split:\s*{re.escape(split_name)}\s*$", front, re.M):
        return readme
    lines = front.splitlines()
    in_rows = False
    insert_at = None
    indent = "  "
    for idx, line in enumerate(lines):
        if re.match(r"^\s*-\s*config_name:\s*rows\s*$", line):
            in_rows = True
            continue
        if in_rows:
            if re.match(r"^\s*-\s*config_name:\s*", line) or (line.strip() and not line.startswith(" ")):
                insert_at = idx
                break
            m = re.match(r"^(\s*)-\s*split:\s*", line)
            if m:
                indent = m.group(1)
            if line.strip():
                insert_at = idx + 1
    if not in_rows or insert_at is None:
        return readme
    new_lines = lines[:insert_at] + [f"{indent}- split: {split_name}", f"{indent}  path: {rel_path}"] + lines[insert_at:]
    return "---" + "\n".join(new_lines) + "\n---" + body


def _mean(vals: list) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def _f3(val: float | None) -> str:
    return "-" if val is None else f"{val:.3f}"


def audit_against_reference(records: list[dict], ref_by_id: dict[str, dict], manifest_kinds: dict[str, str],
                            timing: dict[str, tuple[int, float | None]] | None = None,
                            probe_name: str | None = None, probe_ids: set[str] | None = None,
                            split_name: str = "lucia_v1_2", ref_label: str = "lucia_v1") -> tuple[dict, str]:
    """Compare an extracted split's records against a reference split on the same pictures, by source and by depth."""
    by_src = collections.defaultdict(lambda: {
        "rows": 0, "kept": 0, "shape": 0, "said": [], "backed": [], "ref_said": [], "ref_backed": [],
        "museum": 0, "first": 0, "ref_museum": 0, "ref_first": 0,
    })
    by_depth = collections.defaultdict(lambda: {
        "rows": 0, "kept": 0, "shape": 0, "has_critique": 0, "chars": [], "said": [], "backed": [],
        "ref_said": [], "ref_backed": [],
    })
    reasons = collections.Counter()
    probe_stats = {"rows": 0, "kept": 0, "museum": 0, "first": 0, "ref_museum": 0, "ref_first": 0}
    probe_id_set = set(probe_ids or ())

    for rec in records:
        sid = rec["sample_id"]
        is_probe = (sid in probe_id_set) or bool(probe_name and rec.get("extraction") == probe_name)
        ref = ref_by_id.get(sid)
        kind = manifest_kinds.get(sid)
        if is_probe:
            probe_stats["rows"] += 1
            if rec.get("rejected") is None:
                probe_stats["kept"] += 1
                if kind:
                    probe_stats["museum"] += 1
                    probe_stats["first"] += int(medium.names(medium.first_term(rec.get("text") or ""), kind))
                    if ref and ref.get("rejected") is None:
                        probe_stats["ref_museum"] += 1
                        probe_stats["ref_first"] += int(medium.names(medium.first_term(ref.get("text") or ""), kind))
            continue

        src = rec.get("source") or "unknown"
        depth = rec.get("depth") or "medium"
        s = by_src[src]
        d = by_depth[depth]
        s["rows"] += 1
        d["rows"] += 1
        rej = rec.get("rejected")
        if rej is not None:
            reasons[rej] += 1
            if rej == "row shape":
                s["shape"] += 1
                d["shape"] += 1
            continue

        s["kept"] += 1
        d["kept"] += 1
        w = mix.wordings_of(rec)
        if str(w.get("critique") or "").strip():
            d["has_critique"] += 1
        if rec.get("chars") is not None:
            d["chars"].append(rec["chars"])
        if rec.get("hint_said") is not None and ref and ref.get("rejected") is None and ref.get("hint_said") is not None:
            s["said"].append(rec["hint_said"])
            s["backed"].append(rec["hint_backed"] or 0.0)
            s["ref_said"].append(ref["hint_said"])
            s["ref_backed"].append(ref["hint_backed"] or 0.0)
            d["said"].append(rec["hint_said"])
            d["backed"].append(rec["hint_backed"] or 0.0)
            d["ref_said"].append(ref["hint_said"])
            d["ref_backed"].append(ref["hint_backed"] or 0.0)
        if kind:
            s["museum"] += 1
            s["first"] += int(medium.names(medium.first_term(rec.get("text") or ""), kind))
            if ref and ref.get("rejected") is None:
                s["ref_museum"] += 1
                s["ref_first"] += int(medium.names(medium.first_term(ref.get("text") or ""), kind))

    lines = [
        f"# Split Audit: `{split_name}` vs `{ref_label}`",
        "",
        "## By Depth (Non-Probe Rows Only)",
        "",
        f"| depth | rows | kept (count / rate) | row shape | accepted w/ critique (count / rate) | mean thought chars | said / backed (`{split_name}`) | said / backed (`{ref_label}`, same pictures) | pairs |",
        "|---|---:|---|---:|---|---:|---|---|---:|",
    ]
    depth_summary = {}
    for dep in ("simple", "medium", "deep"):
        if dep not in by_depth:
            continue
        d = by_depth[dep]
        kept_rate = d["kept"] / max(d["rows"], 1)
        shape_rate = d["shape"] / max(d["rows"], 1)
        crit_rate = d["has_critique"] / max(d["kept"], 1)
        mean_chars = _mean(d["chars"])
        sb = f"{_f3(_mean(d['said']))} / {_f3(_mean(d['backed']))}" if d["said"] else "-"
        sb_ref = f"{_f3(_mean(d['ref_said']))} / {_f3(_mean(d['ref_backed']))}" if d["said"] else "-"
        lines.append(
            f"| {dep} | {d['rows']:,} | {d['kept']:,} ({kept_rate:.3f}) | {shape_rate:.4f} | "
            f"{d['has_critique']:,} ({crit_rate:.3f}) | "
            f"{'-' if mean_chars is None else f'{mean_chars:.0f}'} | {sb} | {sb_ref} | {len(d['said']):,} |"
        )
        depth_summary[dep] = {
            "rows": d["rows"], "kept": d["kept"], "kept_rate": round(kept_rate, 4),
            "row_shape_rate": round(shape_rate, 5),
            "accepted_with_critique": d["has_critique"],
            "critique_rate": round(crit_rate, 4),
            "said": _mean(d["said"]), "backed": _mean(d["backed"]),
            "ref_said": _mean(d["ref_said"]), "ref_backed": _mean(d["ref_backed"]), "pairs": len(d["said"]),
        }

    lines += [
        "",
        "## By Source (Non-Probe Rows Only)",
        "",
        f"| source | rows | kept | row shape | said / backed (`{split_name}`) | said / backed (`{ref_label}`, same pictures) | pairs | museum first term (`{split_name}` / `{ref_label}`) |",
        "|---|---:|---:|---:|---|---|---:|---|",
    ]
    tot = collections.Counter()
    source_summary = {}
    for src in sorted(by_src, key=lambda k: -by_src[k]["rows"]):
        s = by_src[src]
        for key in ("rows", "kept", "shape", "museum", "first", "ref_museum", "ref_first"):
            tot[key] += s[key]
        sb = f"{_f3(_mean(s['said']))} / {_f3(_mean(s['backed']))}" if s["said"] else "-"
        sb_ref = f"{_f3(_mean(s['ref_said']))} / {_f3(_mean(s['ref_backed']))}" if s["said"] else "-"
        museum = f"{s['first']}/{s['museum']} / {s['ref_first']}/{s['ref_museum']}" if s["museum"] else "-"
        lines.append(
            f"| {src} | {s['rows']:,} | {s['kept'] / max(s['rows'], 1):.3f} | {s['shape'] / max(s['rows'], 1):.4f} | "
            f"{sb} | {sb_ref} | {len(s['said']):,} | {museum} |"
        )
        source_summary[src] = {
            "rows": s["rows"], "kept": s["kept"], "row_shape": s["shape"],
            "said": _mean(s["said"]), "backed": _mean(s["backed"]),
            "ref_said": _mean(s["ref_said"]), "ref_backed": _mean(s["ref_backed"]), "pairs": len(s["said"]),
        }

    lines.append(
        f"| **all (non-probe)** | **{tot['rows']:,}** | **{tot['kept'] / max(tot['rows'], 1):.3f}** | "
        f"**{tot['shape'] / max(tot['rows'], 1):.4f}** | | | | "
        f"{tot['first']}/{tot['museum']} ({tot['first'] / max(tot['museum'], 1):.3f}) / "
        f"{tot['ref_first']}/{tot['ref_museum']} ({tot['ref_first'] / max(tot['ref_museum'], 1):.3f}) |"
    )
    deep_info = depth_summary.get("deep")
    if deep_info:
        lines += [
            "",
            f"- **Measured accepted long-look rows with critique (`deep`)**: "
            f"**{deep_info['accepted_with_critique']:,}** / {deep_info['rows']:,} planned "
            f"({deep_info['accepted_with_critique'] / max(deep_info['rows'], 1):.1%} of planned; "
            f"{deep_info['critique_rate']:.1%} of {deep_info['kept']:,} kept deep rows).",
        ]
    if probe_stats["rows"]:
        lines += [
            f"- **Held-out probe (`{probe_name or 'split=probe'}`) — excluded from `train_candidates.parquet`**: "
            f"{probe_stats['rows']:,} rows, {probe_stats['kept']:,} kept, "
            f"museum first term {probe_stats['first']}/{probe_stats['museum']} "
            f"(vs `{ref_label}` {probe_stats['ref_first']}/{probe_stats['ref_museum']}).",
        ]
    lines.append(f"- **Rejections**: `{dict(reasons.most_common())}`")

    timing_summary = {}
    if timing:
        non_probe = [(n, s) for name, (n, s) in timing.items() if name != probe_name and s]
        rows_n = sum(n for n, _ in non_probe)
        secs = sum(n * s for n, s in non_probe)
        if rows_n:
            timing_summary = {
                "rows": rows_n, "s_per_row": round(secs / rows_n, 3), "card_hours": round(secs / 3600.0, 2),
                "by_part": {name: s for name, (_, s) in timing.items()},
            }
            lines.append(
                f"- **Throughput**: `{timing_summary['s_per_row']:.3f} s/row` overall (`{timing_summary['card_hours']:.2f}` card-hours)."
            )

    metrics = {
        "split_name": split_name,
        "ref_label": ref_label,
        "total_rows": len(records),
        "non_probe_rows": tot["rows"],
        "non_probe_kept": tot["kept"],
        "non_probe_kept_rate": round(tot["kept"] / max(tot["rows"], 1), 4),
        "accepted_long_with_critique": deep_info["accepted_with_critique"] if deep_info else 0,
        "planned_long_rows": deep_info["rows"] if deep_info else 0,
        "rejections": dict(reasons),
        "by_depth": depth_summary,
        "by_source": source_summary,
        "probe": probe_stats,
        "timing": timing_summary,
    }
    return metrics, "\n".join(lines) + "\n"


def _fetch_json(repo_id: str, path_in_repo: str, repo_type: str, local_dir: str, force: bool = False) -> dict:
    from huggingface_hub import hf_hub_download
    local = with_retries(
        lambda: hf_hub_download(repo_id, path_in_repo, repo_type=repo_type, token=token(),
                                local_dir=local_dir, force_download=force),
        f"fetch {path_in_repo}",
    )
    with open(local, encoding="utf-8") as fh:
        return json.load(fh)


def run(parts: list[str], split_name: str = "lucia_v1_2", out_repo: str = store.DATA_REPO,
        ref_split_path: str = "rows/v2/extracted_rows.parquet", ref_label: str = "lucia_v1",
        manifest: str = f"hub:{store.DATA_REPO}/{store.MANIFEST}", probe_name: str | None = None,
        data: str = "/content/data", out_dir: str = "/content/split_out", offline: bool = False,
        ship: bool = True, update_readme: bool = True, tag: str = "", repo: str | None = None,
        marker_repo_type: str | None = None) -> dict:
    """Assemble `rows/<split_name>/extracted_rows.parquet` from finished extraction markers, run the comparison audit,
    and optionally publish parquet + audit + README YAML config entry to `out_repo`."""
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from ..extract import load_manifest

    marker_repo = repo or REPO
    resolved_marker_type = marker_repo_type or ("dataset" if marker_repo in (out_repo, store.DATA_REPO) else "model")
    os.makedirs(data, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    records: list[dict] = []
    timing: dict[str, tuple[int, float | None]] = {}
    for name in parts:
        if offline:
            m = store.marker(name, data, offline=True)
        else:
            m = _fetch_json(marker_repo, f"runs/done/{name}.json", resolved_marker_type, data, force=True)
        if m.get("status") != "done":
            raise RuntimeError(f"part {name} is not done (status={m.get('status')!r})")
        ex = m.get("extract") or {}
        path_in_repo = ex.get("path_in_repo")
        if not path_in_repo:
            raise RuntimeError(f"part {name} marker has no extract.path_in_repo")
        src_repo = ex.get("out_repo") or out_repo
        src_type = ex.get("repo_type") or "dataset"
        local_rows = os.path.join(data, *path_in_repo.split("/"), "rows.jsonl")
        if not os.path.exists(local_rows):
            if offline:
                raise FileNotFoundError(local_rows)
            local_rows = with_retries(
                lambda r=src_repo, p=f"{path_in_repo}/rows.jsonl", t=src_type: hf_hub_download(
                    r, p, repo_type=t, token=token(), local_dir=data
                ),
                f"fetch {path_in_repo}/rows.jsonl",
            )
        with open(local_rows, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        timing[name] = (len(rows), ex.get("s_per_row"))
        records.extend(mix.rows_record(r, name) for r in rows)

    ids = collections.Counter(r["sample_id"] for r in records)
    dupes = [sid for sid, cnt in ids.items() if cnt > 1]
    if dupes:
        raise RuntimeError(f"{len(dupes)} duplicate sample_ids across parts, e.g. {dupes[:5]}")

    table = mix.rows_table(records)
    parquet_local = os.path.join(out_dir, "extracted_rows.parquet")
    pq.write_table(table, parquet_local, compression="zstd")
    print(f"built {split_name}: {table.num_rows:,} rows ({len(parts)} parts), {len(table.column_names)} columns -> {parquet_local}", flush=True)

    ref_by_id: dict[str, dict] = {}
    if ref_split_path:
        ref_local = os.path.join(data, *ref_split_path.split("/"))
        if not os.path.exists(ref_local) and not offline:
            ref_local = with_retries(
                lambda: hf_hub_download(out_repo, ref_split_path, repo_type="dataset", token=token(), local_dir=data),
                f"fetch {ref_split_path}",
            )
        if os.path.exists(ref_local):
            cols = ["sample_id", "rejected", "hint_said", "hint_backed", "text", "extraction"]
            ref_by_id = {r["sample_id"]: r for r in pq.read_table(ref_local, columns=cols).to_pylist()}

    manifest_kinds: dict[str, str] = {}
    manifest_probe_ids: set[str] = set()
    if manifest:
        for mrow in load_manifest(manifest):
            if mrow.get("split") == "probe":
                manifest_probe_ids.add(mrow["sample_id"])
            cls = (mrow.get("labels") or {}).get("genre") or ((mrow.get("spec") or {}).get("form") or {}).get("classification") or ""
            kind = medium.kind_of_class(cls)
            if kind:
                manifest_kinds[mrow["sample_id"]] = kind

    probe_records = [
        r for r in records
        if (r["sample_id"] in manifest_probe_ids) or bool(probe_name and r.get("extraction") == probe_name)
    ]
    probe_id_set = {r["sample_id"] for r in probe_records} | manifest_probe_ids
    train_candidate_records = [
        r for r in records
        if (r["sample_id"] not in probe_id_set) and (r.get("rejected") is None)
    ]
    train_ids = {r["sample_id"] for r in train_candidate_records}
    if train_ids & probe_id_set:
        raise RuntimeError(f"held-out probe leak detected into train_candidates ({len(train_ids & probe_id_set)} ids)")

    train_parquet_local = os.path.join(out_dir, "train_candidates.parquet")
    pq.write_table(mix.rows_table(train_candidate_records), train_parquet_local, compression="zstd")
    probe_parquet_local = os.path.join(out_dir, "held_out_probe.parquet")
    pq.write_table(mix.rows_table(probe_records), probe_parquet_local, compression="zstd")
    probe_ids_local = os.path.join(out_dir, "held_out_probe_ids.json")
    with open(probe_ids_local, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(sorted(probe_id_set), fh, indent=2)
    print(
        f"separated views: train_candidates={len(train_candidate_records):,} (0 probe ids) | "
        f"held_out_probe={len(probe_records):,} ({len(probe_id_set):,} ids)",
        flush=True,
    )

    metrics, md = audit_against_reference(
        records, ref_by_id, manifest_kinds, timing=timing, probe_name=probe_name,
        probe_ids=probe_id_set, split_name=split_name, ref_label=ref_label,
    )
    print("\n" + md, flush=True)

    md_local = os.path.join(out_dir, f"audit_vs_{ref_label}.md")
    json_local = os.path.join(out_dir, f"audit_vs_{ref_label}.json")
    with open(md_local, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    with open(json_local, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(metrics, fh, indent=2)

    rel_parquet = f"rows/{split_name}/extracted_rows.parquet"
    rel_train_parquet = f"rows/{split_name}/train_candidates.parquet"
    rel_probe_parquet = f"rows/{split_name}/held_out_probe.parquet"
    rel_probe_ids = f"rows/{split_name}/held_out_probe_ids.json"
    rel_md = f"rows/{split_name}/audit_vs_{ref_label}.md"
    rel_json = f"rows/{split_name}/audit_vs_{ref_label}.json"

    summary = {
        "split_name": split_name,
        "parts": list(parts),
        "rows": table.num_rows,
        "train_candidate_rows": len(train_candidate_records),
        "held_out_probe_rows": len(probe_records),
        "accepted_long_with_critique": metrics["accepted_long_with_critique"],
        "planned_long_rows": metrics["planned_long_rows"],
        "columns": len(table.column_names),
        "non_probe_kept_rate": metrics["non_probe_kept_rate"],
        "by_depth": metrics["by_depth"],
        "timing": metrics["timing"],
        "files": [rel_parquet, rel_train_parquet, rel_probe_parquet, rel_probe_ids, rel_md, rel_json],
    }

    if ship:
        api = HfApi(token=token())
        ops = [
            CommitOperationAdd(rel_parquet, parquet_local),
            CommitOperationAdd(rel_train_parquet, train_parquet_local),
            CommitOperationAdd(rel_probe_parquet, probe_parquet_local),
            CommitOperationAdd(rel_probe_ids, probe_ids_local),
            CommitOperationAdd(rel_md, md_local),
            CommitOperationAdd(rel_json, json_local),
        ]
        if update_readme:
            readme_local = with_retries(
                lambda: hf_hub_download(out_repo, "README.md", repo_type="dataset", token=token(),
                                        local_dir=out_dir, force_download=True),
                "fetch README.md",
            )
            readme_old = open(readme_local, encoding="utf-8").read()
            readme_new = register_split_in_readme(readme_old, split_name, rel_parquet)
            if readme_new != readme_old:
                readme_out = os.path.join(out_dir, "README_updated.md")
                with open(readme_out, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(readme_new)
                ops.append(CommitOperationAdd("README.md", readme_out))
                summary["files"].append("README.md")
        info = with_retries(
            lambda: api.create_commit(
                out_repo,
                repo_type="dataset",
                operations=ops,
                commit_message=(
                    f"rows/{split_name}: add {table.num_rows:,} catalog rows "
                    f"({len(train_candidate_records):,} train_candidates, {len(probe_records):,} held_out_probe, "
                    f"{metrics['accepted_long_with_critique']:,} accepted long critiques) and audit vs {ref_label}"
                ),
            ),
            f"publish split {split_name}",
        )
        summary["commit"] = getattr(info, "oid", None)
        print(f"shipped {split_name} -> {out_repo} ({summary['commit']})", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build and audit a single-looker dataset split from finished queue parts.")
    ap.add_argument("--parts", nargs="+", required=True, help="finished extraction run names in order")
    ap.add_argument("--split-name", default="lucia_v1_2", help="split name under rows/<split_name>/")
    ap.add_argument("--probe", default=None, help="optional held-out probe part name (excluded from non-probe totals)")
    ap.add_argument("--out-repo", default=store.DATA_REPO)
    ap.add_argument("--marker-repo", default=REPO)
    ap.add_argument("--ref-split", default="rows/v2/extracted_rows.parquet")
    ap.add_argument("--ref-label", default="lucia_v1")
    ap.add_argument("--out", default="split_out")
    ap.add_argument("--ship", action="store_true", help="publish parquet, audit, and README split entry to out-repo")
    ap.add_argument("--no-readme", action="store_true", help="do not update README.md YAML configs when shipping")
    store.add_common(ap, manifest=True)
    a = ap.parse_args(argv)
    manifest = a.manifest or f"hub:{store.DATA_REPO}/{store.MANIFEST}"
    run(
        parts=a.parts,
        split_name=a.split_name,
        out_repo=a.out_repo,
        ref_split_path=a.ref_split,
        ref_label=a.ref_label,
        manifest=manifest,
        probe_name=a.probe,
        data=store.root(a.data),
        out_dir=a.out,
        offline=a.offline,
        ship=a.ship,
        update_readme=not a.no_readme,
        repo=a.marker_repo,
    )


if __name__ == "__main__":
    main()
