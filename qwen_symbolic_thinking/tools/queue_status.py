"""Queue inspection, stale-lease reclaim, and safe spec-feeding CLI for Hub-queued lanes.

Examples:
    python -m qwen_symbolic_thinking.tools.queue_status inspect \
        --lane relational_edit_v1 --repo AbstractPhil/qwen-image-edit-extractions-prep --repo-type dataset

    python -m qwen_symbolic_thinking.tools.queue_status reclaim-stale \
        --lane relational_edit_v1 --repo AbstractPhil/qwen-image-edit-extractions-prep --repo-type dataset \
        --stale-minutes 90 [--apply]

    python -m qwen_symbolic_thinking.tools.queue_status feed \
        --lane relational_edit_v1 --repo AbstractPhil/qwen-image-edit-extractions-prep --repo-type dataset \
        --specs-json /path/to/new_specs.json [--apply]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .. import REPO, queue
from .relational_edit_synth import PREP_DATASET_REPO


def format_inspection_report(info: Dict[str, Any]) -> str:
    """Render a compact, readable CLI table of queue health, stale leases, and low-water alerts."""
    c = info["counts"]
    lines = [
        f"Queue `{info['lane']}` ({info['repo']}, repo_type={info['repo_type']}): total={info['total_specs']} | "
        f"done={c['done']} running={c['running']} stale={c['stale']} pending={c['pending']} "
        f"blocked={c['blocked']} failed={c['failed']} held={c['held_failed_dep']}",
    ]
    if info.get("stale_specs"):
        lines.append(f"  [STALE LEASES] {len(info['stale_specs'])} stuck in `started`: {info['stale_specs']}")
    if info.get("low_water_alert"):
        lines.append(f"  [LOW-WATER] Only {info['runnable_now']} runnable spec(s) left — feed next wave soon!")
    for r in info["rows"]:
        extra_parts: List[str] = []
        if r.get("age_min") is not None and r["state"] in ("running", "stale"):
            extra_parts.append(f"age={r['age_min']:.1f}m")
        if r.get("host") and r["state"] in ("running", "stale"):
            extra_parts.append(f"host={r['host']}")
        ts = r.get("tool_summary") or {}
        if "edits_total" in ts:
            extra_parts.append(
                f"pass={ts.get('edits_passed')}/{ts.get('edits_total')} "
                f"({float(ts.get('pass_rate') or 0.0):.1%}) in {ts.get('elapsed_s')}s"
            )
        if r.get("missing_deps"):
            extra_parts.append(f"waits={r['missing_deps']}")
        if r.get("missing_files"):
            extra_parts.append(f"files={r['missing_files']}")
        if r.get("error"):
            extra_parts.append(f"err={str(r['error'])[:80]}")
        extra = " | ".join(extra_parts)
        lines.append(f"  {r['name']:38s} | {r['state']:15s} | {extra}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--lane", default="relational_edit_v1", help="Queue lane name (runs/queue_<lane>.json)")
        p.add_argument("--repo", default=PREP_DATASET_REPO, help="HF Hub repo id")
        p.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
        p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_ins = sub.add_parser("inspect", help="Inspect queue specs, active/stale leases, blockers, and low-water status")
    _add_common(p_ins)
    p_ins.add_argument("--stale-minutes", type=float, default=90.0)
    p_ins.add_argument("--low-water", type=int, default=2)

    p_rec = sub.add_parser("reclaim-stale", help="Detect and optionally reclaim stale `started` markers")
    _add_common(p_rec)
    p_rec.add_argument("--stale-minutes", type=float, default=90.0)
    p_rec.add_argument("--mark-status", default="failed", choices=["failed"])
    p_rec.add_argument("--apply", action="store_true", help="Actually update stale markers on HF Hub (default: dry-run)")

    p_feed = sub.add_parser("feed", help="Validate, deduplicate, and append queue specs from a JSON file")
    _add_common(p_feed)
    p_feed.add_argument("--specs-json", required=True, help="Path to JSON list (or {'specs': [...]}) of queue specs")
    p_feed.add_argument("--apply", action="store_true", help="Actually upload updated queue JSON to HF Hub (default: dry-run)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "inspect":
        info = queue.inspect_queue(
            args.lane,
            repo=args.repo,
            repo_type=args.repo_type,
            stale_started_minutes=args.stale_minutes,
            low_water=args.low_water,
        )
        if args.as_json:
            print(json.dumps(info, indent=2))
        else:
            print(format_inspection_report(info))
        return 0

    if args.cmd == "reclaim-stale":
        res = queue.reclaim_stale_markers(
            args.lane,
            repo=args.repo,
            repo_type=args.repo_type,
            stale_started_minutes=args.stale_minutes,
            dry_run=(not args.apply),
            mark_status=args.mark_status,
        )
        if args.as_json:
            print(json.dumps({"dry_run": not args.apply, "reclaimed": res}, indent=2))
        else:
            mode = "APPLIED" if args.apply else "DRY-RUN"
            print(f"[{mode}] Stale markers in {args.lane}: {len(res)}")
            for r in res:
                print(f"  - {r['name']} (age={r['age_min']}m, host={r['old_host']}) -> {r['action']}")
        return 0

    if args.cmd == "feed":
        raw = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
        specs = raw["specs"] if isinstance(raw, dict) and isinstance(raw.get("specs"), list) else raw
        if not isinstance(specs, list):
            raise ValueError(f"Expected JSON list or {{'specs': [...]}} in {args.specs_json}")
        res = queue.append_specs_to_queue(
            args.lane,
            specs,
            repo=args.repo,
            repo_type=args.repo_type,
            dry_run=(not args.apply),
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            mode = "APPLIED" if args.apply else "DRY-RUN"
            print(
                f"[{mode}] Feed {args.lane}: +{len(res['added'])} new, "
                f"{len(res['skipped_existing'])} skipped (total={res['total_after']})"
            )
            if res["added"]:
                print("  added:", res["added"])
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
