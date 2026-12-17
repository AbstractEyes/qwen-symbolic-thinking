"""Safely migrate extraction queue files & runs/done markers from the text-model LoRA repo
(`AbstractPhil/qwen-symbolic-thinking-image-training`, repo_type="model") into the dataset repo
(`AbstractPhil/qwen-thinking-images`, repo_type="dataset").

Usage (dry-run by default — safe while a Colab A100 is still active):
    python -m qwen_symbolic_thinking.tools.migrate_extraction_queue --all-extraction-lanes

Once the active Colab A100 runtime has been disconnected:
    python -m qwen_symbolic_thinking.tools.migrate_extraction_queue --all-extraction-lanes --apply --delete-source
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from typing import Iterable, List, Sequence, Tuple

from .. import EXTRACTION_REPO, REPO
from ..hub import token, with_retries

EXTRACTION_LANES: Tuple[str, ...] = (
    "multi_domain_dual_v12",
    "coco_gap_dual_v12",
    "lucia_v12_9b_reextract",
)


def collect_lane_paths(
    lanes: Sequence[str],
    *,
    src_repo: str = REPO,
    src_repo_type: str = "model",
    src_files: set[str] | None = None,
    read_json=None,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return `(paths_to_move, started_runs)` for the requested extraction lanes.

    `paths_to_move` contains every `runs/queue_<lane>.json` present in `src_repo` plus every
    `runs/done/<spec_name>.json` belonging to any spec in those queues (and any stray markers
    whose prefix matches `MD12_`, `CG12_`, or `XL12_` when that lane is selected).
    `started_runs` lists `(name, lane)` pairs whose marker currently has `status == "started"`.
    """
    from huggingface_hub import HfApi, hf_hub_download

    tok = token()
    if src_files is None:
        src_files = set(with_retries(lambda: HfApi(token=tok).list_repo_files(src_repo, repo_type=src_repo_type), "list source files"))

    def _default_read(path_in_repo: str):
        local = with_retries(
            lambda: hf_hub_download(src_repo, path_in_repo, repo_type=src_repo_type, token=tok, force_download=True),
            f"read {path_in_repo}",
        )
        with open(local, encoding="utf-8") as fh:
            return json.load(fh)

    reader = read_json or _default_read
    lane_prefix = {
        "multi_domain_dual_v12": "MD12_",
        "coco_gap_dual_v12": "CG12_",
        "lucia_v12_9b_reextract": "XL12_",
    }

    selected: List[str] = []
    seen: set[str] = set()
    started: List[Tuple[str, str]] = []

    def _add(p: str) -> None:
        if p in src_files and p not in seen:
            seen.add(p)
            selected.append(p)

    for lane in lanes:
        qpath = f"runs/queue_{lane}.json"
        if qpath in src_files:
            _add(qpath)
            specs = reader(qpath) or []
            for spec in specs:
                name = spec.get("name")
                if not name:
                    continue
                mpath = f"runs/done/{name}.json"
                if mpath in src_files:
                    _add(mpath)
                    m = reader(mpath) or {}
                    if isinstance(m, dict) and m.get("status") == "started":
                        started.append((name, lane))
        pref = lane_prefix.get(lane)
        if pref:
            for f in sorted(src_files):
                if f.startswith(f"runs/done/{pref}") and f.endswith(".json") and f not in seen:
                    _add(f)
                    m = reader(f) or {}
                    if isinstance(m, dict) and m.get("status") == "started":
                        started.append((f[len("runs/done/"):-5], lane))

    return selected, started


def migrate(
    lanes: Sequence[str],
    *,
    src_repo: str = REPO,
    dst_repo: str = EXTRACTION_REPO,
    apply: bool = False,
    delete_source: bool = False,
    force: bool = False,
) -> dict:
    """Copy extraction queue & marker JSONs from model repo -> dataset repo, verify SHA-256, then optionally prune source."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    tok = token()
    api = HfApi(token=tok)
    paths, started = collect_lane_paths(lanes, src_repo=src_repo, src_repo_type="model")
    summary = {
        "src_repo": src_repo,
        "dst_repo": dst_repo,
        "lanes": list(lanes),
        "files_found": len(paths),
        "paths": paths,
        "in_flight_started": started,
        "applied": False,
        "deleted_from_source": False,
    }
    if not apply:
        return summary
    if started and not force:
        raise RuntimeError(
            f"Refusing to migrate while runs are still marked 'started': {started}. "
            "Wait until the Colab A100 finishes / disconnects (or pass --force)."
        )
    if not paths:
        return summary

    with tempfile.TemporaryDirectory(prefix="qst_migrate_") as td:
        ops_add = []
        expected_sha: dict[str, str] = {}
        for p in paths:
            local = with_retries(
                lambda p=p: hf_hub_download(src_repo, p, repo_type="model", token=tok, force_download=True),
                f"download {p}",
            )
            raw = open(local, "rb").read()
            expected_sha[p] = hashlib.sha256(raw).hexdigest()
            staged = os.path.join(td, p.replace("/", "__"))
            with open(staged, "wb") as fh:
                fh.write(raw)
            ops_add.append(CommitOperationAdd(path_in_repo=p, path_or_fileobj=staged))

        with_retries(
            lambda: api.create_commit(
                repo_id=dst_repo,
                repo_type="dataset",
                operations=ops_add,
                commit_message=f"Migrate extraction queues & runs/done markers ({', '.join(lanes)}) from {src_repo}",
            ),
            f"upload {len(ops_add)} files to {dst_repo}",
        )
        summary["applied"] = True

        # Strict SHA-256 readback verification on dst_repo BEFORE any deletion on src_repo
        for p, want_sha in expected_sha.items():
            ver_local = with_retries(
                lambda p=p: hf_hub_download(dst_repo, p, repo_type="dataset", token=tok, force_download=True),
                f"verify {p}",
            )
            got_sha = hashlib.sha256(open(ver_local, "rb").read()).hexdigest()
            if got_sha != want_sha:
                raise RuntimeError(f"SHA-256 mismatch after copy for {p}: {got_sha} != {want_sha}")

        if delete_source:
            ops_del = [CommitOperationDelete(path_in_repo=p) for p in paths]
            with_retries(
                lambda: api.create_commit(
                    repo_id=src_repo,
                    repo_type="model",
                    operations=ops_del,
                    commit_message=f"Remove extraction queues & markers migrated to dataset repo {dst_repo} ({', '.join(lanes)})",
                ),
                f"delete {len(ops_del)} migrated files from {src_repo}",
            )
            summary["deleted_from_source"] = True

    return summary


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate extraction queues & runs/done markers to the dataset repo.")
    ap.add_argument("--lane", action="append", default=[], help="Extraction lane name (repeatable).")
    ap.add_argument("--all-extraction-lanes", action="store_true", help=f"Select all extraction lanes: {EXTRACTION_LANES}")
    ap.add_argument("--src-repo", default=REPO)
    ap.add_argument("--dst-repo", default=EXTRACTION_REPO)
    ap.add_argument("--apply", action="store_true", help="Actually copy files to dst_repo (default is dry-run).")
    ap.add_argument("--delete-source", action="store_true", help="After SHA-256 verify, delete migrated files from src_repo.")
    ap.add_argument("--force", action="store_true", help="Allow migration even if a marker currently says 'started'.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    lanes = list(EXTRACTION_LANES) if args.all_extraction_lanes else list(args.lane or ["multi_domain_dual_v12"])
    res = migrate(
        lanes,
        src_repo=args.src_repo,
        dst_repo=args.dst_repo,
        apply=args.apply,
        delete_source=args.delete_source,
        force=args.force,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
