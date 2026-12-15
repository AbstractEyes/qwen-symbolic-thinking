"""Dual-pass Plain Qwen3.5-9B + Lucia 9B v1.2 COCO-2017 gap extractor & GT comparator.

Fills the exact uncaptioned MS-COCO 2017 gap in AbstractPhil/qwen-thinking-images
(excluding the 6,000 COCO IDs already in manifest_v1.5.jsonl: 5,749 train + 251 val,
leaving 4,749 val2017 + 112,538 train2017 = 117,287 images) using ONE loaded
Qwen/Qwen3.5-9B + unmerged PeftModel (Lucia 9B v1.2 Apache-2.0) via bit-exact
`with model.disable_adapter():` toggling (zero double VRAM):

  1. Batched GPU Depth-Anything-V2-Small (~100 MB, Apache-2.0) + derived surface normals
     + official COCO boxes, pixel-exact segmentations, 17-point keypoints, subject
     fixation, 2D+3D spatial relations, and object<->subject associations.
  2. Pass 1 (Plain Qwen3.5-9B, adapter OFF, max_new_tokens=320): grounded visual read
     capturing exact colors, clothing, materials, lighting, actions, and visible text.
  3. Pass 2 (Lucia 9B v1.2, adapter ON, max_new_tokens=896): full symbolic thought
     chain + caption + color-rich prompt + tags + critique + questions, grounded by
     Pass 1 + COCO human captions + compact factual geometry helper.
  4. Full Ground-Truth Comparator (HARD / PROXY / STRUCTURAL) scoring BOTH Pass 1 and
     Pass 2 against all available COCO ground truth.
  5. Ships resumable shards directly to AbstractPhil/qwen-thinking-images under
     extractions/coco_gap_dual_v1_2/<stamp>_<tag>/ without modifying existing splits.
"""
from __future__ import annotations

import collections
import gc
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from .. import REPO, __version__, chain, family, hub, prompts
from ..extract import MAX_SIDE, bounded, load_manifest
from ..screen import LIBRARY_NOTES, fast_path_note, generate, load_vlm, model_source, preflight
from ..synth import audit
from .coco_gt_comparator import aggregate_gt_comparisons, compare_output_to_coco_gt, format_gt_audit_markdown
from .coco_gt_geometry import (
    DEPTH_MODEL_ID,
    DepthNormalEstimator,
    build_multi_structural_gt,
    ensure_coco_annotations,
    format_geometry_helper,
    load_coco_split_gt,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_ADAPTER = "AbstractPhil/qwen3.5-9b-think-symbolic-image"
DEFAULT_OUT_REPO = "AbstractPhil/qwen-thinking-images"
DEFAULT_MANIFEST = "hub:AbstractPhil/qwen-thinking-images/manifest_v1.5.jsonl"

PASS1_PROMPT_TEMPLATE = (
    "Describe this photograph in concrete, factual visual detail (4 to 6 sentences). "
    "Be exact about: (1) colors of every garment, object, vehicle, animal, and surface; "
    "(2) materials, textures, and lighting/shadows; (3) exact actions, poses, and facing directions; "
    "(4) spatial layout (foreground, background, left, center, right) and any clearly readable text or signs. "
    "Stick strictly to what is visibly present in the image; never invent unseen objects or remark on the prompt."
)


# ---------------------------------------------------------------------------
# Gap computation & deterministic shard slicing
# ---------------------------------------------------------------------------

def covered_coco_ids_from_manifest(manifest: str = DEFAULT_MANIFEST) -> set[int]:
    """Return the exact set of integer COCO image_ids already present in manifest_v1.5.jsonl."""
    rows = load_manifest(manifest)
    out: set[int] = set()
    for r in rows:
        if (r.get("source") or "").lower() == "coco" and r.get("source_id") is not None:
            try:
                out.add(int(r["source_id"]))
            except (TypeError, ValueError):
                pass
    return out


def select_coco_gap_ids(
    all_coco_ids: Sequence[int],
    covered_ids: set[int],
    *,
    include_covered: bool = False,
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
) -> list[int]:
    """Deterministically filter and slice COCO image_ids into exact non-overlapping shards."""
    ordered = sorted(int(i) for i in all_coco_ids)
    pool = ordered if include_covered else [i for i in ordered if i not in covered_ids]
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"invalid shard_idx={shard_idx} for num_shards={num_shards}")
    if num_shards > 1:
        n = len(pool)
        lo = (n * shard_idx) // num_shards
        hi = (n * (shard_idx + 1)) // num_shards
        pool = pool[lo:hi]
    if offset:
        pool = pool[offset:]
    if limit is not None:
        pool = pool[: int(limit)]
    return pool


# ---------------------------------------------------------------------------
# Fast local-first + threaded HTTP COCO image fetcher
# ---------------------------------------------------------------------------

def _fetch_one_coco_image(
    rec: dict[str, Any],
    *,
    local_img_dir: Optional[str],
    cache_dir: str,
    max_side: int = MAX_SIDE,
):
    """Load COCO image from local unzipped split dir if available, else cached HTTP fetch."""
    from PIL import Image
    import requests

    fn = rec["file_name"]
    split = rec["coco_split"]
    if local_img_dir:
        for cand in (
            os.path.join(local_img_dir, fn),
            os.path.join(local_img_dir, split, fn),
        ):
            if os.path.isfile(cand):
                try:
                    with Image.open(cand) as im:
                        return bounded(im.convert("RGB"), max_side), None
                except Exception as e:
                    return None, f"local decode error: {type(e).__name__}: {e}"

    os.makedirs(cache_dir, exist_ok=True)
    cached = os.path.join(cache_dir, f"{split}_{fn}")
    if os.path.isfile(cached) and os.path.getsize(cached) > 256:
        try:
            with Image.open(cached) as im:
                return bounded(im.convert("RGB"), max_side), None
        except Exception:
            try:
                os.remove(cached)
            except OSError:
                pass

    urls = [u for u in (rec.get("coco_url"), rec.get("flickr_url")) if u]
    last_err = "no url"
    for url in urls:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=25)
                if r.status_code == 200 and len(r.content) > 256:
                    im = bounded(Image.open(io.BytesIO(r.content)).convert("RGB"), max_side)
                    tmp = f"{cached}.{os.getpid()}.part"
                    try:
                        with open(tmp, "wb") as fh:
                            fh.write(r.content)
                        os.replace(tmp, cached)
                    except OSError:
                        pass
                    return im, None
                last_err = f"HTTP {r.status_code} ({url})"
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:120]}"
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    return None, last_err


def fetch_coco_images_batch(
    recs: Sequence[dict[str, Any]],
    *,
    local_img_dir: Optional[str],
    cache_dir: str,
    max_side: int = MAX_SIDE,
    workers: int = 24,
) -> tuple[dict[int, Any], dict[int, str]]:
    """Parallel fetch of a chunk of COCO images."""
    imgs: dict[int, Any] = {}
    fails: dict[int, str] = {}

    def _one(r: dict[str, Any]):
        im, err = _fetch_one_coco_image(r, local_img_dir=local_img_dir, cache_dir=cache_dir, max_side=max_side)
        return int(r["image_id"]), im, err

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for iid, im, err in pool.map(_one, recs):
            if im is not None:
                imgs[iid] = im
            else:
                fails[iid] = err or "unknown"
    return imgs, fails


# ---------------------------------------------------------------------------
# Prompt builders & unmerged dual-pass model loader
# ---------------------------------------------------------------------------

def build_pass1_prompt(ms: dict[str, Any], *, include_object_counts: bool = True) -> str:
    """Build Pass-1 Plain Qwen3.5-9B prompt with optional crowd-safe COCO object counts."""
    if not include_object_counts:
        return PASS1_PROMPT_TEMPLATE
    counts = ms.get("category_counts") or {}
    crowd = set(ms.get("crowd_categories") or ())
    if counts:
        c_str = ", ".join(
            (f"many {k}" if k in crowd else f"{n} {k}")
            for k, n in list(counts.items())[:12]
        )
        return f"{PASS1_PROMPT_TEMPLATE}\nVerified objects present: {c_str}."
    return PASS1_PROMPT_TEMPLATE


def build_pass2_prompt(
    depth: str,
    pass1_text: str,
    ms: dict[str, Any],
    *,
    include_human_captions: bool = True,
    include_geometry_helper: bool = False,
) -> tuple[str, dict[str, str]]:
    """Build Pass-2 Lucia 9B v1.2 prompt combining trained ask + structured factual helpers.

    Never forwards Pass-1 `<error ...>` strings into Lucia's prompt. Defaults to
    include_geometry_helper=False (keeping full multi_structural geometry on the row).
    """
    ask = prompts.full(depth)
    helpers: dict[str, str] = {}
    p1_clean = (pass1_text or "").strip()
    if p1_clean and not p1_clean.startswith("<error "):
        helpers["visual_notes"] = p1_clean
        ask += f"\nHelper visual notes: {helpers['visual_notes']}"
    if include_human_captions and ms.get("human_captions"):
        hc = " ".join(c.strip() for c in ms["human_captions"] if c.strip())
        if hc:
            helpers["caption"] = hc
            ask += f"\nHelper caption: {hc}"
    if include_geometry_helper:
        geom = format_geometry_helper(ms)
        if geom:
            helpers["geometry"] = geom
            ask += f"\nHelper geometry: {geom}"
    return ask, helpers


def pick_depth_for_image(image_id: int, depth_mode: str = "deep") -> str:
    """Deterministic depth selector: 'deep' (all full critiques), 'medium', or 'mixed' (50/50)."""
    if depth_mode in ("simple", "medium", "deep"):
        return depth_mode
    if depth_mode == "mixed":
        return "deep" if (int(image_id) % 2 == 0) else "medium"
    raise ValueError(f"unknown depth_mode {depth_mode!r}: expected 'simple', 'medium', 'deep', or 'mixed'")


def load_dual_pass_vlm(
    model_id: str = DEFAULT_MODEL,
    adapter: str = DEFAULT_ADAPTER,
    adapter_subfolder: Optional[str] = None,
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
    image_settings: Optional[dict[str, Any]] = None,
):
    """Load Qwen3.5-9B + unmerged Lucia 9B v1.2 PeftModel for bit-exact disable_adapter() toggling."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor
    from ..screen import _listen

    _listen()
    src = model_source(model_id, trust_remote_code, revision)
    processor = AutoProcessor.from_pretrained(src, trust_remote_code=trust_remote_code)
    processor.tokenizer.padding_side = "left"
    model = load_vlm(src, trust_remote_code=trust_remote_code, dtype=torch.bfloat16, device_map="cuda")
    family.prepare_processor(processor, model)
    note = family.prepare_model(model)
    if note:
        print(f"  {note}", flush=True)
    family.apply_image_settings(processor, image_settings)
    family.prepare_inference(model)
    kwargs = {"subfolder": adapter_subfolder} if adapter_subfolder else {}
    model = PeftModel.from_pretrained(model, adapter, token=hub.token(), **kwargs)
    model.eval()
    return processor, model


# ---------------------------------------------------------------------------
# Incremental Hub chunk checkpointing & resume helpers
# ---------------------------------------------------------------------------

def _load_resumed_hub_chunks(
    out_repo: str,
    repo_type: str,
    repo_folder: str,
    local_chunks_dir: str,
) -> tuple[set[int], list[str], int]:
    """Download any already-shipped chunk_NNNN.jsonl files for repo_folder from Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = hub.token()
    if not tok:
        return set(), [], 0
    prefix = f"{repo_folder.strip('/')}/chunks/"
    try:
        files = sorted(
            f for f in hub.with_retries(
                lambda: HfApi(token=tok).list_repo_files(out_repo, repo_type=repo_type),
                f"list {prefix}",
            )
            if f.startswith(prefix) and f.endswith(".jsonl")
        )
    except Exception:
        return set(), [], 0
    if not files:
        return set(), [], 0

    os.makedirs(local_chunks_dir, exist_ok=True)
    done_ids: set[int] = set()
    local_files: list[str] = []
    for rf in files:
        lp = hub.with_retries(
            lambda rf=rf: hf_hub_download(out_repo, rf, repo_type=repo_type, token=tok),
            f"download {rf}",
        )
        dst = os.path.join(local_chunks_dir, os.path.basename(rf))
        with open(lp, encoding="utf-8") as src_f, open(dst, "w", encoding="utf-8") as dst_f:
            for line in src_f:
                line_s = line.strip()
                if not line_s:
                    continue
                r = json.loads(line_s)
                done_ids.add(int(r["image_id"]))
                dst_f.write(line_s + "\n")
        local_files.append(dst)
    return done_ids, local_files, len(files)


def _upload_chunk_checkpoint(
    local_chunk_path: str,
    repo_folder: str,
    out_repo: str,
    repo_type: str,
) -> None:
    """Ship a completed checkpoint chunk immediately so a cut Colab session never loses a shard."""
    from huggingface_hub import HfApi

    tok = hub.token()
    if not tok:
        return
    fname = os.path.basename(local_chunk_path)
    remote = f"{repo_folder.strip('/')}/chunks/{fname}"
    hub.with_retries(
        lambda: HfApi(token=tok).upload_file(
            path_or_fileobj=local_chunk_path,
            path_in_repo=remote,
            repo_id=out_repo,
            repo_type=repo_type,
            commit_message=f"checkpoint {remote}",
        ),
        f"upload {remote}",
    )
    print(f"  [checkpoint shipped] {out_repo}/{remote}", flush=True)


# ---------------------------------------------------------------------------
# Main queue-compatible entrypoint: run(..., tag=..., repo=...)
# ---------------------------------------------------------------------------

def run(
    *,
    coco_split: str = "val2017",
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
    include_covered: bool = False,
    photo_only: bool = False,
    include_geometry_helper: bool = False,
    manifest: str = DEFAULT_MANIFEST,
    ann_dir: str = "/content/coco_ann",
    local_img_dir: Optional[str] = None,
    model_id: str = DEFAULT_MODEL,
    adapter: str = DEFAULT_ADAPTER,
    adapter_subfolder: Optional[str] = None,
    depth_model_id: Optional[str] = DEPTH_MODEL_ID,
    depth_mode: str = "deep",
    wordings: str = "v1.1",
    batch: int = 24,
    depth_batch: int = 32,
    chunk: int = 512,
    checkpoint_every: int = 1024,
    resume_from_hub: bool = True,
    max_side: int = MAX_SIDE,
    pass1_max_new_tokens: int = 320,
    pass2_max_new_tokens: int = 896,
    out_dir: str = "coco_gap_runs",
    out_repo: str = DEFAULT_OUT_REPO,
    repo_type: str = "dataset",
    do_ship: bool = True,
    tag: str = "CG12",
    repo: str = REPO,
) -> dict[str, Any]:
    """Run dual-pass COCO gap extraction + multi-structural geometry + full GT comparator.

    Compatible with qwen_symbolic_thinking.queue `kind="tool"` dispatch.
    Ships incremental checkpoints every `checkpoint_every` rows (default 1,024) under a
    deterministic Hub folder and resumes cleanly if a Colab session disconnects mid-shard.
    """
    import torch

    env = preflight()
    ann_path = ensure_coco_annotations(ann_dir)
    records = load_coco_split_gt(ann_path, coco_split)
    covered = covered_coco_ids_from_manifest(manifest) if manifest else set()
    selected_ids = select_coco_gap_ids(
        list(records.keys()),
        covered,
        include_covered=include_covered,
        shard_idx=shard_idx,
        num_shards=num_shards,
        offset=offset,
        limit=limit,
    )

    include_p1_counts = not photo_only
    include_p2_captions = not photo_only
    include_p2_geom = (not photo_only) and include_geometry_helper
    if photo_only:
        grounding_mode = "photo_only (zero COCO labels, counts, or human captions given to either writer)"
    else:
        grounding_mode = (
            "helped (COCO object counts given to Pass 1; 5 COCO human captions + Pass 1 notes given to Pass 2; "
            "geometry stored in row only — HARD scores reflect assisted captioning, not blind photo-only reading)"
        )

    base_prefix = "extractions/coco_gap_dual_v1_2_blind" if photo_only else "extractions/coco_gap_dual_v1_2"
    repo_folder = f"{base_prefix}/{tag}"
    run_dir = os.path.join(out_dir, tag)
    chunks_dir = os.path.join(run_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    img_cache = os.path.join(out_dir, "coco_image_cache")
    rows_path = os.path.join(run_dir, "rows.jsonl")
    missing_path = os.path.join(run_dir, "missing.jsonl")

    resumed_ids: set[int] = set()
    resumed_files: list[str] = []
    next_ckpt_idx = 0
    if do_ship and resume_from_hub:
        resumed_ids, resumed_files, next_ckpt_idx = _load_resumed_hub_chunks(
            out_repo, repo_type, repo_folder, chunks_dir
        )

    remaining_ids = [iid for iid in selected_ids if iid not in resumed_ids]

    print(
        f"coco_gap_dual_extract {tag}: split={coco_split} shard={shard_idx}/{num_shards} "
        f"selected={len(selected_ids):,} resumed={len(resumed_ids):,} remaining={len(remaining_ids):,} | "
        f"photo_only={photo_only} | depth_mode={depth_mode} | tokens=({pass1_max_new_tokens}, {pass2_max_new_tokens}) | "
        f"batch={batch} | checkpoint_every={checkpoint_every}",
        flush=True,
    )

    oom = collections.Counter()
    reasons = collections.Counter()
    kept_n = 0
    done_n = 0
    missing_n = 0
    p1_tok_total = 0
    p2_tok_total = 0
    t0 = time.time()
    all_rows_for_audit: list[dict[str, Any]] = []

    # Rehydrate counts & audit rows from resumed chunks so final summary/audit covers 100% of the shard
    for lf in resumed_files:
        with open(lf, encoding="utf-8") as fh:
            for line in fh:
                line_s = line.strip()
                if not line_s:
                    continue
                r = json.loads(line_s)
                done_n += 1
                if r.get("rejected") is None:
                    kept_n += 1
                else:
                    reasons[r["rejected"]] += 1
                if r.get("gt_comparison"):
                    all_rows_for_audit.append({"gt_comparison": r["gt_comparison"]})

    new_done_n = 0
    if remaining_ids:
        depth_est = DepthNormalEstimator(depth_model_id) if depth_model_id else None
        processor, model = load_dual_pass_vlm(model_id=model_id, adapter=adapter, adapter_subfolder=adapter_subfolder)
        gen_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        mark = family.marker(gen_model)

        def _gen_safe(convs: list, pics: list, max_toks: int, disable_adapter: bool):
            try:
                if disable_adapter:
                    with model.disable_adapter():
                        return generate(processor, gen_model, convs, pics, max_toks, False, None)
                return generate(processor, gen_model, convs, pics, max_toks, False, None)
            except Exception as e:
                is_oom = type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if is_oom and len(convs) > 1:
                    oom["splits"] += 1
                    h = len(convs) // 2
                    a = _gen_safe(convs[:h], pics[:h], max_toks, disable_adapter)
                    b = _gen_safe(convs[h:], pics[h:], max_toks, disable_adapter)
                    return a[0] + b[0], a[1] + b[1]
                oom["rows_failed" if is_oom else "errors"] += len(convs)
                return [f"<error {type(e).__name__}: {str(e)[:200]}>"] * len(convs), [0] * len(convs)

        ckpt_buffer: list[str] = []

        def _flush_ckpt_chunk(force: bool = False) -> None:
            nonlocal next_ckpt_idx
            if not ckpt_buffer or (not force and len(ckpt_buffer) < checkpoint_every):
                return
            cpath = os.path.join(chunks_dir, f"chunk_{next_ckpt_idx:04d}.jsonl")
            with open(cpath, "w", encoding="utf-8") as cfh:
                for line_str in ckpt_buffer:
                    cfh.write(line_str + "\n")
            resumed_files.append(cpath)
            ckpt_buffer.clear()
            next_ckpt_idx += 1
            if do_ship:
                _upload_chunk_checkpoint(cpath, repo_folder, out_repo, repo_type)

        id_chunks = [remaining_ids[i : i + chunk] for i in range(0, len(remaining_ids), chunk)]
        prefetch = ThreadPoolExecutor(1)

        def _fetch_chunk(ids: list[int]):
            return fetch_coco_images_batch(
                [records[i] for i in ids],
                local_img_dir=local_img_dir,
                cache_dir=img_cache,
                max_side=max_side,
            )

        pending = prefetch.submit(_fetch_chunk, id_chunks[0]) if id_chunks else None
        for ci, id_group in enumerate(id_chunks):
            pics, fails = pending.result()
            pending = prefetch.submit(_fetch_chunk, id_chunks[ci + 1]) if ci + 1 < len(id_chunks) else None

            if fails:
                missing_n += len(fails)
                with open(missing_path, "a", encoding="utf-8") as fh:
                    for iid, why in fails.items():
                        fh.write(json.dumps({"image_id": iid, "coco_split": coco_split, "why": why}) + "\n")

            valid_ids = [iid for iid in id_group if iid in pics]
            if not valid_ids:
                continue

            # Step A: Fast aspect-bucketed GPU Depth-Anything-V2 + derived unit surface normals
            depth_results: dict[int, tuple[Any, Any]] = {}
            if depth_est is not None:
                for d0 in range(0, len(valid_ids), depth_batch):
                    d_ids = valid_ids[d0 : d0 + depth_batch]
                    preds = depth_est.predict_batch([pics[i] for i in d_ids])
                    for i, dn in zip(d_ids, preds):
                        depth_results[i] = dn

            # Build complete multi-structural GT record per image (stored on every row!)
            ms_by_id: dict[int, dict[str, Any]] = {}
            for iid in valid_ids:
                d01, nrm = depth_results.get(iid, (None, None))
                ms_by_id[iid] = build_multi_structural_gt(
                    records[iid],
                    image=pics[iid],
                    depth_01=d01,
                    normals=nrm,
                )

            # Step B + C + D in GPU batches
            for b0 in range(0, len(valid_ids), batch):
                b_ids = valid_ids[b0 : b0 + batch]
                b_pics = [pics[i] for i in b_ids]

                # Pass 1: Plain Qwen3.5-9B (adapter OFF, bit-exact)
                p1_convs = [
                    [
                        {
                            "role": "user",
                            "content": family.content(
                                build_pass1_prompt(ms_by_id[i], include_object_counts=include_p1_counts),
                                pics[i],
                                mark,
                            ),
                        }
                    ]
                    for i in b_ids
                ]
                p1_texts, p1_lens = _gen_safe(p1_convs, b_pics, pass1_max_new_tokens, disable_adapter=True)
                p1_tok_total += sum(p1_lens)
                if new_done_n == 0 and all(t.startswith("<error ") for t in p1_texts):
                    raise RuntimeError(f"every Pass-1 text of the first batch failed: {p1_texts[0][:300]}")

                # Pass 2: Lucia 9B v1.2 (adapter ON, increased token budget)
                b_depths = [pick_depth_for_image(i, depth_mode) for i in b_ids]
                p2_asks_and_helpers = [
                    build_pass2_prompt(
                        dp,
                        p1_t,
                        ms_by_id[i],
                        include_human_captions=include_p2_captions,
                        include_geometry_helper=include_p2_geom,
                    )
                    for i, dp, p1_t in zip(b_ids, b_depths, p1_texts)
                ]
                p2_convs = [
                    [{"role": "user", "content": family.content(ask, pics[i], mark)}]
                    for i, (ask, _) in zip(b_ids, p2_asks_and_helpers)
                ]
                p2_texts, p2_lens = _gen_safe(p2_convs, b_pics, pass2_max_new_tokens, disable_adapter=False)
                p2_tok_total += sum(p2_lens)
                if new_done_n == 0 and all(t.startswith("<error ") for t in p2_texts):
                    raise RuntimeError(f"every Pass-2 text of the first batch failed: {p2_texts[0][:300]}")

                for iid, dp, p1_t, (_, helpers_d), p2_t in zip(b_ids, b_depths, p1_texts, p2_asks_and_helpers, p2_texts):
                    rec = records[iid]
                    ms = ms_by_id[iid]
                    hint = " ".join(ms.get("human_captions") or [])
                    parsed = chain.parse(p2_t)
                    scores = chain.score(parsed, {"depth": dp, "spec": {}, "thoughts": [], "hint": hint}, wordings)
                    why = audit(scores, 0.0, 0.0)
                    if why is None and not scores.get("full_ok"):
                        why = "row shape"
                    if why is None:
                        kept_n += 1
                    else:
                        reasons[why] += 1

                    gt_p1 = compare_output_to_coco_gt(p1_t, ms, expected_depth=None)
                    gt_p2 = compare_output_to_coco_gt(
                        p2_t,
                        ms,
                        parsed=parsed,
                        chain_scores=scores,
                        rejected=why,
                        pass1_text=p1_t,
                        expected_depth=dp,
                    )
                    row_out = {
                        "sample_id": f"coco-{iid:012d}",
                        "source": "coco",
                        "coco_split": coco_split,
                        "image_id": iid,
                        "group": "photo",
                        "depth": dp,
                        "photo_only": photo_only,
                        "text": p2_t,
                        "thoughts": parsed["thoughts"],
                        "wordings": parsed["wordings"],
                        "questions": parsed["questions"],
                        "scores": scores,
                        "rejected": why,
                        "hinted": bool(hint),
                        "pass1_qwen_text": p1_t,
                        "helpers": helpers_d,
                        "image": {
                            "kind": "url",
                            "urls": [u for u in (rec.get("coco_url"), rec.get("flickr_url")) if u],
                        },
                        "license": "CC BY-NC-SA 4.0 (COCO photo viewed by VLM; annotations CC BY 4.0)",
                        "multi_structural": ms,
                        "gt_comparison": {
                            "pass1_qwen": gt_p1,
                            "pass2_lucia": gt_p2,
                        },
                    }
                    ckpt_buffer.append(json.dumps(row_out, ensure_ascii=False))
                    all_rows_for_audit.append({"gt_comparison": row_out["gt_comparison"]})

                done_n += len(b_ids)
                new_done_n += len(b_ids)
                spent = time.time() - t0
                eta_s = spent / max(new_done_n, 1) * max(0, len(remaining_ids) - new_done_n)
                tps = (p1_tok_total + p2_tok_total) / max(spent, 1e-9)
                print(
                    f"  {done_n:,}/{len(selected_ids):,} rows (session +{new_done_n:,}) | "
                    f"kept {kept_n:,} ({kept_n / max(done_n, 1):.1%}) | "
                    f"{spent / max(new_done_n, 1):.2f} s/row | {tps:.0f} tok/s | ETA {eta_s / 60:.1f} min",
                    flush=True,
                )
                if new_done_n == len(b_ids):
                    print("  linear attention:", fast_path_note(), flush=True)
                _flush_ckpt_chunk(force=False)

        _flush_ckpt_chunk(force=True)
        prefetch.shutdown(wait=False)
        del model, processor, depth_est
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Merge all shard chunks into one canonical rows.jsonl (deduplicated by image_id)
    seen_merge: set[int] = set()
    with open(rows_path, "w", encoding="utf-8") as out_fh:
        for lf in sorted(set(resumed_files)):
            with open(lf, encoding="utf-8") as in_fh:
                for line in in_fh:
                    line_s = line.strip()
                    if not line_s:
                        continue
                    iid = int(json.loads(line_s)["image_id"])
                    if iid not in seen_merge:
                        seen_merge.add(iid)
                        out_fh.write(line_s + "\n")

    gt_audit = aggregate_gt_comparisons(all_rows_for_audit)
    gt_md = format_gt_audit_markdown(
        gt_audit,
        title=f"COCO Ground-Truth Audit — {tag}",
        grounding_mode=grounding_mode,
    )
    with open(os.path.join(run_dir, "gt_audit.json"), "w", encoding="utf-8") as fh:
        json.dump(gt_audit, fh, indent=2)
    with open(os.path.join(run_dir, "gt_audit.md"), "w", encoding="utf-8") as fh:
        fh.write(gt_md)

    elapsed_s = time.time() - t0
    summary = {
        "package": __version__,
        "tag": tag,
        "coco_split": coco_split,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "photo_only": photo_only,
        "grounding_mode": grounding_mode,
        "include_geometry_helper": include_p2_geom,
        "model": model_id,
        "adapter": adapter,
        "depth_model": depth_model_id,
        "depth_mode": depth_mode,
        "wordings": wordings,
        "batch": batch,
        "checkpoint_every": checkpoint_every,
        "pass1_max_new_tokens": pass1_max_new_tokens,
        "pass2_max_new_tokens": pass2_max_new_tokens,
        "rows_selected": len(selected_ids),
        "rows_resumed": len(resumed_ids),
        "rows_session_new": new_done_n,
        "rows_done": done_n,
        "kept": kept_n,
        "rejected": dict(reasons),
        "pictures_missing": missing_n,
        "oom": dict(oom),
        "elapsed_s": round(elapsed_s, 1),
        "s_per_row": round(elapsed_s / max(new_done_n, 1), 3) if new_done_n else 0.0,
        "pass1_tok_total": p1_tok_total,
        "pass2_tok_total": p2_tok_total,
        "tok_per_s": round((p1_tok_total + p2_tok_total) / max(elapsed_s, 1e-9), 1) if new_done_n else 0.0,
        "gt_audit_pass2_hard": (gt_audit.get("pass2_lucia") or {}).get("hard"),
        "gt_audit_pass2_proxy": (gt_audit.get("pass2_lucia") or {}).get("proxy"),
        "gt_audit_pass2_structural": (gt_audit.get("pass2_lucia") or {}).get("structural"),
        "env": env,
        "library_notes": LIBRARY_NOTES[-20:],
        "path_in_repo": repo_folder,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n{gt_md}", flush=True)

    if do_ship:
        commit_url = hub.ship(
            run_dir,
            repo_folder,
            f"COCO dual-pass GT extraction {tag}: {kept_n}/{done_n} kept (photo_only={photo_only})",
            repo=out_repo,
            repo_type=repo_type,
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship {tag} to {out_repo}; local rows remain in {run_dir}")
        print(f"  shipped: {out_repo}/{repo_folder}", flush=True)
    return summary

