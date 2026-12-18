"""Commercial-Clean / Apache-2.0 High-Res (>=1024px) & 3D-Edit Dual-Pass Lucia 9B v1.2 Extractor.

Uses ONE loaded `Qwen/Qwen3.5-9B` + unmerged `Lucia 9B v1.2` (`Apache-2.0`) PeftModel plus
`Depth-Anything-V2-Small` (`Apache-2.0`) to extract rich dual-pass Lucia `SceneDoc` captions,
3x3 depth grids, unit surface normals, and pixel-aligned 3D edit diff geometry across 10
verified commercial-clean datasets (`Apache-2.0`, `MIT`, `CDLA-Permissive-2.0 / CC0`, `CC BY`):

  Edit / 3D Counterfactual Pairs (Priority 1 — paired `source` & `edited` linked by `pair_id`):
    1. `apply_texture_qwen`   (Apache-2.0, 1920x1080, 385 geometry-locked material reskin pairs)
    2. `nhr_edit`             (Apache-2.0, med 896x1152, 6,000 high-res object/scene edit pairs)
    3. `omniedit_3d`          (MIT, med 768x1152, 6,000 quality-filtered 5-task structural pairs)

  Real Native High-Res Photos & Multi-Object GT Boxes (Priority 2-3):
    4. `commoncatalog_sq`     (CC BY 4.0, 1024-4096px 1:1 square, 12,000 rows)
    5. `openimages_bbox`      (CC BY 2.0/4.0, med 1024x768 + 601-class GT boxes, 25,000 rows)
    6. `flickr2k_apache`      (Apache-2.0, 2K lossless PNGs, 2,650 rows)
    7. `abo_objects`          (CC BY 4.0, med 1454px studio objects, 12,000 rows)
    8. `fashionpedia_highres` (CC BY 4.0, med 682x1024 + 46-class GT boxes, Age-23+ gated, 8,000 rows)
    9. `commoncatalog_ar`     (CC BY 4.0, 1024-4096px multi-aspect, 18,000 rows)
   10. `pd12m_highres`        (CDLA-Permissive-2.0 / CC0, >=1024px public domain, 12,000 rows)

All queues and `runs/done` markers live strictly inside the DATASET repository
`AbstractPhil/qwen-thinking-images` (`repo_type="dataset"`).
"""
from __future__ import annotations

import collections
import gc
import io
import json
import os
import time
from typing import Any, Iterator, Optional, Sequence

from PIL import Image

from .. import EXTRACTION_REPO, __version__, chain, family, hub, prompts
from ..extract import MAX_SIDE, bounded
from ..screen import LIBRARY_NOTES, fast_path_note, generate, preflight
from ..synth import audit
from .coco_gap_dual_extract import DEFAULT_ADAPTER, DEFAULT_MODEL, load_dual_pass_vlm
from .coco_gt_geometry import DEPTH_MODEL_ID, DepthNormalEstimator
from .commercial_highres_specs import (
    ABO_REPO,
    APPLY_TEXTURE_REPO,
    CHV1_DATASET_SPECS,
    COMMERCIAL_CLEAN_TIERS,
    COMMONCATALOG_REPO,
    DEFAULT_CHV1_OUT_PREFIX,
    DEFAULT_CHV1_SPLIT_FOLDER,
    EDIT_PAIR_DATASETS,
    FASHIONPEDIA_REPO,
    FLICKR2K_REPO,
    OMNIEDIT_REPO,
    OPENIMAGES_BBOX_REPO,
    PD12M_REPO,
    PINNED_SHARDS,
    QWEN_DEEPFASHION_REPO,
    QWEN_SYNTH_CHARS_REPO,
    SDXL_QWEN_PHASE0_REPO,
    SUPPORTED_CHV1_DATASETS,
    build_apply_texture_triplet_specs,
    compute_edit_diff_geometry,
    iter_abo_parquet,
    iter_commoncatalog_parquet,
    iter_fashionpedia_parquet,
    iter_flickr2k_zip,
    iter_nhr_edit_parquet,
    iter_omniedit_parquet,
    iter_openimages_bbox_parquet,
    iter_pd12m_tar,
    iter_qwen_fused_parquet,
    iter_sdxl_qwen_phase0_parquet,
)
from .multi_domain_dual_extract import (
    _load_resumed_hub_chunks,
    _upload_chunk_checkpoint,
    aggregate_multi_domain_audit,
    assign_deterministic_split,
    build_generic_geometry_summary,
    build_pass2_prompt,
    format_multi_domain_audit_markdown,
    load_held_out_probe_ids,
    score_multi_domain_row,
    slice_shard,
    text_safety_reason,
)

# Domain-tailored Pass-1 prompts (concrete visual grounding, zero edit/meta leakage into T2I prompt)
CHV1_PASS1_PROMPTS: dict[str, str] = {
    "default": (
        "Describe this photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) colors of every object, garment, vehicle, animal, and surface; "
        "(2) materials, textures, and lighting/shadows; (3) exact actions, poses, and facing directions; "
        "(4) spatial layout (foreground, midground, background, left, center, right) and any clearly readable text or signs. "
        "Stick strictly to what is visibly present; never invent unseen objects or mention editing."
    ),
    "abo_objects": (
        "Describe this studio object photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) the object's exact category, 3D silhouette, proportions, and parts/hardware; "
        "(2) surface materials, grain, fabric weave, glaze, metal finish, and exact colors; "
        "(3) camera angle, perspective, studio backdrop color, and contact shadows/reflections. "
        "Stick strictly to visible facts."
    ),
    "fashionpedia_highres": (
        "Describe this adult fashion photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) every garment type, cut, sleeve/hem length, color, pattern, and fabric texture; "
        "(2) layers, collars, closures, footwear, bags, and accessories; (3) exact body pose, limb placement, "
        "and facing direction; (4) visible lighting and background setting. Never guess names; describe only visible facts."
    ),
    "edit_3d": (
        "Describe this scene in concrete, factual visual detail (4 to 6 sentences) as a standalone photograph. "
        "Be exact about: (1) every distinct foreground and background object, its exact position (left, center, right, near, far), "
        "size, and occlusion overlap; (2) exact colors, surface materials, textures, and reflections; "
        "(3) lighting direction, time of day, weather/atmosphere, and cast shadows. "
        "Never refer to any edit, change, before/after state, or prompt; describe only what is visibly present right now."
    ),
    "omniedit_humans_w3": (
        "Describe this photograph of people in concrete, factual visual detail (4 to 6 sentences) as a standalone photograph. "
        "Be exact about: (1) each adult person's pose, body posture, arm/hand placement, finger gestures, gaze direction, "
        "and facial expression; (2) hair color/style, garments, colors, textures, and held or worn objects; "
        "(3) spatial arrangement (foreground, midground, background, left, center, right) and lighting/setting. "
        "Never mention editing, before/after states, or unseen details; describe only what is visibly present right now."
    ),
    "apply_texture_qwen": (
        "Describe this 3D object image in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) the exact 3D object shape, edges, contours, and camera angle; "
        "(2) the exact surface material, pattern, weave, grain, glossiness, and colors wrapping the object; "
        "(3) specular highlights, shadows, and studio backdrop. Describe only what is visibly present."
    ),
}


def build_chv1_pass1_prompt(dataset: str) -> str:
    if dataset in ("omniedit_humans_w3", "qwen_deepfashion_fused", "qwen_synth_characters_fused"):
        return CHV1_PASS1_PROMPTS["omniedit_humans_w3"]
    if dataset in ("nhr_edit", "nhr_edit_w2", "omniedit_3d", "omniedit_w2"):
        return CHV1_PASS1_PROMPTS["edit_3d"]
    return CHV1_PASS1_PROMPTS.get(dataset, CHV1_PASS1_PROMPTS["default"])


def _safe_unlink(path: Optional[str]) -> None:
    if not path:
        return
    try:
        if os.path.isfile(path) or os.path.islink(path):
            os.unlink(path)
    except OSError:
        pass


def _download_ephemeral(
    repo_id: str,
    remote_path: str,
    cache_dir: str,
    *,
    cleanup_after: bool = True,
) -> tuple[str, bool]:
    """Download one upstream shard into a clean ephemeral directory (returns `(local_path, should_unlink)`)."""
    from huggingface_hub import hf_hub_download

    os.makedirs(cache_dir, exist_ok=True)
    # Download straight to local_dir when cleanup_after=True so HF cache doesn't accumulate 50+ GB on Colab!
    if cleanup_after:
        sub_dir = os.path.join(cache_dir, "_ephemeral")
        os.makedirs(sub_dir, exist_ok=True)
        lp = hub.with_retries(
            lambda: hf_hub_download(
                repo_id,
                remote_path,
                repo_type="dataset",
                token=hub.token(),
                local_dir=sub_dir,
            ),
            f"download {repo_id}/{remote_path}",
        )
        return lp, True
    lp = hub.with_retries(
        lambda: hf_hub_download(repo_id, remote_path, repo_type="dataset", token=hub.token()),
        f"download {repo_id}/{remote_path}",
    )
    return lp, False


def _iter_dataset_stream(
    dataset: str,
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
    openimages_split: str = "train",
    max_side: int = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    held_out_probe_ids: Optional[set[str]] = None,
    cache_dir: str = "/content/commercial_highres_cache",
    cleanup_ephemeral: bool = True,
) -> Iterator[list[tuple[dict[str, Any], Image.Image]]]:
    """Yield unit groups: `[(item, img)]` for single-photo sets, or `[(src_item, src_im), (dst_item, dst_im)]` for edit pairs.

    Grouping pairs together ensures both sides of an edit pair receive depth maps in the same
    chunk so `edit_diff_geometry` includes 3D depth-delta measurements inside the edit mask.
    """
    from huggingface_hub import HfApi

    probe_skip = held_out_probe_ids or set()
    skip = resumed_ids or set()
    emitted_units = 0
    skipped_off = 0

    def _gate_and_yield(unit: list[tuple[dict[str, Any], Image.Image]]) -> Optional[list[tuple[dict[str, Any], Image.Image]]]:
        nonlocal emitted_units, skipped_off
        if any(it["sample_id"] in probe_skip for it, _ in unit):
            return None
        if all(it["sample_id"] in skip for it, _ in unit):
            return None
        if skipped_off < offset:
            skipped_off += 1
            return None
        if limit is not None and emitted_units >= int(limit):
            return None
        emitted_units += 1
        return unit

    if dataset in ("commoncatalog_sq", "commoncatalog_ar"):
        shards = slice_shard(PINNED_SHARDS[dataset], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(COMMONCATALOG_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_commoncatalog_parquet(rf, lp, dataset=dataset, max_side=max_side, resumed_ids=skip):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "openimages_bbox":
        key = "openimages_bbox_val" if openimages_split == "val" else "openimages_bbox_train"
        shards = slice_shard(PINNED_SHARDS[key], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(OPENIMAGES_BBOX_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_openimages_bbox_parquet(rf, lp, max_side=max_side, resumed_ids=skip):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "abo_objects":
        shards = slice_shard(PINNED_SHARDS["abo_objects"], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(ABO_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_abo_parquet(rf, lp, max_side=max_side, resumed_ids=skip):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset in ("pd12m_highres", "pd12m_modern_w2"):
        shards = slice_shard(PINNED_SHARDS[dataset], shard_idx=shard_idx, num_shards=num_shards)
        modern_only = dataset == "pd12m_modern_w2"
        for rf in shards:
            lp, do_rm = _download_ephemeral(PD12M_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_pd12m_tar(
                    rf,
                    lp,
                    dataset=dataset,
                    modern_color_only=modern_only,
                    max_side=max_side,
                    resumed_ids=skip,
                ):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "fashionpedia_highres":
        shards = slice_shard(PINNED_SHARDS["fashionpedia_highres"], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(FASHIONPEDIA_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_fashionpedia_parquet(rf, lp, max_side=max_side, resumed_ids=skip):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "flickr2k_apache":
        rf = PINNED_SHARDS["flickr2k_apache"][0]
        lp, do_rm = _download_ephemeral(FLICKR2K_REPO, rf, cache_dir, cleanup_after=False)
        for it, im in iter_flickr2k_zip(rf, lp, max_side=max_side, resumed_ids=skip):
            u = _gate_and_yield([(it, im)])
            if u is not None:
                yield u
            if limit is not None and emitted_units >= int(limit):
                return

    elif dataset in ("nhr_edit", "nhr_edit_w2"):
        entries = slice_shard(PINNED_SHARDS[dataset], shard_idx=shard_idx, num_shards=num_shards)
        for entry in entries:
            repo_id, rf, part_tag = entry.split("::")
            lp, do_rm = _download_ephemeral(repo_id, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for s_it, s_im, d_it, d_im in iter_nhr_edit_parquet(
                    repo_id, rf, part_tag, lp, dataset=dataset, max_side=max_side, resumed_ids=skip
                ):
                    u = _gate_and_yield([(s_it, s_im), (d_it, d_im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset in ("omniedit_3d", "omniedit_w2", "omniedit_humans_w3"):
        shards = slice_shard(PINNED_SHARDS[dataset], shard_idx=shard_idx, num_shards=num_shards)
        human_only = dataset == "omniedit_humans_w3"
        for rf in shards:
            lp, do_rm = _download_ephemeral(OMNIEDIT_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for s_it, s_im, d_it, d_im in iter_omniedit_parquet(
                    rf,
                    lp,
                    dataset=dataset,
                    max_side=max_side,
                    resumed_ids=skip,
                    human_anatomy_only=human_only,
                ):
                    u = _gate_and_yield([(s_it, s_im), (d_it, d_im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset in ("qwen_deepfashion_fused", "qwen_synth_characters_fused"):
        repo_id = QWEN_DEEPFASHION_REPO if dataset == "qwen_deepfashion_fused" else QWEN_SYNTH_CHARS_REPO
        shards = slice_shard(PINNED_SHARDS[dataset], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(repo_id, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_qwen_fused_parquet(
                    rf, lp, dataset=dataset, max_side=max_side, resumed_ids=skip
                ):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "sdxl_qwen_phase0":
        shards = slice_shard(PINNED_SHARDS["sdxl_qwen_phase0"], shard_idx=shard_idx, num_shards=num_shards)
        for rf in shards:
            lp, do_rm = _download_ephemeral(SDXL_QWEN_PHASE0_REPO, rf, cache_dir, cleanup_after=cleanup_ephemeral)
            try:
                for it, im in iter_sdxl_qwen_phase0_parquet(
                    rf, lp, max_side=max_side, resumed_ids=skip
                ):
                    u = _gate_and_yield([(it, im)])
                    if u is not None:
                        yield u
                    if limit is not None and emitted_units >= int(limit):
                        return
            finally:
                if do_rm:
                    _safe_unlink(lp)

    elif dataset == "apply_texture_qwen":
        api = HfApi(token=hub.token())
        repo_fs = hub.with_retries(
            lambda: api.list_repo_files(APPLY_TEXTURE_REPO, repo_type="dataset"),
            f"list {APPLY_TEXTURE_REPO}",
        )
        triplets = slice_shard(build_apply_texture_triplet_specs(repo_fs), shard_idx=shard_idx, num_shards=num_shards)
        spec = CHV1_DATASET_SPECS["apply_texture_qwen"]
        for tr in triplets:
            stem = tr["stem"]
            pair_id = f"qwentex-{stem}"
            src_sid = f"{pair_id}-src"
            dst_sid = f"{pair_id}-dst"
            if src_sid in skip and dst_sid in skip:
                continue
            lp_src, _ = _download_ephemeral(APPLY_TEXTURE_REPO, tr["control_object"], cache_dir, cleanup_after=False)
            lp_dst, _ = _download_ephemeral(APPLY_TEXTURE_REPO, tr["output"], cache_dir, cleanup_after=False)
            try:
                with Image.open(lp_src) as im_s0:
                    s_im0 = im_s0.convert("RGB")
                with Image.open(lp_dst) as im_d0:
                    d_im0 = im_d0.convert("RGB")
            except Exception:
                continue
            diff_geom = compute_edit_diff_geometry(s_im0, d_im0)
            split = assign_deterministic_split("apply_texture_qwen", stem, float(spec["val_fraction"]))
            s_im = bounded(s_im0, max_side) if max_side else s_im0
            d_im = bounded(d_im0, max_side) if max_side else d_im0
            shared_meta = {
                "pair_id": pair_id,
                "edit_instruction": tr["edit_instruction"],
                "edit_task": "texture_transfer",
                "object_name": tr["object_name"],
                "texture_name": tr["texture_name"],
                "control_texture_path": tr["control_texture"],
                "width": d_im0.size[0],
                "height": d_im0.size[1],
                "edit_diff_geometry": diff_geom,
            }
            src_item = {
                "sample_id": src_sid,
                "dataset": "apply_texture_qwen",
                "source": spec["source"],
                "source_id": f"{stem}/src",
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [f"3D studio render of a {tr['object_name']}."],
                "use_helper_caption": True,
                "metadata": {**shared_meta, "pair_role": "source"},
                "image_spec": {
                    "kind": "hf_file",
                    "repo": APPLY_TEXTURE_REPO,
                    "repo_type": "dataset",
                    "path": tr["control_object"],
                },
            }
            dst_item = {
                "sample_id": dst_sid,
                "dataset": "apply_texture_qwen",
                "source": spec["source"],
                "source_id": f"{stem}/dst",
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [f"3D studio render of a {tr['object_name']} wrapped in {tr['texture_name']} material."],
                "use_helper_caption": True,
                "metadata": {**shared_meta, "pair_role": "edited"},
                "image_spec": {
                    "kind": "hf_file",
                    "repo": APPLY_TEXTURE_REPO,
                    "repo_type": "dataset",
                    "path": tr["output"],
                },
            }
            u = _gate_and_yield([(src_item, s_im), (dst_item, d_im)])
            if u is not None:
                yield u
            if limit is not None and emitted_units >= int(limit):
                return
    else:
        raise ValueError(f"unsupported commercial_highres dataset={dataset!r}")


# ---------------------------------------------------------------------------
# Priority Queue Builder (26 steps -> AbstractPhil/qwen-thinking-images)
# ---------------------------------------------------------------------------

def build_commercial_highres_queue(
    *,
    batch: int = 128,
    depth_batch: int = 128,
    checkpoint_every: int = 1024,
    needs: str = "0.1.91",
) -> list[dict[str, Any]]:
    """Build the resumable `commercial_highres_v1` queue in Apache/MIT/CC0 Human-First priority order.

    Order:
      0. `CHV1_smoke_nhr_32`       (completed live gate)
      1. Pure Apache-2.0 / MIT / CC0-CDLA T2I Base (ZERO NHR-Edit Wave-2 — halted!):
         - FAST single-pass `qwen_deepfashion_fused` (20k full-body adults, reuses Qwen3.5-4B + AnimeTIMM!)
         - FAST single-pass `qwen_synth_characters_fused` (12k adult portraits, reuses Qwen3.5-4B + AnimeTIMM!)
         - `omniedit_humans_w3` (adult human anatomy pairs)
         - `sdxl_qwen_phase0` (15k native 1024px Apache-2.0 diverse scenes, Age-23+ & SFW gated)
         - `omniedit_3d` / `omniedit_w2` -> `flickr2k` -> `pd12m_modern_w2` -> `apply_texture_v2`
         -> `BuildApacheBaseSplit_v1`
      2. Commercial-Clean CC-BY Finetune Expansion (`commoncatalog_sq/ar`, `openimages_bbox`, `abo`, `fashionpedia`)
         -> `BuildCommercialHighResSplit_v1`
    """
    base_args: dict[str, Any] = {
        "model_id": DEFAULT_MODEL,
        "adapter": DEFAULT_ADAPTER,
        "depth_model_id": DEPTH_MODEL_ID,
        "depth_mode": "deep",
        "wordings": "v1.1",
        "batch": batch,
        "depth_batch": depth_batch,
        "chunk": 512,
        "checkpoint_every": checkpoint_every,
        "resume_from_hub": True,
        "max_side": MAX_SIDE,
        "pass1_max_new_tokens": 320,
        "pass2_max_new_tokens": 896,
        "out_repo": EXTRACTION_REPO,
        "repo_type": "dataset",
        "out_prefix": DEFAULT_CHV1_OUT_PREFIX,
        "cache_dir": "/content/commercial_highres_cache",
        "do_ship": True,
    }

    def _spec(
        name: str,
        extra_args: dict[str, Any],
        waits: Optional[list[str]] = None,
        step_needs: Optional[str] = None,
    ) -> dict[str, Any]:
        s: dict[str, Any] = {
            "name": name,
            "kind": "tool",
            "needs": step_needs or needs,
            "tool": {
                "module": "commercial_highres_dual_extract",
                "args": {**base_args, **extra_args},
            },
        }
        if waits:
            s["waits_for_runs"] = waits
        return s

    gate = ["CHV1_smoke_nhr_32"]
    apache_specs: list[dict[str, Any]] = [
        # Gate 0: 16 NHR-Edit pairs = 32 rows (historical completed done-marker anchor)
        _spec(
            "CHV1_smoke_nhr_32",
            {"dataset": "nhr_edit", "shard_idx": 0, "num_shards": 3, "offset": 0, "limit": 16},
            step_needs="0.1.85",
        ),
        # Wave-1 historical completed done-marker anchors (excluded from T2I base via --exclude-datasets)
        _spec(
            "CHV1_nhr_edit_00",
            {"dataset": "nhr_edit", "shard_idx": 0, "num_shards": 3, "offset": 16, "limit": 1500},
            waits=gate,
            step_needs="0.1.85",
        ),
        _spec(
            "CHV1_nhr_edit_01",
            {"dataset": "nhr_edit", "shard_idx": 1, "num_shards": 3, "limit": 2250},
            waits=gate,
            step_needs="0.1.85",
        ),
        _spec(
            "CHV1_nhr_edit_02",
            {"dataset": "nhr_edit", "shard_idx": 2, "num_shards": 3, "limit": 2250},
            waits=gate,
            step_needs="0.1.85",
        ),
    ]
    # TOP PRIORITY Wave-3B/3C: Pure Apache-2.0 pre-audited human sets (FAST single-pass via Qwen3.5-4B + AnimeTIMM!)
    for si in range(5):
        apache_specs.append(
            _spec(
                f"CHV1_deepfashion_{si:02d}",
                {"dataset": "qwen_deepfashion_fused", "shard_idx": si, "num_shards": 5, "limit": 4000},
                waits=gate,
                step_needs="0.1.90",
            )
        )
    for si in range(3):
        apache_specs.append(
            _spec(
                f"CHV1_synthchars_{si:02d}",
                {"dataset": "qwen_synth_characters_fused", "shard_idx": si, "num_shards": 3, "limit": 4000},
                waits=gate,
                step_needs="0.1.90",
            )
        )
    # Wave-3A: MIT OmniEdit Adult Human Anatomy Focus (real-photo human anatomy + 3D edits!)
    for si in range(5):
        apache_specs.append(
            _spec(
                f"CHV1_omniedit_humans_{si:02d}",
                {"dataset": "omniedit_humans_w3", "shard_idx": si, "num_shards": 5, "limit": 2000},
                waits=gate,
                step_needs="0.1.89",
            )
        )
    # Wave-3D: Pure Apache-2.0 native 1024px diverse general-domain scenes (sdxl-qwen-phase0)
    for si in range(3):
        apache_specs.append(
            _spec(
                f"CHV1_phase0_{si:02d}",
                {"dataset": "sdxl_qwen_phase0", "shard_idx": si, "num_shards": 3, "limit": 5000},
                waits=gate,
                step_needs="0.1.91",
            )
        )
    for si in range(5):
        apache_specs.append(
            _spec(
                f"CHV1_omniedit_{si:02d}",
                {"dataset": "omniedit_3d", "shard_idx": si, "num_shards": 5, "limit": 1200},
                waits=gate,
                step_needs="0.1.87" if si < 3 else "0.1.85",
            )
        )
    for si in range(5):
        apache_specs.append(
            _spec(
                f"CHV1_omniedit_w2_{si:02d}",
                {"dataset": "omniedit_w2", "shard_idx": si, "num_shards": 5, "limit": 1200},
                waits=gate,
                step_needs="0.1.88",
            )
        )
    apache_specs.append(
        _spec(
            "CHV1_flickr2k",
            {"dataset": "flickr2k_apache", "shard_idx": 0, "num_shards": 1},
            waits=gate,
            step_needs="0.1.85",
        )
    )
    for si in range(2):
        apache_specs.append(
            _spec(
                f"CHV1_pd12m_{si:02d}",
                {"dataset": "pd12m_highres", "shard_idx": si, "num_shards": 2, "limit": 6000},
                waits=gate,
                step_needs="0.1.85",
            )
        )
    for si in range(4):
        apache_specs.append(
            _spec(
                f"CHV1_pd12m_modern_{si:02d}",
                {"dataset": "pd12m_modern_w2", "shard_idx": si, "num_shards": 4, "limit": 5500},
                waits=gate,
                step_needs="0.1.88",
            )
        )
    apache_specs.append(
        _spec(
            "CHV1_apply_texture_v2",
            {"dataset": "apply_texture_qwen", "shard_idx": 0, "num_shards": 1},
            waits=gate,
            step_needs="0.1.86",
        )
    )

    apache_extract_names = [s["name"] for s in apache_specs]
    specs: list[dict[str, Any]] = list(apache_specs)
    specs.append({
        "name": "BuildApacheBaseSplit_v1",
        "kind": "tool",
        "needs": "0.1.91",
        "waits_for_runs": apache_extract_names,
        "tool": {
            "module": "commercial_highres_build_split",
            "args": {
                "dataset_repo": EXTRACTION_REPO,
                "prefix": f"{DEFAULT_CHV1_OUT_PREFIX}/",
                "split_folder": DEFAULT_CHV1_SPLIT_FOLDER,
                "ship": True,
            },
        },
    })

    # Tier 2: Commercial-Clean CC-BY Finetune Expansion (after pure Apache/MIT/CC0 base split ships)
    ccby_specs: list[dict[str, Any]] = []
    for si in range(2):
        ccby_specs.append(
            _spec(
                f"CHV1_ccby_sq_{si:02d}",
                {"dataset": "commoncatalog_sq", "shard_idx": si, "num_shards": 2, "limit": 6000},
                waits=gate,
                step_needs="0.1.85",
            )
        )
    ccby_specs.append(
        _spec(
            "CHV1_oibbox_val",
            {"dataset": "openimages_bbox", "openimages_split": "val", "shard_idx": 0, "num_shards": 1, "limit": 2000},
            waits=gate,
            step_needs="0.1.85",
        )
    )
    for si in range(4):
        ccby_specs.append(
            _spec(
                f"CHV1_oibbox_{si:02d}",
                {"dataset": "openimages_bbox", "openimages_split": "train", "shard_idx": si, "num_shards": 4, "limit": 5750},
                waits=gate,
                step_needs="0.1.85",
            )
        )
    for si in range(2):
        ccby_specs.append(
            _spec(
                f"CHV1_abo_{si:02d}",
                {"dataset": "abo_objects", "shard_idx": si, "num_shards": 2, "limit": 6000},
                waits=gate,
                step_needs="0.1.85",
            )
        )
    for si in range(2):
        ccby_specs.append(
            _spec(
                f"CHV1_fashionpedia_{si:02d}",
                {"dataset": "fashionpedia_highres", "shard_idx": si, "num_shards": 2, "limit": 4000},
                waits=gate,
                step_needs="0.1.85",
            )
        )
    for si in range(3):
        ccby_specs.append(
            _spec(
                f"CHV1_ccby_ar_{si:02d}",
                {"dataset": "commoncatalog_ar", "shard_idx": si, "num_shards": 3, "limit": 6000},
                waits=gate,
                step_needs="0.1.85",
            )
        )

    specs.extend(ccby_specs)

    all_extract = apache_extract_names + [s["name"] for s in ccby_specs]
    specs.append({
        "name": "BuildCommercialHighResSplit_v1",
        "kind": "tool",
        "needs": "0.1.91",
        "waits_for_runs": all_extract,
        "tool": {
            "module": "commercial_highres_build_split",
            "args": {
                "dataset_repo": EXTRACTION_REPO,
                "prefix": f"{DEFAULT_CHV1_OUT_PREFIX}/",
                "split_folder": DEFAULT_CHV1_SPLIT_FOLDER,
                "ship": True,
            },
        },
    })
    return specs


# ---------------------------------------------------------------------------
# Main queue-compatible entrypoint: run(..., tag=..., repo=...)
# ---------------------------------------------------------------------------

def run(
    *,
    dataset: str = "nhr_edit",
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
    openimages_split: str = "train",
    photo_only: bool = False,
    cache_dir: str = "/content/commercial_highres_cache",
    cleanup_ephemeral: bool = True,
    model_id: str = DEFAULT_MODEL,
    adapter: str = DEFAULT_ADAPTER,
    adapter_subfolder: Optional[str] = None,
    depth_model_id: Optional[str] = DEPTH_MODEL_ID,
    depth_mode: str = "deep",
    wordings: str = "v1.1",
    batch: int = 32,
    depth_batch: int = 24,
    chunk: int = 512,
    checkpoint_every: int = 1024,
    resume_from_hub: bool = True,
    max_side: int = MAX_SIDE,
    pass1_max_new_tokens: int = 320,
    pass2_max_new_tokens: int = 896,
    out_dir: str = "commercial_highres_runs",
    out_repo: str = EXTRACTION_REPO,
    repo_type: str = "dataset",
    out_prefix: str = DEFAULT_CHV1_OUT_PREFIX,
    do_ship: bool = True,
    tag: str = "CHV1",
    repo: str = EXTRACTION_REPO,
) -> dict[str, Any]:
    """Run commercial-clean dual-pass Plain Qwen3.5-9B + Lucia 9B v1.2 extraction for one shard."""
    import torch

    if dataset not in SUPPORTED_CHV1_DATASETS:
        raise ValueError(f"unsupported dataset={dataset!r}; expected one of {SUPPORTED_CHV1_DATASETS}")
    spec_info = CHV1_DATASET_SPECS[dataset]
    assert spec_info["license_tier"] in COMMERCIAL_CLEAN_TIERS

    env = preflight()
    held_out_probe_ids: set[str] = set()
    try:
        held_out_probe_ids |= load_held_out_probe_ids(out_repo)
    except Exception:
        pass

    repo_folder = f"{out_prefix.strip('/')}/{tag}"
    run_dir = os.path.join(out_dir, tag)
    chunks_dir = os.path.join(run_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    rows_path = os.path.join(run_dir, "rows.jsonl")

    resumed_ids: set[str] = set()
    resumed_files: list[str] = []
    next_ckpt_idx = 0
    if do_ship and resume_from_hub:
        resumed_ids, resumed_files, next_ckpt_idx = _load_resumed_hub_chunks(
            out_repo, repo_type, repo_folder, chunks_dir
        )

    is_edit = dataset in EDIT_PAIR_DATASETS
    print(
        f"commercial_highres_dual_extract {tag}: dataset={dataset} ({spec_info['license_tier']}) "
        f"shard={shard_idx}/{num_shards} offset={offset} limit={limit} resumed={len(resumed_ids):,} | "
        f"edit_pairs={is_edit} | batch={batch} | depth_batch={depth_batch}",
        flush=True,
    )

    oom = collections.Counter()
    reasons = collections.Counter()
    kept_n = 0
    done_n = 0
    p1_tok_total = 0
    p2_tok_total = 0
    t0 = time.time()
    all_rows_for_audit: list[dict[str, Any]] = []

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
                if r.get("quality_audit"):
                    all_rows_for_audit.append({"quality_audit": r["quality_audit"]})

    new_done_n = 0
    depth_est = DepthNormalEstimator(depth_model_id) if depth_model_id else None
    processor, model = load_dual_pass_vlm(model_id=model_id, adapter=adapter, adapter_subfolder=adapter_subfolder)
    gen_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    mark = family.marker(gen_model)
    p1_prompt_txt = build_chv1_pass1_prompt(dataset)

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

    def _process_chunk(chunk_items: list[dict[str, Any]], chunk_pics: dict[str, Image.Image]) -> None:
        nonlocal done_n, new_done_n, kept_n, p1_tok_total, p2_tok_total
        valid_items = [it for it in chunk_items if it["sample_id"] in chunk_pics]
        if not valid_items:
            return

        # Step A: Apache-2.0 Depth-Anything-V2-Small + Scharr surface normals
        depth_results: dict[str, tuple[Any, Any]] = {}
        if depth_est is not None:
            for d0 in range(0, len(valid_items), depth_batch):
                d_its = valid_items[d0 : d0 + depth_batch]
                preds = depth_est.predict_batch([chunk_pics[it["sample_id"]] for it in d_its])
                for it, dn in zip(d_its, preds):
                    depth_results[it["sample_id"]] = dn

        # Enrich edit pairs with 3D depth-delta metrics inside/outside the pixel diff mask
        if is_edit and depth_results:
            by_pair: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
            for it in valid_items:
                meta = it.get("metadata") or {}
                pid = meta.get("pair_id")
                role = meta.get("pair_role")
                if pid and role in ("source", "edited"):
                    by_pair[str(pid)][str(role)] = it
            for pid, pair_d in by_pair.items():
                if "source" in pair_d and "edited" in pair_d:
                    s_sid = pair_d["source"]["sample_id"]
                    d_sid = pair_d["edited"]["sample_id"]
                    d_src = depth_results.get(s_sid, (None, None))[0]
                    d_dst = depth_results.get(d_sid, (None, None))[0]
                    enriched = compute_edit_diff_geometry(
                        chunk_pics[s_sid], chunk_pics[d_sid], depth_src=d_src, depth_dst=d_dst
                    )
                    pair_d["source"]["metadata"]["edit_diff_geometry"] = enriched
                    pair_d["edited"]["metadata"]["edit_diff_geometry"] = enriched

        geom_by_id: dict[str, dict[str, Any]] = {}
        for it in valid_items:
            sid = it["sample_id"]
            d01, nrm = depth_results.get(sid, (None, None))
            geom_by_id[sid] = build_generic_geometry_summary(chunk_pics[sid], depth_01=d01, normals=nrm)

        # Step B + C: Dual-Pass Plain Qwen3.5-9B + Lucia 9B v1.2 (or fast single-pass when Qwen3.5-4B + AnimeTIMM already exist!)
        for b0 in range(0, len(valid_items), batch):
            b_its = valid_items[b0 : b0 + batch]
            b_pics = [chunk_pics[it["sample_id"]] for it in b_its]

            prebuilt = [str(it.get("prebuilt_pass1_text") or "").strip() for it in b_its]
            need_p1_idx = [i for i, txt in enumerate(prebuilt) if not txt]
            if not need_p1_idx:
                p1_texts = prebuilt
                p1_lens = [0] * len(b_its)
            else:
                p1_texts = list(prebuilt)
                p1_lens = [0] * len(b_its)
                sub_pics = [b_pics[i] for i in need_p1_idx]
                p1_convs = [[{"role": "user", "content": family.content(p1_prompt_txt, pic, mark)}] for pic in sub_pics]
                sub_texts, sub_lens = _gen_safe(p1_convs, sub_pics, pass1_max_new_tokens, disable_adapter=True)
                for idx_i, txt_i, len_i in zip(need_p1_idx, sub_texts, sub_lens):
                    p1_texts[idx_i] = txt_i
                    p1_lens[idx_i] = len_i
                p1_tok_total += sum(p1_lens)
                if new_done_n == 0 and all(t.startswith("<error ") for t in sub_texts):
                    raise RuntimeError(f"every Pass-1 text of the first batch failed: {sub_texts[0][:300]}")

            b_depths = [depth_mode if depth_mode in ("simple", "medium", "deep") else "deep" for _ in b_its]
            p2_asks_and_helpers = [
                build_pass2_prompt(dp, p1_t, it, photo_only=photo_only)
                for it, dp, p1_t in zip(b_its, b_depths, p1_texts)
            ]
            p2_convs = [
                [{"role": "user", "content": family.content(ask, pic, mark)}]
                for (ask, _), pic in zip(p2_asks_and_helpers, b_pics)
            ]
            p2_texts, p2_lens = _gen_safe(p2_convs, b_pics, pass2_max_new_tokens, disable_adapter=False)
            p2_tok_total += sum(p2_lens)
            if new_done_n == 0 and all(t.startswith("<error ") for t in p2_texts):
                raise RuntimeError(f"every Pass-2 text of the first batch failed: {p2_texts[0][:300]}")

            for it, dp, p1_t, (_, helpers_d), p2_t in zip(b_its, b_depths, p1_texts, p2_asks_and_helpers, p2_texts):
                sid = it["sample_id"]
                hcaps = it.get("human_captions") or []
                hint = " ".join(hcaps)
                parsed = chain.parse(p2_t)
                scores = chain.score(parsed, {"depth": dp, "spec": {}, "thoughts": [], "hint": hint}, wordings)
                why = audit(scores, 0.0, 0.0)
                if why is None and not scores.get("full_ok"):
                    why = "row shape"
                # Post-caption Age-23+ & SFW safety screen on Pass-1 + Pass-2 text
                if why is None:
                    cap_check = text_safety_reason(f"{p1_t} {p2_t}")
                    if cap_check is not None:
                        why = f"safety_{cap_check}"

                if why is None:
                    kept_n += 1
                else:
                    reasons[why] += 1

                qa_p1 = score_multi_domain_row(p1_t, hcaps, expected_depth=None)
                qa_p2 = score_multi_domain_row(
                    p2_t,
                    hcaps,
                    parsed=parsed,
                    chain_scores=scores,
                    rejected=why,
                    pass1_text=p1_t,
                    expected_depth=dp,
                )
                row_out = {
                    "sample_id": sid,
                    "dataset": it["dataset"],
                    "source": it["source"],
                    "source_id": it["source_id"],
                    "split": it["split"],
                    "upstream_split": it["upstream_split"],
                    "group": it["group"],
                    "depth": dp,
                    "photo_only": photo_only or (not it.get("use_helper_caption")),
                    "text": p2_t,
                    "thoughts": parsed["thoughts"],
                    "wordings": parsed["wordings"],
                    "questions": parsed["questions"],
                    "scores": scores,
                    "rejected": why,
                    "hinted": bool(helpers_d.get("caption")),
                    "pass1_qwen_text": p1_t,
                    "helpers": helpers_d,
                    "human_captions": hcaps,
                    "image": it["image_spec"],
                    "metadata": it["metadata"],
                    "geometry": geom_by_id[sid],
                    "quality_audit": {
                        "pass1_qwen": qa_p1,
                        "pass2_lucia": qa_p2,
                    },
                    "license": it["license"],
                    "license_tier": it["license_tier"],
                }
                ckpt_buffer.append(json.dumps(row_out, ensure_ascii=False))
                all_rows_for_audit.append({"quality_audit": row_out["quality_audit"]})

            done_n += len(b_its)
            new_done_n += len(b_its)
            spent = time.time() - t0
            tps = (p1_tok_total + p2_tok_total) / max(spent, 1e-9)
            print(
                f"  [{tag}] {done_n:,} rows (session +{new_done_n:,}) | "
                f"kept {kept_n:,} ({kept_n / max(done_n, 1):.1%}) | "
                f"{spent / max(new_done_n, 1):.2f} s/row | {tps:.0f} tok/s",
                flush=True,
            )
            if new_done_n == len(b_its):
                print("  linear attention:", fast_path_note(), flush=True)
            _flush_ckpt_chunk(force=False)

    buf_items: list[dict[str, Any]] = []
    buf_pics: dict[str, Image.Image] = {}
    for unit in _iter_dataset_stream(
        dataset,
        shard_idx=shard_idx,
        num_shards=num_shards,
        offset=offset,
        limit=limit,
        openimages_split=openimages_split,
        max_side=max_side,
        resumed_ids=resumed_ids,
        held_out_probe_ids=held_out_probe_ids,
        cache_dir=cache_dir,
        cleanup_ephemeral=cleanup_ephemeral,
    ):
        for it, im in unit:
            if it["sample_id"] in resumed_ids:
                continue
            buf_items.append(it)
            buf_pics[it["sample_id"]] = im
        if len(buf_items) >= chunk:
            _process_chunk(buf_items, buf_pics)
            buf_items.clear()
            buf_pics.clear()
    if buf_items:
        _process_chunk(buf_items, buf_pics)
        buf_items.clear()
        buf_pics.clear()

    _flush_ckpt_chunk(force=True)
    del model, processor, depth_est
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Merge chunks deduplicated by sample_id
    seen_merge: set[str] = set()
    with open(rows_path, "w", encoding="utf-8") as out_fh:
        for lf in sorted(set(resumed_files)):
            with open(lf, encoding="utf-8") as in_fh:
                for line in in_fh:
                    line_s = line.strip()
                    if not line_s:
                        continue
                    sid = str(json.loads(line_s)["sample_id"])
                    if sid not in seen_merge:
                        seen_merge.add(sid)
                        out_fh.write(line_s + "\n")

    qa_agg = aggregate_multi_domain_audit(all_rows_for_audit)
    qa_md = format_multi_domain_audit_markdown(qa_agg, title=f"Commercial-Clean High-Res Audit — {tag} ({dataset})")
    with open(os.path.join(run_dir, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(qa_agg, fh, indent=2)
    with open(os.path.join(run_dir, "audit.md"), "w", encoding="utf-8") as fh:
        fh.write(qa_md)

    elapsed_s = time.time() - t0
    summary = {
        "package": __version__,
        "tag": tag,
        "dataset": dataset,
        "license_tier": spec_info["license_tier"],
        "is_edit_pair": is_edit,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "rows_resumed": len(resumed_ids),
        "rows_session_new": new_done_n,
        "rows_done": done_n,
        "kept": kept_n,
        "rejected": dict(reasons),
        "oom": dict(oom),
        "elapsed_s": round(elapsed_s, 1),
        "s_per_row": round(elapsed_s / max(new_done_n, 1), 3) if new_done_n else 0.0,
        "tok_per_s": round((p1_tok_total + p2_tok_total) / max(elapsed_s, 1e-9), 1) if new_done_n else 0.0,
        "env": env,
        "library_notes": LIBRARY_NOTES[-20:],
        "path_in_repo": repo_folder,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\n{qa_md}", flush=True)

    if do_ship:
        commit_url = hub.ship(
            run_dir,
            repo_folder,
            f"Commercial high-res dual-pass extraction {tag} ({dataset}): {kept_n}/{done_n} kept",
            repo=out_repo,
            repo_type=repo_type,
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship {tag} to {out_repo}; local rows remain in {run_dir}")
        print(f"  shipped: {out_repo}/{repo_folder}", flush=True)
    return summary
