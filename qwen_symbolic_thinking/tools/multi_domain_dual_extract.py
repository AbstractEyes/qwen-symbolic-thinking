"""Multi-domain dual-pass Plain Qwen3.5-9B + Lucia 9B v1.2 extractor for lucia-diffusion.

Expands AbstractPhil/qwen-thinking-images beyond COCO-2017 and manifest_v1.5 with six
curated, strictly SFW, high-value visual datasets using ONE loaded Qwen/Qwen3.5-9B +
unmerged Lucia 9B v1.2 (Apache-2.0) PeftModel (`with model.disable_adapter():` — zero
double VRAM):

  1. mega_liminal          (AbstractPhil/mega-liminal: 1,027 unique watermark-free
                            images deduplicated by sha256 from 1,873 files, zero humans)
  2. docci_gap             (Google DOCCI CC BY 4.0: ~11,467 unextracted real photos
                            skipping the 3,000 in manifest_v1.5, preserving official
                            train vs test/qual_dev/qual_test holdouts)
  3. ffhq_adult_gap        (AbstractPhil/diffusion-pretrain-set-ft1 ffhq: ~24,397
                            Age-23+ verified adult faces skipping manifest_v1.5's 2,500;
                            uses `ffhqpos-` namespace and NEVER reads `extra_json`)
  4. deepfashion_adult_gap (AbstractPhil/diffusion-pretrain-set-ft1 deepfashion: ~8,313
                            Age-23+ verified adult fashion photos skipping manifest_v1.5's
                            2,500; NEVER reads `extra_json`)
  5. archdaily_30k         (AbstractPhil/ossaili_archdaily_30k_cropped_captioned-sd-scripts:
                            ~30,300 crisp 1024x1024 architectural interiors/exteriors;
                            photo-only dual-pass — noisy raw .txt never forwarded to VLM)
  6. openimages_ln_val     (OpenImages V6 Validation Localized Narratives, CC BY 2.0/4.0:
                            ~40,656 high-res real-world scenes outside COCO)

Every image receives:
  - Batched aspect-bucketed GPU Depth-Anything-V2-Small (~100 MB, Apache-2.0) depth stats,
    3x3 spatial depth grid, Scharr-derived unit surface normals, and composition/lighting stats.
  - Pass 1 (Plain Qwen3.5-9B, adapter OFF, max_new_tokens=320): domain-aware concrete
    visual grounding (colors, materials, lighting, poses, spatial layout, readable text).
  - Pass 2 (Lucia 9B v1.2, adapter ON, depth="deep", max_new_tokens=896, wordings="v1.1"):
    full symbolic thought chain + caption + color-rich prompt + tags + critique + questions.
  - Quality audit (PROXY richness, STRUCTURAL invariants, and human-caption alignment).
  - Resumable 1,024-row Hub chunk checkpoints compatible with `queue.resumes()`.
"""
from __future__ import annotations

import collections
import gc
import hashlib
import io
import json
import math
import os
import re
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from .. import REPO, __version__, chain, family, hub, prompts
from ..extract import MAX_SIDE, _archive, _extracted, bounded, load_manifest
from ..screen import LIBRARY_NOTES, fast_path_note, generate, preflight
from ..synth import audit
from .coco_gap_dual_extract import DEFAULT_ADAPTER, DEFAULT_MANIFEST, DEFAULT_MODEL, DEFAULT_OUT_REPO, load_dual_pass_vlm
from .coco_gt_comparator import (
    T2I_BANNED_RE,
    _content_words,
    _count_colors,
    _count_lighting_material,
)
from .coco_gt_geometry import DEPTH_MODEL_ID, DepthNormalEstimator, summarize_depth_and_normals

# Upstream dataset locators
FT1_REPO = "AbstractPhil/diffusion-pretrain-set-ft1"
MEGA_LIMINAL_REPO = "AbstractPhil/mega-liminal"
ARCHDAILY_REPO = "AbstractPhil/ossaili_archdaily_30k_cropped_captioned-sd-scripts"
DOCCI_DESC_URL = "https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines"
DOCCI_TAR_URL = "https://storage.googleapis.com/docci/data/docci_images.tar.gz"
OPENIMAGES_LN_VAL_URL = "https://storage.googleapis.com/localized-narratives/annotations/open_images_validation_captions.jsonl"
OPENIMAGES_S3_URL_TMPL = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
DEFAULT_PROBE_IDS_PATH = "rows/lucia_v1_2/held_out_probe_ids.json"
DEFAULT_OUT_PREFIX = "extractions/multi_domain_dual_v1_2"

SUPPORTED_DATASETS: tuple[str, ...] = (
    "mega_liminal",
    "docci_gap",
    "ffhq_adult_gap",
    "deepfashion_adult_gap",
    "archdaily_30k",
    "openimages_ln_val",
)

# Explicit safe column projection for AbstractPhil/diffusion-pretrain-set-ft1.
# Architecturally excludes `extra_json`, `celeb_name_raw`, and `copyright_provenance`.
FORBIDDEN_COLUMNS: frozenset[str] = frozenset({"extra_json", "celeb_name_raw", "copyright_provenance"})
FT1_SAFE_COLUMNS: tuple[str, ...] = (
    "id",
    "source",
    "source_id",
    "image",
    "image_width",
    "image_height",
    "captions_source_json",
    "age_classifier_score",
    "age_classifier_pass",
    "audit",
    "age_flag_pre_json",
)
assert not (set(FT1_SAFE_COLUMNS) & FORBIDDEN_COLUMNS), "FT1_SAFE_COLUMNS must never read audit-only fields"

# Mega-liminal class specificity priority (matches C008 / 2026-09-25_liminal_lora)
MEGA_LIMINAL_CLASS_PRIORITY: tuple[str, ...] = (
    "cityscape",
    "empty mall",
    "movie theatre",
    "parking garage",
    "vanishing point",
    "simulacrum",
    "hand sourced",
    "suburban",
    "landscape",
    "mega liminal",
)

# Strict SFW & Age-23+ text screen (conservative belt-and-suspenders guard)
MINOR_SAFETY_RE = re.compile(
    r"\b("
    r"child|children|kid|kids|baby|babies|toddler|toddlers|infant|infants|"
    r"boy|boys|girl|girls|teen|teenager|teenagers|schoolboy|schoolgirl|schoolchild|"
    r"classroom|playground|kindergarten|newborn|youth|minor|minors|adolescent|"
    r"loli|shota"
    r")\b",
    re.I,
)
NSFW_SAFETY_RE = re.compile(
    r"\b("
    r"nude|naked|lingerie|bikini|underwear|bra|panties|nsfw|erotic|"
    r"topless|cleavage|swimsuit|bathing suit|breast|breasts"
    r")\b",
    re.I,
)

# Dataset metadata registry (license strings, license tiers, default val fractions)
DATASET_SPECS: dict[str, dict[str, Any]] = {
    "mega_liminal": {
        "source": "mega_liminal",
        "group": "scene",
        "license": "web-collected-images (curated liminal research; no humans by design)",
        "license_tier": "non_commercial",
        "use_helper_caption": True,
        "val_fraction": 0.10,
    },
    "docci_gap": {
        "source": "docci",
        "group": "photo",
        "license": "CC BY 4.0 (Google DOCCI images & descriptions)",
        "license_tier": "cc_by",
        "use_helper_caption": True,
        "val_fraction": None,  # uses official Google DOCCI train vs test/qual_dev/qual_test
    },
    "ffhq_adult_gap": {
        "source": "ffhq",
        "group": "portrait",
        "license": "CC BY-NC-SA 4.0 (derived from FFHQ via ft1; Age-23+ verified; non-commercial research)",
        "license_tier": "non_commercial",
        "use_helper_caption": True,
        "val_fraction": 0.04,
    },
    "deepfashion_adult_gap": {
        "source": "deepfashion",
        "group": "fashion",
        "license": "CC BY-NC (DeepFashion via ft1; Age-23+ verified; research only)",
        "license_tier": "non_commercial",
        "use_helper_caption": True,
        "val_fraction": 0.06,
    },
    "archdaily_30k": {
        "source": "archdaily",
        "group": "architecture",
        "license": "research (ArchDaily architecture photography)",
        "license_tier": "non_commercial",
        "use_helper_caption": False,  # raw .txt is repetitive noise; pure photo-only dual-pass
        "val_fraction": 0.033,
    },
    "openimages_ln_val": {
        "source": "openimages_ln",
        "group": "photo",
        "license": "CC BY 2.0 / CC BY 4.0 (OpenImages V6 photos & Google Localized Narratives)",
        "license_tier": "cc_by",
        "use_helper_caption": True,
        "val_fraction": 0.05,
    },
}

# Domain-aware Pass-1 Plain Qwen3.5-9B prompts for maximum concrete visual/color richness
PASS1_PROMPTS: dict[str, str] = {
    "default": (
        "Describe this photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) colors of every garment, object, vehicle, animal, and surface; "
        "(2) materials, textures, and lighting/shadows; (3) exact actions, poses, and facing directions; "
        "(4) spatial layout (foreground, background, left, center, right) and any clearly readable text or signs. "
        "Stick strictly to what is visibly present in the image; never invent unseen objects or remark on the prompt."
    ),
    "ffhq_adult_gap": (
        "Describe this adult portrait photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) hair color, length, texture, and style, plus eye color, facial hair, and skin tone; "
        "(2) facial expression, gaze direction, and head angle; (3) exact colors and materials of any eyewear, "
        "headwear, earrings, jewelry, or visible clothing at the neckline; (4) lighting direction, softness, "
        "shadows, and background colors or blur. Never guess identity or name any person; describe only visible facts."
    ),
    "deepfashion_adult_gap": (
        "Describe this adult fashion photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) every garment type, cut, sleeve/hem length, color, pattern, and fabric texture; "
        "(2) layers, closures, pockets, footwear, and accessories; (3) exact body pose, limb placement, "
        "and facing direction; (4) hair/visible styling and studio backdrop color and lighting. "
        "Stick strictly to visible facts; never invent unseen items or remark on the prompt."
    ),
    "archdaily_30k": (
        "Describe this architectural photograph in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) architectural form, structural geometry, rooflines, arches, openings, and perspective; "
        "(2) exact materials, surface finishes, and colors (concrete, timber, brick, steel, glass, stone, plaster); "
        "(3) interior furnishings, landscaping, or surrounding environment; (4) natural daylight or artificial lighting, "
        "shadows, reflections, and spatial depth from foreground to background. Stick strictly to visible facts."
    ),
    "mega_liminal": (
        "Describe this liminal environment image in concrete, factual visual detail (4 to 6 sentences). "
        "Be exact about: (1) setting, architecture or landscape geometry, perspective, and vanishing points; "
        "(2) exact colors, tones, surface materials, and weathered or smooth textures; "
        "(3) light sources (fluorescent, dusk sky, fog, streetlights, neon, overcast), shadows, and reflections; "
        "(4) framing, foreground-to-background layout, and any visible signs or fixtures. Stick strictly to visible facts."
    ),
}


# ---------------------------------------------------------------------------
# Safety gates, deduplication, and deterministic split helpers
# ---------------------------------------------------------------------------

def text_safety_reason(text: str) -> Optional[str]:
    """Return a rejection tag if text hits minor or NSFW safety lexicons, else None."""
    if not text:
        return None
    if MINOR_SAFETY_RE.search(text):
        return "minor_lexicon"
    if NSFW_SAFETY_RE.search(text):
        return "nsfw_lexicon"
    return None


def passes_age23_gate(row: dict[str, Any], *, min_age: float = 23.0) -> tuple[bool, Optional[str]]:
    """Enforce the Age-23 house rule and SFW text screen on an ft1 photoreal row.

    Requires:
      1. audit == "approved"
      2. age_classifier_pass is True
      3. finite age_classifier_score >= min_age (default 23.0)
      4. empty age_flag_pre_json["high"]
      5. clean source captions under text_safety_reason()
    """
    if str(row.get("audit") or "").strip().lower() != "approved":
        return False, "audit_not_approved"
    if row.get("age_classifier_pass") is not True:
        return False, "age_classifier_not_passed"
    score = row.get("age_classifier_score")
    try:
        score_f = float(score)
    except (TypeError, ValueError):
        return False, "age_score_missing"
    if not math.isfinite(score_f) or score_f < float(min_age):
        return False, "age_below_23"
    raw_pre = row.get("age_flag_pre_json")
    if raw_pre:
        try:
            pre = json.loads(raw_pre) if isinstance(raw_pre, str) else raw_pre
        except (ValueError, TypeError):
            pre = {}
        if isinstance(pre, dict) and pre.get("high"):
            return False, "age_flag_pre_high"
    caps_text = extract_ft1_caption_text(row.get("captions_source_json"))
    why_txt = text_safety_reason(caps_text)
    if why_txt is not None:
        return False, why_txt
    return True, None


def extract_ft1_caption_text(raw_captions_json: Any, *, max_chars: int = 700) -> str:
    """Parse ft1 captions_source_json into a single clean helper string."""
    if not raw_captions_json:
        return ""
    try:
        data = json.loads(raw_captions_json) if isinstance(raw_captions_json, str) else raw_captions_json
    except (ValueError, TypeError):
        return ""
    if not isinstance(data, dict):
        return ""
    parts: list[str] = []
    seen: set[str] = set()
    # Prefer richer descriptive keys in stable order
    preferred = ("llava", "deepfashion_caption", "handwritten", "florence", "blip")
    ordered_keys = [k for k in preferred if k in data] + sorted(k for k in data if k not in preferred)
    for k in ordered_keys:
        v = data.get(k)
        if isinstance(v, str):
            s = " ".join(v.strip().split())
            if s and s.lower() not in seen:
                seen.add(s.lower())
                parts.append(s)
    joined = " ".join(parts)
    return _truncate_clean(joined, max_chars=max_chars)


def _truncate_clean(text: str, *, max_chars: int = 700) -> str:
    s = " ".join((text or "").strip().split())
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_dot = cut.rfind(". ")
    if last_dot >= max_chars // 2:
        return cut[: last_dot + 1].strip()
    last_sp = cut.rfind(" ")
    return (cut[:last_sp] if last_sp > 0 else cut).strip()


def assign_deterministic_split(dataset: str, key: str, val_fraction: float) -> str:
    """Deterministically assign 'val' or 'train' from sha256(dataset:key)."""
    if val_fraction <= 0.0:
        return "train"
    if val_fraction >= 1.0:
        return "val"
    h = hashlib.sha256(f"{dataset}:{key}".encode("utf-8")).digest()
    bucket = int.from_bytes(h[:4], "big") % 10000
    return "val" if bucket < int(round(val_fraction * 10000)) else "train"


def load_covered_source_ids(manifest: Optional[str] = DEFAULT_MANIFEST) -> tuple[dict[str, set[str]], set[str]]:
    """Return ({source: set(str(source_id))}, probe_sample_ids) from manifest_v1.5.jsonl."""
    covered: dict[str, set[str]] = collections.defaultdict(set)
    probe_ids: set[str] = set()
    if not manifest:
        return covered, probe_ids
    rows = load_manifest(manifest)
    for r in rows:
        src = str(r.get("source") or "").lower()
        sid = r.get("source_id")
        if src and sid is not None:
            covered[src].add(str(sid))
        if str(r.get("split") or "").lower() == "probe" and r.get("sample_id"):
            probe_ids.add(str(r["sample_id"]))
    return covered, probe_ids


def load_held_out_probe_ids(
    dataset_repo: str = DEFAULT_OUT_REPO,
    path_in_repo: str = DEFAULT_PROBE_IDS_PATH,
    local_path: Optional[str] = None,
) -> set[str]:
    """Load the official held-out probe sample_id set (e.g. rows/lucia_v1_2/held_out_probe_ids.json)."""
    if local_path:
        with open(local_path, encoding="utf-8") as fh:
            data = json.load(fh)
        return {str(x) for x in data}
    from huggingface_hub import hf_hub_download

    lp = hub.with_retries(
        lambda: hf_hub_download(dataset_repo, path_in_repo, repo_type="dataset", token=hub.token()),
        f"download {path_in_repo}",
    )
    with open(lp, encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(x) for x in data}


def slice_shard(
    items: Sequence[Any],
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
) -> list[Any]:
    """Deterministically slice an ordered list into exact non-overlapping shards."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"invalid shard_idx={shard_idx} for num_shards={num_shards}")
    pool = list(items)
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
# Dataset-specific index builders (clean, deterministic, offline-testable)
# ---------------------------------------------------------------------------

def _mega_liminal_rank(cls_name: str) -> int:
    try:
        return MEGA_LIMINAL_CLASS_PRIORITY.index(cls_name)
    except ValueError:
        return len(MEGA_LIMINAL_CLASS_PRIORITY)


def build_mega_liminal_items(
    metadata_records: Sequence[dict[str, Any]],
    *,
    repo_id: str = MEGA_LIMINAL_REPO,
    val_fraction: float = 0.10,
) -> list[dict[str, Any]]:
    """Deduplicate mega-liminal by sha256 preferring specific class, drop watermarks, stratify val."""
    by_sha: dict[str, dict[str, Any]] = {}
    for rec in metadata_records:
        sha = str(rec.get("sha256") or "").strip()
        if not sha:
            continue
        cls_name = str(rec.get("class") or "mega liminal")
        if sha not in by_sha or _mega_liminal_rank(cls_name) < _mega_liminal_rank(str(by_sha[sha].get("class") or "")):
            by_sha[sha] = rec

    clean = [r for r in by_sha.values() if not r.get("watermark")]
    clean.sort(key=lambda r: (str(r.get("class") or ""), str(r.get("sha256") or "")))

    # Deterministic stratified val split per class (at least 1 val if class has >= 8 items)
    by_cls: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean:
        by_cls[str(r.get("class") or "mega liminal")].append(r)

    val_shas: set[str] = set()
    for cls_name, group in by_cls.items():
        if val_fraction <= 0.0:
            continue
        scored = sorted(
            group,
            key=lambda r: hashlib.sha256(f"mega_liminal:{cls_name}:{r['sha256']}".encode("utf-8")).hexdigest(),
        )
        n_val = max(1, int(round(len(scored) * val_fraction))) if len(scored) >= 8 else 0
        for r in scored[:n_val]:
            val_shas.add(str(r["sha256"]))

    spec = DATASET_SPECS["mega_liminal"]
    items: list[dict[str, Any]] = []
    for r in clean:
        sha = str(r["sha256"])
        fn = str(r["file_name"])
        cap = _truncate_clean(str(r.get("text") or ""), max_chars=700)
        items.append({
            "sample_id": f"megaliminal-{sha[:16]}",
            "dataset": "mega_liminal",
            "source": spec["source"],
            "source_id": sha,
            "split": "val" if sha in val_shas else "train",
            "upstream_split": "train",
            "license": spec["license"],
            "license_tier": spec["license_tier"],
            "group": spec["group"],
            "human_captions": [cap] if cap else [],
            "use_helper_caption": bool(spec["use_helper_caption"] and cap),
            "metadata": {
                "class": str(r.get("class") or ""),
                "medium": str(r.get("medium") or ""),
                "width": r.get("width"),
                "height": r.get("height"),
                "sha256": sha,
                "file_name": fn,
            },
            "image_spec": {
                "kind": "hf_file",
                "repo": repo_id,
                "repo_type": "dataset",
                "path": f"data/{fn}",
            },
        })
    items.sort(key=lambda x: x["sample_id"])
    return items


def build_docci_gap_items(
    desc_records: Sequence[dict[str, Any]],
    covered_docci_ids: set[str],
    *,
    docci_split_group: str = "all",
    apply_safety_screen: bool = True,
) -> list[dict[str, Any]]:
    """Build exact unextracted DOCCI gap items preserving official train vs test/qual holdouts.

    docci_split_group:
      - "all": all gap rows (train + test + qual_dev + qual_test)
      - "train": official train split only
      - "val": official held-out test + qual_dev + qual_test splits only
    """
    if docci_split_group not in ("all", "train", "val"):
        raise ValueError(f"invalid docci_split_group={docci_split_group!r}")
    spec = DATASET_SPECS["docci_gap"]
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rec in desc_records:
        ex_id = str(rec.get("example_id") or "").strip()
        if not ex_id or ex_id in covered_docci_ids or ex_id in seen:
            continue
        seen.add(ex_id)
        up_split = str(rec.get("split") or "train").strip()
        norm_split = "train" if up_split == "train" else "val"
        if docci_split_group != "all" and norm_split != docci_split_group:
            continue
        desc = " ".join(str(rec.get("description") or "").strip().split())
        if apply_safety_screen and text_safety_reason(desc) is not None:
            continue
        img_file = str(rec.get("image_file") or f"{ex_id}.jpg")
        items.append({
            "sample_id": f"docci-{ex_id}",
            "dataset": "docci_gap",
            "source": spec["source"],
            "source_id": ex_id,
            "split": norm_split,
            "upstream_split": up_split,
            "license": spec["license"],
            "license_tier": spec["license_tier"],
            "group": spec["group"],
            "human_captions": [desc] if desc else [],
            "use_helper_caption": bool(spec["use_helper_caption"] and desc),
            "metadata": {
                "example_id": ex_id,
                "upstream_split": up_split,
                "image_file": img_file,
            },
            "image_spec": {
                "kind": "url_archive",
                "archive_url": DOCCI_TAR_URL,
                "member": f"images/{img_file}",
                "example_id": ex_id,
            },
        })
    items.sort(key=lambda x: x["sample_id"])
    return items


def build_openimages_ln_items(
    ln_records: Sequence[dict[str, Any]],
    *,
    oi_split: str = "validation",
    val_fraction: float = 0.05,
    apply_safety_screen: bool = True,
) -> list[dict[str, Any]]:
    """Build clean deduplicated OpenImages V6 Localized Narratives items."""
    by_img: dict[str, list[str]] = collections.defaultdict(list)
    for rec in ln_records:
        iid = str(rec.get("image_id") or "").strip()
        cap = " ".join(str(rec.get("caption") or "").strip().split())
        if iid and cap:
            by_img[iid].append(cap)

    spec = DATASET_SPECS["openimages_ln_val"]
    items: list[dict[str, Any]] = []
    for iid in sorted(by_img.keys()):
        caps = by_img[iid]
        joined = " ".join(caps)
        if apply_safety_screen and text_safety_reason(joined) is not None:
            continue
        split = assign_deterministic_split("openimages_ln_val", iid, val_fraction)
        items.append({
            "sample_id": f"openimages-{oi_split[:3]}-{iid}",
            "dataset": "openimages_ln_val",
            "source": spec["source"],
            "source_id": iid,
            "split": split,
            "upstream_split": oi_split,
            "license": spec["license"],
            "license_tier": spec["license_tier"],
            "group": spec["group"],
            "human_captions": caps,
            "use_helper_caption": bool(spec["use_helper_caption"] and caps),
            "metadata": {
                "image_id": iid,
                "oi_split": oi_split,
                "num_narratives": len(caps),
            },
            "image_spec": {
                "kind": "url",
                "urls": [OPENIMAGES_S3_URL_TMPL.format(split=oi_split, image_id=iid)],
            },
        })
    return items


def iter_ft1_parquet_items(
    parquet_paths: Sequence[tuple[str, str]],
    *,
    dataset: str,
    covered_source_ids: set[str],
    min_age: float = 23.0,
    max_side: int = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    repo_id: str = FT1_REPO,
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Stream Age-23+ verified, deduplicated items & decoded PIL images from ft1 parquet shards.

    Each element of `parquet_paths` is `(remote_path_in_repo, local_file_path)`.
    Reads ONLY `FT1_SAFE_COLUMNS` — architecturally never touches `extra_json` or `celeb_name_raw`.
    """
    import pyarrow.parquet as pq
    from PIL import Image

    if dataset not in ("ffhq_adult_gap", "deepfashion_adult_gap"):
        raise ValueError(f"unsupported ft1 dataset={dataset!r}")
    spec = DATASET_SPECS[dataset]
    id_prefix = "ffhqpos" if dataset == "ffhq_adult_gap" else "deepfashion"
    skip = resumed_ids or set()
    seen_sids: set[str] = set()

    for remote_path, local_path in parquet_paths:
        pf = pq.ParquetFile(local_path)
        schema_cols = set(pf.schema_arrow.names)
        read_cols = [c for c in FT1_SAFE_COLUMNS if c in schema_cols]
        assert not (set(read_cols) & FORBIDDEN_COLUMNS), "forbidden audit column requested!"
        row_offset = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=read_cols)
            rows = tbl.to_pylist()
            for local_i, r in enumerate(rows):
                global_i = row_offset + local_i
                sid = str(r.get("source_id") or "").strip()
                if not sid or sid in covered_source_ids or sid in seen_sids:
                    continue
                ok, _why = passes_age23_gate(r, min_age=min_age)
                if not ok:
                    continue
                seen_sids.add(sid)
                sample_id = f"{id_prefix}-{sid}"
                if sample_id in skip:
                    continue
                cell = r.get("image")
                img_bytes = cell.get("bytes") if isinstance(cell, dict) else cell
                if not img_bytes:
                    continue
                try:
                    im = bounded(Image.open(io.BytesIO(img_bytes)).convert("RGB"), max_side)
                except Exception:
                    continue
                cap = extract_ft1_caption_text(r.get("captions_source_json"), max_chars=700)
                split = assign_deterministic_split(dataset, sid, float(spec["val_fraction"]))
                item = {
                    "sample_id": sample_id,
                    "dataset": dataset,
                    "source": spec["source"],
                    "source_id": sid,
                    "split": split,
                    "upstream_split": "train",
                    "license": spec["license"],
                    "license_tier": spec["license_tier"],
                    "group": spec["group"],
                    "human_captions": [cap] if cap else [],
                    "use_helper_caption": bool(spec["use_helper_caption"] and cap),
                    "metadata": {
                        "ft1_id": str(r.get("id") or ""),
                        "width": r.get("image_width"),
                        "height": r.get("image_height"),
                        "age_classifier_score": round(float(r["age_classifier_score"]), 3),
                        "age_classifier_pass": True,
                    },
                    "image_spec": {
                        "kind": "hf_parquet",
                        "repo": repo_id,
                        "repo_type": "dataset",
                        "path": remote_path,
                        "row_index": global_i,
                        "column": "image",
                    },
                }
                yield item, im
            row_offset += len(rows)


def iter_archdaily_zip_items(
    zip_paths: Sequence[tuple[str, str]],
    *,
    max_side: int = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    apply_safety_screen: bool = True,
    repo_id: str = ARCHDAILY_REPO,
) -> Iterator[tuple[dict[str, Any], Any]]:
    """Stream clean 1024x1024 ArchDaily images from zip shards (photo-only; raw .txt used only for safety)."""
    from PIL import Image

    spec = DATASET_SPECS["archdaily_30k"]
    skip = resumed_ids or set()
    img_exts = (".jpg", ".jpeg", ".png", ".webp")

    for remote_path, local_path in zip_paths:
        z_stem = os.path.splitext(os.path.basename(remote_path))[0]
        with zipfile.ZipFile(local_path) as zf:
            names = set(zf.namelist())
            img_names = sorted(n for n in names if n.lower().endswith(img_exts) and not n.startswith("__MACOSX"))
            for member in img_names:
                stem = os.path.splitext(os.path.basename(member))[0]
                sample_id = f"archdaily-{z_stem}-{stem}"
                if sample_id in skip:
                    continue
                txt_member = os.path.splitext(member)[0] + ".txt"
                if apply_safety_screen and txt_member in names:
                    try:
                        raw_txt = zf.read(txt_member).decode("utf-8", errors="replace")
                    except Exception:
                        raw_txt = ""
                    if text_safety_reason(raw_txt) is not None:
                        continue
                try:
                    raw_bytes = zf.read(member)
                    with Image.open(io.BytesIO(raw_bytes)) as im0:
                        orig_w, orig_h = im0.size
                        im = bounded(im0.convert("RGB"), max_side)
                except Exception:
                    continue
                split = assign_deterministic_split("archdaily_30k", f"{z_stem}/{stem}", float(spec["val_fraction"]))
                item = {
                    "sample_id": sample_id,
                    "dataset": "archdaily_30k",
                    "source": spec["source"],
                    "source_id": f"{z_stem}/{stem}",
                    "split": split,
                    "upstream_split": "train",
                    "license": spec["license"],
                    "license_tier": spec["license_tier"],
                    "group": spec["group"],
                    "human_captions": [],  # never forward repetitive raw ArchDaily .txt into VLM
                    "use_helper_caption": False,
                    "metadata": {
                        "zip_path": remote_path,
                        "member": member,
                        "width": orig_w,
                        "height": orig_h,
                    },
                    "image_spec": {
                        "kind": "zip_member",
                        "repo": repo_id,
                        "repo_type": "dataset",
                        "path": remote_path,
                        "member": member,
                    },
                }
                yield item, im


# ---------------------------------------------------------------------------
# Generic geometry (Depth-Anything-V2 + normals + 3x3 depth grid + luminance)
# ---------------------------------------------------------------------------

def build_generic_geometry_summary(
    image: Any,
    *,
    depth_01: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Build compact scene geometry & visual composition statistics for any image."""
    comp: dict[str, Any] = {}
    if image is not None:
        w, h = image.size
        comp["width"] = int(w)
        comp["height"] = int(h)
        comp["aspect_ratio"] = round(w / max(h, 1), 4)
        gray = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
        mean_l = float(gray.mean())
        std_l = float(gray.std())
        left = gray[:, :32]
        right = np.fliplr(gray[:, 32:])
        top = gray[:32, :]
        bot = np.flipud(gray[32:, :])

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            ac, bc = a - a.mean(), b - b.mean()
            denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
            return float((ac * bc).sum() / denom) if denom > 1e-6 else 0.0

        sv = _corr(left, right)
        sh = _corr(top, bot)
        axis = "vertical" if sv >= 0.80 and sv >= sh else ("horizontal" if sh >= 0.80 else "none")
        comp.update({
            "mean_luminance": round(mean_l, 4),
            "contrast_std": round(std_l, 4),
            "lighting_key": "low_key" if mean_l < 0.32 else ("high_key" if mean_l > 0.68 else "mid_key"),
            "symmetry_v": round(sv, 4),
            "symmetry_h": round(sh, 4),
            "symmetry_axis": axis,
        })

    depth_summary = None
    normal_summary = None
    depth_grid_3x3 = None
    if depth_01 is not None and normals is not None:
        depth_summary, normal_summary = summarize_depth_and_normals(depth_01, normals)
        H, W = depth_01.shape
        grid: list[list[float]] = []
        for r in range(3):
            y0, y1 = (H * r) // 3, (H * (r + 1)) // 3
            row_vals: list[float] = []
            for c in range(3):
                x0, x1 = (W * c) // 3, (W * (c + 1)) // 3
                patch = depth_01[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
                row_vals.append(round(float(np.median(patch)), 4))
            grid.append(row_vals)
        depth_grid_3x3 = grid

    return {
        "composition": comp,
        "depth_summary": depth_summary,
        "normal_summary": normal_summary,
        "depth_grid_3x3": depth_grid_3x3,
    }


# ---------------------------------------------------------------------------
# Prompt builders & quality comparator
# ---------------------------------------------------------------------------

def build_pass1_prompt(dataset: str) -> str:
    """Select domain-tailored concrete visual Pass-1 prompt for Plain Qwen3.5-9B."""
    return PASS1_PROMPTS.get(dataset, PASS1_PROMPTS["default"])


def build_pass2_prompt(
    depth: str,
    pass1_text: str,
    item: dict[str, Any],
    *,
    photo_only: bool = False,
) -> tuple[str, dict[str, str]]:
    """Build Pass-2 Lucia 9B v1.2 prompt combining trained ask + Pass-1 notes + optional clean caption."""
    ask = prompts.full(depth)
    helpers: dict[str, str] = {}
    p1_clean = (pass1_text or "").strip()
    if p1_clean and not p1_clean.startswith("<error "):
        helpers["visual_notes"] = p1_clean
        ask += f"\nHelper visual notes: {p1_clean}"
    if (not photo_only) and item.get("use_helper_caption") and item.get("human_captions"):
        hc = _truncate_clean(" ".join(c for c in item["human_captions"] if c), max_chars=700)
        if hc:
            helpers["caption"] = hc
            ask += f"\nHelper caption: {hc}"
    return ask, helpers


def score_multi_domain_row(
    text: str,
    human_captions: Sequence[str],
    *,
    parsed: Optional[dict[str, Any]] = None,
    chain_scores: Optional[dict[str, Any]] = None,
    rejected: Optional[str] = None,
    pass1_text: Optional[str] = None,
    expected_depth: Optional[str] = "deep",
) -> dict[str, Any]:
    """Score one dual-pass output on PROXY richness, STRUCTURAL invariants, and human-caption alignment."""
    wordings = (parsed or {}).get("wordings") or {}
    caption_line = str(wordings.get("caption") or "")
    prompt_line = str(wordings.get("prompt") or "")
    tags_line = str(wordings.get("tags") or "")
    critique_line = str(wordings.get("critique") or "")

    # Human caption alignment (where clean source/human captions exist)
    human_joined = " ".join(c for c in (human_captions or []) if c)
    h_words = _content_words(human_joined)
    p_words = _content_words(caption_line or prompt_line or text)
    if h_words and p_words:
        inter = len(h_words & p_words)
        h_said = round(inter / len(h_words), 4)
        h_backed = round(inter / len(p_words), 4)
        h_f1 = round(2 * h_said * h_backed / (h_said + h_backed), 4) if (h_said + h_backed) > 0 else 0.0
    else:
        h_said = h_backed = h_f1 = None

    c_all = _count_colors(text)
    c_cap = _count_colors(caption_line)
    c_prompt = _count_colors(prompt_line)
    c_pass1 = _count_colors(pass1_text) if pass1_text else None
    color_retention = (
        round(min(1.0, max(c_prompt, c_cap, c_all) / c_pass1), 4)
        if (c_pass1 is not None and c_pass1 > 0)
        else None
    )
    prompt_color_retention = (
        round(min(1.0, c_prompt / c_pass1), 4)
        if (c_pass1 is not None and c_pass1 > 0 and prompt_line)
        else None
    )
    lm_count = _count_lighting_material(text)
    t2i_clean = not bool(T2I_BANNED_RE.search(prompt_line or caption_line))

    cs = chain_scores or {}
    structural = {
        "schema_ok": bool(rejected is None and (cs.get("full_ok", True) if parsed is not None else bool(text.strip()))),
        "rejected_reason": rejected,
        "has_caption": bool(caption_line.strip()),
        "has_prompt": bool(prompt_line.strip()),
        "has_tags": bool(tags_line.strip()),
        "has_critique": bool(critique_line.strip()),
        "critique_expected": expected_depth == "deep",
        "zero_remarks": int(cs.get("remark_hits", 0)) == 0,
        "zero_definitions": int(cs.get("gloss_hits", 0)) == 0,
        "word_count": len(re.findall(r"\S+", text or "")),
    }

    return {
        "alignment": {
            "human_caption_said": h_said,
            "human_caption_backed": h_backed,
            "human_caption_f1": h_f1,
        },
        "proxy": {
            "color_count_all": c_all,
            "color_count_caption": c_cap,
            "color_count_prompt": c_prompt,
            "color_count_pass1": c_pass1,
            "color_retention_vs_pass1": color_retention,
            "prompt_color_retention_vs_pass1": prompt_color_retention,
            "lighting_material_count": lm_count,
            "t2i_vocab_clean": t2i_clean,
        },
        "structural": structural,
    }


def _mean_non_null(vals: Sequence[Any]) -> Optional[float]:
    nums = [float(v) for v in vals if v is not None]
    return round(sum(nums) / len(nums), 4) if nums else None


def aggregate_multi_domain_audit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate quality, richness, and structural metrics across a shard or split."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "pass1_qwen": {}, "pass2_lucia": {}}

    def _agg(key: str) -> dict[str, Any]:
        comps = [r["quality_audit"][key] for r in rows if r.get("quality_audit") and r["quality_audit"].get(key)]
        if not comps:
            return {}
        align_keys = ("human_caption_said", "human_caption_backed", "human_caption_f1")
        proxy_keys = (
            "color_count_all", "color_count_caption", "color_count_prompt",
            "color_retention_vs_pass1", "prompt_color_retention_vs_pass1",
            "lighting_material_count", "t2i_vocab_clean",
        )
        struct_keys = (
            "schema_ok", "has_caption", "has_prompt", "has_tags",
            "has_critique", "zero_remarks", "zero_definitions", "word_count",
        )
        return {
            "n": len(comps),
            "alignment": {k: _mean_non_null([c["alignment"].get(k) for c in comps]) for k in align_keys},
            "proxy": {k: _mean_non_null([c["proxy"].get(k) for c in comps]) for k in proxy_keys},
            "structural": {k: _mean_non_null([c["structural"].get(k) for c in comps]) for k in struct_keys},
            "deep_with_critique": sum(1 for c in comps if c["structural"].get("critique_expected") and c["structural"].get("has_critique")),
            "deep_expected": sum(1 for c in comps if c["structural"].get("critique_expected")),
        }

    return {
        "n": n,
        "pass1_qwen": _agg("pass1_qwen"),
        "pass2_lucia": _agg("pass2_lucia"),
    }


def format_multi_domain_audit_markdown(audit_data: dict[str, Any], *, title: str = "Multi-Domain Dual-Pass Audit") -> str:
    """Format a compact Markdown audit table for shard & split summaries."""
    p1 = audit_data.get("pass1_qwen") or {}
    p2 = audit_data.get("pass2_lucia") or {}
    a1, a2 = p1.get("alignment") or {}, p2.get("alignment") or {}
    px1, px2 = p1.get("proxy") or {}, p2.get("proxy") or {}
    st2 = p2.get("structural") or {}

    def _pct(v: Any) -> str:
        return "n/a" if v is None else f"{float(v) * 100:.2f}%"

    def _num(v: Any) -> str:
        return "n/a" if v is None else f"{float(v):.3f}"

    lines = [
        f"# {title}",
        "",
        f"- **Images audited**: `{audit_data.get('n', 0):,}`",
        "",
        "## PROXY Richness & Human-Caption Alignment",
        "",
        "| Metric | Pass 1 (Plain Qwen3.5-9B) | Pass 2 (Lucia 9B v1.2) |",
        "|---|---:|---:|",
        f"| Colors per Full Output | {_num(px1.get('color_count_all'))} | {_num(px2.get('color_count_all'))} |",
        f"| Colors in `caption:` Line | {_num(px1.get('color_count_caption'))} | {_num(px2.get('color_count_caption'))} |",
        f"| Colors in `prompt:` Line | {_num(px1.get('color_count_prompt'))} | {_num(px2.get('color_count_prompt'))} |",
        f"| Color Retention vs Pass 1 (All) | n/a | {_pct(px2.get('color_retention_vs_pass1'))} |",
        f"| Color Retention vs Pass 1 (`prompt:`) | n/a | {_pct(px2.get('prompt_color_retention_vs_pass1'))} |",
        f"| Lighting / Material Descriptors | {_num(px1.get('lighting_material_count'))} | {_num(px2.get('lighting_material_count'))} |",
        f"| T2I Vocab Clean (`prompt:`) | {_pct(px1.get('t2i_vocab_clean'))} | {_pct(px2.get('t2i_vocab_clean'))} |",
        f"| Human Caption Recall (said) | {_pct(a1.get('human_caption_said'))} | {_pct(a2.get('human_caption_said'))} |",
        f"| Human Caption Precision (backed) | {_pct(a1.get('human_caption_backed'))} | {_pct(a2.get('human_caption_backed'))} |",
        f"| Human Caption F1 | {_pct(a1.get('human_caption_f1'))} | {_pct(a2.get('human_caption_f1'))} |",
        "",
        "## STRUCTURAL Invariants (Pass 2 Lucia 9B v1.2)",
        "",
        f"- **Schema valid (`full_ok` & accepted)**: `{_pct(st2.get('schema_ok'))}`",
        f"- **Has `prompt:` line**: `{_pct(st2.get('has_prompt'))}` | **Has `tags:`**: `{_pct(st2.get('has_tags'))}`",
        f"- **Deep rows with accepted `critique:`**: `{p2.get('deep_with_critique', 0):,} / {p2.get('deep_expected', 0):,}`",
        f"- **Mean words per Pass-2 output**: `{_num(st2.get('word_count'))}` | **Zero task remarks**: `{_pct(st2.get('zero_remarks'))}`",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Image fetchers for URL / HF-file / DOCCI-tar datasets
# ---------------------------------------------------------------------------

def ensure_docci_assets(cache_dir: str) -> tuple[str, str]:
    """Download DOCCI descriptions jsonlines and extract docci_images.tar.gz once into cache_dir."""
    import requests

    os.makedirs(cache_dir, exist_ok=True)
    desc_path = os.path.join(cache_dir, "docci_descriptions.jsonlines")
    if not (os.path.isfile(desc_path) and os.path.getsize(desc_path) > 1000):
        tmp = desc_path + ".part"
        r = requests.get(DOCCI_DESC_URL, timeout=60)
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            fh.write(r.content)
        os.replace(tmp, desc_path)
    tar_local = _archive(DOCCI_TAR_URL, cache_dir)
    img_dir = _extracted(tar_local)
    return desc_path, img_dir


def _ensure_openimages_ln_jsonl(cache_dir: str) -> str:
    import requests

    os.makedirs(cache_dir, exist_ok=True)
    local = os.path.join(cache_dir, "open_images_validation_captions.jsonl")
    if not (os.path.isfile(local) and os.path.getsize(local) > 1000):
        tmp = local + ".part"
        r = requests.get(OPENIMAGES_LN_VAL_URL, timeout=60)
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            fh.write(r.content)
        os.replace(tmp, local)
    return local


def _fetch_item_images_batch(
    items: Sequence[dict[str, Any]],
    *,
    cache_dir: str,
    docci_img_dir: Optional[str] = None,
    max_side: int = MAX_SIDE,
    workers: int = 24,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Fetch a chunk of images for mega_liminal, docci_gap, or openimages_ln_val."""
    from huggingface_hub import hf_hub_download
    from PIL import Image
    import requests

    os.makedirs(cache_dir, exist_ok=True)
    tok = hub.token()

    def _one(it: dict[str, Any]):
        sid = it["sample_id"]
        spec = it["image_spec"]
        kind = spec["kind"]
        if kind == "url_archive" and docci_img_dir:
            p = os.path.join(docci_img_dir, spec["member"])
            if not os.path.isfile(p):
                p2 = os.path.join(docci_img_dir, os.path.basename(spec["member"]))
                p = p2 if os.path.isfile(p2) else p
            try:
                with Image.open(p) as im:
                    return sid, bounded(im.convert("RGB"), max_side), None
            except Exception as e:
                return sid, None, f"docci decode: {type(e).__name__}: {e}"
        if kind == "hf_file":
            try:
                lp = hub.with_retries(
                    lambda: hf_hub_download(spec["repo"], spec["path"], repo_type=spec.get("repo_type", "dataset"), token=tok),
                    f"download {spec['path']}",
                )
                with Image.open(lp) as im:
                    return sid, bounded(im.convert("RGB"), max_side), None
            except Exception as e:
                return sid, None, f"hf_file: {type(e).__name__}: {str(e)[:120]}"
        if kind == "url":
            cached = os.path.join(cache_dir, f"{sid}.jpg")
            if os.path.isfile(cached) and os.path.getsize(cached) > 256:
                try:
                    with Image.open(cached) as im:
                        return sid, bounded(im.convert("RGB"), max_side), None
                except Exception:
                    try:
                        os.remove(cached)
                    except OSError:
                        pass
            last_err = "no url"
            for url in spec.get("urls") or []:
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
                            return sid, im, None
                        last_err = f"HTTP {r.status_code}"
                    except Exception as e:
                        last_err = f"{type(e).__name__}: {str(e)[:120]}"
                    if attempt < 2:
                        time.sleep(0.5 * (attempt + 1))
            return sid, None, last_err
        return sid, None, f"unsupported image_spec kind {kind!r}"

    imgs: dict[str, Any] = {}
    fails: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sid, im, err in pool.map(_one, items):
            if im is not None:
                imgs[sid] = im
            else:
                fails[sid] = err or "unknown"
    return imgs, fails


# ---------------------------------------------------------------------------
# Incremental Hub chunk checkpointing & resume helpers (keyed by sample_id)
# ---------------------------------------------------------------------------

def _load_resumed_hub_chunks(
    out_repo: str,
    repo_type: str,
    repo_folder: str,
    local_chunks_dir: str,
) -> tuple[set[str], list[str], int]:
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
    done_ids: set[str] = set()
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
                done_ids.add(str(r["sample_id"]))
                dst_f.write(line_s + "\n")
        local_files.append(dst)
    return done_ids, local_files, len(files)


def _upload_chunk_checkpoint(
    local_chunk_path: str,
    repo_folder: str,
    out_repo: str,
    repo_type: str,
) -> None:
    """Ship a completed checkpoint chunk immediately so a cut Colab session never loses work."""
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
# Queue builder for the canonical 19-step multi-domain Lucia 9B v1.2 campaign
# ---------------------------------------------------------------------------

def build_multi_domain_queue(
    *,
    needs: str = "0.1.83",
    batch: int = 48,
    depth_batch: int = 64,
    checkpoint_every: int = 1024,
) -> list[dict[str, Any]]:
    """Build the canonical 19-step resumable Hub queue for multi-domain dual-pass extraction."""
    base_args: dict[str, Any] = {
        "manifest": DEFAULT_MANIFEST,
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
        "min_age": 23.0,
        "pass1_max_new_tokens": 320,
        "pass2_max_new_tokens": 896,
        "out_repo": DEFAULT_OUT_REPO,
        "repo_type": "dataset",
        "out_prefix": DEFAULT_OUT_PREFIX,
        "cache_dir": "/content/multi_domain_cache",
        "do_ship": True,
    }

    def _spec(name: str, extra_args: dict[str, Any], waits: Optional[list[str]] = None) -> dict[str, Any]:
        s: dict[str, Any] = {
            "name": name,
            "kind": "tool",
            "needs": needs,
            "tool": {
                "module": "multi_domain_dual_extract",
                "args": {**base_args, **extra_args},
            },
        }
        if waits:
            s["waits_for_runs"] = waits
        return s

    specs: list[dict[str, Any]] = [
        # Gate 0: 64-row DOCCI val live smoke (~60s)
        _spec(
            "MD12_smoke_64",
            {"dataset": "docci_gap", "docci_split_group": "val", "offset": 0, "limit": 64},
        ),
        # Tier 1: Mega-Liminal (1,027) + DOCCI gap (4,075 val + 7,392 train = 11,467)
        _spec("MD12_mega_liminal", {"dataset": "mega_liminal"}, waits=["MD12_smoke_64"]),
        _spec(
            "MD12_docci_val",
            {"dataset": "docci_gap", "docci_split_group": "val", "offset": 64, "limit": None},
            waits=["MD12_smoke_64"],
        ),
        _spec(
            "MD12_docci_train",
            {"dataset": "docci_gap", "docci_split_group": "train"},
            waits=["MD12_smoke_64"],
        ),
    ]

    # Tier 2: FFHQ Age-23+ gap (4 shards of 4 parquets each, ~24,397 rows) + DeepFashion Age-23+ gap (~8,313 rows)
    for si in range(4):
        specs.append(
            _spec(
                f"MD12_ffhq_{si:02d}",
                {"dataset": "ffhq_adult_gap", "shard_idx": si, "num_shards": 4},
                waits=["MD12_smoke_64"],
            )
        )
    specs.append(
        _spec(
            "MD12_deepfashion",
            {"dataset": "deepfashion_adult_gap", "shard_idx": 0, "num_shards": 1},
            waits=["MD12_smoke_64"],
        )
    )

    # Tier 3A: ArchDaily 30K 1024x1024 architecture (4 shards of 7-8 zips each, ~30,300 rows, photo-only)
    for si in range(4):
        specs.append(
            _spec(
                f"MD12_archdaily_{si:02d}",
                {"dataset": "archdaily_30k", "shard_idx": si, "num_shards": 4, "photo_only": True},
                waits=["MD12_smoke_64"],
            )
        )

    # Tier 3B: OpenImages V6 Validation Localized Narratives (5 shards, 40,656 CC BY 2.0/4.0 rows)
    for si in range(5):
        specs.append(
            _spec(
                f"MD12_openimages_{si:02d}",
                {"dataset": "openimages_ln_val", "shard_idx": si, "num_shards": 5},
                waits=["MD12_smoke_64"],
            )
        )

    all_extract_names = [s["name"] for s in specs]
    specs.append({
        "name": "BuildMultiDomainSplit_v1_2",
        "kind": "tool",
        "needs": needs,
        "waits_for_runs": all_extract_names,
        "tool": {
            "module": "multi_domain_build_split",
            "args": {
                "dataset_repo": DEFAULT_OUT_REPO,
                "prefix": f"{DEFAULT_OUT_PREFIX}/",
                "split_folder": "rows/multi_domain_lucia_v1_2",
                "manifest": DEFAULT_MANIFEST,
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
    dataset: str = "docci_gap",
    shard_idx: int = 0,
    num_shards: int = 1,
    offset: int = 0,
    limit: Optional[int] = None,
    docci_split_group: str = "all",
    photo_only: bool = False,
    min_age: float = 23.0,
    manifest: str = DEFAULT_MANIFEST,
    cache_dir: str = "/content/multi_domain_cache",
    model_id: str = DEFAULT_MODEL,
    adapter: str = DEFAULT_ADAPTER,
    adapter_subfolder: Optional[str] = None,
    depth_model_id: Optional[str] = DEPTH_MODEL_ID,
    depth_mode: str = "deep",
    wordings: str = "v1.1",
    batch: int = 48,
    depth_batch: int = 64,
    chunk: int = 512,
    checkpoint_every: int = 1024,
    resume_from_hub: bool = True,
    max_side: int = MAX_SIDE,
    pass1_max_new_tokens: int = 320,
    pass2_max_new_tokens: int = 896,
    out_dir: str = "multi_domain_runs",
    out_repo: str = DEFAULT_OUT_REPO,
    repo_type: str = "dataset",
    out_prefix: str = DEFAULT_OUT_PREFIX,
    do_ship: bool = True,
    tag: str = "MD12",
    repo: str = REPO,
) -> dict[str, Any]:
    """Run dual-pass Plain Qwen3.5-9B + Lucia 9B v1.2 extraction for one dataset shard.

    Compatible with qwen_symbolic_thinking.queue `kind="tool"` dispatch and
    `queue.resumes()` automatic restart on cut Colab sessions.
    """
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"unsupported dataset={dataset!r}; expected one of {SUPPORTED_DATASETS}")

    env = preflight()
    covered_by_src, manifest_probe_ids = load_covered_source_ids(manifest)
    held_out_probe_ids = set(manifest_probe_ids)
    try:
        held_out_probe_ids |= load_held_out_probe_ids(out_repo)
    except Exception:
        pass

    repo_folder = f"{out_prefix.strip('/')}/{tag}"
    run_dir = os.path.join(out_dir, tag)
    chunks_dir = os.path.join(run_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    rows_path = os.path.join(run_dir, "rows.jsonl")
    missing_path = os.path.join(run_dir, "missing.jsonl")

    resumed_ids: set[str] = set()
    resumed_files: list[str] = []
    next_ckpt_idx = 0
    if do_ship and resume_from_hub:
        resumed_ids, resumed_files, next_ckpt_idx = _load_resumed_hub_chunks(
            out_repo, repo_type, repo_folder, chunks_dir
        )

    # Prepare dataset-specific stream of (item_dict, pil_image) chunks
    streaming_mode = dataset in ("ffhq_adult_gap", "deepfashion_adult_gap", "archdaily_30k")
    selected_items: list[dict[str, Any]] = []
    docci_img_dir: Optional[str] = None
    stream_pairs_iter: Optional[Iterator[tuple[dict[str, Any], Any]]] = None

    if dataset == "mega_liminal":
        meta_local = hub.with_retries(
            lambda: hf_hub_download(MEGA_LIMINAL_REPO, "data/metadata.jsonl", repo_type="dataset", token=hub.token()),
            "download mega-liminal metadata",
        )
        with open(meta_local, encoding="utf-8") as fh:
            meta_recs = [json.loads(l) for l in fh if l.strip()]
        all_items = build_mega_liminal_items(meta_recs)
        selected_items = slice_shard(all_items, shard_idx=shard_idx, num_shards=num_shards, offset=offset, limit=limit)
    elif dataset == "docci_gap":
        desc_path, docci_img_dir = ensure_docci_assets(os.path.join(cache_dir, "docci"))
        with open(desc_path, encoding="utf-8") as fh:
            desc_recs = [json.loads(l) for l in fh if l.strip()]
        all_items = build_docci_gap_items(
            desc_recs,
            covered_by_src.get("docci", set()),
            docci_split_group=docci_split_group,
        )
        selected_items = slice_shard(all_items, shard_idx=shard_idx, num_shards=num_shards, offset=offset, limit=limit)
    elif dataset == "openimages_ln_val":
        ln_path = _ensure_openimages_ln_jsonl(os.path.join(cache_dir, "openimages"))
        with open(ln_path, encoding="utf-8") as fh:
            ln_recs = [json.loads(l) for l in fh if l.strip()]
        all_items = build_openimages_ln_items(ln_recs)
        selected_items = slice_shard(all_items, shard_idx=shard_idx, num_shards=num_shards, offset=offset, limit=limit)
    elif dataset in ("ffhq_adult_gap", "deepfashion_adult_gap"):
        sub = "ffhq" if dataset == "ffhq_adult_gap" else "deepfashion"
        api = HfApi(token=hub.token())
        all_pqs = sorted(
            f for f in hub.with_retries(lambda: api.list_repo_files(FT1_REPO, repo_type="dataset"), f"list {FT1_REPO}")
            if f.startswith(f"data/{sub}/") and f.endswith(".parquet")
        )
        shard_pqs = slice_shard(all_pqs, shard_idx=shard_idx, num_shards=num_shards)

        def _ft1_stream() -> Iterator[tuple[dict[str, Any], Any]]:
            emitted = 0
            skipped_off = 0
            for rf in shard_pqs:
                lp = hub.with_retries(
                    lambda rf=rf: hf_hub_download(FT1_REPO, rf, repo_type="dataset", token=hub.token()),
                    f"download {rf}",
                )
                for it, im in iter_ft1_parquet_items(
                    [(rf, lp)],
                    dataset=dataset,
                    covered_source_ids=covered_by_src.get(sub, set()),
                    min_age=min_age,
                    max_side=max_side,
                    resumed_ids=resumed_ids,
                ):
                    if it["sample_id"] in held_out_probe_ids:
                        continue
                    if skipped_off < offset:
                        skipped_off += 1
                        continue
                    if limit is not None and emitted >= int(limit):
                        return
                    emitted += 1
                    yield it, im

        stream_pairs_iter = _ft1_stream()
    elif dataset == "archdaily_30k":
        api = HfApi(token=hub.token())
        all_zips = sorted(
            f for f in hub.with_retries(lambda: api.list_repo_files(ARCHDAILY_REPO, repo_type="dataset"), f"list {ARCHDAILY_REPO}")
            if f.endswith(".zip")
        )
        shard_zips = slice_shard(all_zips, shard_idx=shard_idx, num_shards=num_shards)

        def _arch_stream() -> Iterator[tuple[dict[str, Any], Any]]:
            emitted = 0
            skipped_off = 0
            for rf in shard_zips:
                lp = hub.with_retries(
                    lambda rf=rf: hf_hub_download(ARCHDAILY_REPO, rf, repo_type="dataset", token=hub.token()),
                    f"download {rf}",
                )
                for it, im in iter_archdaily_zip_items(
                    [(rf, lp)],
                    max_side=max_side,
                    resumed_ids=resumed_ids,
                ):
                    if it["sample_id"] in held_out_probe_ids:
                        continue
                    if skipped_off < offset:
                        skipped_off += 1
                        continue
                    if limit is not None and emitted >= int(limit):
                        return
                    emitted += 1
                    yield it, im

        stream_pairs_iter = _arch_stream()

    if not streaming_mode:
        selected_items = [it for it in selected_items if it["sample_id"] not in held_out_probe_ids]
        remaining_items = [it for it in selected_items if it["sample_id"] not in resumed_ids]
    else:
        remaining_items = []

    print(
        f"multi_domain_dual_extract {tag}: dataset={dataset} shard={shard_idx}/{num_shards} "
        f"resumed={len(resumed_ids):,} | {'streaming' if streaming_mode else f'selected={len(selected_items):,} remaining={len(remaining_items):,}'} | "
        f"photo_only={photo_only} | min_age={min_age} | depth_mode={depth_mode} | batch={batch} | checkpoint_every={checkpoint_every}",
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
    has_work = streaming_mode or bool(remaining_items)
    if has_work:
        depth_est = DepthNormalEstimator(depth_model_id) if depth_model_id else None
        processor, model = load_dual_pass_vlm(model_id=model_id, adapter=adapter, adapter_subfolder=adapter_subfolder)
        gen_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        mark = family.marker(gen_model)
        p1_prompt_txt = build_pass1_prompt(dataset)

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

        def _process_chunk(chunk_items: list[dict[str, Any]], chunk_pics: dict[str, Any]) -> None:
            nonlocal done_n, new_done_n, kept_n, p1_tok_total, p2_tok_total
            valid_items = [it for it in chunk_items if it["sample_id"] in chunk_pics]
            if not valid_items:
                return

            # Step A: Aspect-bucketed Depth-Anything-V2 + derived unit surface normals
            depth_results: dict[str, tuple[Any, Any]] = {}
            if depth_est is not None:
                for d0 in range(0, len(valid_items), depth_batch):
                    d_its = valid_items[d0 : d0 + depth_batch]
                    preds = depth_est.predict_batch([chunk_pics[it["sample_id"]] for it in d_its])
                    for it, dn in zip(d_its, preds):
                        depth_results[it["sample_id"]] = dn

            geom_by_id: dict[str, dict[str, Any]] = {}
            for it in valid_items:
                sid = it["sample_id"]
                d01, nrm = depth_results.get(sid, (None, None))
                geom_by_id[sid] = build_generic_geometry_summary(chunk_pics[sid], depth_01=d01, normals=nrm)

            # Step B + C + D in GPU batches
            for b0 in range(0, len(valid_items), batch):
                b_its = valid_items[b0 : b0 + batch]
                b_pics = [chunk_pics[it["sample_id"]] for it in b_its]

                # Pass 1: Plain Qwen3.5-9B (adapter OFF)
                p1_convs = [
                    [{"role": "user", "content": family.content(p1_prompt_txt, pic, mark)}]
                    for pic in b_pics
                ]
                p1_texts, p1_lens = _gen_safe(p1_convs, b_pics, pass1_max_new_tokens, disable_adapter=True)
                p1_tok_total += sum(p1_lens)
                if new_done_n == 0 and all(t.startswith("<error ") for t in p1_texts):
                    raise RuntimeError(f"every Pass-1 text of the first batch failed: {p1_texts[0][:300]}")

                # Pass 2: Lucia 9B v1.2 (adapter ON, depth="deep")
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
                eta_part = ""
                if not streaming_mode:
                    eta_s = spent / max(new_done_n, 1) * max(0, len(remaining_items) - new_done_n)
                    eta_part = f" | ETA {eta_s / 60:.1f} min"
                print(
                    f"  [{tag}] {done_n:,} rows (session +{new_done_n:,}) | "
                    f"kept {kept_n:,} ({kept_n / max(done_n, 1):.1%}) | "
                    f"{spent / max(new_done_n, 1):.2f} s/row | {tps:.0f} tok/s{eta_part}",
                    flush=True,
                )
                if new_done_n == len(b_its):
                    print("  linear attention:", fast_path_note(), flush=True)
                _flush_ckpt_chunk(force=False)

        if streaming_mode:
            assert stream_pairs_iter is not None
            buf_items: list[dict[str, Any]] = []
            buf_pics: dict[str, Any] = {}
            for it, im in stream_pairs_iter:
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
        else:
            img_cache = os.path.join(cache_dir, f"{dataset}_img_cache")
            item_chunks = [remaining_items[i : i + chunk] for i in range(0, len(remaining_items), chunk)]
            prefetch = ThreadPoolExecutor(1)

            def _fetch(its: list[dict[str, Any]]):
                return _fetch_item_images_batch(its, cache_dir=img_cache, docci_img_dir=docci_img_dir, max_side=max_side)

            pending = prefetch.submit(_fetch, item_chunks[0]) if item_chunks else None
            for ci, grp in enumerate(item_chunks):
                pics, fails = pending.result()
                pending = prefetch.submit(_fetch, item_chunks[ci + 1]) if ci + 1 < len(item_chunks) else None
                if fails:
                    missing_n += len(fails)
                    with open(missing_path, "a", encoding="utf-8") as fh:
                        for sid, why in fails.items():
                            fh.write(json.dumps({"sample_id": sid, "dataset": dataset, "why": why}) + "\n")
                _process_chunk(grp, pics)
            prefetch.shutdown(wait=False)

        _flush_ckpt_chunk(force=True)
        del model, processor, depth_est
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Merge all shard chunks into canonical rows.jsonl deduplicated by sample_id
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
    qa_md = format_multi_domain_audit_markdown(qa_agg, title=f"Multi-Domain Dual-Pass Audit — {tag} ({dataset})")
    with open(os.path.join(run_dir, "audit.json"), "w", encoding="utf-8") as fh:
        json.dump(qa_agg, fh, indent=2)
    with open(os.path.join(run_dir, "audit.md"), "w", encoding="utf-8") as fh:
        fh.write(qa_md)

    elapsed_s = time.time() - t0
    summary = {
        "package": __version__,
        "tag": tag,
        "dataset": dataset,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "photo_only": photo_only,
        "min_age": min_age,
        "model": model_id,
        "adapter": adapter,
        "depth_model": depth_model_id,
        "depth_mode": depth_mode,
        "wordings": wordings,
        "batch": batch,
        "checkpoint_every": checkpoint_every,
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
        "audit_pass2_proxy": (qa_agg.get("pass2_lucia") or {}).get("proxy"),
        "audit_pass2_structural": (qa_agg.get("pass2_lucia") or {}).get("structural"),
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
            f"Multi-domain dual-pass extraction {tag} ({dataset}): {kept_n}/{done_n} kept",
            repo=out_repo,
            repo_type=repo_type,
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship {tag} to {out_repo}; local rows remain in {run_dir}")
        print(f"  shipped: {out_repo}/{repo_folder}", flush=True)
    return summary
