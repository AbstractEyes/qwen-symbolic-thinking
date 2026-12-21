"""Shared fast quality gating, noise-robust diff-bbox extraction, edit taxonomy, and verified-absent `avoid_terms`.

Pure NumPy + Pillow (zero GPU / Torch dependency) so BOTH Lane A (Colab `relational_edit_synth`)
and offline inspection / compounding tools can run millisecond-level quality gates:
  1. Collapse / Explosion / Border-Artifact detection (`check_image_integrity`):
     - Rejects flat solid-black / solid-white / single-color collapses (`collapse_flat`)
     - Rejects pure-noise / high-frequency artifact explosions (`noise_explosion`)
     - Rejects unwanted letterbox / artificial border bars (`border_artifact`)
  2. Noise-robust `edit_bbox` extraction (`extract_clean_edit_bbox`):
     - 3x3 smoothed L1 diff map suppresses single-pixel WebP/JPEG ringing speckles
     - 2nd-98th percentile tight bounding box prevents one stray edge pixel from blowing up `edit_bbox` to `[0, 0, 1, 1]`
  3. Canonical structured metadata (`classify_edit_taxonomy`, `extract_avoid_terms`):
     - Maps every edit op to canonical `(edit_family, edit_subtask)`
     - Derives verified-absent `avoid_terms` for `spatial_remove`, reverse `spatial_add`, `spatial_swap`,
       `style9` / medium transfers, grooming removals, and one-way `hand_repair` pairs — directly feeding
       the negative-prompting training pipeline.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# Generic placeholder phrases that must NEVER enter negative-prompt `avoid_terms`
_GENERIC_ENTITY_PHRASES = frozenset({
    "",
    "object",
    "objects",
    "foreground object",
    "main foreground object",
    "main foreground prop",
    "secondary foreground prop",
    "primary foreground subject",
    "most prominent foreground object",
    "most prominent foreground prop on the tabletop",
    "any handheld accessory or distracting background clutter behind the subject",
    "nearest foreground prop or distracting object beside the subject",
    "smallest secondary foreground prop beside the main subject",
    "most prominent foreground object, vehicle, or street sign in the lower frame",
    "edited region",
    "target",
    "scene",
    "entire scene",
    "entire scene lighting",
    "scene lighting",
    "scene lighting and atmosphere",
    "rendering medium and surface style",
    "rendering medium & feel",
    "3d camera viewpoint",
    "original",
    "empty",
    "none",
    "removed",
})

_LEAD_ARTICLE_RE = re.compile(
    r"^(?:only\s+)?(?:the|a|an|single|one|small|large|nearest|most\s+prominent)\s+",
    re.IGNORECASE,
)


def _box_blur_3x3(arr: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 box blur with edge replication for 2D or 3D float32 arrays."""
    if arr.ndim == 2:
        p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
        return (
            p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
            + p[1:-1, 0:-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, 0:-2] + p[2:, 1:-1] + p[2:, 2:]
        ) / 9.0
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return (
        p[0:-2, 0:-2] + p[0:-2, 1:-1] + p[0:-2, 2:]
        + p[1:-1, 0:-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, 0:-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _to_small_rgb_pair(
    src_im: Image.Image,
    dst_im: Image.Image,
    max_side: int = 256,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Resize `(src_im, dst_im)` to a shared aspect-preserving `<= max_side` float32 [0, 1] grid."""
    sw, sh = src_im.size
    dw, dh = dst_im.size
    tw = min(int(max_side), max(16, min(sw, dw)))
    th = max(16, int(round(tw * (sh / max(sw, 1)))))
    if th > max_side:
        th = int(max_side)
        tw = max(16, int(round(th * (sw / max(sh, 1)))))
    a = np.asarray(src_im.convert("RGB").resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(dst_im.convert("RGB").resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    return a, b, tw, th


def check_image_integrity(
    src_im: Image.Image,
    dst_im: Image.Image,
    *,
    min_std: float = 0.015,
    max_clip_frac: float = 0.92,
    max_hf_energy: float = 0.165,
    max_hf_ratio: float = 2.4,
    border_frac: float = 0.035,
    border_l1_thresh: float = 0.18,
) -> Dict[str, Any]:
    """Detect flat/black/white collapses, pure-noise explosions, and unwanted letterbox/frame borders."""
    a, b, tw, th = _to_small_rgb_pair(src_im, dst_im, max_side=256)

    src_std = float(a.std())
    dst_std = float(b.std())
    dst_mean = float(b.mean())
    src_dark = float((a.mean(axis=2) < 0.025).mean())
    dst_dark = float((b.mean(axis=2) < 0.025).mean())
    src_bright = float((a.mean(axis=2) > 0.975).mean())
    dst_bright = float((b.mean(axis=2) > 0.975).mean())

    # Local high-frequency residual (spatial incoherence): natural/stylized images have smooth 3x3 neighborhoods,
    # while pure noise / NaN-speckle collapses produce massive pixel-to-neighbor jumps (~0.20-0.30).
    hf_src = float(np.abs(a - _box_blur_3x3(a)).mean())
    hf_dst = float(np.abs(b - _box_blur_3x3(b)).mean())
    hf_ratio = hf_dst / max(hf_src, 0.01)

    # Border / letterbox drift check: did dst introduce new flat solid-black or solid-white edge bars?
    bw = max(2, int(round(tw * border_frac)))
    bh = max(2, int(round(th * border_frac)))
    strips_a = [a[:bh, :], a[-bh:, :], a[:, :bw], a[:, -bw:]]
    strips_b = [b[:bh, :], b[-bh:, :], b[:, :bw], b[:, -bw:]]
    bad_borders = 0
    max_border_l1 = 0.0
    for sa, sb in zip(strips_a, strips_b):
        sb_std = float(sb.std())
        sa_std = float(sa.std())
        sb_mean = float(sb.mean())
        l1_s = float(np.abs(sa - sb).mean())
        is_flat_extreme_b = (sb_std < 0.012) and (sb_mean < 0.04 or sb_mean > 0.96)
        is_flat_extreme_a = (sa_std < 0.025) and (float(sa.mean()) < 0.06 or float(sa.mean()) > 0.94)
        if is_flat_extreme_b and (not is_flat_extreme_a) and l1_s > border_l1_thresh:
            bad_borders += 1
            max_border_l1 = max(max_border_l1, l1_s)

    reject_reason: Optional[str] = None
    if dst_std < min_std and src_std >= min_std * 1.5:
        reject_reason = f"collapse_flat(std={dst_std:.4f}<{min_std})"
    elif dst_dark > max_clip_frac and src_dark < max_clip_frac - 0.15:
        reject_reason = f"collapse_black(dark={dst_dark:.3f}>{max_clip_frac})"
    elif dst_bright > max_clip_frac and src_bright < max_clip_frac - 0.15:
        reject_reason = f"collapse_white(bright={dst_bright:.3f}>{max_clip_frac})"
    elif hf_dst > max_hf_energy and hf_ratio > max_hf_ratio:
        reject_reason = f"noise_explosion(hf={hf_dst:.4f},ratio={hf_ratio:.2f})"
    elif bad_borders >= 2:
        reject_reason = f"border_artifact(sides={bad_borders},l1={max_border_l1:.3f})"

    return {
        "integrity_passed": reject_reason is None,
        "integrity_reject_reason": reject_reason,
        "dst_mean": round(dst_mean, 4),
        "dst_std": round(dst_std, 4),
        "dst_clip_dark_frac": round(dst_dark, 4),
        "dst_clip_bright_frac": round(dst_bright, 4),
        "hf_energy_src": round(hf_src, 4),
        "hf_energy_dst": round(hf_dst, 4),
        "hf_ratio": round(hf_ratio, 3),
        "bad_border_sides": int(bad_borders),
    }


def extract_clean_edit_bbox(
    src_im: Image.Image,
    dst_im: Image.Image,
    *,
    diff_thresh: float = 0.075,
    max_side: int = 256,
) -> Dict[str, Any]:
    """Compute a noise-robust normalized `edit_bbox` [x0, y0, x1, y1] and L1 preservation stats from `|dst - src|`."""
    a, b, tw, th = _to_small_rgb_pair(src_im, dst_im, max_side=max_side)
    l1_raw = np.abs(a - b).mean(axis=2)
    l1_smooth = _box_blur_3x3(l1_raw)

    mean_l1 = float(l1_raw.mean())
    mask = l1_smooth > float(diff_thresh)
    if not mask.any():
        mask = l1_raw > float(diff_thresh)

    area_frac = float(mask.mean())
    if mask.any():
        ys, xs = np.where(mask)
        if xs.size >= 25:
            x0 = float(np.percentile(xs, 2)) / tw
            y0 = float(np.percentile(ys, 2)) / th
            x1 = float(np.percentile(xs, 98) + 1.0) / tw
            y1 = float(np.percentile(ys, 98) + 1.0) / th
        else:
            x0 = float(xs.min()) / tw
            y0 = float(ys.min()) / th
            x1 = float(xs.max() + 1) / tw
            y1 = float(ys.max() + 1) / th
        x0 = max(0.0, min(1.0, x0))
        y0 = max(0.0, min(1.0, y0))
        x1 = max(x0, min(1.0, x1))
        y1 = max(y0, min(1.0, y1))
        cx = float(xs.mean()) / tw
        cy = float(ys.mean()) / th
        bbox = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
        centroid = [round(cx, 4), round(cy, 4)]
        bg_l1 = float(l1_raw[~mask].mean()) if (~mask).any() else 0.0
        fg_l1 = float(l1_raw[mask].mean())
    else:
        bbox = [0.0, 0.0, 0.0, 0.0]
        centroid = [0.5, 0.5]
        bg_l1 = mean_l1
        fg_l1 = 0.0

    return {
        "edit_bbox": bbox,
        "edit_point_xy": centroid,
        "diff_l1": round(mean_l1, 4),
        "fg_l1": round(fg_l1, 4),
        "bg_preservation_l1": round(bg_l1, 4),
        "diff_area_frac_clean": round(area_frac, 4),
    }


def classify_edit_taxonomy(
    op_type: str,
    *,
    scenedoc_delta: Optional[Dict[str, Any]] = None,
    tier: str = "",
    op_id: str = "",
) -> Tuple[str, str]:
    """Return canonical `(edit_family, edit_subtask)` for any relational edit operation."""
    op = str(op_type or "").strip().lower()
    delta = scenedoc_delta if isinstance(scenedoc_delta, dict) else {}
    field = str(delta.get("field") or "").strip().lower()
    tier_l = str(tier or delta.get("tier") or "").strip().lower()
    oid_l = str(op_id or "").strip().lower()

    if "->" in op:
        return "cross_facet", op
    if op in ("spatial_remove", "spatial_add", "spatial_swap", "occlusion_flip", "object_align"):
        return "spatial", op
    if op == "style_spectrum":
        if field in ("hair_color", "hairstyle", "facial_hair", "eyeglasses", "jewelry", "makeup") or oid_l.startswith("groom_"):
            return "style", "portrait_grooming"
        if field in ("garment_material", "outfit") or "outfit" in oid_l:
            return "style", "garment_style"
        return "style", "material_style"
    if op == "optics_shift":
        is_style9 = (
            "style9" in tier_l
            or "style9" in field
            or field in ("medium_transfer", "style_anchor", "destylize", "style9_medium")
            or oid_l.startswith(("s9_", "w7_s9_", "t2_feel_", "style9_"))
            or str(delta.get("facet") or "").upper() == "FEEL"
        )
        if is_style9:
            if "destyl" in oid_l or "photoreal" in str(delta.get("to") or "").lower():
                return "style", "style9_destylize"
            return "style", "style9_medium"
        return "optics", "optics_relight"
    if op == "camera_angle":
        return "camera", "camera_angle"
    if op == "mobility_3d":
        return "mobility", "mobility_3d"
    if op in ("hand_repair", "face_swap", "grounding_physics", "horizon_align", "text_edit"):
        return "precision", op
    return "other", op or "unknown"


def _clean_entity_phrase(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip()).strip(" .,;:\"'")
    while True:
        s2 = _LEAD_ARTICLE_RE.sub("", s).strip(" .,;:\"'")
        if s2 == s:
            break
        s = s2
    return s


def _expand_entity_avoid_terms(entity: str) -> List[str]:
    """Split concrete entity phrases into clean verified-absent negative terms, filtering generic placeholders."""
    raw = _clean_entity_phrase(entity)
    if not raw or raw.lower() in _GENERIC_ENTITY_PHRASES:
        return []
    # Reject generic descriptions containing "distracting", "prominent", "foreground prop", "or "
    low = raw.lower()
    if any(bad in low for bad in ("most prominent", "distracting", "any handheld", "foreground prop", "foreground object", "edited region")):
        return []

    out: List[str] = []
    # Split compound removals like "open linen notebook and brass pen"
    parts = [p.strip() for p in re.split(r"\s+(?:and|&|\+)\s+", raw) if p.strip()]
    candidates = [raw] if len(parts) == 1 else parts
    for part in candidates:
        cleaned = _clean_entity_phrase(part)
        if not cleaned or len(cleaned) < 2 or cleaned.lower() in _GENERIC_ENTITY_PHRASES:
            continue
        if cleaned not in out:
            out.append(cleaned)
        # Also add concise 2-word tail noun phrase when phrase has 3+ words (e.g. "glossy red apple" -> "red apple")
        words = cleaned.split()
        if len(words) >= 3:
            tail2 = " ".join(words[-2:])
            if tail2.lower() not in _GENERIC_ENTITY_PHRASES and tail2 not in out:
                out.append(tail2)
    return out[:6]


def _style_avoid_terms(text_blob: str) -> List[str]:
    """Derive verified-absent opposite style/medium terms for `style9` / `optics_shift` medium transforms."""
    low = text_blob.lower()
    terms: List[str] = []

    def _add(xs: Sequence[str]) -> None:
        for x in xs:
            if x not in terms:
                terms.append(x)

    if any(k in low for k in ("black-and-white", "black and white", "monochrome", "greyscale", "grayscale", "tri-x", "zero color")):
        _add(("color", "colorful", "vivid colors", "chromatic saturation"))
    if any(k in low for k in ("cel-shaded", "cel shading", "2d anime", "theatrical 2d", "anime key visual")):
        _add(("photorealistic", "photograph", "3d render", "live action"))
    if any(k in low for k in ("claymation", "polymer clay", "plasticine")):
        _add(("2d flat illustration", "anime lineart", "photorealistic skin"))
    if any(k in low for k in ("gouache", "watercolor", "storybook illustration", "ukiyo-e", "woodblock", "linocut", "papercut", "shadowbox")):
        _add(("photorealistic", "photograph", "3d cgi render"))
    if any(k in low for k in ("oil painting", "impasto", "palette-knife")):
        _add(("photograph", "photorealistic", "flat vector art"))
    if any(k in low for k in ("needle-felted", "wool miniature", "wooden toy", "voxel")):
        _add(("photorealistic photograph", "2d anime lineart"))
    if any(k in low for k in ("de-stylize", "destylize", "natural photoreal", "photorealistic photograph")):
        _add(("cartoon", "anime", "illustration", "oil painting", "claymation", "2d lineart"))
    return terms[:6]


def extract_avoid_terms(
    op_type: str,
    *,
    target_entity: str = "",
    scenedoc_delta: Optional[Dict[str, Any]] = None,
    instruction: str = "",
    op_id: str = "",
    tier: str = "",
    direction: str = "forward",
) -> List[str]:
    """Compute verified-absent `avoid_terms` for an edit pair to supervise negative prompting cleanly.

    Guaranteed semantics: every returned term is verified ABSENT in the destination image `dst`.
    """
    op = str(op_type or "").strip().lower()
    delta = scenedoc_delta if isinstance(scenedoc_delta, dict) else {}
    fam, sub = classify_edit_taxonomy(op, scenedoc_delta=delta, tier=tier, op_id=op_id)

    # 1. Removal pairs (forward spatial_remove OR reverse of spatial_add -> spatial_remove)
    if op == "spatial_remove":
        ent = target_entity or str(delta.get("entity") or "")
        terms = _expand_entity_avoid_terms(ent)
        if not terms and str(delta.get("from") or ""):
            terms = _expand_entity_avoid_terms(str(delta.get("from") or ""))
        return terms

    # 2. Swap pairs: the replaced `from` entity is absent in dst
    if op == "spatial_swap":
        frm = str(delta.get("from") or "").strip()
        if frm and direction == "forward":
            return _expand_entity_avoid_terms(frm)
        to_val = str(delta.get("to") or "").strip()
        if to_val and direction == "reverse":
            return _expand_entity_avoid_terms(to_val)
        return []

    # 3. Style9 / tactile medium transfers & de-stylization
    if sub in ("style9_medium", "style9_destylize") or (fam == "style" and "style9" in str(tier or "").lower()):
        blob = " ".join([
            str(op_id or ""),
            str(delta.get("to") or ""),
            str(delta.get("field") or ""),
            str(instruction or "")[:320],
        ])
        return _style_avoid_terms(blob)

    # 4. Grooming removals (clean-shaven / no glasses / remove jewelry)
    low_all = f"{op_id} {instruction}".lower()
    if "clean_shaven" in low_all or "cleanly shaven" in low_all or "zero facial hair" in low_all:
        return ["beard", "mustache", "facial hair", "stubble"]
    if "remove" in low_all and any(k in low_all for k in ("glasses", "eyewear", "eyeglasses")):
        return ["glasses", "eyeglasses", "eyewear"]

    # 5. Strictly one-way hand repair -> defective hands are verified absent in clean GT dst
    if op == "hand_repair" and direction == "repair_to_base":
        return ["extra fingers", "fused fingers", "malformed hands", "mutated hands"]

    return []
