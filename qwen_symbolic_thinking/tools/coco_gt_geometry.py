"""Multi-structural ground-truth geometry for MS-COCO 2017 images.

Combines official MS-COCO 2017 annotations (5 human captions, 80-class instance
bounding boxes, pixel-exact polygon/RLE segmentations, and 17-point person
keypoints) with deterministic spatial/depth/normal geometry inspired by the
sound specialist helpers in AbstractPhil/qwen-caption-array (Depth-Anything-V2,
outline contour tracing, subject fixation, 2D+3D spatial relations, and
object-subject association). Deliberately omits the retired 12-task prose
prompting tier.

Pure NumPy + PIL for all geometry/mask/normal math (zero pycocotools C-build
requirement on Colab); optional GPU batched Depth-Anything-V2-Small (~100 MB,
Apache-2.0) and optional open-vocab GroundingDINO verification.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request
import zipfile
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional, Sequence

import numpy as np

COCO_ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"  # Apache-2.0, ~100 MB
GDINO_MODEL_ID = "IDEA-Research/grounding-dino-base"          # Apache-2.0, ~0.9 GB

MASK_GRID = 160  # matches qwen-caption-array/fusion_metrics.py _GRID

# COCO 17-keypoint indices
KP_NOSE = 0
KP_L_EYE, KP_R_EYE = 1, 2
KP_L_EAR, KP_R_EAR = 3, 4
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_ELBOW, KP_R_ELBOW = 7, 8
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_KNEE, KP_R_KNEE = 13, 14
KP_L_ANKLE, KP_R_ANKLE = 15, 16

WEARABLE_CLASSES = frozenset({"backpack", "handbag", "tie", "umbrella", "skis", "snowboard"})
RIDE_OR_SIT_CLASSES = frozenset({
    "bicycle", "motorcycle", "horse", "skateboard", "surfboard",
    "chair", "couch", "bed", "bench", "boat", "elephant",
})
HOLDABLE_CLASSES = frozenset({
    "umbrella", "handbag", "suitcase", "frisbee", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "hot dog", "pizza", "donut", "cake",
    "laptop", "remote", "cell phone", "book", "scissors", "teddy bear",
    "hair drier", "toothbrush", "backpack",
})


# ---------------------------------------------------------------------------
# COCO annotation download & loading
# ---------------------------------------------------------------------------

def ensure_coco_annotations(ann_dir: str, url: str = COCO_ANN_ZIP_URL) -> str:
    """Ensure COCO 2017 train/val instance, caption, and keypoint JSONs exist in ann_dir."""
    os.makedirs(ann_dir, exist_ok=True)
    needed = (
        "instances_train2017.json",
        "instances_val2017.json",
        "captions_train2017.json",
        "captions_val2017.json",
        "person_keypoints_train2017.json",
        "person_keypoints_val2017.json",
    )
    nested = os.path.join(ann_dir, "annotations")
    if all(os.path.isfile(os.path.join(ann_dir, n)) for n in needed):
        return ann_dir
    if all(os.path.isfile(os.path.join(nested, n)) for n in needed):
        return nested

    zip_path = os.path.join(ann_dir, "annotations_trainval2017.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading COCO 2017 annotations ({url}) -> {zip_path} ...", flush=True)
        tmp = zip_path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(ann_dir)
    if all(os.path.isfile(os.path.join(nested, n)) for n in needed):
        return nested
    if all(os.path.isfile(os.path.join(ann_dir, n)) for n in needed):
        return ann_dir
    raise FileNotFoundError(f"COCO 2017 annotation files not found in {ann_dir} after extraction")


def load_coco_split_gt(ann_dir: str, coco_split: str = "val2017") -> dict[int, dict[str, Any]]:
    """Load merged COCO ground truth per image_id for 'train2017' or 'val2017'.

    Returns {image_id: {image_id, coco_split, file_name, width, height, coco_url,
                        flickr_url, license, captions, instances, keypoints}}.
    """
    if coco_split not in ("train2017", "val2017"):
        raise ValueError(f"coco_split must be 'train2017' or 'val2017', got {coco_split!r}")
    base = os.path.join(ann_dir, "annotations") if os.path.isdir(os.path.join(ann_dir, "annotations")) else ann_dir
    inst_path = os.path.join(base, f"instances_{coco_split}.json")
    cap_path = os.path.join(base, f"captions_{coco_split}.json")
    kp_path = os.path.join(base, f"person_keypoints_{coco_split}.json")

    with open(inst_path, encoding="utf-8") as fh:
        inst_data = json.load(fh)
    cats = {int(c["id"]): (str(c["name"]), str(c.get("supercategory") or "")) for c in inst_data.get("categories", [])}

    records: dict[int, dict[str, Any]] = {}
    for im in inst_data.get("images", []):
        iid = int(im["id"])
        fn = str(im.get("file_name") or f"{iid:012d}.jpg")
        records[iid] = {
            "image_id": iid,
            "coco_split": coco_split,
            "file_name": fn,
            "width": int(im["width"]),
            "height": int(im["height"]),
            "coco_url": str(im.get("coco_url") or f"http://images.cocodataset.org/{coco_split}/{fn}"),
            "flickr_url": str(im.get("flickr_url") or ""),
            "license": int(im.get("license") or 0),
            "captions": [],
            "instances": [],
            "keypoints": {},
        }

    for ann in inst_data.get("annotations", []):
        iid = int(ann["image_id"])
        rec = records.get(iid)
        if rec is None:
            continue
        cat_name, supercat = cats.get(int(ann["category_id"]), ("object", ""))
        x, y, w, h = [float(v) for v in ann["bbox"]]
        rec["instances"].append({
            "ann_id": int(ann["id"]),
            "label": cat_name,
            "supercategory": supercat,
            "bbox_xyxy": [x, y, x + w, y + h],
            "area": float(ann.get("area") or max(0.0, w * h)),
            "iscrowd": int(ann.get("iscrowd") or 0),
            "segmentation": ann.get("segmentation"),
        })

    if os.path.isfile(cap_path):
        with open(cap_path, encoding="utf-8") as fh:
            cap_data = json.load(fh)
        for ann in cap_data.get("annotations", []):
            rec = records.get(int(ann["image_id"]))
            if rec is not None:
                c = str(ann.get("caption") or "").strip()
                if c:
                    rec["captions"].append(c)

    if os.path.isfile(kp_path):
        with open(kp_path, encoding="utf-8") as fh:
            kp_data = json.load(fh)
        for ann in kp_data.get("annotations", []):
            rec = records.get(int(ann["image_id"]))
            if rec is not None and ann.get("keypoints"):
                rec["keypoints"][int(ann["id"])] = {
                    "keypoints": list(ann["keypoints"]),
                    "num_keypoints": int(ann.get("num_keypoints") or 0),
                }

    return records


# ---------------------------------------------------------------------------
# Pure-Python COCO segmentation (polygon + compressed/uncompressed RLE)
# ---------------------------------------------------------------------------

def decode_coco_rle_counts(counts_str: str) -> list[int]:
    """Pure-Python decoder for COCO LEB128-compressed RLE string (matches pycocotools maskApi.c)."""
    cnts: list[int] = []
    p = 0
    m = 0
    n = len(counts_str)
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            c = ord(counts_str[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += cnts[m - 2]
        cnts.append(x)
        m += 1
    return cnts


def rasterize_coco_segmentation(
    segmentation: Any,
    width: int,
    height: int,
    grid: int = MASK_GRID,
) -> Optional[np.ndarray]:
    """Rasterize a COCO polygon list or RLE dict to a boolean mask of shape (grid, grid)."""
    if not segmentation or width <= 0 or height <= 0:
        return None
    from PIL import Image, ImageDraw

    if isinstance(segmentation, list):
        canvas = Image.new("L", (grid, grid), 0)
        draw = ImageDraw.Draw(canvas)
        sx = grid / float(width)
        sy = grid / float(height)
        drew = False
        for poly in segmentation:
            if not isinstance(poly, (list, tuple)) or len(poly) < 6:
                continue
            pts = [(float(poly[i]) * sx, float(poly[i + 1]) * sy) for i in range(0, len(poly) - 1, 2)]
            if len(pts) >= 3:
                draw.polygon(pts, fill=1)
                drew = True
        if not drew:
            return None
        return np.asarray(canvas, dtype=np.uint8) > 0

    if isinstance(segmentation, dict) and "size" in segmentation and "counts" in segmentation:
        h_rle, w_rle = int(segmentation["size"][0]), int(segmentation["size"][1])
        if h_rle <= 0 or w_rle <= 0:
            return None
        raw_counts = segmentation["counts"]
        if isinstance(raw_counts, bytes):
            raw_counts = raw_counts.decode("ascii")
        counts = decode_coco_rle_counts(raw_counts) if isinstance(raw_counts, str) else [int(v) for v in raw_counts]
        total = h_rle * w_rle
        flat = np.zeros(total, dtype=np.uint8)
        pos = 0
        val = 0
        for c in counts:
            if c < 0:
                return None
            end = min(total, pos + c)
            if val:
                flat[pos:end] = 255
            pos = end
            val ^= 1
            if pos >= total:
                break
        # COCO RLE is column-major (Fortran order)
        full_mask = flat.reshape((h_rle, w_rle), order="F")
        im = Image.fromarray(full_mask, mode="L").resize((grid, grid), resample=Image.NEAREST)
        return np.asarray(im, dtype=np.uint8) > 127

    return None


def outline_polygon(mask: np.ndarray, max_points: int = 48) -> list[list[float]]:
    """Row-scan boundary polygon tracer returning normalized [x, y] vertices in [0, 1]."""
    H, W = mask.shape[:2]
    ys = np.where(mask.any(axis=1))[0]
    if ys.size == 0:
        return []
    left_pts: list[tuple[int, int]] = []
    right_pts: list[tuple[int, int]] = []
    for y in ys:
        xs = np.where(mask[y])[0]
        left_pts.append((int(xs[0]), int(y)))
        right_pts.append((int(xs[-1]), int(y)))
    ring = left_pts + list(reversed(right_pts))
    if len(ring) > max_points:
        idx = np.linspace(0, len(ring) - 1, max_points, dtype=int)
        ring = [ring[i] for i in idx]
    return [[round(x / max(W - 1, 1), 4), round(y / max(H - 1, 1), 4)] for x, y in ring]


def mask_sdf_stats(mask: np.ndarray) -> dict[str, float]:
    """Compute foreground coverage, boundary ring ratio, and approximate interior SDF peak.

    Pure NumPy (iterative erosion proxy on the 160x160 mask) so scipy is optional.
    """
    H, W = mask.shape[:2]
    total = float(H * W)
    fg = int(mask.sum())
    if fg == 0:
        return {"mask_area_frac": 0.0, "boundary_frac": 0.0, "sdf_peak_norm": 0.0}
    m = mask.astype(bool)
    # 4-connected interior check for boundary ring
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = m & (~eroded)
    boundary_frac = float(boundary.sum()) / total
    # Approximate max inscribed radius via fast morphological erosion steps (capped at 40 steps)
    cur = eroded
    steps = 1 if fg > 0 else 0
    while steps < 40 and cur.any():
        p = np.pad(cur, 1, mode="constant", constant_values=False)
        cur = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        steps += 1
    return {
        "mask_area_frac": round(fg / total, 5),
        "boundary_frac": round(boundary_frac, 5),
        "sdf_peak_norm": round(steps / float(min(H, W) * 0.5), 4),
    }


# ---------------------------------------------------------------------------
# 17-point COCO person keypoints -> face box, pose, orientation, contact points
# ---------------------------------------------------------------------------

def analyze_person_keypoints(
    kp_flat: Sequence[float],
    width: int,
    height: int,
    bbox_xyxy: Sequence[float],
) -> dict[str, Any]:
    """Extract face box, eye spacing, pose class, facing direction, and wrist/ankle points."""
    if not kp_flat or len(kp_flat) < 51 or width <= 0 or height <= 0:
        return {}
    pts: dict[int, tuple[float, float]] = {}
    for idx in range(17):
        x, y, v = float(kp_flat[3 * idx]), float(kp_flat[3 * idx + 1]), int(kp_flat[3 * idx + 2])
        if v > 0 and (x > 0 or y > 0):
            pts[idx] = (x / width, y / height)
    if not pts:
        return {}

    out: dict[str, Any] = {"visible_keypoints": len(pts)}

    # Face box & eye spacing (supports face-specialist grounding directly!)
    face_ids = [i for i in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR) if i in pts]
    if len(face_ids) >= 2:
        fxs = [pts[i][0] for i in face_ids]
        fys = [pts[i][1] for i in face_ids]
        span = max(max(fxs) - min(fxs), max(fys) - min(fys), 0.02)
        pad_x = span * 0.65
        pad_top = span * 0.95
        pad_bot = span * 1.05
        fx1 = max(0.0, min(fxs) - pad_x)
        fy1 = max(0.0, min(fys) - pad_top)
        fx2 = min(1.0, max(fxs) + pad_x)
        fy2 = min(1.0, max(fys) + pad_bot)
        out["face_box_norm"] = [round(fx1, 4), round(fy1, 4), round(fx2, 4), round(fy2, 4)]
    if KP_L_EYE in pts and KP_R_EYE in pts:
        dx = pts[KP_L_EYE][0] - pts[KP_R_EYE][0]
        dy = pts[KP_L_EYE][1] - pts[KP_R_EYE][1]
        ed = math.hypot(dx, dy)
        out["eye_dist_norm"] = round(ed, 4)
        out["eye_dist_512px"] = round(ed * 512.0, 1)

    # Facing direction from nose + eyes + ears
    has_nose = KP_NOSE in pts
    has_l_eye, has_r_eye = KP_L_EYE in pts, KP_R_EYE in pts
    has_l_ear, has_r_ear = KP_L_EAR in pts, KP_R_EAR in pts
    if not has_nose and not has_l_eye and not has_r_eye and (has_l_ear or has_r_ear):
        out["facing"] = "back_or_away"
    elif has_nose and has_l_eye and has_r_eye:
        mid_eye_x = 0.5 * (pts[KP_L_EYE][0] + pts[KP_R_EYE][0])
        eye_w = max(abs(pts[KP_L_EYE][0] - pts[KP_R_EYE][0]), 1e-4)
        offset = (pts[KP_NOSE][0] - mid_eye_x) / eye_w
        if offset > 0.45:
            out["facing"] = "right_profile"
        elif offset < -0.45:
            out["facing"] = "left_profile"
        else:
            out["facing"] = "front"
    elif has_nose and has_l_ear and not has_r_ear:
        out["facing"] = "right_profile" if pts[KP_NOSE][0] > pts[KP_L_EAR][0] else "left_profile"
    elif has_nose and has_r_ear and not has_l_ear:
        out["facing"] = "right_profile" if pts[KP_NOSE][0] > pts[KP_R_EAR][0] else "left_profile"
    else:
        out["facing"] = "unknown"

    # Pose classification from torso + legs + box aspect
    shoulders = [pts[i] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if i in pts]
    hips = [pts[i] for i in (KP_L_HIP, KP_R_HIP) if i in pts]
    knees = [pts[i] for i in (KP_L_KNEE, KP_R_KNEE) if i in pts]
    ankles = [pts[i] for i in (KP_L_ANKLE, KP_R_ANKLE) if i in pts]
    bw = max(1e-5, (bbox_xyxy[2] - bbox_xyxy[0]) / width)
    bh = max(1e-5, (bbox_xyxy[3] - bbox_xyxy[1]) / height)

    if not shoulders and not hips:
        out["pose_class"] = "head_only"
    elif shoulders and not hips and not knees and not ankles:
        out["pose_class"] = "upper_body_only"
    elif shoulders and hips:
        sx = sum(p[0] for p in shoulders) / len(shoulders)
        sy = sum(p[1] for p in shoulders) / len(shoulders)
        hx = sum(p[0] for p in hips) / len(hips)
        hy = sum(p[1] for p in hips) / len(hips)
        torso_dx = abs(sx - hx)
        torso_dy = abs(hy - sy)
        if torso_dx > torso_dy * 1.35 and bw > bh * 1.15:
            out["pose_class"] = "lying"
        elif knees:
            ky = sum(p[1] for p in knees) / len(knees)
            thigh_dy = ky - hy
            torso_len = max(math.hypot(torso_dx, torso_dy), 1e-4)
            if thigh_dy < 0.35 * torso_len:
                out["pose_class"] = "sitting"
            elif ankles:
                ay = sum(p[1] for p in ankles) / len(ankles)
                if (ay - hy) < 1.15 * torso_len:
                    out["pose_class"] = "crouching"
                else:
                    out["pose_class"] = "standing"
            else:
                out["pose_class"] = "standing"
        else:
            out["pose_class"] = "upper_body_only"
    else:
        out["pose_class"] = "standing" if bh >= bw else "lying"

    wrists = [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in (KP_L_WRIST, KP_R_WRIST) if i in pts]
    ankles_xy = [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in (KP_L_ANKLE, KP_R_ANKLE) if i in pts]
    if wrists:
        out["wrists_norm"] = wrists
    if ankles_xy:
        out["ankles_norm"] = ankles_xy
    return out


# ---------------------------------------------------------------------------
# Depth-Anything-V2-Small + analytical unit surface normals on S^2
# ---------------------------------------------------------------------------

def _smooth_3x3(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 binomial smoothing [[1,2,1],[2,4,2],[1,2,1]] / 16 in pure NumPy."""
    p = np.pad(arr.astype(np.float32), 1, mode="edge")
    return (
        p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
        + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) / 16.0


def compute_surface_normals_from_depth(
    depth_01: np.ndarray,
    depth_scale: float = 4.0,
) -> np.ndarray:
    """Derive unit surface normal map (H, W, 3) with (nx, ny, nz), nz > 0 camera-facing.

    Uses Scharr gradients on lightly smoothed normalized depth (higher = nearer).
    """
    d = _smooth_3x3(np.asarray(depth_01, dtype=np.float32))
    p = np.pad(d, 1, mode="edge")
    # Scharr horizontal/vertical derivative operators (normalized by 32)
    gx = (
        3.0 * p[:-2, 2:] + 10.0 * p[1:-1, 2:] + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2] - 10.0 * p[1:-1, :-2] - 3.0 * p[2:, :-2]
    ) / 32.0
    gy = (
        3.0 * p[2:, :-2] + 10.0 * p[2:, 1:-1] + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2] - 10.0 * p[:-2, 1:-1] - 3.0 * p[:-2, 2:]
    ) / 32.0
    # depth_01 increases toward camera -> surface normal points toward (-dz/dx, -dz/dy, +1)
    # Wait: if depth increases to the right (gx > 0), right side is closer, so surface faces LEFT (nx < 0).
    nx = -gx * depth_scale
    ny = -gy * depth_scale
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1)


def _classify_normal(nx: float, ny: float, nz: float) -> str:
    if nz >= 0.82:
        return "camera_facing"
    if abs(ny) >= abs(nx):
        return "upward_surface" if ny < 0 else "downward_surface"
    return "right_facing" if nx > 0 else "left_facing"


def summarize_depth_and_normals(depth_01: np.ndarray, normals: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Scene-level depth + surface normal statistics plus compact 8x8 summary grids."""
    from PIL import Image

    d = np.asarray(depth_01, dtype=np.float32)
    fg_frac = float((d >= 0.66).mean())
    mid_frac = float(((d >= 0.33) & (d < 0.66)).mean())
    bg_frac = float((d < 0.33).mean())

    d8 = np.asarray(Image.fromarray((np.clip(d, 0, 1) * 255).astype(np.uint8)).resize((8, 8), Image.BILINEAR), dtype=np.float32) / 255.0
    depth_summary = {
        "mean": round(float(d.mean()), 4),
        "std": round(float(d.std()), 4),
        "fg_frac": round(fg_frac, 4),
        "mid_frac": round(mid_frac, 4),
        "bg_frac": round(bg_frac, 4),
        "grid_8x8": [[round(float(v), 3) for v in row] for row in d8],
    }

    nx, ny, nz = normals[..., 0], normals[..., 1], normals[..., 2]
    cam_frac = float((nz >= 0.82).mean())
    not_cam = nz < 0.82
    up_frac = float((not_cam & (np.abs(ny) >= np.abs(nx)) & (ny < 0)).mean())
    down_frac = float((not_cam & (np.abs(ny) >= np.abs(nx)) & (ny >= 0)).mean())
    right_frac = float((not_cam & (np.abs(nx) > np.abs(ny)) & (nx > 0)).mean())
    left_frac = float((not_cam & (np.abs(nx) > np.abs(ny)) & (nx <= 0)).mean())
    mean_vec = [float(nx.mean()), float(ny.mean()), float(nz.mean())]
    planarity = float(math.sqrt(sum(v * v for v in mean_vec)))
    normal_summary = {
        "mean_vector": [round(v, 4) for v in mean_vec],
        "planarity": round(planarity, 4),
        "camera_facing_frac": round(cam_frac, 4),
        "upward_surface_frac": round(up_frac, 4),
        "downward_surface_frac": round(down_frac, 4),
        "left_facing_frac": round(left_frac, 4),
        "right_facing_frac": round(right_frac, 4),
    }
    return depth_summary, normal_summary


class DepthNormalEstimator:
    """Batched GPU Depth-Anything-V2-Small (~100 MB, Apache-2.0) + surface normals."""

    def __init__(self, model_id: str = DEPTH_MODEL_ID, device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        except TypeError:
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()

    def predict_batch(
        self,
        images: Sequence[Any],
        out_grid: int = MASK_GRID,
        max_subbatch: int = 64,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return list of (depth_01[grid, grid], normals[grid, grid, 3]) per PIL image.

        DPTImageProcessor preserves each image's aspect ratio (e.g. [3, 350, 518] vs
        [3, 560, 518]), so mixed-aspect batches cannot be stacked directly. We preprocess
        with return_tensors=None and group identical (H, W) shapes into GPU sub-batches,
        preserving exact aspect ratios with zero distortion and full GPU batching.
        """
        import torch
        import torch.nn.functional as F

        if not images:
            return []

        raw = self.processor(images=list(images), return_tensors=None)
        pv_list = raw["pixel_values"]
        if isinstance(pv_list, np.ndarray) and pv_list.ndim == 4:
            pv_list = [pv_list[i] for i in range(pv_list.shape[0])]
        elif hasattr(pv_list, "ndim") and pv_list.ndim == 4:
            pv_list = [pv_list[i] for i in range(pv_list.shape[0])]

        buckets: dict[tuple[int, ...], list[tuple[int, torch.Tensor]]] = defaultdict(list)
        for idx, item in enumerate(pv_list):
            t = item if isinstance(item, torch.Tensor) else torch.as_tensor(np.asarray(item))
            if t.ndim == 4 and t.shape[0] == 1:
                t = t.squeeze(0)
            buckets[tuple(t.shape)].append((idx, t))

        model_dtype = next(self.model.parameters()).dtype
        out: list[Optional[tuple[np.ndarray, np.ndarray]]] = [None] * len(images)

        with torch.no_grad():
            for items in buckets.values():
                for start in range(0, len(items), max_subbatch):
                    sub = items[start : start + max_subbatch]
                    batch_pv = torch.stack([t for _, t in sub], dim=0).to(self.device, dtype=model_dtype)
                    pred = self.model(pixel_values=batch_pv).predicted_depth  # (B, H', W')
                    if pred.ndim == 2:
                        pred = pred.unsqueeze(0)
                    resized = F.interpolate(
                        pred.unsqueeze(1).float(),
                        size=(out_grid, out_grid),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1).cpu().numpy()
                    for (orig_idx, _), arr in zip(sub, resized):
                        lo = float(np.percentile(arr, 1.0))
                        hi = float(np.percentile(arr, 99.0))
                        if hi - lo < 1e-6:
                            d01 = np.full_like(arr, 0.5, dtype=np.float32)
                        else:
                            d01 = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
                        out[orig_idx] = (d01, compute_surface_normals_from_depth(d01))

        return out  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Deterministic geometry: grid placement, subject fixation, 2D+3D relations,
# object-subject associations, and composition
# ---------------------------------------------------------------------------

def _uniq_labels(labels: Sequence[str]) -> list[str]:
    counts = Counter(labels)
    running: dict[str, int] = defaultdict(int)
    out: list[str] = []
    for lab in labels:
        if counts[lab] == 1:
            out.append(lab)
        else:
            running[lab] += 1
            out.append(f"{lab}_{running[lab]}")
    return out


def _grid_pos(cx: float, cy: float) -> str:
    col = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    row = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    if row == "middle" and col == "center":
        return "center"
    if row == "middle":
        return col
    if col == "center":
        return row
    return f"{row}-{col}"


def _box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = _box_area(a) + _box_area(b) - inter
    return inter / u if u > 0 else 0.0


def _box_contains(outer: Sequence[float], inner: Sequence[float], frac: float = 0.80) -> bool:
    ix1, iy1 = max(outer[0], inner[0]), max(outer[1], inner[1])
    ix2, iy2 = min(outer[2], inner[2]), min(outer[3], inner[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ai = _box_area(inner)
    return ai > 0 and (inter / ai) >= frac


def _point_near_box(px: float, py: float, b: Sequence[float], margin: float = 0.06) -> bool:
    return (b[0] - margin) <= px <= (b[2] + margin) and (b[1] - margin) <= py <= (b[3] + margin)


def _image_composition_stats(image: Any, instances: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Symmetry, luminance/contrast lighting key, and deterministic layout class."""
    comp: dict[str, Any] = {}
    if image is not None:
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

    n = len(instances)
    if n == 0:
        layout = "empty_or_minimal"
    elif n == 1:
        cx, cy = instances[0]["centroid_xy"]
        layout = "single_centered" if (0.30 <= cx <= 0.70 and 0.25 <= cy <= 0.75) else "single_off_center"
    elif n >= 6:
        layout = "crowded"
    else:
        xs = [it["centroid_xy"][0] for it in instances]
        layout = "horizontal_spread" if (max(xs) - min(xs)) > 0.45 else "grouped_multi_subject"
    comp["layout_kind"] = layout
    return comp


def build_multi_structural_gt(
    coco_rec: dict[str, Any],
    *,
    image: Any = None,
    depth_01: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    max_instances: int = 24,
    max_relations: int = 18,
    max_outline_points: int = 36,
) -> dict[str, Any]:
    """Build complete multi-structural ground-truth dictionary for one COCO image."""
    W = int(coco_rec["width"])
    H = int(coco_rec["height"])
    raw_insts = list(coco_rec.get("instances") or [])
    kp_map = coco_rec.get("keypoints") or {}

    # Sort by area desc, drop tiny/crowd noise beyond budget while keeping exact full class counts
    full_counts = Counter(str(it["label"]) for it in raw_insts)
    sorted_insts = sorted(raw_insts, key=lambda it: -float(it.get("area") or 0.0))[:max_instances]
    entity_ids = _uniq_labels([str(it["label"]) for it in sorted_insts])

    union_fg = np.zeros((MASK_GRID, MASK_GRID), dtype=bool)
    entities: list[dict[str, Any]] = []
    entity_masks: list[Optional[np.ndarray]] = []

    for eid, raw in zip(entity_ids, sorted_insts):
        x1, y1, x2, y2 = [float(v) for v in raw["bbox_xyxy"]]
        bx = [
            round(max(0.0, min(1.0, x1 / max(W, 1))), 4),
            round(max(0.0, min(1.0, y1 / max(H, 1))), 4),
            round(max(0.0, min(1.0, x2 / max(W, 1))), 4),
            round(max(0.0, min(1.0, y2 / max(H, 1))), 4),
        ]
        cx = round(0.5 * (bx[0] + bx[2]), 4)
        cy = round(0.5 * (bx[1] + bx[3]), 4)
        b_area = max(1e-6, (bx[2] - bx[0]) * (bx[3] - bx[1]))

        mask = rasterize_coco_segmentation(raw.get("segmentation"), W, H, grid=MASK_GRID)
        if mask is None:
            # Fallback to box mask on grid if crowd/unsegmented
            mask = np.zeros((MASK_GRID, MASK_GRID), dtype=bool)
            gx1 = max(0, min(MASK_GRID - 1, int(round(bx[0] * (MASK_GRID - 1)))))
            gy1 = max(0, min(MASK_GRID - 1, int(round(bx[1] * (MASK_GRID - 1)))))
            gx2 = max(gx1 + 1, min(MASK_GRID, int(round(bx[2] * MASK_GRID))))
            gy2 = max(gy1 + 1, min(MASK_GRID, int(round(bx[3] * MASK_GRID))))
            mask[gy1:gy2, gx1:gx2] = True
            has_exact_mask = False
        else:
            has_exact_mask = True

        union_fg |= mask
        entity_masks.append(mask)
        m_stats = mask_sdf_stats(mask)
        poly = outline_polygon(mask, max_points=max_outline_points) if has_exact_mask else []

        ent: dict[str, Any] = {
            "entity_id": eid,
            "ann_id": int(raw["ann_id"]),
            "label": str(raw["label"]),
            "supercategory": str(raw.get("supercategory") or ""),
            "iscrowd": int(raw.get("iscrowd") or 0),
            "bbox_xyxy_norm": bx,
            "centroid_xy": [cx, cy],
            "grid_pos": _grid_pos(cx, cy),
            "bbox_area_frac": round(b_area, 5),
            "has_exact_mask": has_exact_mask,
            "mask_area_frac": m_stats["mask_area_frac"],
            "mask_solidity": round(min(1.0, m_stats["mask_area_frac"] / b_area), 4),
            "boundary_frac": m_stats["boundary_frac"],
            "sdf_peak_norm": m_stats["sdf_peak_norm"],
        }
        if poly:
            ent["outline_poly"] = poly

        # Person keypoints -> face box, pose, facing, contact landmarks
        kp_rec = kp_map.get(int(raw["ann_id"]))
        if kp_rec and kp_rec.get("keypoints"):
            kp_info = analyze_person_keypoints(kp_rec["keypoints"], W, H, raw["bbox_xyxy"])
            if kp_info:
                ent["keypoints"] = kp_info

        # Mask-pooled depth + surface normal stats
        if depth_01 is not None and mask.any():
            d_vals = depth_01[mask]
            d_med = float(np.median(d_vals))
            d_p10 = float(np.percentile(d_vals, 10))
            d_p90 = float(np.percentile(d_vals, 90))
            ent["depth"] = {
                "median": round(d_med, 4),
                "iqr": round(float(np.percentile(d_vals, 75) - np.percentile(d_vals, 25)), 4),
                "p10": round(d_p10, 4),
                "p90": round(d_p90, 4),
                "band": "foreground" if d_med >= 0.66 else ("background" if d_med < 0.33 else "midground"),
            }
        if normals is not None and mask.any():
            n_vals = normals[mask]
            mv = n_vals.mean(axis=0)
            mag = float(np.linalg.norm(mv))
            unit = mv / max(mag, 1e-6)
            ent["normal"] = {
                "mean_vector": [round(float(unit[0]), 4), round(float(unit[1]), 4), round(float(unit[2]), 4)],
                "dominant_facing": _classify_normal(float(unit[0]), float(unit[1]), float(unit[2])),
                "dispersion": round(max(0.0, 1.0 - mag), 4),
            }
        entities.append(ent)

    # Depth rank across entities (1 = nearest to camera)
    depth_order_list: list[str] = []
    if depth_01 is not None and entities:
        ranked = sorted(
            [e for e in entities if "depth" in e],
            key=lambda e: -float(e["depth"]["median"]),
        )
        for rk, e in enumerate(ranked, 1):
            e["depth"]["rank"] = rk
            depth_order_list.append(e["entity_id"])

    # Subject fixation (size + centrality + foreground depth + person saliency)
    subject_scores: list[tuple[float, str]] = []
    for e in entities:
        cx, cy = e["centroid_xy"]
        dist_center = math.hypot(cx - 0.5, cy - 0.5) / 0.7071
        centrality = max(0.0, 1.0 - dist_center)
        area_term = min(1.0, math.sqrt(max(e["mask_area_frac"], e["bbox_area_frac"]) * 4.0))
        depth_term = float(e["depth"]["median"]) if "depth" in e else 0.5
        person_bonus = 0.15 if e["label"] == "person" else 0.0
        sc = 0.45 * area_term + 0.30 * centrality + 0.25 * depth_term + person_bonus
        e["saliency_score"] = round(sc, 4)
        subject_scores.append((sc, e["entity_id"]))
    subject_scores.sort(key=lambda x: -x[0])
    primary_subject = subject_scores[0][1] if subject_scores else None

    # 2D + 3D spatial relations (nearest centroid pairs first)
    relations: list[dict[str, Any]] = []
    seen_rel: set[tuple[str, str, str]] = set()
    pairs = [
        (i, j)
        for i in range(len(entities))
        for j in range(len(entities))
        if i != j
    ]
    pairs.sort(
        key=lambda ij: (
            (entities[ij[0]]["centroid_xy"][0] - entities[ij[1]]["centroid_xy"][0]) ** 2
            + (entities[ij[0]]["centroid_xy"][1] - entities[ij[1]]["centroid_xy"][1]) ** 2
        )
    )

    def _emit_rel(a_id: str, pred: str, b_id: str) -> None:
        key = (a_id, pred, b_id)
        if key not in seen_rel and len(relations) < max_relations:
            seen_rel.add(key)
            relations.append({"subject": a_id, "predicate": pred, "object": b_id})

    CONTAINER_CLASSES = frozenset({
        "bowl", "cup", "vase", "sink", "car", "bus", "truck", "boat", "train",
        "airplane", "refrigerator", "oven", "microwave", "suitcase", "backpack",
        "handbag", "bed", "couch", "dining table",
    })

    for i, j in pairs:
        if len(relations) >= max_relations:
            break
        ei, ej = entities[i], entities[j]
        bi, bj = ei["bbox_xyxy_norm"], ej["bbox_xyxy_norm"]
        cxi, cyi = ei["centroid_xy"]
        cxj, cyj = ej["centroid_xy"]
        if ej["label"] in CONTAINER_CLASSES and ei["label"] != ej["label"] and _box_contains(bj, bi):
            _emit_rel(ei["entity_id"], "inside", ej["entity_id"])
            continue
        dx = cxi - cxj
        dy = cyi - cyj
        if abs(dx) >= abs(dy) and abs(dx) > 0.08:
            _emit_rel(ei["entity_id"], "left_of" if dx < 0 else "right_of", ej["entity_id"])
        elif abs(dy) > 0.08:
            _emit_rel(ei["entity_id"], "above" if dy < 0 else "below", ej["entity_id"])
        if "depth" in ei and "depth" in ej:
            dd = float(ei["depth"]["median"]) - float(ej["depth"]["median"])
            if abs(dd) > 0.10:
                _emit_rel(ei["entity_id"], "in_front_of" if dd > 0 else "behind", ej["entity_id"])

    # Object <-> subject associations (person <-> object via masks, keypoints, depth)
    associations: list[dict[str, Any]] = []
    person_idxs = [i for i, e in enumerate(entities) if e["label"] == "person"]
    obj_idxs = [i for i, e in enumerate(entities) if e["label"] != "person"]
    for pi in person_idxs:
        pe = entities[pi]
        pb = pe["bbox_xyxy_norm"]
        pmask = entity_masks[pi]
        kp = pe.get("keypoints") or {}
        wrists = kp.get("wrists_norm") or []
        ankles = kp.get("ankles_norm") or []
        p_depth = pe.get("depth", {}).get("median")

        for oi in obj_idxs:
            oe = entities[oi]
            ob = oe["bbox_xyxy_norm"]
            omask = entity_masks[oi]
            o_depth = oe.get("depth", {}).get("median")
            depth_close = (p_depth is None or o_depth is None) or (abs(p_depth - o_depth) <= 0.18)
            if not depth_close:
                continue

            iou = _box_iou(pb, ob)
            # Check mask contact (dilated overlap proxy via box + direct mask intersection)
            mask_touch = False
            if pmask is not None and omask is not None:
                if (pmask & omask).any():
                    mask_touch = True
                else:
                    # 1-pixel dilation contact check
                    pad = np.pad(pmask, 2, mode="constant", constant_values=False)
                    dil = (
                        pad[2:-2, 2:-2] | pad[:-4, 2:-2] | pad[4:, 2:-2]
                        | pad[2:-2, :-4] | pad[2:-2, 4:]
                    )
                    mask_touch = bool((dil & omask).any())

            wrist_touch = any(_point_near_box(wx, wy, ob, margin=0.06) for wx, wy in wrists)
            ankle_touch = any(_point_near_box(ax, ay, ob, margin=0.08) for ax, ay in ankles)

            rel_type = None
            conf = 0.0
            if oe["label"] in RIDE_OR_SIT_CLASSES and (ankle_touch or (iou > 0.08 and pe["centroid_xy"][1] <= oe["centroid_xy"][1] + 0.08)):
                rel_type = "riding_or_on"
                conf = 0.85 if (ankle_touch or mask_touch) else 0.65
            elif oe["label"] in WEARABLE_CLASSES and (iou > 0.05 or mask_touch):
                rel_type = "wearing_or_carrying"
                conf = 0.85 if mask_touch else 0.65
            elif oe["label"] in HOLDABLE_CLASSES and (wrist_touch or mask_touch):
                rel_type = "holding_or_touching"
                conf = 0.90 if wrist_touch else 0.70
            elif mask_touch or iou > 0.08:
                rel_type = "interacting_with"
                conf = 0.75 if mask_touch else 0.55
            else:
                dist = math.hypot(pe["centroid_xy"][0] - oe["centroid_xy"][0], pe["centroid_xy"][1] - oe["centroid_xy"][1])
                if dist <= 0.28:
                    rel_type = "near"
                    conf = round(max(0.40, 0.75 - dist), 3)

            if rel_type:
                associations.append({
                    "subject": pe["entity_id"],
                    "relation": rel_type,
                    "object": oe["entity_id"],
                    "object_label": oe["label"],
                    "confidence": round(conf, 3),
                })

    associations.sort(key=lambda a: -float(a["confidence"]))
    associations = associations[:16]

    depth_summary, normal_summary = (
        summarize_depth_and_normals(depth_01, normals)
        if (depth_01 is not None and normals is not None)
        else (None, None)
    )
    comp = _image_composition_stats(image, entities)
    comp["fg_coverage_frac"] = round(float(union_fg.mean()), 4)
    crowd_cats = sorted({str(it["label"]) for it in raw_insts if int(it.get("iscrowd") or 0) > 0})

    return {
        "image_id": int(coco_rec["image_id"]),
        "coco_split": str(coco_rec["coco_split"]),
        "width": W,
        "height": H,
        "human_captions": list(coco_rec.get("captions") or []),
        "total_instances": len(raw_insts),
        "category_counts": dict(sorted(full_counts.items())),
        "crowd_categories": crowd_cats,
        "primary_subject": primary_subject,
        "depth_order": depth_order_list,
        "entities": entities,
        "spatial_relations": relations,
        "object_subject_associations": associations,
        "depth_summary": depth_summary,
        "normal_summary": normal_summary,
        "composition": comp,
    }


def _plain_entity_name(eid: str) -> str:
    """Strip disambiguation suffix ('person_2' -> 'person') for natural text helpers."""
    if "_" in eid and eid.rsplit("_", 1)[1].isdigit():
        return eid.rsplit("_", 1)[0]
    return eid


def format_geometry_helper(ms: dict[str, Any]) -> str:
    """Compact factual geometry anchor string (crowd-safe, no numbered IDs, no false 'inside')."""
    parts: list[str] = []
    counts = ms.get("category_counts") or {}
    crowd = set(ms.get("crowd_categories") or ())
    if counts:
        c_str = ", ".join(
            (f"many {k}" if k in crowd else f"{n} {k}")
            for k, n in list(counts.items())[:12]
        )
        parts.append(f"COCO objects: {c_str}")
    prim = ms.get("primary_subject")
    if prim:
        ent = next((e for e in ms.get("entities") or [] if e["entity_id"] == prim), None)
        if ent:
            extra = [ent["grid_pos"]]
            if "depth" in ent:
                extra.append(ent["depth"]["band"])
            if "keypoints" in ent and ent["keypoints"].get("pose_class"):
                extra.append(ent["keypoints"]["pose_class"])
            parts.append(f"primary subject: {_plain_entity_name(prim)} ({', '.join(extra)})")
    assocs = ms.get("object_subject_associations") or []
    if assocs:
        a_str = "; ".join(
            f"{_plain_entity_name(a['subject'])} {a['relation'].replace('_', ' ')} {_plain_entity_name(a['object'])}"
            for a in assocs[:5]
        )
        parts.append(f"associations: {a_str}")
    rels = [r for r in (ms.get("spatial_relations") or []) if r.get("predicate") != "inside"]
    if rels:
        r_str = "; ".join(
            f"{_plain_entity_name(r['subject'])} {r['predicate'].replace('_', ' ')} {_plain_entity_name(r['object'])}"
            for r in rels[:5]
        )
        parts.append(f"spatial: {r_str}")
    return " | ".join(parts)
