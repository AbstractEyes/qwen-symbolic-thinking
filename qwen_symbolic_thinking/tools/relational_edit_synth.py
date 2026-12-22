"""Relational 3D & Scene-Control Edit Dataset Extractor (`Qwen-Image-2512` + `Qwen-Image-Edit-2511`, 100% Apache-2.0).

Synthesizes pure `Apache-2.0` relational scene families directly from clean Lucia 9B v1.2 `SceneDoc`
blueprints (or curated official-dataset mirror blueprints), pairing each native `1024px` base scene
with explicitly defined edit points across four structured relational edit axes:

  1. `style_spectrum`  — Object-level style / material editing with locked scene, camera & lighting continuity
  2. `spatial_add` / `spatial_swap` / `spatial_remove` — Defined-point 3D object placement / swap / removal
  3. `mobility_3d`     — 3D anatomical pose / limb mobility preserving adult identity, outfit & environment
  4. `optics_shift`    — Global lighting / atmosphere counterfactual preserving exact 3D scene geometry

Every `(I_base, I_edit)` pair passes a fast pixel-diff + `Depth-Anything-V2-Small` (`Apache-2.0`)
geometric verification gate checking background stability (`outside_mask_l1`), expected edit-point
spatial hit (`edit_point_hit`), and 3D depth lock/delta — storing compact WebP images + lightweight
relational JSONL graphs (masks reconstructed on the fly at training time, zero giant mask bloat).

Queue & extractions live in `AbstractPhil/qwen-image-edit-extractions-prep` (`repo_type="dataset"`),
designed for continuous rapid iteration via `queue.run_queue("relational_edit_v1", ...)`.
"""
from __future__ import annotations

import collections
import gc
import io
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .. import EXTRACTION_REPO, __version__, chain, hub
from .coco_gt_geometry import DEPTH_MODEL_ID, DepthNormalEstimator
from .commercial_highres_specs import compute_edit_diff_geometry
from .edit_quality import (
    check_image_integrity,
    classify_edit_taxonomy,
    extract_avoid_terms,
    extract_clean_edit_bbox,
)
from .multi_domain_dual_extract import assign_deterministic_split, text_safety_reason

PREP_DATASET_REPO = "AbstractPhil/qwen-image-edit-extractions-prep"
DEFAULT_RE_OUT_PREFIX = "extractions/relational_edit_v1"

# Strictly Apache-2.0 upstream model IDs (NEVER Qwen-Image-2.1 license:other!)
BASE_T2I_MODEL_ID = "Qwen/Qwen-Image-2512"
EDIT_MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
LIGHTNING_T2I_LORA_REPO = "lightx2v/Qwen-Image-2512-Lightning"
LIGHTNING_T2I_LORA_WEIGHT = "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"
LIGHTNING_EDIT_LORA_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LIGHTNING_EDIT_LORA_WEIGHT = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
MULTI_ANGLE_LORA_REPO = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
MULTI_ANGLE_LORA_WEIGHT = "qwen-image-edit-2511-multiple-angles-lora.safetensors"

# Standard Qwen-Image aspect buckets (multiples of 64/32, native ~1MP)
ASPECT_BUCKETS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1280, 768),
    "9:16": (768, 1280),
}

# Canonical named spatial anchor boxes [x0, y0, x1, y1] in normalized [0, 1] image coords
NAMED_EDIT_REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "center": (0.20, 0.20, 0.80, 0.80),
    "foreground_left": (0.02, 0.40, 0.52, 0.98),
    "foreground_center": (0.22, 0.42, 0.78, 0.98),
    "foreground_right": (0.48, 0.40, 0.98, 0.98),
    "midground_left": (0.04, 0.22, 0.52, 0.80),
    "midground_center": (0.22, 0.22, 0.78, 0.80),
    "midground_right": (0.48, 0.22, 0.96, 0.80),
    "tabletop_left": (0.05, 0.35, 0.55, 0.92),
    "tabletop_center": (0.20, 0.35, 0.80, 0.92),
    "tabletop_right": (0.45, 0.35, 0.95, 0.92),
    "upper_center": (0.15, 0.02, 0.85, 0.55),
    "full_subject": (0.15, 0.05, 0.85, 0.98),
    "global": (0.0, 0.0, 1.0, 1.0),
}

DEFAULT_NEGATIVE_PROMPT = (
    "low resolution, blurry, deformed limbs, extra arms, mutated hands, extra fingers, "
    "oversaturated plastic skin, garbled text, watermark, frame border, chaotic composition"
)

# ---------------------------------------------------------------------------
# Curated Pure-Apache Mirror Blueprints (Pilot Gate 0 across 4 Official-Dataset Mirror Domains)
# ---------------------------------------------------------------------------

CURATED_MIRROR_BLUEPRINTS: Tuple[Dict[str, Any], ...] = (
    # --- Domain 1: mirror_coco_tabletop (COCO / OpenImages-BBox / ABO pure-Apache mirror) ---
    {
        "scene_key": "coco_oak_breakfast_table",
        "domain_mirror": "mirror_coco_tabletop",
        "aspect": "4:3",
        "base_prompt": (
            "Natural daylight photograph of a warm oak kitchen table viewed from a slight 25-degree downward angle. "
            "On the left side of the tabletop sits a matte terracotta ceramic coffee mug filled with black coffee. "
            "In the center rests a shallow white porcelain bowl holding three ripe yellow lemons. "
            "On the right side lies an open linen-bound notebook with a brass fountain pen beside it. "
            "Soft morning window light enters from the upper right, casting crisp contact shadows across the wood grain; "
            "a blurred sage-green tiled kitchen wall forms the background."
        ),
        "base_scenedoc": (
            "see: a matte terracotta coffee mug, a white bowl with three yellow lemons, and an open linen notebook with a brass pen on an oak kitchen table\n"
            "hold: smooth glazed terracotta cylinder, porcelain bowl, brushed brass pen, grained oak planks\n"
            "place: foreground left terracotta mug, tabletop center porcelain lemon bowl, tabletop right open notebook, soft sage tile wall in background\n"
            "light: soft morning window light from upper right with crisp contact shadows, 50mm f/2.8 natural depth of field\n"
            "feel: quiet, sunlit, grounded everyday domestic still life"
        ),
        "edits": [
            {
                "op_id": "style_mug_cobalt_glass",
                "op_type": "style_spectrum",
                "target_entity": "terracotta coffee mug",
                "expected_region": "tabletop_left",
                "instruction": (
                    "Keep the exact oak table, white bowl of three lemons, open notebook, brass pen, camera angle, "
                    "lighting, and sage kitchen background completely unchanged. Change ONLY the matte terracotta coffee mug "
                    "on the left into a translucent frosted cobalt-blue blown glass coffee mug of the exact same shape and position, "
                    "refracting the warm morning window light cleanly onto the oak wood."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "coffee mug", "from": "matte terracotta ceramic", "to": "frosted cobalt-blue blown glass"},
            },
            {
                "op_id": "spatial_swap_lemons_croissants",
                "op_type": "spatial_swap",
                "target_entity": "white bowl with three yellow lemons",
                "expected_region": "tabletop_center",
                "instruction": (
                    "Keep the oak table, the terracotta mug on the left, the open notebook and brass pen on the right, "
                    "and the entire kitchen background and lighting completely unchanged. Replace ONLY the white porcelain bowl "
                    "of three yellow lemons in the center with a rustic woven wicker basket holding two golden flaky croissants "
                    "occupying the exact same central tabletop footprint with matching contact shadows."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_swap", "entity": "center vessel", "from": "white porcelain bowl with three yellow lemons", "to": "woven wicker basket with two golden croissants"},
            },
            {
                "op_id": "spatial_remove_notebook",
                "op_type": "spatial_remove",
                "target_entity": "open linen notebook and brass pen",
                "expected_region": "tabletop_right",
                "instruction": (
                    "Keep the oak table, the terracotta coffee mug on the left, the white bowl of three yellow lemons in the center, "
                    "the lighting, and the background completely unchanged. Cleanly remove ONLY the open linen notebook and brass fountain pen "
                    "from the right side of the table, revealing continuous natural oak wood grain with realistic lighting."
                ),
                "scenedoc_delta": {"facet": "LAYOUT", "field": "object_remove", "entity": "open notebook and brass pen", "from": "tabletop_right", "to": "removed"},
            },
            {
                "op_id": "optics_golden_sunset",
                "op_type": "optics_shift",
                "target_entity": "entire scene lighting",
                "expected_region": "global",
                "instruction": (
                    "Keep every single object, its exact position, material, shape, and camera framing completely locked and unchanged "
                    "(the terracotta mug on the left, white bowl of three lemons in the center, open notebook and brass pen on the right). "
                    "Shift ONLY the lighting from bright morning daylight to warm amber late-evening candlelight entering from the left, "
                    "casting long soft shadows to the right with warm specular glints."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "lighting", "from": "soft morning window light from upper right", "to": "warm amber evening candlelight from left with long shadows"},
            },
        ],
    },
    {
        "scene_key": "coco_workshop_workbench",
        "domain_mirror": "mirror_coco_tabletop",
        "aspect": "4:3",
        "base_prompt": (
            "Crisp editorial photograph of a carpenter's solid maple workbench in a sunlit studio. "
            "In the foreground center sits a vintage green cast-iron hand plane resting on wood shavings. "
            "On the left stands a glass mason jar filled with steel wood chisels. "
            "On the right sits a folded yellow canvas tool roll. Overhead diffused skylight illuminates the bench; "
            "a pegboard wall with neatly hung clamps sits out of focus in the background."
        ),
        "base_scenedoc": (
            "see: a vintage green cast-iron hand plane in wood shavings, a glass jar of steel chisels, and a folded yellow canvas tool roll on a maple workbench\n"
            "hold: painted cast iron, clear glass, forged steel blades, heavy woven yellow canvas, solid maple wood\n"
            "place: tabletop left glass chisel jar, foreground center green hand plane, tabletop right yellow tool roll, pegboard wall in background\n"
            "light: bright diffused overhead studio skylight with crisp wood-grain texture and tight contact shadows\n"
            "feel: tactile, orderly craftsman workshop atmosphere"
        ),
        "edits": [
            {
                "op_id": "style_plane_brushed_copper",
                "op_type": "style_spectrum",
                "target_entity": "green cast-iron hand plane",
                "expected_region": "foreground_center",
                "instruction": (
                    "Keep the maple workbench, wood shavings, glass jar of chisels on the left, yellow tool roll on the right, "
                    "pegboard wall, camera angle, and lighting completely unchanged. Change ONLY the painted green body of the hand plane "
                    "in the center into polished brushed copper and dark walnut wood of the exact same 3D shape and orientation."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "hand plane", "from": "green painted cast iron", "to": "brushed copper and dark walnut"},
            },
            {
                "op_id": "spatial_add_tape_measure",
                "op_type": "spatial_add",
                "target_entity": "red metal tape measure",
                "expected_region": "foreground_right",
                "instruction": (
                    "Keep the workbench, chisel jar on the left, green hand plane in the center, folded yellow tool roll, "
                    "and pegboard background completely unchanged. Place a compact red steel tape measure resting naturally on the maple bench "
                    "in the right foreground just in front of the yellow tool roll, casting a matching diffused contact shadow."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": "red steel tape measure", "from": "empty", "to": "foreground_right"},
            },
            {
                "op_id": "spatial_remove_chisel_jar",
                "op_type": "spatial_remove",
                "target_entity": "glass mason jar of chisels",
                "expected_region": "tabletop_left",
                "instruction": (
                    "Keep the maple workbench, green hand plane, wood shavings, yellow tool roll, lighting, and pegboard background "
                    "completely unchanged. Cleanly remove ONLY the glass mason jar and steel chisels from the left side of the workbench, "
                    "leaving bare worn maple wood and continuous background pegboard."
                ),
                "scenedoc_delta": {"facet": "LAYOUT", "field": "object_remove", "entity": "glass jar of chisels", "from": "tabletop_left", "to": "removed"},
            },
        ],
    },
    # --- Domain 2: mirror_docci_arch (DOCCI / ArchDaily camera-grounded architecture mirror) ---
    {
        "scene_key": "docci_brutalist_courtyard",
        "domain_mirror": "mirror_docci_arch",
        "aspect": "4:3",
        "base_prompt": (
            "Architectural documentary photograph shot on 28mm full-frame lens looking across a minimalist modern courtyard. "
            "Smooth board-formed gray concrete walls frame a recessed glass entryway on the left. "
            "In the center foreground sits a single low rectilinear travertine stone bench on pale gravel. "
            "On the right rises a sculptural olive tree planted in a square weathered steel planter. "
            "Clear late-afternoon sunlight casts sharp diagonal architectural shadows across the concrete facade."
        ),
        "base_scenedoc": (
            "see: a minimalist architectural courtyard with board-formed concrete walls, a glass entryway, a low travertine stone bench, and an olive tree in a steel planter\n"
            "hold: board-formed concrete, honed travertine limestone, pale pea gravel, weathered corten steel, silver-green olive foliage\n"
            "place: midground left recessed glass doorway, foreground center low travertine bench, midground right olive tree in square planter\n"
            "light: crisp late-afternoon directional sunlight casting geometric diagonal shadows across concrete, 28mm architectural perspective\n"
            "feel: serene, geometric, modern architectural stillness"
        ),
        "edits": [
            {
                "op_id": "style_bench_glazed_emerald",
                "op_type": "style_spectrum",
                "target_entity": "low travertine stone bench",
                "expected_region": "foreground_center",
                "instruction": (
                    "Keep the concrete architecture, recessed glass doorway, olive tree, steel planter, gravel ground, "
                    "camera lens perspective, and sunlight shadows completely unchanged. Transform ONLY the low travertine stone bench "
                    "in the center foreground into a glossy emerald-green glazed ceramic tile bench of the exact same rectangular geometry and footprint."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "courtyard bench", "from": "honed travertine stone", "to": "glossy emerald-green glazed ceramic tile"},
            },
            {
                "op_id": "spatial_add_terracotta_vessel",
                "op_type": "spatial_add",
                "target_entity": "tall fluted terracotta amphora",
                "expected_region": "foreground_left",
                "instruction": (
                    "Keep the concrete walls, doorway, travertine bench, olive tree, and sunlight shadows completely unchanged. "
                    "Add a single tall fluted terracotta ceramic amphora standing on the gravel in the left foreground beside the glass entryway, "
                    "casting a matching crisp diagonal afternoon shadow onto the gravel."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": "fluted terracotta amphora", "from": "empty", "to": "foreground_left"},
            },
            {
                "op_id": "optics_blue_hour_interior_glow",
                "op_type": "optics_shift",
                "target_entity": "entire courtyard lighting",
                "expected_region": "global",
                "instruction": (
                    "Keep the exact concrete walls, travertine bench, olive tree, steel planter, gravel, and camera framing completely locked. "
                    "Shift ONLY the time of day and lighting from late-afternoon sun to cool twilight blue hour, with warm 2700K interior light "
                    "glowing softly out through the recessed glass doorway on the left and subtle uplighting beneath the olive tree."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "lighting", "from": "late-afternoon directional sun", "to": "twilight blue hour with warm interior glow from glass entryway"},
            },
        ],
    },
    {
        "scene_key": "docci_nordic_reading_nook",
        "domain_mirror": "mirror_docci_arch",
        "aspect": "3:4",
        "base_prompt": (
            "Interior architectural photograph of a bright Scandinavian reading corner with pale whitewashed pine floorboards "
            "and a tall mullioned window on the left. Centered in the room sits a mid-century tan leather lounge chair "
            "angled slightly toward the window, paired with a slim black steel floor lamp behind its right shoulder. "
            "A cream wool rug anchors the floor beneath the chair; built-in birch bookshelves line the rear wall."
        ),
        "base_scenedoc": (
            "see: a Scandinavian reading corner with a tan leather lounge chair, black steel floor lamp, cream wool rug, tall window, and birch bookshelves\n"
            "hold: stitched tan leather, bent birch plywood, matte black steel, looped cream wool, whitewashed pine planks\n"
            "place: midground left tall window, midground center angled tan leather chair, midground right black floor lamp, rear wall birch bookshelves\n"
            "light: cool northern daylight streaming softly from the left window across the leather and floorboards\n"
            "feel: calm, airy, curated architectural interior"
        ),
        "edits": [
            {
                "op_id": "style_chair_rust_boucle",
                "op_type": "style_spectrum",
                "target_entity": "tan leather lounge chair",
                "expected_region": "midground_center",
                "instruction": (
                    "Keep the tall window, pine floorboards, cream wool rug, black steel floor lamp, birch bookshelves, camera angle, "
                    "and northern daylight completely unchanged. Re-upholster ONLY the tan leather lounge chair in the center into "
                    "textured burnt-terracotta wool boucle fabric while keeping its exact bentwood frame, pose, and contact shadows."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "lounge chair", "from": "stitched tan leather", "to": "burnt-terracotta wool boucle"},
            },
            {
                "op_id": "spatial_add_side_table_lamp",
                "op_type": "spatial_add",
                "target_entity": "round walnut side table with ceramic vase",
                "expected_region": "foreground_left",
                "instruction": (
                    "Keep the lounge chair, floor lamp, cream rug, bookshelves, window, and lighting completely unchanged. "
                    "Place a small round dark-walnut three-legged side table holding a matte white ceramic bud vase in the left foreground "
                    "between the window and the lounge chair, grounded naturally on the rug edge."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": "round walnut side table with white bud vase", "from": "empty", "to": "foreground_left"},
            },
            {
                "op_id": "spatial_remove_floor_lamp",
                "op_type": "spatial_remove",
                "target_entity": "black steel floor lamp",
                "expected_region": "midground_right",
                "instruction": (
                    "Keep the tan leather chair, cream rug, window, birch bookshelves, pine floor, and daylight completely unchanged. "
                    "Cleanly remove ONLY the slim black steel floor lamp on the right behind the chair, reconstructing the continuous birch bookshelves cleanly."
                ),
                "scenedoc_delta": {"facet": "LAYOUT", "field": "object_remove", "entity": "black steel floor lamp", "from": "midground_right", "to": "removed"},
            },
        ],
    },
    # --- Domain 3: mirror_deepfashion_mobility (Clothed adult apparel + 3D anatomical mobility mirror) ---
    {
        "scene_key": "fashion_botanist_courtyard_adult",
        "domain_mirror": "mirror_deepfashion_mobility",
        "aspect": "3:4",
        "base_prompt": (
            "Full-body natural-light street fashion photograph of a 32-year-old adult woman with shoulder-length dark brown hair "
            "standing centered on a stone sidewalk outside a brick conservatory. She wears a tailored olive-green linen blazer "
            "over a crisp cream cotton t-shirt, relaxed dark indigo straight-leg denim trousers, and brown leather loafers. "
            "She stands facing forward in a relaxed neutral posture with both hands resting loosely at her sides, looking toward the camera. "
            "Soft overcast daylight renders natural skin texture and realistic fabric drape."
        ),
        "base_scenedoc": (
            "see: a 32-year-old adult woman in an olive linen blazer, cream tee, dark indigo jeans, and brown loafers standing outside a brick conservatory\n"
            "hold: slubbed olive linen fabric, crisp cotton knit, selvedge dark denim, burnished brown leather, weathered red brick\n"
            "place: full subject centered on stone sidewalk facing camera with relaxed arms at sides, brick conservatory entrance behind\n"
            "light: even soft overcast daylight with natural skin pores, realistic clothing folds, and grounded shoe shadows\n"
            "feel: candid, authentic urban fashion documentary"
        ),
        "edits": [
            {
                "op_id": "style_blazer_camel_corduroy",
                "op_type": "style_spectrum",
                "target_entity": "olive-green linen blazer",
                "expected_region": "full_subject",
                "instruction": (
                    "Keep the exact same adult woman, her face, hair, neutral standing pose, cream t-shirt, dark indigo jeans, "
                    "brown loafers, stone sidewalk, brick conservatory background, and overcast daylight completely unchanged. "
                    "Change ONLY her olive-green linen blazer into a rich camel-tan wide-wale corduroy blazer of the exact same tailored cut and fit."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "garment_material", "entity": "blazer", "from": "olive-green linen", "to": "camel-tan wide-wale corduroy"},
            },
            {
                "op_id": "mobility_turn_and_coffee",
                "op_type": "mobility_3d",
                "target_entity": "adult woman body posture",
                "expected_region": "full_subject",
                "instruction": (
                    "Keep the exact same 32-year-old woman, identical face, hair, olive-green linen blazer, cream t-shirt, dark indigo jeans, "
                    "brown loafers, brick conservatory background, stone sidewalk, and overcast daylight unchanged. "
                    "Articulate her 3D body pose so she turns three-quarters toward the right, bends her right elbow to hold a white ceramic "
                    "takeaway coffee cup naturally at chest height with anatomically accurate five-finger grip, while her left hand rests inside her trouser pocket."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "pose_mobility_3d", "entity": "adult woman", "from": "standing front-facing arms at sides", "to": "turned three-quarters right holding coffee cup in right hand, left hand in pocket"},
            },
            {
                "op_id": "spatial_add_leather_tote",
                "op_type": "spatial_add",
                "target_entity": "structured cognac leather tote bag",
                "expected_region": "midground_right",
                "instruction": (
                    "Keep the exact same woman, face, standing pose, olive blazer, jeans, shoes, brick conservatory, and lighting completely unchanged. "
                    "Add a structured cognac leather tote bag hanging naturally from her left shoulder by its strap, resting against her left hip with natural weight and shadow."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": "cognac leather tote bag", "from": "none", "to": "left_shoulder"},
            },
        ],
    },
    {
        "scene_key": "fashion_ceramist_studio_adult",
        "domain_mirror": "mirror_deepfashion_mobility",
        "aspect": "3:4",
        "base_prompt": (
            "Full-body editorial photograph of a 38-year-old adult man with short salt-and-pepper beard standing centered "
            "inside a sunlit pottery workshop beside wooden drying shelves filled with unfired clay bowls. "
            "He wears a charcoal heavy-cotton chore jacket over a heather-gray henley shirt, khaki canvas work pants, "
            "and worn tan suede boots. He stands squarely facing the camera with both arms relaxed at his sides. "
            "Warm diffused daylight enters from a tall industrial window to the right."
        ),
        "base_scenedoc": (
            "see: a 38-year-old adult man in a charcoal chore jacket, gray henley, khaki work pants, and suede boots standing in a sunlit pottery studio\n"
            "hold: brushed cotton duck canvas, rib-knit cotton, suede leather, raw stoneware clay vessels, pine shelving\n"
            "place: full subject centered on concrete workshop floor facing camera, wooden pottery shelves behind left and industrial window right\n"
            "light: warm directional window daylight from the right highlighting natural beard texture and fabric creases\n"
            "feel: grounded, artisanal studio portrait"
        ),
        "edits": [
            {
                "op_id": "style_jacket_indigo_denim",
                "op_type": "style_spectrum",
                "target_entity": "charcoal chore jacket",
                "expected_region": "full_subject",
                "instruction": (
                    "Keep the exact same 38-year-old man, identical face, beard, standing pose, gray henley, khaki pants, tan suede boots, "
                    "pottery shelves, studio background, and right-side daylight completely unchanged. Change ONLY his charcoal chore jacket "
                    "into a faded medium-indigo selvedge denim chore jacket with brass buttons of the exact same fit and drape."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "garment_material", "entity": "chore jacket", "from": "charcoal cotton canvas", "to": "faded medium-indigo selvedge denim with brass buttons"},
            },
            {
                "op_id": "mobility_inspect_vase",
                "op_type": "mobility_3d",
                "target_entity": "adult man body posture",
                "expected_region": "full_subject",
                "instruction": (
                    "Keep the exact same 38-year-old man, identical face, beard, charcoal chore jacket, gray henley, khaki pants, suede boots, "
                    "pottery workshop, shelves, and right-side window lighting unchanged. Change ONLY his 3D posture so he turns slightly left "
                    "and holds a hand-thrown raw stoneware vase with both hands at waist-to-chest height, looking down calmly at the rim with natural finger placement."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "pose_mobility_3d", "entity": "adult man", "from": "standing facing camera arms relaxed", "to": "turned slightly left cradling stoneware vase with both hands looking down at rim"},
            },
            {
                "op_id": "optics_warm_tungsten_evening",
                "op_type": "optics_shift",
                "target_entity": "entire studio lighting",
                "expected_region": "global",
                "instruction": (
                    "Keep the exact same man, pose, clothing, shelves, pottery, and camera framing completely locked. "
                    "Change ONLY the lighting from bright afternoon window daylight to warm evening overhead tungsten workshop pendant lighting "
                    "with deep blue twilight visible outside the right window."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "lighting", "from": "afternoon industrial window daylight", "to": "warm overhead tungsten workshop lighting with evening twilight window"},
            },
        ],
    },
    # --- Domain 4: mirror_storybook_pets (Multi-entity spatial binding showcase — led by the Pet Bus!) ---
    {
        "scene_key": "storybook_pet_bus_flagship",
        "domain_mirror": "mirror_storybook_pets",
        "aspect": "1:1",
        "base_prompt": (
            "Charming crisp 2D storybook vector illustration with clean dark ink outlines and warm flat pastel colors. "
            "A cheerful yellow-and-coral retro mini-bus drives left-to-right along a sunny country road with green grass and small flowers in the foreground. "
            "Seated neatly in a row along the roof of the bus are five smiling cartoon pets: a tabby cat, a gray puppy, a small brown bear, a white bunny, and a golden shiba. "
            "Peeking happily out of the side windows are a calico cat, a round bear cub, and a floppy-eared rabbit, while a cheerful corgi dog in a blue sweater steers the wheel behind the windshield. "
            "Bright sky-blue background with fluffy cream clouds and rounded green trees."
        ),
        "base_scenedoc": (
            "see: a cheerful yellow-and-coral cartoon mini-bus packed with smiling cats, dogs, bears, and bunnies riding on the roof and peeking out every window\n"
            "hold: clean dark ink linework, warm matte flat storybook gouache fills, soft cream clouds, sunny pastel palette\n"
            "place: foreground center yellow-and-coral bus driving right, upper center row of five smiling rooftop pets, side windows filled with peeking animals, front windshield corgi driver\n"
            "light: bright cheerful flat storybook daylight with soft road shadow beneath tires\n"
            "feel: joyful, whimsical, heartwarming children's book charm"
        ),
        "edits": [
            {
                "op_id": "style_bus_mint_retro",
                "op_type": "style_spectrum",
                "target_entity": "yellow-and-coral bus body",
                "expected_region": "center",
                "instruction": (
                    "Keep every single cartoon animal on the roof, inside the windows, and driving the wheel, plus the road, "
                    "flowers, trees, sky, clouds, and crisp ink illustration style completely unchanged. "
                    "Repaint ONLY the yellow-and-coral body of the mini-bus into mint-teal on top and warm cream on the lower panel "
                    "with a thin terracotta stripe."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_color", "entity": "mini-bus body", "from": "yellow and coral", "to": "mint-teal and cream with terracotta stripe"},
            },
            {
                "op_id": "spatial_add_red_balloon",
                "op_type": "spatial_add",
                "target_entity": "bunch of pastel party balloons",
                "expected_region": "upper_center",
                "instruction": (
                    "Keep the entire bus, all animals on the roof and windows, the road, trees, and storybook art style completely unchanged. "
                    "Add a cheerful cluster of three pastel balloons (red, sky blue, and sunshine yellow) tied by thin strings to the rear roof rack "
                    "floating gently backward in the breeze above the left side of the bus."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": "cluster of three pastel balloons", "from": "empty", "to": "upper_center_rear_roof"},
            },
            {
                "op_id": "optics_starry_twilight_headlights",
                "op_type": "optics_shift",
                "target_entity": "entire storybook atmosphere",
                "expected_region": "global",
                "instruction": (
                    "Keep the exact bus, every single cartoon pet on the roof and inside the windows, the road, and the crisp storybook ink linework locked. "
                    "Shift ONLY the time of day from sunny daytime to a cozy starry lavender-indigo twilight sky with a crescent moon, "
                    "turning on the bus's warm glowing yellow headlights and cozy warm golden light inside the bus windows."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "lighting", "from": "bright sunny blue sky daytime", "to": "cozy starry twilight with glowing yellow headlights and warm interior window light"},
            },
        ],
    },
    {
        "scene_key": "coco_ceramic_teapot_stilllife",
        "domain_mirror": "mirror_coco_tabletop",
        "aspect": "1:1",
        "base_prompt": (
            "High-resolution studio still-life photograph on a matte slate-gray stone plinth against a soft warm plaster backdrop. "
            "Centered on the plinth stands a round speckled cream stoneware teapot with a curved bamboo handle. "
            "To its left sits a small matching ceramic teacup; to its right rests a dark bronze tea caddy tin. "
            "Soft raking side light from the left defines the speckled stoneware glaze and casts clean velvety shadows to the right."
        ),
        "base_scenedoc": (
            "see: a speckled cream stoneware teapot with a bamboo handle, a small matching teacup, and a dark bronze tea caddy on a slate stone plinth\n"
            "hold: speckled matte stoneware glaze, bent blond bamboo, patinated dark bronze, honed slate stone\n"
            "place: tabletop left matching ceramic teacup, center speckled stoneware teapot, tabletop right bronze tea caddy, warm plaster wall behind\n"
            "light: soft raking side light from the left with velvety contact shadows extending right\n"
            "feel: tranquil, sculptural wabi-sabi still life"
        ),
        "edits": [
            {
                "op_id": "style_teapot_hammered_brass",
                "op_type": "style_spectrum",
                "target_entity": "speckled cream stoneware teapot",
                "expected_region": "center",
                "instruction": (
                    "Keep the slate plinth, small cream teacup on the left, dark bronze tea caddy on the right, plaster backdrop, "
                    "camera framing, and left-side raking light completely unchanged. Transform ONLY the central stoneware teapot body "
                    "into hand-hammered satin antique brass while keeping its exact round silhouette, curved bamboo handle, and spout."
                ),
                "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "teapot", "from": "speckled cream stoneware", "to": "hand-hammered satin antique brass"},
            },
            {
                "op_id": "spatial_swap_caddy_matcha_whisk",
                "op_type": "spatial_swap",
                "target_entity": "dark bronze tea caddy tin",
                "expected_region": "tabletop_right",
                "instruction": (
                    "Keep the slate plinth, speckled cream teapot in the center, small teacup on the left, plaster backdrop, "
                    "and left-side raking light completely unchanged. Replace ONLY the dark bronze tea caddy tin on the right "
                    "with an upright blond bamboo matcha whisk resting on a tiny celadon ceramic whisk stand in the exact same position."
                ),
                "scenedoc_delta": {"facet": "ENTITY", "field": "object_swap", "entity": "right tea accessory", "from": "dark bronze tea caddy tin", "to": "bamboo matcha whisk on celadon ceramic stand"},
            },
            {
                "op_id": "spatial_remove_teacup",
                "op_type": "spatial_remove",
                "target_entity": "small ceramic teacup",
                "expected_region": "tabletop_left",
                "instruction": (
                    "Keep the slate plinth, central stoneware teapot, dark bronze tea caddy on the right, plaster backdrop, "
                    "and left-side lighting completely unchanged. Cleanly remove ONLY the small ceramic teacup on the left, "
                    "leaving bare honed slate stone and continuous plaster background."
                ),
                "scenedoc_delta": {"facet": "LAYOUT", "field": "object_remove", "entity": "ceramic teacup", "from": "tabletop_left", "to": "removed"},
            },
        ],
    },
)


# ---------------------------------------------------------------------------
# Automatic Relational Blueprint Synthesis from Live Apache Lucia 9B SceneDocs
# ---------------------------------------------------------------------------

_STYLE_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("frosted cobalt-blue blown glass", "translucent frosted cobalt glass"),
    ("brushed antique brass", "warm satin brushed brass metal"),
    ("hand-carved dark walnut wood", "rich oiled walnut wood grain"),
    ("matte glazed emerald ceramic", "glossy deep-emerald stoneware glaze"),
    ("woven natural oatmeal linen", "textured woven linen fabric"),
    ("terracotta matte clay", "warm unglazed terracotta ceramic"),
)

_OPTICS_SHIFTS: Tuple[Tuple[str, str], ...] = (
    (
        "golden-hour sunset light entering low from the left casting long warm amber shadows",
        "low golden-hour sunlight from the left with warm amber highlights and long soft shadows",
    ),
    (
        "cool overcast blue-hour twilight with subtle warm practical interior light",
        "cool twilight blue-hour atmosphere with soft diffused shadows",
    ),
    (
        "crisp high-contrast studio directional side light from the upper right",
        "crisp directional side key light from upper right with clean contact shadows",
    ),
)

_ADD_PROPS: Tuple[Tuple[str, str], ...] = (
    ("a small matte terracotta ceramic vase with a single olive branch", "foreground_left"),
    ("a neatly folded linen cloth and a brass compass", "foreground_right"),
    ("a vintage dark-leather-bound hardcover book", "foreground_left"),
    ("a clear glass carafe filled with fresh water", "foreground_right"),
)


def _first_noun_phrase_from_scenedoc(scenedoc: str, fallback: str = "the primary foreground subject") -> str:
    """Extract a concrete primary visible entity from Lucia SceneDoc `see:` / `prompt:` lines."""
    parsed = chain.parse(scenedoc or "")
    for th in parsed.get("thoughts") or []:
        if str(th.get("step") or "").lower() == "see":
            txt = str(th.get("text") or "").strip()
            if txt:
                # Take the opening subject clause up to comma/preposition/verb
                m = re.match(r"^(?:an?|the)\s+([a-z0-9,\-\s]{3,42}?)(?:\s+(?:is|are|sits|stands|rests|lies|in|on|at|with|beside|near|against|over|under)\b|[,.]|$)", txt, re.I)
                if m:
                    cand = re.sub(r"\s+", " ", m.group(1)).strip(" ,-")
                    if len(cand) >= 3 and text_safety_reason(cand) is None:
                        return cand
    return fallback


def build_blueprint_from_apache_scenedoc(
    row: Dict[str, Any],
    *,
    idx: int = 0,
    max_edits: int = 3,
) -> Optional[Dict[str, Any]]:
    """Convert any clean-room Apache/MIT/CC0 Lucia 9B SceneDoc row into a relational edit blueprint."""
    if str(row.get("rejected") or "").strip():
        return None
    tier = str(row.get("license_tier") or "")
    if tier not in ("apache_2_0", "mit", "cc0_cdla"):
        return None
    scenedoc = str(row.get("text") or row.get("lucia_scenedoc") or "").strip()
    w = row.get("wordings") or {}
    prompt = str(row.get("prompt") or (w.get("prompt") if isinstance(w, dict) else "") or "").strip()
    if not prompt or not scenedoc:
        return None
    if text_safety_reason(f"{prompt} {scenedoc}") is not None:
        return None

    sid = str(row.get("sample_id") or f"seed_{idx:05d}")
    ds = str(row.get("dataset") or "apache_seed")
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    iw, ih = int(meta.get("width") or 1024), int(meta.get("height") or 1024)
    if ih > iw * 1.15:
        aspect = "3:4"
    elif iw > ih * 1.15:
        aspect = "4:3"
    else:
        aspect = "1:1"

    is_human = ds in ("qwen_deepfashion_fused", "qwen_synth_characters_fused", "omniedit_humans_w3") or bool(
        re.search(r"\b(woman|man|person|model|portrait)\b", prompt, re.I)
    )
    anchor = _first_noun_phrase_from_scenedoc(scenedoc)
    edits: List[Dict[str, Any]] = []

    if is_human:
        edits.append({
            "op_id": "style_garment_texture",
            "op_type": "style_spectrum",
            "target_entity": "outer garment",
            "expected_region": "full_subject",
            "instruction": (
                "Keep the exact same adult person, identical face, hair, body posture, background environment, camera framing, "
                "and lighting completely unchanged. Change ONLY the color and material of their primary outer garment into "
                "deep forest-green textured wool fabric while preserving the exact cut, folds, and contact shadows."
            ),
            "scenedoc_delta": {"facet": "OPTICS", "field": "garment_material", "entity": "outer garment", "from": "original", "to": "deep forest-green textured wool"},
        })
        edits.append({
            "op_id": "mobility_three_quarter_turn",
            "op_type": "mobility_3d",
            "target_entity": "adult subject pose",
            "expected_region": "full_subject",
            "instruction": (
                "Keep the exact same adult person, identical face, hair, complete outfit, background environment, and lighting unchanged. "
                "Articulate ONLY their 3D body pose so they turn gently three-quarters to the right with a natural relaxed posture "
                "and anatomically accurate hands."
            ),
            "scenedoc_delta": {"facet": "ENTITY", "field": "pose_mobility_3d", "entity": "adult subject", "from": "base pose", "to": "relaxed three-quarters turn to right"},
        })
    else:
        mat_name, mat_desc = _STYLE_SWAPS[idx % len(_STYLE_SWAPS)]
        edits.append({
            "op_id": "style_primary_material",
            "op_type": "style_spectrum",
            "target_entity": anchor,
            "expected_region": "center",
            "instruction": (
                f"Keep the entire surrounding scene, background, camera angle, and lighting completely unchanged. "
                f"Transform ONLY the surface material of the {anchor} into {mat_name} ({mat_desc}) "
                f"while preserving its exact 3D shape, silhouette, position, and contact shadows."
            ),
            "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": anchor, "from": "original", "to": mat_name},
        })
        prop_txt, prop_reg = _ADD_PROPS[idx % len(_ADD_PROPS)]
        reg_words = prop_reg.replace("_", " ")
        edits.append({
            "op_id": "spatial_add_prop",
            "op_type": "spatial_add",
            "target_entity": prop_txt,
            "expected_region": prop_reg,
            "instruction": (
                f"Keep the exact scene, primary subjects, background, camera angle, and lighting completely unchanged. "
                f"Add {prop_txt} resting naturally on a grounded surface in the {reg_words}, matching the scene perspective, "
                f"scale, depth of field, and cast shadows."
            ),
            "scenedoc_delta": {"facet": "ENTITY", "field": "object_add", "entity": prop_txt, "from": "empty", "to": prop_reg},
        })

    opt_desc, opt_short = _OPTICS_SHIFTS[idx % len(_OPTICS_SHIFTS)]
    edits.append({
        "op_id": "optics_lighting_shift",
        "op_type": "optics_shift",
        "target_entity": "scene lighting",
        "expected_region": "global",
        "instruction": (
            f"Keep every object, subject, position, material, and camera framing completely locked and unchanged. "
            f"Shift ONLY the lighting and atmosphere to {opt_desc}."
        ),
        "scenedoc_delta": {"facet": "OPTICS", "field": "lighting", "from": "original lighting", "to": opt_short},
    })

    return {
        "scene_key": f"sd_{re.sub(r'[^a-zA-Z0-9_-]+', '_', sid)[:48]}",
        "domain_mirror": f"apache_scenedoc_{ds}",
        "source_sample_id": sid,
        "source_dataset": ds,
        "source_license_tier": tier,
        "aspect": aspect,
        "base_prompt": prompt,
        "base_scenedoc": scenedoc,
        "edits": edits[:max_edits],
    }


def apply_scenedoc_delta(base_scenedoc: str, delta: Dict[str, Any], instruction: str) -> str:
    """Deterministically produce an updated destination SceneDoc carrying explicit edit provenance."""
    lines = [l.rstrip() for l in str(base_scenedoc or "").splitlines() if l.strip()]
    facet = str(delta.get("facet") or "ENTITY").upper()
    field = str(delta.get("field") or "edit")
    ent = str(delta.get("entity") or "target")
    dst_val = str(delta.get("to") or "").strip()
    note = f"edit_delta: [{facet}/{field}] {ent} -> {dst_val}" if dst_val else f"edit_delta: [{facet}/{field}] {instruction[:120]}"
    lines.append(note)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fast Geometric & Continuity Verification Gate (Pixel Lock + Region Hit + 3D Depth)
# ---------------------------------------------------------------------------

def evaluate_relational_edit_pair(
    base_im: Image.Image,
    edit_im: Image.Image,
    *,
    op_type: str,
    expected_region: str = "center",
    depth_base: Optional[np.ndarray] = None,
    depth_edit: Optional[np.ndarray] = None,
    max_bg_l1_localized: float = 0.055,
    max_bg_l1_mobility: float = 0.090,
    min_diff_area: float = 0.012,
    max_diff_area_localized: float = 0.68,
    min_optics_depth_corr: float = 0.90,
    check_integrity: bool = True,
) -> Dict[str, Any]:
    """Verify pixel-aligned continuity, collapse/noise integrity, expected edit-point hit, and 3D depth rationality."""
    diff = compute_edit_diff_geometry(base_im, edit_im, depth_src=depth_base, depth_dst=depth_edit)
    clean_geo = extract_clean_edit_bbox(base_im, edit_im)
    integrity = check_image_integrity(base_im, edit_im) if check_integrity else {"integrity_passed": True, "integrity_reject_reason": None}

    area = float(diff.get("diff_area_frac") or 0.0)
    bg_l1 = float(diff.get("bg_stability_l1") or 0.0)
    # Use noise-robust clean edit_bbox when populated so single-pixel speckles don't blow up bbox/centroid!
    clean_bbox = clean_geo["edit_bbox"]
    raw_bbox = diff.get("diff_bbox_xyxy_norm") or [0.0, 0.0, 0.0, 0.0]
    bbox = clean_bbox if (clean_bbox[2] > clean_bbox[0] and clean_bbox[3] > clean_bbox[1]) else raw_bbox
    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    cy = 0.5 * (float(bbox[1]) + float(bbox[3]))

    rx0, ry0, rx1, ry1 = NAMED_EDIT_REGIONS.get(expected_region, NAMED_EDIT_REGIONS["center"])
    # Compute overlap & centroid containment against expected edit-point region
    ix0, iy0 = max(rx0, float(bbox[0])), max(ry0, float(bbox[1]))
    ix1, iy1 = min(rx1, float(bbox[2])), min(ry1, float(bbox[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    b_area = max(1e-6, (float(bbox[2]) - float(bbox[0])) * (float(bbox[3]) - float(bbox[1])))
    overlap_frac = inter / b_area if area > 0 else 0.0
    centroid_hit = (rx0 <= cx <= rx1) and (ry0 <= cy <= ry1) if area > 0 else False

    # Compute global 3D depth Pearson correlation when depth maps are present
    depth_corr: Optional[float] = None
    if depth_base is not None and depth_edit is not None:
        a = np.asarray(depth_base, dtype=np.float32).reshape(-1)
        b = np.asarray(depth_edit, dtype=np.float32).reshape(-1)
        if a.shape == b.shape and float(a.std()) > 1e-5 and float(b.std()) > 1e-5:
            depth_corr = round(float(np.corrcoef(a, b)[0, 1]), 4)

    # Hard quality gate per edit axis (integrity collapse/noise/border checked first!)
    reject_reason: Optional[str] = None
    if not integrity.get("integrity_passed", True):
        reject_reason = str(integrity["integrity_reject_reason"])
    elif area < float(min_diff_area):
        reject_reason = f"noop_edit(area={area:.4f}<{min_diff_area})"
    elif op_type == "optics_shift":
        if depth_corr is not None and depth_corr < float(min_optics_depth_corr):
            reject_reason = f"optics_geometry_drift(depth_corr={depth_corr:.3f}<{min_optics_depth_corr})"
    elif op_type == "camera_angle":
        # Global 3D viewpoint shift: verify substantive visual change without localized-bg lock
        if area < max(float(min_diff_area), 0.05):
            reject_reason = f"weak_camera_shift(area={area:.4f}<0.05)"
    elif op_type == "mobility_3d":
        if bg_l1 > float(max_bg_l1_mobility):
            reject_reason = f"mobility_bg_drift(bg_l1={bg_l1:.4f}>{max_bg_l1_mobility})"
    else:
        # Localized edits: style_spectrum, spatial_add, spatial_swap, spatial_remove
        if bg_l1 > float(max_bg_l1_localized):
            reject_reason = f"localized_bg_drift(bg_l1={bg_l1:.4f}>{max_bg_l1_localized})"
        elif area > float(max_diff_area_localized):
            reject_reason = f"overbroad_edit(area={area:.3f}>{max_diff_area_localized})"
        elif not centroid_hit and overlap_frac < 0.25:
            reject_reason = f"missed_edit_point(cx={cx:.2f},cy={cy:.2f},region={expected_region})"

    return {
        **diff,
        "edit_bbox": bbox,
        "diff_l1": clean_geo["diff_l1"],
        "fg_l1": clean_geo["fg_l1"],
        "bg_preservation_l1": clean_geo["bg_preservation_l1"],
        "integrity": integrity,
        "edit_point_xy": [round(cx, 4), round(cy, 4)],
        "expected_region": expected_region,
        "expected_region_xyxy": [rx0, ry0, rx1, ry1],
        "edit_point_centroid_hit": bool(centroid_hit),
        "edit_point_overlap_frac": round(float(overlap_frac), 4),
        "depth_corr_global": depth_corr,
        "gate_passed": reject_reason is None,
        "reject_reason": reject_reason,
    }


def render_diff_overlay(base_im: Image.Image, edit_im: Image.Image, bbox_norm: Sequence[float]) -> Image.Image:
    """Create a visual diagnostic tile showing pixel-diff heat overlay + edit bounding box."""
    w, h = base_im.size
    a = np.asarray(base_im.convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(edit_im.convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    d = np.mean(np.abs(a - b), axis=2)
    heat = np.clip((d - 0.04) / 0.28, 0.0, 1.0)
    vis = a * (1.0 - 0.55 * heat[:, :, None]) + np.array([1.0, 0.22, 0.15], dtype=np.float32) * (0.55 * heat[:, :, None])
    out = Image.fromarray((np.clip(vis, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    dr = ImageDraw.Draw(out)
    if len(bbox_norm) == 4 and float(bbox_norm[2]) > float(bbox_norm[0]):
        x0, y0, x1, y1 = [float(v) for v in bbox_norm]
        dr.rectangle([int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)], outline=(50, 255, 110), width=max(2, w // 256))
    return out


def make_relational_contact_sheet(
    scene_rows: List[List[Tuple[Image.Image, str]]],
    *,
    title: str,
    tile_size: int = 288,
) -> Image.Image:
    """Assemble an un-cropped contact sheet showing Base + Relational Edits + Diff Overlay per scene."""
    if not scene_rows:
        return Image.new("RGB", (512, 128), (18, 20, 24))
    max_cols = max(len(r) for r in scene_rows)
    pad = 8
    lbl_h = 28
    hdr_h = 36
    cell_w = tile_size
    cell_h = tile_size + lbl_h
    W = pad + max_cols * (cell_w + pad)
    H = hdr_h + pad + len(scene_rows) * (cell_h + pad)
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 10), title[:150], fill=(235, 240, 248))

    for ri, row in enumerate(scene_rows):
        y0 = hdr_h + pad + ri * (cell_h + pad)
        for ci, (im, lbl) in enumerate(row):
            x0 = pad + ci * (cell_w + pad)
            # Fit preserving aspect ratio onto dark neutral tile
            tw, th = im.size
            scale = min(cell_w / max(tw, 1), tile_size / max(th, 1))
            nw, nh = max(1, int(round(tw * scale))), max(1, int(round(th * scale)))
            resized = im.convert("RGB").resize((nw, nh), Image.LANCZOS)
            ox = x0 + (cell_w - nw) // 2
            oy = y0 + (tile_size - nh) // 2
            canvas.paste(resized, (ox, oy))
            color = (120, 240, 150) if "PASS" in lbl else ((255, 130, 120) if "FAIL" in lbl else (225, 232, 240))
            dr.text((x0 + 2, y0 + tile_size + 4), lbl[:44], fill=color)
    return canvas


# ---------------------------------------------------------------------------
# Apache-2.0 Pipeline Loaders (Qwen-Image-2512 + Qwen-Image-Edit-2511)
# ---------------------------------------------------------------------------

LIGHTNING_SCHEDULER_CONFIG: Dict[str, Any] = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),   # Official ModelTC/Qwen-Image-Lightning distillation shift=3
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,      # Critical for Lightning step-distilled LoRAs!
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


_PIPELINE_CACHE: Dict[str, Tuple[Tuple[Any, ...], Any]] = {}


def _evict_pipeline_from_cuda(pipe) -> None:
    """Explicitly relocate every module of a diffusers pipeline off CUDA -> CPU so zero zombie VRAM lingers."""
    if pipe is None:
        return
    try:
        if hasattr(pipe, "to"):
            pipe.to("cpu")
    except Exception:
        pass
    for attr in ("transformer", "text_encoder", "text_encoder_2", "vae", "vision_encoder", "unet"):
        mod = getattr(pipe, attr, None)
        if mod is not None and hasattr(mod, "to"):
            try:
                mod.to("cpu")
            except Exception:
                pass


def clear_pipeline_cache() -> None:
    """Release any resident cached T2I/Edit pipeline, explicitly move weights off CUDA, and reclaim GPU memory."""
    if _PIPELINE_CACHE:
        evicted = list(_PIPELINE_CACHE.values())
        _PIPELINE_CACHE.clear()
        for _, pipe in evicted:
            _evict_pipeline_from_cuda(pipe)
        del evicted
    gc.collect()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _configure_cuda_fast_path(torch_mod) -> None:
    """Enable TF32 tensor cores and high-precision matmul fast paths on Ada/Ampere/Hopper/Blackwell."""
    try:
        if torch_mod.cuda.is_available():
            if hasattr(torch_mod, "backends"):
                if hasattr(torch_mod.backends, "cuda") and hasattr(torch_mod.backends.cuda, "matmul"):
                    torch_mod.backends.cuda.matmul.allow_tf32 = True
                if hasattr(torch_mod.backends, "cudnn"):
                    torch_mod.backends.cudnn.allow_tf32 = True
            if hasattr(torch_mod, "set_float32_matmul_precision"):
                torch_mod.set_float32_matmul_precision("high")
    except Exception:
        pass


def _fuse_and_unload_lora(pipe, repo_id: str, weight_name: str, scale: float, token: Optional[str]) -> bool:
    """Load, fuse into base GEMMs, and strip PEFT wrappers for zero hook overhead."""
    pipe.load_lora_weights(repo_id, weight_name=weight_name, token=token)
    try:
        pipe.fuse_lora(lora_scale=float(scale))
        if hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
        return True
    except Exception:
        return False


def _apply_optional_quant_and_compile(pipe, *, quant: str = "bf16", compile_transformer: bool = False) -> None:
    """Optionally quantize transformer weights to FP8 (`torchao`) and/or `torch.compile` the DiT."""
    if str(quant or "bf16").lower() == "fp8" and hasattr(pipe, "transformer"):
        try:
            from torchao.quantization import Float8WeightOnlyConfig, quantize_
            quantize_(pipe.transformer, Float8WeightOnlyConfig())
            print("  [FAST-PATH] Applied torchao Float8WeightOnly quantization to transformer", flush=True)
        except Exception as exc:
            print(f"  [FAST-PATH WARN] FP8 quantization unavailable ({type(exc).__name__}: {str(exc)[:100]}); using bf16", flush=True)
    if compile_transformer and hasattr(pipe, "transformer"):
        try:
            import torch
            pipe.transformer = torch.compile(pipe.transformer, mode="default")
            print("  [FAST-PATH] Enabled torch.compile on transformer", flush=True)
        except Exception as exc:
            print(f"  [FAST-PATH WARN] torch.compile skipped ({type(exc).__name__}: {str(exc)[:100]})", flush=True)


def _place_pipeline(pipe, offload_mode: str) -> None:
    """Place a 20B Qwen-Image pipeline cleanly based on available GPU VRAM, with strict bf16 & OOM offload fallback."""
    if offload_mode == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload_mode == "model":
        pipe.enable_model_cpu_offload()
    else:
        try:
            try:
                import torch
                pipe.to(device="cuda", dtype=torch.bfloat16)
            except (ImportError, TypeError):
                pipe.to("cuda")
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__:
                print(
                    f"  [OOM RECOVERY] Resident pipe.to('cuda') hit OOM ({str(exc)[:120]}); "
                    f"evicting to CPU and falling back to enable_model_cpu_offload()",
                    flush=True,
                )
                _evict_pipeline_from_cuda(pipe)
                gc.collect()
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                if hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
                    return
            raise


def _select_offload_mode(vram_gb: float) -> str:
    """Choose VRAM residency tier: resident >=68 GB (G4/A100-80/H100), model >=44 GB (A40/L40S), sequential <44 GB."""
    if vram_gb >= 68.0:
        return "none"
    if vram_gb >= 44.0:
        return "model"
    return "sequential"


def _load_t2i_pipeline(
    model_id: str = BASE_T2I_MODEL_ID,
    *,
    use_lightning: bool = True,
    lora_repo: str = LIGHTNING_T2I_LORA_REPO,
    lora_weight: str = LIGHTNING_T2I_LORA_WEIGHT,
    lora_scale: float = 1.0,
    offload_mode: str = "none",
    quant: str = "bf16",
    compile_transformer: bool = False,
):
    import torch
    from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler

    _configure_cuda_fast_path(torch)
    tok = hub.token()
    load_kw: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "token": tok}
    if use_lightning and lora_repo:
        load_kw["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER_CONFIG)
    pipe = DiffusionPipeline.from_pretrained(model_id, **load_kw)
    if use_lightning and lora_repo:
        _fuse_and_unload_lora(pipe, lora_repo, lora_weight, float(lora_scale), tok)
    _apply_optional_quant_and_compile(pipe, quant=quant, compile_transformer=compile_transformer)
    _place_pipeline(pipe, offload_mode)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_edit_pipeline(
    model_id: str = EDIT_MODEL_ID,
    *,
    use_lightning: bool = True,
    lora_repo: str = LIGHTNING_EDIT_LORA_REPO,
    lora_weight: str = LIGHTNING_EDIT_LORA_WEIGHT,
    lora_scale: float = 1.0,
    extra_lora_repo: Optional[str] = None,
    extra_lora_weight: Optional[str] = None,
    extra_lora_scale: float = 0.85,
    offload_mode: str = "none",
    quant: str = "bf16",
    compile_transformer: bool = False,
):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

    _configure_cuda_fast_path(torch)
    tok = hub.token()
    load_kw: Dict[str, Any] = {"torch_dtype": torch.bfloat16, "token": tok}
    if use_lightning and lora_repo:
        load_kw["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config(LIGHTNING_SCHEDULER_CONFIG)
    pipe = QwenImageEditPlusPipeline.from_pretrained(model_id, **load_kw)
    # Sequentially fuse EVERY LoRA into base GEMMs and strip PEFT wrappers -> ZERO hook overhead!
    if use_lightning and lora_repo:
        fused_l = _fuse_and_unload_lora(pipe, lora_repo, lora_weight, float(lora_scale), tok)
        if extra_lora_repo and extra_lora_weight:
            if fused_l:
                _fuse_and_unload_lora(pipe, extra_lora_repo, extra_lora_weight, float(extra_lora_scale), tok)
            else:
                pipe.load_lora_weights(extra_lora_repo, weight_name=extra_lora_weight, adapter_name="extra", token=tok)
                if hasattr(pipe, "set_adapters"):
                    pipe.set_adapters(["default", "extra"], adapter_weights=[float(lora_scale), float(extra_lora_scale)])
    elif extra_lora_repo and extra_lora_weight:
        _fuse_and_unload_lora(pipe, extra_lora_repo, extra_lora_weight, float(extra_lora_scale), tok)
    _apply_optional_quant_and_compile(pipe, quant=quant, compile_transformer=compile_transformer)
    _place_pipeline(pipe, offload_mode)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_hub_blueprints(
    hub_path: str,
    *,
    repo: str = PREP_DATASET_REPO,
    repo_type: str = "dataset",
) -> List[Dict[str, Any]]:
    """Fetch a rapid-iteration JSON blueprint file fresh from HF Hub (zero Colab restart needed!)."""
    from huggingface_hub import hf_hub_download

    tok = hub.token()
    lp = hub.with_retries(
        lambda: hf_hub_download(repo, hub_path, repo_type=repo_type, token=tok, force_download=True),
        f"download blueprints {hub_path}",
    )
    data = json.loads(Path(lp).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("blueprints"), list):
        return list(data["blueprints"])
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"Expected JSON list or {{'blueprints': [...]}} in {hub_path}")


def _load_apache_scenedoc_blueprints(
    *,
    seed_repo: str = EXTRACTION_REPO,
    seed_prefix: str = "extractions/commercial_highres_v1/",
    datasets_allow: Sequence[str] = (
        "qwen_deepfashion_fused",
        "qwen_synth_characters_fused",
        "sdxl_qwen_phase0",
        "flickr2k_apache",
        "pd12m_modern_w2",
    ),
    offset: int = 0,
    limit: int = 32,
    max_edits_per_scene: int = 3,
) -> List[Dict[str, Any]]:
    """Sample verified pure-Apache Lucia 9B v1.2 SceneDocs from HF Hub and convert to relational blueprints."""
    from huggingface_hub import HfApi, hf_hub_download

    tok = hub.token()
    api = HfApi(token=tok)
    fs = hub.with_retries(lambda: api.list_repo_files(seed_repo, repo_type="dataset"), f"list {seed_repo}")
    rows_files = sorted(f for f in fs if f.startswith(seed_prefix) and f.endswith("/rows.jsonl"))
    allow = set(datasets_allow)
    out: List[Dict[str, Any]] = []
    seen = 0
    for rf in rows_files:
        if len(out) >= limit:
            break
        lp = hub.with_retries(
            lambda rf=rf: hf_hub_download(seed_repo, rf, repo_type="dataset", token=tok),
            f"download {rf}",
        )
        with open(lp, encoding="utf-8") as fh:
            for line in fh:
                line_s = line.strip()
                if not line_s:
                    continue
                r = json.loads(line_s)
                if allow and str(r.get("dataset") or "") not in allow:
                    continue
                bp = build_blueprint_from_apache_scenedoc(r, idx=seen, max_edits=max_edits_per_scene)
                if bp is None:
                    continue
                if seen < offset:
                    seen += 1
                    continue
                seen += 1
                out.append(bp)
                if len(out) >= limit:
                    break
    return out


# ---------------------------------------------------------------------------
# Rapid-Iteration Hub Queue Builder -> AbstractPhil/qwen-image-edit-extractions-prep
# ---------------------------------------------------------------------------

def build_relational_edit_queue(
    *,
    needs: str = "0.1.92",
    out_repo: str = PREP_DATASET_REPO,
) -> List[Dict[str, Any]]:
    """Build the rapid-iteration relational edit extraction queue for `AbstractPhil/qwen-image-edit-extractions-prep`.

    Order:
      0. `RE_pilot_curated_lightning_v1` — 8 curated official-mirror scenes (~25 relational edits, 8-step Lightning, ~3-5 min on G4!)
      1. `RE_pilot_curated_fullcfg_v1`   — Same 4 flagship scenes at native 28-step true_cfg=4.0 for A/B quality comparison!
      2. `RE_apache_scenedoc_wave1_00..01` — 2 × 40 live Apache Lucia 9B SceneDoc seeds (~240 relational edits)
    """
    base_args: Dict[str, Any] = {
        "t2i_model_id": BASE_T2I_MODEL_ID,
        "edit_model_id": EDIT_MODEL_ID,
        "depth_model_id": DEPTH_MODEL_ID,
        "out_repo": out_repo,
        "repo_type": "dataset",
        "out_prefix": DEFAULT_RE_OUT_PREFIX,
        "webp_quality": 94,
        "do_ship": True,
    }

    def _spec(name: str, extra: Dict[str, Any], waits: Optional[List[str]] = None) -> Dict[str, Any]:
        s: Dict[str, Any] = {
            "name": name,
            "kind": "tool",
            "needs": needs,
            "tool": {
                "module": "relational_edit_synth",
                "args": {**base_args, **extra},
            },
        }
        if waits:
            s["waits_for_runs"] = waits
        return s

    gate = ["RE_pilot_curated_lightning_v1"]
    return [
        # Gate 0: All 8 curated official-dataset mirror blueprints (~25 relational edits, fast 8-step Lightning!)
        _spec(
            "RE_pilot_curated_lightning_v1",
            {
                "seed_source": "curated_mirrors",
                "offset": 0,
                "limit": 8,
                "use_lightning": True,
                "t2i_steps": 8,
                "edit_steps": 8,
                "t2i_true_cfg": 1.0,
                "edit_true_cfg": 1.0,
                "seed": 42,
            },
        ),
        # Step 1: Native 28-step full-CFG A/B benchmark on the 4 flagship mirror scenes (tabletop, arch, fashion mobility, pet bus!)
        _spec(
            "RE_pilot_curated_fullcfg_v1",
            {
                "seed_source": "curated_mirrors",
                "scene_keys": [
                    "coco_oak_breakfast_table",
                    "docci_brutalist_courtyard",
                    "fashion_botanist_courtyard_adult",
                    "storybook_pet_bus_flagship",
                ],
                "use_lightning": False,
                "t2i_steps": 28,
                "edit_steps": 28,
                "t2i_true_cfg": 4.0,
                "edit_true_cfg": 4.0,
                "seed": 42,
            },
            waits=gate,
        ),
        # Step 2: Live pure-Apache Lucia 9B SceneDoc expansion waves (40 scenes x 3 edits = 120 edits each)
        _spec(
            "RE_apache_scenedoc_wave1_00",
            {
                "seed_source": "apache_scenedoc_hub",
                "offset": 0,
                "limit": 40,
                "max_edits_per_scene": 3,
                "use_lightning": True,
                "t2i_steps": 8,
                "edit_steps": 8,
                "t2i_true_cfg": 1.0,
                "edit_true_cfg": 1.0,
                "seed": 1001,
            },
            waits=["RE_pilot_curated_lightning_v1", "RE_pilot_curated_fullcfg_v1"],
        ),
        _spec(
            "RE_apache_scenedoc_wave1_01",
            {
                "seed_source": "apache_scenedoc_hub",
                "offset": 40,
                "limit": 40,
                "max_edits_per_scene": 3,
                "use_lightning": True,
                "t2i_steps": 8,
                "edit_steps": 8,
                "t2i_true_cfg": 1.0,
                "edit_true_cfg": 1.0,
                "seed": 2001,
            },
            waits=["RE_pilot_curated_lightning_v1", "RE_pilot_curated_fullcfg_v1"],
        ),
    ]


# ---------------------------------------------------------------------------
# Queue-Compatible Main Entrypoint: run(..., tag=..., repo=...)
# ---------------------------------------------------------------------------

def _load_reused_bases(
    bps: List[Dict[str, Any]],
    *,
    reuse_base_from_tag: str,
    out_repo: str,
    repo_type: str,
    out_prefix: str,
    run_dir: Path,
    webp_quality: int,
    max_workers: int = 16,
) -> Tuple[Dict[str, Image.Image], Dict[str, str]]:
    """Load previously synthesized base scenes fast: local SSD first, then parallel direct HTTPS (bypassing per-file Xet overhead), with Hub fallback."""
    import urllib.request
    from huggingface_hub import hf_hub_download, hf_hub_url

    t0 = time.time()
    tok = hub.token()
    src_folder = f"{out_prefix.strip('/')}/{reuse_base_from_tag}"
    local_base_root = run_dir.parent / reuse_base_from_tag
    (run_dir / "images").mkdir(parents=True, exist_ok=True)

    base_images: Dict[str, Image.Image] = {}
    base_relpaths: Dict[str, str] = {}
    remote_queue: List[Tuple[str, str, Path]] = []
    n_local = 0
    n_https = 0
    n_fallback = 0

    # 1. Local-first reuse (0.02s when base run just finished in the same session, zero re-encoding)
    for bp in bps:
        skey = bp["scene_key"]
        rel = f"images/{skey}__base.webp"
        dst = run_dir / rel
        local_src = local_base_root / rel
        hit_path: Optional[Path] = None
        if dst.is_file() and dst.stat().st_size > 100:
            hit_path = dst
        elif local_src.is_file() and local_src.stat().st_size > 100:
            shutil.copy2(local_src, dst)
            hit_path = dst
        if hit_path is not None:
            try:
                with Image.open(hit_path) as im0:
                    base_images[skey] = im0.convert("RGB")
                base_relpaths[skey] = rel
                n_local += 1
                continue
            except Exception:
                pass
        remote_queue.append((skey, rel, dst))

    # 2. Parallel direct HTTPS download via stdlib urllib (bypasses ~10.3s/file hf_xet per-file stall)
    if remote_queue:
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}

        def _fetch_one(item: Tuple[str, str, Path]) -> Tuple[str, str, Image.Image, str]:
            skey, rel, dst = item
            hub_rel = f"{src_folder}/{rel}"
            url = hf_hub_url(out_repo, hub_rel, repo_type=repo_type)
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = resp.read()
                    if len(data) > 100:
                        with Image.open(io.BytesIO(data)) as im0:
                            im = im0.convert("RGB")
                        dst.write_bytes(data)
                        return skey, rel, im, "https"
                    last_err = RuntimeError(f"short body ({len(data)}B)")
                except Exception as exc:
                    last_err = exc
                time.sleep(0.4 * (attempt + 1))

            # Fallback to huggingface_hub if direct HTTPS failed
            lp = hub.with_retries(
                lambda r=hub_rel: hf_hub_download(out_repo, r, repo_type=repo_type, token=tok),
                f"reuse base {skey} (after direct HTTPS err: {last_err})",
            )
            with Image.open(lp) as im0:
                im = im0.convert("RGB")
            if str(lp).lower().endswith(".webp"):
                shutil.copy2(lp, dst)
            else:
                im.save(dst, format="WEBP", quality=int(webp_quality), method=4)
            return skey, rel, im, "hub_fallback"

        with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), len(remote_queue)))) as pool:
            for skey, rel, im, via in pool.map(_fetch_one, remote_queue):
                base_images[skey] = im
                base_relpaths[skey] = rel
                if via == "https":
                    n_https += 1
                else:
                    n_fallback += 1

    print(
        f"  Loaded {len(base_images)} reused bases in {time.time() - t0:.2f}s "
        f"(local={n_local}, https={n_https}, hub_fallback={n_fallback})",
        flush=True,
    )
    return base_images, base_relpaths


def _ship_with_spill(
    run_dir: Path,
    repo_folder: str,
    message: str,
    *,
    out_repo: str,
    repo_type: str,
    spill_repos: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """Ship extraction folder to primary repo, automatically spilling to private fallback repo on rate limits."""
    candidates = [out_repo] + [r for r in (spill_repos or ()) if r and r != out_repo]
    for idx, target_repo in enumerate(candidates):
        if idx > 0:
            try:
                from huggingface_hub import HfApi
                HfApi(token=hub.token()).create_repo(target_repo, repo_type=repo_type, private=True, exist_ok=True)
            except Exception as exc:
                print(f"  spill create_repo {target_repo} note: {type(exc).__name__}: {str(exc)[:100]}", flush=True)
        url = hub.ship(
            str(run_dir),
            repo_folder,
            message,
            repo=target_repo,
            retries=4 if idx < len(candidates) - 1 else 8,
            repo_type=repo_type,
        )
        if url is not None:
            return target_repo, url
    raise RuntimeError(f"Failed to ship {repo_folder} to any repo in {candidates}")


_RETRYABLE_REJECT_PREFIXES = (
    "noop_edit",
    "collapse_flat",
    "collapse_black",
    "collapse_white",
    "noise_explosion",
    "border_artifact",
    "localized_bg_drift",
    "overbroad_edit",
    "missed_edit_point",
    "weak_camera_shift",
)


def _is_retryable_reject(reason: Optional[str]) -> bool:
    if not reason:
        return False
    return any(str(reason).startswith(p) for p in _RETRYABLE_REJECT_PREFIXES)


def _save_webp_file(im: Image.Image, dst: Path, quality: int) -> None:
    im.save(dst, format="WEBP", quality=int(quality), method=4)


def _get_or_load_cached_pipeline(
    slot: str,
    cache_key: Tuple[Any, ...],
    loader,
    *,
    use_cache: bool = True,
):
    """Single-slot VRAM-safe pipeline cache: reuses identical Edit/T2I pipelines across consecutive queue specs."""
    if not use_cache:
        clear_pipeline_cache()
        return loader()
    existing = _PIPELINE_CACHE.get(slot)
    if existing is not None and existing[0] == cache_key:
        print(f"  [PIPELINE CACHE HIT] Reusing resident {slot} pipeline (0.0s load!)", flush=True)
        return existing[1]
    # Evict any other cached pipeline before loading so VRAM never holds two 20B models simultaneously!
    clear_pipeline_cache()
    pipe = loader()
    _PIPELINE_CACHE[slot] = (cache_key, pipe)
    return pipe


def _run_t2i_batched(
    t2i_pipe,
    bps: List[Dict[str, Any]],
    *,
    t2i_steps: int,
    t2i_true_cfg: float,
    neg_t2i: str,
    seed: int,
    t2i_batch_size: int,
    run_dir: Path,
    webp_quality: int,
    io_pool: ThreadPoolExecutor,
    io_futures: List[Future],
    torch_mod,
) -> Tuple[Dict[str, Image.Image], Dict[str, str]]:
    """Generate base scenes grouped by exact `(width, height)` aspect bucket with optional batching + async WebP saves."""
    by_wh: Dict[Tuple[int, int], List[Tuple[int, Dict[str, Any]]]] = collections.defaultdict(list)
    for si, bp in enumerate(bps):
        w, h = ASPECT_BUCKETS.get(bp.get("aspect", "1:1"), (1024, 1024))
        by_wh[(w, h)].append((si, bp))

    base_images: Dict[str, Image.Image] = {}
    base_relpaths: Dict[str, str] = {}
    eff_bs = max(1, int(t2i_batch_size))
    done_cnt = 0

    for (w, h), bucket in by_wh.items():
        i0 = 0
        while i0 < len(bucket):
            chunk = bucket[i0 : i0 + eff_bs]
            B = len(chunk)
            t_s = time.time()
            ims_out: Optional[List[Image.Image]] = None

            if B > 1:
                try:
                    prompts_b = [bp["base_prompt"] for _, bp in chunk]
                    gens_b = [torch_mod.Generator(device="cpu").manual_seed(int(seed) + si * 101) for si, _ in chunk]
                    kw_b: Dict[str, Any] = {
                        "prompt": prompts_b,
                        "width": w,
                        "height": h,
                        "num_inference_steps": int(t2i_steps),
                        "true_cfg_scale": float(t2i_true_cfg),
                        "generator": gens_b,
                    }
                    if float(t2i_true_cfg) > 1.0 and neg_t2i:
                        kw_b["negative_prompt"] = [neg_t2i] * B
                    with torch_mod.inference_mode():
                        out = t2i_pipe(**kw_b).images
                    if len(out) == B:
                        ims_out = [im.convert("RGB") for im in out]
                except Exception as exc:
                    print(f"  [T2I BATCH FALLBACK] bs={B} -> bs=1 ({type(exc).__name__}: {str(exc)[:100]})", flush=True)
                    eff_bs = 1
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()

            if ims_out is None:
                ims_out = []
                for si, bp in chunk:
                    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed) + si * 101)
                    kw: Dict[str, Any] = {
                        "prompt": bp["base_prompt"],
                        "width": w,
                        "height": h,
                        "num_inference_steps": int(t2i_steps),
                        "true_cfg_scale": float(t2i_true_cfg),
                        "generator": gen,
                    }
                    if float(t2i_true_cfg) > 1.0 and neg_t2i:
                        kw["negative_prompt"] = neg_t2i
                    with torch_mod.inference_mode():
                        ims_out.append(t2i_pipe(**kw).images[0].convert("RGB"))

            dt = time.time() - t_s
            for (si, bp), im in zip(chunk, ims_out):
                skey = bp["scene_key"]
                rel = f"images/{skey}__base.webp"
                io_futures.append(io_pool.submit(_save_webp_file, im, run_dir / rel, int(webp_quality)))
                base_images[skey] = im
                base_relpaths[skey] = rel
                done_cnt += 1
                print(f"  [Base {done_cnt}/{len(bps)}] {skey} ({w}x{h}, bs={len(chunk)}) in {dt/len(chunk):.1f}s/img", flush=True)
            i0 += len(chunk)

    return base_images, base_relpaths


def _select_default_batch_sizes(vram_gb: float, *, quant: str = "bf16") -> Tuple[int, int]:
    """Auto-select safe `(t2i_batch_size, edit_batch_size)` based on GPU VRAM when caller leaves them unset."""
    q = str(quant or "bf16").lower().strip()
    if vram_gb >= 88.0:
        # 96 GB G4 (RTX PRO 6000) / H200 / B200: 100% resident bf16 + ~38 GB headroom -> bs=4 T2I, bs=3 star-burst edit!
        return 4, 3
    if vram_gb >= 72.0:
        # 80 GB A100 / H100: fp8 has ample headroom; bf16 stays safely at bs=2/2
        return (4, 2) if q == "fp8" else (2, 2)
    return 1, 1


def _pipe_uses_guidance_embeds(pipe) -> bool:
    """True only if the pipeline's DiT is guidance-distilled (`transformer.config.guidance_embeds == True`)."""
    tr = getattr(pipe, "transformer", None)
    cfg = getattr(tr, "config", None) if tr is not None else None
    return bool(getattr(cfg, "guidance_embeds", False))


def _build_edit_call_kwargs(
    edit_pipe,
    *,
    img_arg: Any,
    prompt_arg: Any,
    batch_size: int,
    bw: int,
    bh: int,
    edit_accepts_wh: bool,
    edit_steps: int,
    edit_true_cfg: float,
    edit_guidance_scale: float,
    edit_negative_prompt: Optional[str],
    generator: Any,
) -> Dict[str, Any]:
    """Build clean `QwenImageEditPlusPipeline` kwargs without triggering benign CFG / guidance_scale warnings."""
    kw: Dict[str, Any] = {
        "image": img_arg,
        "prompt": prompt_arg,
        "num_inference_steps": int(edit_steps),
        "true_cfg_scale": float(edit_true_cfg),
        "num_images_per_prompt": 1,
        "generator": generator,
    }
    # Only pass `guidance_scale` when the transformer actually consumes guidance_embeds (or non-default override)
    if _pipe_uses_guidance_embeds(edit_pipe) or (edit_guidance_scale is not None and float(edit_guidance_scale) != 1.0):
        kw["guidance_scale"] = float(edit_guidance_scale)
    # Only pass `negative_prompt` when true CFG is actually enabled (`true_cfg_scale > 1.0`)
    if float(edit_true_cfg) > 1.0 and edit_negative_prompt is not None:
        kw["negative_prompt"] = [str(edit_negative_prompt)] * batch_size if batch_size > 1 else str(edit_negative_prompt)
    if edit_accepts_wh:
        kw["width"] = bw
        kw["height"] = bh
    return kw


def _call_single_edit(
    edit_pipe,
    *,
    base_im: Image.Image,
    instruction: str,
    bw: int,
    bh: int,
    edit_accepts_wh: bool,
    edit_steps: int,
    edit_true_cfg: float,
    edit_guidance_scale: float,
    edit_negative_prompt: Optional[str],
    seed_val: int,
    torch_mod,
) -> Image.Image:
    gen = torch_mod.Generator(device="cpu").manual_seed(int(seed_val))
    kw_e = _build_edit_call_kwargs(
        edit_pipe,
        img_arg=[base_im],
        prompt_arg=instruction,
        batch_size=1,
        bw=bw,
        bh=bh,
        edit_accepts_wh=edit_accepts_wh,
        edit_steps=edit_steps,
        edit_true_cfg=edit_true_cfg,
        edit_guidance_scale=edit_guidance_scale,
        edit_negative_prompt=edit_negative_prompt,
        generator=gen,
    )
    with torch_mod.inference_mode():
        eim = edit_pipe(**kw_e).images[0].convert("RGB")
    if eim.size != base_im.size:
        eim = eim.resize(base_im.size, Image.LANCZOS)
    return eim


def _run_same_source_edit_batch(
    edit_pipe,
    *,
    base_im: Image.Image,
    instructions: List[str],
    seed_vals: List[int],
    bw: int,
    bh: int,
    edit_accepts_wh: bool,
    edit_steps: int,
    edit_true_cfg: float,
    edit_guidance_scale: float,
    edit_negative_prompt: Optional[str],
    allow_batched: bool,
    torch_mod,
) -> Tuple[List[Image.Image], bool]:
    """Run multiple edit prompts sharing ONE `base_im` together (single source-image encode per star-burst!)
    with cached verified image-arg layout, bleed independence guard (`diff <= 0.035`), OOM halving, and serial fallback."""
    B = len(instructions)
    if B == 0:
        return [], allow_batched
    cached_mode = getattr(edit_pipe, "_re_same_src_img_mode", None)
    if cached_mode == "disabled":
        allow_batched = False

    if allow_batched and B > 1:
        candidates: List[Tuple[str, Any]] = [
            ("single_list", [base_im]),
            ("nested_list", [[base_im]] * B),
        ]
        if cached_mode in ("single_list", "nested_list"):
            candidates = [c for c in candidates if c[0] == cached_mode]

        ref0_cache: Optional[Image.Image] = None
        bleed_failed_all = False
        for mode_name, img_arg in candidates:
            try:
                gens = [torch_mod.Generator(device="cpu").manual_seed(int(sv)) for sv in seed_vals]
                kw_b = _build_edit_call_kwargs(
                    edit_pipe,
                    img_arg=img_arg,
                    prompt_arg=list(instructions),
                    batch_size=B,
                    bw=bw,
                    bh=bh,
                    edit_accepts_wh=edit_accepts_wh,
                    edit_steps=edit_steps,
                    edit_true_cfg=edit_true_cfg,
                    edit_guidance_scale=edit_guidance_scale,
                    edit_negative_prompt=edit_negative_prompt,
                    generator=gens,
                )
                with torch_mod.inference_mode():
                    out = edit_pipe(**kw_b).images
                if len(out) != B:
                    continue
                out_rgb = [
                    (im.convert("RGB").resize(base_im.size, Image.LANCZOS) if im.size != base_im.size else im.convert("RGB"))
                    for im in out
                ]
                # One-time bleed independence check guaranteeing batched outputs match bs=1 cleanly
                if cached_mode is None:
                    if ref0_cache is None:
                        ref0_cache = _call_single_edit(
                            edit_pipe,
                            base_im=base_im,
                            instruction=instructions[0],
                            bw=bw,
                            bh=bh,
                            edit_accepts_wh=edit_accepts_wh,
                            edit_steps=edit_steps,
                            edit_true_cfg=edit_true_cfg,
                            edit_guidance_scale=edit_guidance_scale,
                            edit_negative_prompt=edit_negative_prompt,
                            seed_val=seed_vals[0],
                            torch_mod=torch_mod,
                        )
                    a0 = np.asarray(out_rgb[0].resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
                    r0 = np.asarray(ref0_cache.resize((128, 128), Image.BILINEAR), dtype=np.float32) / 255.0
                    diff0 = float(np.abs(a0 - r0).mean())
                    if diff0 > 0.035:
                        print(f"  [SAME-SRC BATCH BLEED GUARD] mode={mode_name} diff={diff0:.4f} > 0.035 -> trying next layout", flush=True)
                        bleed_failed_all = True
                        continue
                    edit_pipe._re_same_src_img_mode = mode_name
                    edit_pipe._re_same_src_batch_checked = True
                    print(f"  [SAME-SRC BATCH VERIFIED] mode={mode_name} bs={B} independent (diff={diff0:.4f} <= 0.035)", flush=True)
                return out_rgb, True
            except Exception as exc:
                if "OutOfMemoryError" in type(exc).__name__:
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                    if B > 2:
                        mid = B // 2
                        l_out, ok1 = _run_same_source_edit_batch(
                            edit_pipe,
                            base_im=base_im,
                            instructions=instructions[:mid],
                            seed_vals=seed_vals[:mid],
                            bw=bw,
                            bh=bh,
                            edit_accepts_wh=edit_accepts_wh,
                            edit_steps=edit_steps,
                            edit_true_cfg=edit_true_cfg,
                            edit_guidance_scale=edit_guidance_scale,
                            edit_negative_prompt=edit_negative_prompt,
                            allow_batched=True,
                            torch_mod=torch_mod,
                        )
                        r_out, ok2 = _run_same_source_edit_batch(
                            edit_pipe,
                            base_im=base_im,
                            instructions=instructions[mid:],
                            seed_vals=seed_vals[mid:],
                            bw=bw,
                            bh=bh,
                            edit_accepts_wh=edit_accepts_wh,
                            edit_steps=edit_steps,
                            edit_true_cfg=edit_true_cfg,
                            edit_guidance_scale=edit_guidance_scale,
                            edit_negative_prompt=edit_negative_prompt,
                            allow_batched=ok1,
                            torch_mod=torch_mod,
                        )
                        return l_out + r_out, ok2
                    edit_pipe._re_same_src_img_mode = "disabled"
                    allow_batched = False
                    break
                continue
        if bleed_failed_all or cached_mode is None:
            edit_pipe._re_same_src_img_mode = "disabled"
        allow_batched = False

    outs = [
        _call_single_edit(
            edit_pipe,
            base_im=base_im,
            instruction=instr,
            bw=bw,
            bh=bh,
            edit_accepts_wh=edit_accepts_wh,
            edit_steps=edit_steps,
            edit_true_cfg=edit_true_cfg,
            edit_guidance_scale=edit_guidance_scale,
            edit_negative_prompt=edit_negative_prompt,
            seed_val=sv,
            torch_mod=torch_mod,
        )
        for instr, sv in zip(instructions, seed_vals)
    ]
    return outs, allow_batched


def run(
    *,
    seed_source: str = "curated_mirrors",
    scene_keys: Optional[Sequence[str]] = None,
    blueprints_hub_path: Optional[str] = None,
    custom_blueprints: Optional[List[Dict[str, Any]]] = None,
    reuse_base_from_tag: Optional[str] = None,
    seed_repo: str = EXTRACTION_REPO,
    datasets_allow: Optional[Sequence[str]] = None,
    offset: int = 0,
    limit: int = 8,
    max_edits_per_scene: int = 4,
    t2i_model_id: str = BASE_T2I_MODEL_ID,
    edit_model_id: str = EDIT_MODEL_ID,
    depth_model_id: Optional[str] = DEPTH_MODEL_ID,
    use_lightning: bool = True,
    t2i_lora_repo: str = LIGHTNING_T2I_LORA_REPO,
    t2i_lora_weight: str = LIGHTNING_T2I_LORA_WEIGHT,
    t2i_lora_scale: float = 1.0,
    edit_lora_repo: str = LIGHTNING_EDIT_LORA_REPO,
    edit_lora_weight: str = LIGHTNING_EDIT_LORA_WEIGHT,
    edit_lora_scale: float = 1.0,
    extra_edit_lora_repo: Optional[str] = None,
    extra_edit_lora_weight: Optional[str] = None,
    extra_edit_lora_scale: float = 0.85,
    t2i_steps: int = 8,
    edit_steps: int = 8,
    t2i_true_cfg: float = 1.0,
    edit_true_cfg: float = 1.0,
    edit_guidance_scale: float = 1.0,
    negative_prompt: Optional[str] = None,
    edit_negative_prompt: str = " ",
    instruction_prefix: str = "",
    instruction_suffix: str = "",
    max_bg_l1_localized: float = 0.055,
    max_bg_l1_mobility: float = 0.090,
    min_diff_area: float = 0.012,
    max_diff_area_localized: float = 0.68,
    min_optics_depth_corr: float = 0.90,
    seed: int = 42,
    webp_quality: int = 94,
    out_dir: str = "relational_edit_runs",
    out_repo: str = PREP_DATASET_REPO,
    spill_repos: Optional[Sequence[str]] = ("AbstractPhil/qwen-image-edit-extractions-prep-spill-1",),
    repo_type: str = "dataset",
    out_prefix: str = DEFAULT_RE_OUT_PREFIX,
    do_ship: bool = True,
    tag: str = "RE_pilot",
    repo: str = PREP_DATASET_REPO,
    quant: str = "bf16",
    compile_transformer: bool = False,
    t2i_batch_size: Optional[int] = None,
    edit_batch_size: Optional[int] = None,
    max_retries: int = 1,
    reuse_pipeline_cache: bool = True,
) -> Dict[str, Any]:
    """Synthesize base scenes (`Qwen-Image-2512`), apply relational edits (`Qwen-Image-Edit-2511`),
    run geometric + collapse/noise + depth verification with inline retry, build visual contact sheets,
    and ship to HF dataset repo."""
    import inspect
    import torch

    t0 = time.time()
    _configure_cuda_fast_path(torch)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    offload_mode = _select_offload_mode(vram_gb)
    auto_t2i_bs, auto_edit_bs = _select_default_batch_sizes(vram_gb, quant=quant)
    eff_t2i_bs = max(1, int(auto_t2i_bs if t2i_batch_size is None else t2i_batch_size))
    eff_edit_bs = max(1, int(auto_edit_bs if edit_batch_size is None else edit_batch_size))
    bs_tag = "auto" if (t2i_batch_size is None and edit_batch_size is None) else "override"

    if seed_source == "curated_mirrors":
        bps = list(CURATED_MIRROR_BLUEPRINTS)
        if scene_keys:
            want = set(scene_keys)
            bps = [b for b in bps if b["scene_key"] in want]
        else:
            bps = bps[offset : offset + limit]
    elif seed_source == "hub_json":
        if not blueprints_hub_path:
            raise ValueError("seed_source='hub_json' requires blueprints_hub_path")
        bps = _load_hub_blueprints(blueprints_hub_path, repo=out_repo, repo_type=repo_type)
        if scene_keys:
            want = set(scene_keys)
            bps = [b for b in bps if b["scene_key"] in want]
        else:
            bps = bps[offset : offset + limit]
    elif seed_source == "inline":
        if not custom_blueprints:
            raise ValueError("seed_source='inline' requires custom_blueprints")
        bps = list(custom_blueprints)[offset : offset + limit]
    elif seed_source == "apache_scenedoc_hub":
        kw_sd: Dict[str, Any] = {
            "seed_repo": seed_repo,
            "offset": offset,
            "limit": limit,
            "max_edits_per_scene": max_edits_per_scene,
        }
        if datasets_allow:
            kw_sd["datasets_allow"] = tuple(datasets_allow)
        bps = _load_apache_scenedoc_blueprints(**kw_sd)
    else:
        raise ValueError(f"Unsupported seed_source={seed_source!r}")

    if not bps:
        raise RuntimeError(f"No blueprints selected for seed_source={seed_source!r} offset={offset} limit={limit}")

    run_dir = Path(out_dir) / tag
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    repo_folder = f"{out_prefix.strip('/')}/{tag}"

    print(
        f"relational_edit_synth {tag}: scenes={len(bps)} | source={seed_source} | reuse_base={reuse_base_from_tag} | "
        f"lightning={use_lightning} (steps={t2i_steps}/{edit_steps}, cfg={t2i_true_cfg}/{edit_true_cfg}) | "
        f"quant={quant} bs={eff_t2i_bs}/{eff_edit_bs}({bs_tag}) retries={max_retries} | "
        f"vram={vram_gb:.1f}GB offload={offload_mode}",
        flush=True,
    )

    io_pool = ThreadPoolExecutor(max_workers=4)
    io_futures: List[Future] = []
    try:
        # ------------------------------------------------------------------
        # Phase 1: Base Scene Synthesis (Qwen-Image-2512, Apache-2.0) or Hub Reuse
        # ------------------------------------------------------------------
        if reuse_base_from_tag:
            print(f"[Phase 1/3] Reusing base scenes from {out_repo}/{out_prefix}/{reuse_base_from_tag}...", flush=True)
            base_images, base_relpaths = _load_reused_bases(
                bps,
                reuse_base_from_tag=reuse_base_from_tag,
                out_repo=out_repo,
                repo_type=repo_type,
                out_prefix=out_prefix,
                run_dir=run_dir,
                webp_quality=webp_quality,
            )
        else:
            print(f"[Phase 1/3] Loading {t2i_model_id} (lightning={use_lightning}, quant={quant}, offload={offload_mode})...", flush=True)
            t2i_key = (
                "t2i",
                id(_load_t2i_pipeline),
                t2i_model_id,
                bool(use_lightning),
                t2i_lora_repo,
                t2i_lora_weight,
                float(t2i_lora_scale),
                offload_mode,
                quant,
                bool(compile_transformer),
            )

            def _load_t2i_cur():
                kw_l: Dict[str, Any] = {
                    "use_lightning": use_lightning,
                    "lora_repo": t2i_lora_repo,
                    "lora_weight": t2i_lora_weight,
                    "lora_scale": t2i_lora_scale,
                    "offload_mode": offload_mode,
                }
                if quant != "bf16":
                    kw_l["quant"] = quant
                if compile_transformer:
                    kw_l["compile_transformer"] = compile_transformer
                return _load_t2i_pipeline(t2i_model_id, **kw_l)

            t2i_pipe = _get_or_load_cached_pipeline("t2i", t2i_key, _load_t2i_cur, use_cache=reuse_pipeline_cache)
            neg_t2i = DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
            base_images, base_relpaths = _run_t2i_batched(
                t2i_pipe,
                bps,
                t2i_steps=int(t2i_steps),
                t2i_true_cfg=float(t2i_true_cfg),
                neg_t2i=neg_t2i,
                seed=int(seed),
                t2i_batch_size=eff_t2i_bs,
                run_dir=run_dir,
                webp_quality=int(webp_quality),
                io_pool=io_pool,
                io_futures=io_futures,
                torch_mod=torch,
            )
            _evict_pipeline_from_cuda(t2i_pipe)
            del t2i_pipe
            clear_pipeline_cache()

        # ------------------------------------------------------------------
        # Phase 2: Relational Defined-Point Edits (Qwen-Image-Edit-2511, Apache-2.0)
        # ------------------------------------------------------------------
        print(f"[Phase 2/3] Loading {edit_model_id} (lightning={use_lightning}, quant={quant}, offload={offload_mode})...", flush=True)
        edit_key = (
            "edit",
            id(_load_edit_pipeline),
            edit_model_id,
            bool(use_lightning),
            edit_lora_repo,
            edit_lora_weight,
            float(edit_lora_scale),
            extra_edit_lora_repo,
            extra_edit_lora_weight,
            float(extra_edit_lora_scale),
            offload_mode,
            quant,
            bool(compile_transformer),
        )

        def _load_edit_cur():
            kw_e_load: Dict[str, Any] = {
                "use_lightning": use_lightning,
                "lora_repo": edit_lora_repo,
                "lora_weight": edit_lora_weight,
                "lora_scale": edit_lora_scale,
                "extra_lora_repo": extra_edit_lora_repo,
                "extra_lora_weight": extra_edit_lora_weight,
                "extra_lora_scale": extra_edit_lora_scale,
                "offload_mode": offload_mode,
            }
            if quant != "bf16":
                kw_e_load["quant"] = quant
            if compile_transformer:
                kw_e_load["compile_transformer"] = compile_transformer
            return _load_edit_pipeline(edit_model_id, **kw_e_load)

        edit_pipe = _get_or_load_cached_pipeline("edit", edit_key, _load_edit_cur, use_cache=reuse_pipeline_cache)
        try:
            edit_sig_params = set(inspect.signature(edit_pipe.__call__).parameters.keys())
        except Exception:
            edit_sig_params = set()
        edit_accepts_wh = ("width" in edit_sig_params) and ("height" in edit_sig_params)

        edit_images: Dict[Tuple[str, str], Image.Image] = {}
        edit_relpaths: Dict[Tuple[str, str], str] = {}
        resolved_instructions: Dict[Tuple[str, str], str] = {}
        retry_counts: Dict[Tuple[str, str], int] = {}
        edits_retried = 0
        edits_recovered = 0
        allow_same_src_batch = eff_edit_bs > 1

        for si, bp in enumerate(bps):
            skey = bp["scene_key"]
            base_im = base_images[skey]
            bw, bh = base_im.size
            ops = list((bp.get("edits") or [])[:max_edits_per_scene])
            full_instrs = [
                " ".join(p.strip() for p in (instruction_prefix, op["instruction"], instruction_suffix) if p and p.strip())
                for op in ops
            ]
            seed_vals = [int(seed) + si * 101 + (ei + 1) * 17 for ei in range(len(ops))]

            for op, fi in zip(ops, full_instrs):
                resolved_instructions[(skey, op["op_id"])] = fi

            # Generate edits in same-source star-burst batches (encodes base_im once per batch when supported!)
            t_scene = time.time()
            cand_ims: List[Image.Image] = []
            used_edit_bs_list: List[int] = []
            for b0 in range(0, len(ops), eff_edit_bs):
                sub_instrs = full_instrs[b0 : b0 + eff_edit_bs]
                sub_seeds = seed_vals[b0 : b0 + eff_edit_bs]
                batch_ims, allow_same_src_batch = _run_same_source_edit_batch(
                    edit_pipe,
                    base_im=base_im,
                    instructions=sub_instrs,
                    seed_vals=sub_seeds,
                    bw=bw,
                    bh=bh,
                    edit_accepts_wh=edit_accepts_wh,
                    edit_steps=int(edit_steps),
                    edit_true_cfg=float(edit_true_cfg),
                    edit_guidance_scale=float(edit_guidance_scale),
                    edit_negative_prompt=str(edit_negative_prompt) if edit_negative_prompt is not None else None,
                    allow_batched=allow_same_src_batch,
                    torch_mod=torch,
                )
                cand_ims.extend(batch_ims)
                chunk_bs = len(sub_instrs) if (allow_same_src_batch and len(sub_instrs) > 1) else 1
                used_edit_bs_list.extend([chunk_bs] * len(batch_ims))
            scene_dt = time.time() - t_scene

            # Inline fast pixel QC gate + deterministic seed retry while edit_pipe is still hot in VRAM!
            for ei, (op, fi, eim) in enumerate(zip(ops, full_instrs, cand_ims)):
                oid = op["op_id"]
                otype = op["op_type"]
                n_retried = 0
                if int(max_retries) > 0:
                    fast_ev = evaluate_relational_edit_pair(
                        base_im,
                        eim,
                        op_type=otype,
                        expected_region=op.get("expected_region", "center"),
                        depth_base=None,
                        depth_edit=None,
                        max_bg_l1_localized=max_bg_l1_localized,
                        max_bg_l1_mobility=max_bg_l1_mobility,
                        min_diff_area=min_diff_area,
                        max_diff_area_localized=max_diff_area_localized,
                        min_optics_depth_corr=min_optics_depth_corr,
                    )
                    if (not fast_ev["gate_passed"]) and _is_retryable_reject(fast_ev.get("reject_reason")):
                        for r_idx in range(1, int(max_retries) + 1):
                            n_retried += 1
                            edits_retried += 1
                            retry_seed = seed_vals[ei] + r_idx * 7919
                            alt_im = _call_single_edit(
                                edit_pipe,
                                base_im=base_im,
                                instruction=fi,
                                bw=bw,
                                bh=bh,
                                edit_accepts_wh=edit_accepts_wh,
                                edit_steps=int(edit_steps),
                                edit_true_cfg=float(edit_true_cfg),
                                edit_guidance_scale=float(edit_guidance_scale),
                                edit_negative_prompt=str(edit_negative_prompt) if edit_negative_prompt is not None else None,
                                seed_val=retry_seed,
                                torch_mod=torch,
                            )
                            alt_ev = evaluate_relational_edit_pair(
                                base_im,
                                alt_im,
                                op_type=otype,
                                expected_region=op.get("expected_region", "center"),
                                depth_base=None,
                                depth_edit=None,
                                max_bg_l1_localized=max_bg_l1_localized,
                                max_bg_l1_mobility=max_bg_l1_mobility,
                                min_diff_area=min_diff_area,
                                max_diff_area_localized=max_diff_area_localized,
                                min_optics_depth_corr=min_optics_depth_corr,
                            )
                            if alt_ev["gate_passed"]:
                                eim = alt_im
                                edits_recovered += 1
                                print(
                                    f"  [RETRY RECOVERED] {skey}__{oid}: {fast_ev['reject_reason']} -> PASS (attempt {r_idx})",
                                    flush=True,
                                )
                                break
                            # Keep retry if original collapsed/noop and retry has valid integrity + larger clean diff
                            if (not fast_ev.get("integrity", {}).get("integrity_passed", True)) and alt_ev.get("integrity", {}).get("integrity_passed", True):
                                eim, fast_ev = alt_im, alt_ev

                rel = f"images/{skey}__{oid}.webp"
                io_futures.append(io_pool.submit(_save_webp_file, eim, run_dir / rel, int(webp_quality)))
                edit_images[(skey, oid)] = eim
                edit_relpaths[(skey, oid)] = rel
                retry_counts[(skey, oid)] = n_retried
                bs_used = used_edit_bs_list[ei] if ei < len(used_edit_bs_list) else 1
                print(
                    f"  [Edit {si+1}/{len(bps)}.{ei+1}] {skey}__{oid} ({otype}, bs={bs_used}) "
                    f"in {scene_dt/max(len(ops), 1):.1f}s" + (f" [retries={n_retried}]" if n_retried else ""),
                    flush=True,
                )

        if not reuse_pipeline_cache:
            _evict_pipeline_from_cuda(edit_pipe)
            del edit_pipe
            clear_pipeline_cache()
        else:
            # Keep resident edit_pipe cached ONLY when no Depth model needs to share tight VRAM (<68 GB)
            del edit_pipe
            if depth_model_id and vram_gb < 68.0:
                clear_pipeline_cache()

        # Drain all background WebP writes cleanly before Phase 3 & Hub shipping
        for fut in io_futures:
            fut.result()
        io_futures.clear()
    finally:
        io_pool.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Phase 3: Depth-Anything-V2 + Geometric Lock Verification + Contact Sheets
    # ------------------------------------------------------------------
    print("[Phase 3/3] Running Depth-Anything-V2 + geometric lock verifier + contact sheets...", flush=True)
    depth_est = DepthNormalEstimator(depth_model_id) if depth_model_id else None
    depth_cache: Dict[str, Optional[np.ndarray]] = {}
    if depth_est is not None:
        all_keys: List[str] = []
        all_ims: List[Image.Image] = []
        for bp in bps:
            skey = bp["scene_key"]
            all_keys.append(f"{skey}__base")
            all_ims.append(base_images[skey])
            for op in (bp.get("edits") or [])[:max_edits_per_scene]:
                oid = op["op_id"]
                all_keys.append(f"{skey}__{oid}")
                all_ims.append(edit_images[(skey, oid)])
        for i0 in range(0, len(all_ims), 16):
            preds = depth_est.predict_batch(all_ims[i0 : i0 + 16])
            for k, (d01, _nrm) in zip(all_keys[i0 : i0 + 16], preds):
                depth_cache[k] = d01
        if getattr(depth_est, "model", None) is not None and hasattr(depth_est.model, "to"):
            try:
                depth_est.model.to("cpu")
            except Exception:
                pass
        del depth_est
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    records: List[Dict[str, Any]] = []
    sheet_rows: List[List[Tuple[Image.Image, str]]] = []
    pass_by_op = collections.Counter()
    total_by_op = collections.Counter()
    reject_reasons = collections.Counter()

    for bp in bps:
        skey = bp["scene_key"]
        base_im = base_images[skey]
        d_base = depth_cache.get(f"{skey}__base")
        split = assign_deterministic_split("relational_edit_v1", skey, 0.10)
        row_tiles: List[Tuple[Image.Image, str]] = [(base_im, f"BASE {skey[:20]} ({bp.get('aspect','1:1')})")]
        edit_recs: List[Dict[str, Any]] = []
        first_local_overlay: Optional[Tuple[Image.Image, str]] = None

        for op in (bp.get("edits") or [])[:max_edits_per_scene]:
            oid = op["op_id"]
            otype = op["op_type"]
            eim = edit_images[(skey, oid)]
            d_edit = depth_cache.get(f"{skey}__{oid}")
            ev = evaluate_relational_edit_pair(
                base_im,
                eim,
                op_type=otype,
                expected_region=op.get("expected_region", "center"),
                depth_base=d_base,
                depth_edit=d_edit,
                max_bg_l1_localized=max_bg_l1_localized,
                max_bg_l1_mobility=max_bg_l1_mobility,
                min_diff_area=min_diff_area,
                max_diff_area_localized=max_diff_area_localized,
                min_optics_depth_corr=min_optics_depth_corr,
            )
            total_by_op[otype] += 1
            if ev["gate_passed"]:
                pass_by_op[otype] += 1
            else:
                reject_reasons[str(ev["reject_reason"]).split("(")[0]] += 1

            status_tag = "PASS" if ev["gate_passed"] else "FAIL"
            short_lbl = f"{status_tag} {otype[:10]} bg={ev['bg_stability_l1']:.3f} a={ev['diff_area_frac']:.2f}"
            row_tiles.append((eim, short_lbl))
            if first_local_overlay is None and otype not in ("optics_shift", "camera_angle"):
                ov = render_diff_overlay(base_im, eim, ev.get("edit_bbox") or ev.get("diff_bbox_xyxy_norm") or [])
                first_local_overlay = (ov, f"MASK {oid[:18]} hit={int(ev['edit_point_centroid_hit'])}")

            instr_used = resolved_instructions[(skey, oid)]
            delta = op.get("scenedoc_delta") or {}
            edit_family, edit_subtask = classify_edit_taxonomy(
                otype, scenedoc_delta=delta, tier=str(op.get("tier") or ""), op_id=oid
            )
            avoid_terms = op.get("avoid_terms") or extract_avoid_terms(
                otype,
                target_entity=str(op.get("target_entity") or ""),
                scenedoc_delta=delta,
                instruction=instr_used,
                op_id=oid,
                tier=str(op.get("tier") or ""),
                direction="forward",
            )
            edit_recs.append({
                "pair_id": f"{tag}__{skey}__{oid}",
                "op_id": oid,
                "op_type": otype,
                "edit_family": edit_family,
                "edit_subtask": edit_subtask,
                "edit_bbox": ev["edit_bbox"],
                "diff_l1": ev["diff_l1"],
                "bg_preservation_l1": ev["bg_preservation_l1"],
                "avoid_terms": list(avoid_terms),
                "retry_count": int(retry_counts.get((skey, oid), 0)),
                "target_entity": op.get("target_entity", ""),
                "expected_region": op.get("expected_region", "center"),
                "instruction": instr_used,
                "scenedoc_delta": delta,
                "dst_scenedoc": apply_scenedoc_delta(bp.get("base_scenedoc", ""), delta, instr_used),
                "edit_image_relpath": edit_relpaths[(skey, oid)],
                "metrics": ev,
                "gate_passed": ev["gate_passed"],
                "reject_reason": ev["reject_reason"],
            })

        if first_local_overlay is not None:
            row_tiles.append(first_local_overlay)
        sheet_rows.append(row_tiles)
        records.append({
            "scene_id": f"{tag}__{skey}",
            "scene_key": skey,
            "tag": tag,
            "split": split,
            "domain_mirror": bp.get("domain_mirror", ""),
            "source_sample_id": bp.get("source_sample_id"),
            "source_dataset": bp.get("source_dataset"),
            "reuse_base_from_tag": reuse_base_from_tag,
            "license": "Apache-2.0 (Qwen-Image-2512 + Qwen-Image-Edit-2511 + Depth-Anything-V2-Small)",
            "license_tier": "apache_2_0",
            "aspect": bp.get("aspect", "1:1"),
            "width": base_im.size[0],
            "height": base_im.size[1],
            "base_prompt": bp["base_prompt"],
            "base_scenedoc": bp.get("base_scenedoc", ""),
            "base_image_relpath": base_relpaths[skey],
            "edits": edit_recs,
        })

    # Write JSONL + contact sheet(s) (8 scenes per sheet so sheets stay crisp and viewable!)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    sheet_paths: List[str] = []
    for si0 in range(0, len(sheet_rows), 8):
        sub = sheet_rows[si0 : si0 + 8]
        sname = "sheet_grid.png" if si0 == 0 else f"sheet_grid_{si0 // 8:02d}.png"
        sh = make_relational_contact_sheet(
            sub,
            title=f"{tag} | Qwen-Image-2512 + Edit-2511 (Apache-2.0 | lightning={use_lightning} steps={t2i_steps}/{edit_steps})",
        )
        sh.save(run_dir / sname)
        sheet_paths.append(sname)

    tot_edits = sum(total_by_op.values())
    tot_pass = sum(pass_by_op.values())
    elapsed_s = round(time.time() - t0, 1)
    summary = {
        "package": __version__,
        "tag": tag,
        "seed_source": seed_source,
        "reuse_base_from_tag": reuse_base_from_tag,
        "license_tier": "apache_2_0",
        "t2i_model_id": t2i_model_id,
        "edit_model_id": edit_model_id,
        "use_lightning": use_lightning,
        "t2i_steps": t2i_steps,
        "edit_steps": edit_steps,
        "t2i_true_cfg": t2i_true_cfg,
        "edit_true_cfg": edit_true_cfg,
        "quant": quant,
        "scenes": len(records),
        "edits_total": tot_edits,
        "edits_passed": tot_pass,
        "edits_retried": edits_retried,
        "edits_recovered_by_retry": edits_recovered,
        "pass_rate": round(tot_pass / max(tot_edits, 1), 4),
        "by_op_type": {k: {"passed": pass_by_op[k], "total": total_by_op[k]} for k in sorted(total_by_op)},
        "reject_reasons": dict(reject_reasons),
        "sheets": sheet_paths,
        "elapsed_s": elapsed_s,
        "shipped_repo": out_repo,
        "path_in_repo": repo_folder,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Relational Edit Extraction Audit — `{tag}`",
        "",
        f"- **Models**: `{t2i_model_id}` + `{edit_model_id}` (`Apache-2.0`, `lightning={use_lightning}`, steps `{t2i_steps}/{edit_steps}`, cfg `{t2i_true_cfg}/{edit_true_cfg}`)",
        f"- **Scenes**: `{len(records)}` | **Edits Passed**: **`{tot_pass}/{tot_edits}` (`{summary['pass_rate']:.1%}`)** | **Retries Recovered**: `{edits_recovered}/{edits_retried}` | **Elapsed**: `{elapsed_s:.1f}s`",
        "",
        "| Edit Axis | Passed | Total | Pass Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k in sorted(total_by_op):
        p_k, t_k = pass_by_op[k], total_by_op[k]
        md_lines.append(f"| `{k}` | `{p_k}` | `{t_k}` | `{p_k / max(t_k, 1):.1%}` |")
    if reject_reasons:
        md_lines += ["", f"- **Reject Reasons**: `{dict(reject_reasons)}`"]
    (run_dir / "audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines), flush=True)

    if do_ship:
        shipped_repo, commit_url = _ship_with_spill(
            run_dir,
            repo_folder,
            f"Relational edit extraction {tag}: {len(records)} scenes, {tot_pass}/{tot_edits} edits passed",
            out_repo=out_repo,
            repo_type=repo_type,
            spill_repos=spill_repos,
        )
        summary["shipped_repo"] = shipped_repo
        print(f"  shipped: {shipped_repo}/{repo_folder} ({commit_url})", flush=True)
    return summary


