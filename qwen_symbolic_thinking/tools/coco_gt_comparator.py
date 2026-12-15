"""Full COCO ground-truth comparator for Lucia 9B v1.2 & Pass-1 Plain Qwen outputs.

Strictly separates three metric classes (following AbstractPhil/qwen-caption-array's
fusion_metrics.py discipline — never mixing hard GT scores with proxies):

  HARD       — anchored strictly to COCO-2017 ground truth + deterministic Depth/Normal
               geometry (object recall/precision/F1/hallucination, exact counts,
               2D spatial placement/relations, 3D depth ordering, primary subject
               fixation, object<->subject associations, keypoint pose/orientation,
               and 5-human-caption alignment).
  PROXY      — richness & downstream T2I readiness (color counts in caption/prompt,
               color retention vs Pass-1 Qwen, lighting/material richness, and T2I
               vocabulary cleanliness check).
  STRUCTURAL — schema PASS/FAIL invariants (chain.parse, synth.audit, prompt/tags/
               critique presence, zero task remarks, zero word definitions).

Pure Python / NumPy, completely offline & torch-free.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable, Optional, Sequence

# Canonical COCO-80 synonym dictionary -> official COCO category name
# Covers singular, plural, and everyday visual synonyms used by VLMs & humans.
COCO_SYNONYMS: dict[str, str] = {
    # person
    "person": "person", "people": "person", "man": "person", "men": "person",
    "woman": "person", "women": "person", "boy": "person", "boys": "person",
    "girl": "person", "girls": "person", "child": "person", "children": "person",
    "kid": "person", "kids": "person", "baby": "person", "toddler": "person",
    "lady": "person", "gentleman": "person", "guy": "person", "player": "person",
    "players": "person", "skier": "person", "skiers": "person", "surfer": "person",
    "surfers": "person", "rider": "person", "riders": "person", "cyclist": "person",
    "pedestrian": "person", "pedestrians": "person", "crowd": "person",
    "spectator": "person", "spectators": "person", "worker": "person",
    "athlete": "person", "batter": "person", "pitcher": "person", "catcher": "person",
    "skateboarder": "person", "snowboarder": "person", "tennis player": "person",
    # vehicles
    "bicycle": "bicycle", "bicycles": "bicycle", "bike": "bicycle", "bikes": "bicycle",
    "car": "car", "cars": "car", "sedan": "car", "suv": "car", "taxi": "car",
    "cab": "car", "automobile": "car", "vehicle": "car", "vehicles": "car",
    "motorcycle": "motorcycle", "motorcycles": "motorcycle", "motorbike": "motorcycle",
    "scooter": "motorcycle", "moped": "motorcycle",
    "airplane": "airplane", "airplanes": "airplane", "plane": "airplane", "planes": "airplane",
    "jet": "airplane", "aircraft": "airplane", "airliner": "airplane",
    "bus": "bus", "buses": "bus", "double-decker": "bus",
    "train": "train", "trains": "train", "locomotive": "train", "subway": "train", "tram": "train",
    "truck": "truck", "trucks": "truck", "pickup": "truck", "lorry": "truck", "van": "truck", "semi": "truck",
    "boat": "boat", "boats": "boat", "ship": "boat", "sailboat": "boat", "kayak": "boat",
    "canoe": "boat", "yacht": "boat", "ferry": "boat", "raft": "boat",
    # outdoor
    "traffic light": "traffic light", "traffic lights": "traffic light", "stoplight": "traffic light",
    "fire hydrant": "fire hydrant", "fire hydrants": "fire hydrant", "hydrant": "fire hydrant",
    "stop sign": "stop sign", "stop signs": "stop sign",
    "parking meter": "parking meter", "parking meters": "parking meter",
    "bench": "bench", "benches": "bench",
    # animals
    "bird": "bird", "birds": "bird", "seagull": "bird", "pigeon": "bird", "duck": "bird",
    "owl": "bird", "eagle": "bird", "parrot": "bird", "swan": "bird", "goose": "bird",
    "cat": "cat", "cats": "cat", "kitten": "cat", "feline": "cat",
    "dog": "dog", "dogs": "dog", "puppy": "dog", "hound": "dog", "canine": "dog",
    "horse": "horse", "horses": "horse", "pony": "horse", "foal": "horse",
    "sheep": "sheep", "lamb": "sheep", "lambs": "sheep", "ewe": "sheep",
    "cow": "cow", "cows": "cow", "cattle": "cow", "calf": "cow", "bull": "cow", "ox": "cow",
    "elephant": "elephant", "elephants": "elephant",
    "bear": "bear", "bears": "bear", "grizzly": "bear", "polar bear": "bear",
    "zebra": "zebra", "zebras": "zebra",
    "giraffe": "giraffe", "giraffes": "giraffe",
    # accessories
    "backpack": "backpack", "backpacks": "backpack", "rucksack": "backpack", "knapsack": "backpack",
    "umbrella": "umbrella", "umbrellas": "umbrella", "parasol": "umbrella",
    "handbag": "handbag", "handbags": "handbag", "purse": "handbag", "tote": "handbag",
    "tie": "tie", "ties": "tie", "necktie": "tie", "bowtie": "tie", "bow tie": "tie",
    "suitcase": "suitcase", "suitcases": "suitcase", "luggage": "suitcase",
    # sports
    "frisbee": "frisbee", "frisbees": "frisbee",
    "skis": "skis", "ski": "skis",
    "snowboard": "snowboard", "snowboards": "snowboard",
    "sports ball": "sports ball", "ball": "sports ball", "soccer ball": "sports ball",
    "basketball": "sports ball", "baseball": "sports ball", "tennis ball": "sports ball",
    "volleyball": "sports ball", "football": "sports ball",
    "kite": "kite", "kites": "kite",
    "baseball bat": "baseball bat", "bat": "baseball bat",
    "baseball glove": "baseball glove", "mitt": "baseball glove",
    "skateboard": "skateboard", "skateboards": "skateboard",
    "surfboard": "surfboard", "surfboards": "surfboard",
    "tennis racket": "tennis racket", "racket": "tennis racket", "racquet": "tennis racket",
    # kitchen / food
    "bottle": "bottle", "bottles": "bottle",
    "wine glass": "wine glass", "wine glasses": "wine glass", "goblet": "wine glass",
    "cup": "cup", "cups": "cup", "mug": "cup", "mugs": "cup", "coffee cup": "cup",
    "fork": "fork", "forks": "fork",
    "knife": "knife", "knives": "knife",
    "spoon": "spoon", "spoons": "spoon",
    "bowl": "bowl", "bowls": "bowl",
    "banana": "banana", "bananas": "banana",
    "apple": "apple", "apples": "apple",
    "sandwich": "sandwich", "sandwiches": "sandwich", "burger": "sandwich", "hamburger": "sandwich",
    "orange": "orange", "oranges": "orange",
    "broccoli": "broccoli",
    "carrot": "carrot", "carrots": "carrot",
    "hot dog": "hot dog", "hot dogs": "hot dog", "hotdog": "hot dog",
    "pizza": "pizza", "pizzas": "pizza",
    "donut": "donut", "donuts": "donut", "doughnut": "donut", "doughnuts": "donut",
    "cake": "cake", "cakes": "cake", "cupcake": "cake", "pastry": "cake",
    # furniture
    "chair": "chair", "chairs": "chair", "stool": "chair", "armchair": "chair",
    "couch": "couch", "couches": "couch", "sofa": "couch", "sofas": "couch", "loveseat": "couch",
    "potted plant": "potted plant", "potted plants": "potted plant", "houseplant": "potted plant",
    "bed": "bed", "beds": "bed", "mattress": "bed", "bunk bed": "bed",
    "dining table": "dining table", "table": "dining table", "tables": "dining table", "desk": "dining table",
    "toilet": "toilet", "toilets": "toilet",
    # electronics
    "tv": "tv", "television": "tv", "monitor": "tv", "computer monitor": "tv", "screen": "tv",
    "laptop": "laptop", "laptops": "laptop", "notebook computer": "laptop",
    "mouse": "mouse", "computer mouse": "mouse",
    "remote": "remote", "remotes": "remote", "remote control": "remote",
    "keyboard": "keyboard", "keyboards": "keyboard",
    "cell phone": "cell phone", "cellphone": "cell phone", "phone": "cell phone",
    "smartphone": "cell phone", "mobile phone": "cell phone", "iphone": "cell phone",
    # appliances
    "microwave": "microwave",
    "oven": "oven", "stove": "oven", "range": "oven",
    "toaster": "toaster",
    "sink": "sink", "sinks": "sink", "washbasin": "sink",
    "refrigerator": "refrigerator", "fridge": "refrigerator",
    # indoor
    "book": "book", "books": "book", "novel": "book", "magazine": "book",
    "clock": "clock", "clocks": "clock", "watch": "clock",
    "vase": "vase", "vases": "vase",
    "scissors": "scissors",
    "teddy bear": "teddy bear", "teddy bears": "teddy bear", "stuffed bear": "teddy bear",
    "hair drier": "hair drier", "hair dryer": "hair drier", "blow dryer": "hair drier",
    "toothbrush": "toothbrush", "toothbrushes": "toothbrush",
}

# Precompile multi-word + single-word patterns longest-first so "wine glass" matches before "glass",
# "tennis racket" before "racket", "hot dog" before "dog", "teddy bear" before "bear", etc.
_SYNONYM_KEYS_SORTED = sorted(COCO_SYNONYMS.keys(), key=lambda s: (-len(s), s))
_COCO_TERM_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _SYNONYM_KEYS_SORTED) + r")\b",
    re.IGNORECASE,
)

# Color vocabulary (matches concrete color lexicon used in Claude's READ_C007_AND_ADDONS + strata.py)
COLOR_WORDS = frozenset({
    "red", "blue", "green", "yellow", "orange", "purple", "violet", "pink",
    "brown", "tan", "beige", "cream", "ivory", "white", "black", "gray", "grey",
    "silver", "gold", "golden", "bronze", "copper", "teal", "turquoise", "cyan",
    "navy", "maroon", "burgundy", "crimson", "scarlet", "magenta", "lavender",
    "olive", "khaki", "indigo", "amber", "ochre", "peach", "coral", "mint",
    "emerald", "charcoal", "slate", "pastel", "multicolored", "colorful",
})

LIGHTING_MATERIAL_WORDS = frozenset({
    "sunlit", "sunlight", "daylight", "overcast", "shadow", "shadows", "shadowed",
    "backlit", "fluorescent", "neon", "warm", "cool", "dim", "bright", "harsh",
    "soft", "diffused", "natural", "indoor", "outdoor", "night", "dusk", "dawn",
    "golden hour", "glare", "reflection", "reflections", "glossy", "matte",
    "wooden", "wood", "metal", "metallic", "steel", "brick", "concrete", "stone",
    "glass", "plastic", "ceramic", "leather", "denim", "cotton", "wool", "silk",
    "plaid", "striped", "checkered", "floral", "knitted", "fabric", "tiled", "tile",
    "carpet", "carpeted", "grass", "snow", "sand", "water", "asphalt", "gravel",
})

NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "single": 1, "solo": 1,
    "two": 2, "pair": 2, "couple": 2, "both": 2,
    "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "their", "his", "her",
    "into", "over", "under", "near", "next", "there", "here", "very", "some",
    "one", "two", "three", "photograph", "photo", "image", "picture", "scene",
    "shows", "showing", "seen", "likely", "suggests", "appears",
})

POSE_KEYWORDS = {
    "standing": ("standing", "stands", "upright", "walking", "walks", "running", "runs"),
    "sitting": ("sitting", "sits", "seated", "perched"),
    "lying": ("lying", "lies", "reclining", "sleeping", "prone", "stretched out"),
    "crouching": ("crouching", "crouches", "kneeling", "kneels", "squatting", "bending", "leaning"),
}

T2I_BANNED_RE = re.compile(r"\b(boy|boys|girl|girls)\b", re.IGNORECASE)


def _content_words(text: str) -> set[str]:
    toks = re.findall(r"[a-z]+", (text or "").lower())
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}


def extract_coco_categories(text: str) -> set[str]:
    """Extract canonical COCO-80 categories mentioned in text, guarding color 'orange' vs fruit."""
    if not text:
        return set()
    low = text.lower()
    found: set[str] = set()
    for m in _COCO_TERM_RE.finditer(low):
        raw = m.group(1).lower()
        cat = COCO_SYNONYMS[raw]
        # Avoid counting "orange jacket / orange shirt / orange poles / orange sky" as the fruit "orange"
        if raw == "orange":
            after = low[m.end():m.end() + 24]
            before = low[max(0, m.start() - 16):m.start()]
            # Only treat singular "orange" as fruit if preceded by article/count or fruit context
            if re.match(r"^\s+[a-z]{3,}", after) and not re.match(r"^\s+(and|or|on|in|at|with|next|near|beside|slice|peel|juice|fruit)\b", after):
                continue
            if re.search(r"\b(bright|dark|light|pale|vivid|warm|neon|burnt|red-)\s*$", before):
                continue
        found.add(cat)
    return found


def extract_explicit_counts(text: str, questions: Optional[Sequence[dict[str, Any]]] = None) -> dict[str, int]:
    """Extract explicit category counts from text and Lucia question lines."""
    counts: dict[str, int] = {}
    low = (text or "").lower()

    # 1. Explicit Lucia question lines: `question: person count -> 2 [record]`
    for q in questions or ():
        key = str(q.get("key") or "").lower().strip()
        val = str(q.get("value") or "").lower().strip()
        m_num = re.search(r"\b(\d+)\b", val)
        num = int(m_num.group(1)) if m_num else NUM_WORDS.get(val)
        if num is None:
            continue
        if "person" in key and "count" in key:
            counts["person"] = num

    # 2. Natural-language `<num> <adj>? <coco_term>` phrases (prefer higher-certainty numeric mentions)
    num_pat = r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|single|pair of|couple of)\s+(?:[a-z-]+\s+){0,2}?(" + "|".join(re.escape(k) for k in _SYNONYM_KEYS_SORTED) + r")\b"
    for m in re.finditer(num_pat, low):
        tok_n = m.group(1).replace(" of", "").strip()
        cat = COCO_SYNONYMS[m.group(2)]
        if m.group(2) == "orange":
            continue
        val = int(tok_n) if tok_n.isdigit() else NUM_WORDS.get(tok_n)
        if val is not None and 1 <= val <= 50:
            # Keep first/max mention carefully: prefer exact explicit digits over vague words
            if cat not in counts:
                counts[cat] = val
    return counts


def _count_colors(text: str) -> int:
    if not text:
        return 0
    toks = set(re.findall(r"[a-z]+", text.lower()))
    return len(toks & COLOR_WORDS)


def _count_lighting_material(text: str) -> int:
    if not text:
        return 0
    low = text.lower()
    toks = set(re.findall(r"[a-z]+", low))
    hits = len(toks & LIGHTING_MATERIAL_WORDS)
    if "golden hour" in low:
        hits += 1
    return hits


def _score_spatial_2d(text: str, ms: dict[str, Any]) -> dict[str, Any]:
    """Compare explicit 2D placement & pairwise relation claims against COCO GT boxes."""
    low = (text or "").lower()
    entities = ms.get("entities") or []
    if not entities:
        return {"checked": 0, "agreed": 0, "agreement": None}

    by_label: dict[str, list[dict[str, Any]]] = {}
    for e in entities:
        by_label.setdefault(e["label"], []).append(e)

    checked = 0
    agreed = 0

    # Check sentence-level single-object placement claims: "<cat> ... on the left/right / in the center"
    for sent in re.split(r"[.\n;]+", low):
        sent = sent.strip()
        if not sent:
            continue
        cats_in_sent = extract_coco_categories(sent)
        if len(cats_in_sent) == 1:
            cat = next(iter(cats_in_sent))
            ents = by_label.get(cat)
            if not ents:
                continue
            for side, pred_fn in (
                ("on the left", lambda e: e["centroid_xy"][0] < 0.45),
                ("to the left", lambda e: e["centroid_xy"][0] < 0.45),
                ("on the right", lambda e: e["centroid_xy"][0] > 0.55),
                ("to the right", lambda e: e["centroid_xy"][0] > 0.55),
                ("in the center", lambda e: 0.25 <= e["centroid_xy"][0] <= 0.75),
                ("in the centre", lambda e: 0.25 <= e["centroid_xy"][0] <= 0.75),
                ("at the top", lambda e: e["centroid_xy"][1] < 0.45),
                ("at the bottom", lambda e: e["centroid_xy"][1] > 0.55),
            ):
                if side in sent:
                    checked += 1
                    if any(pred_fn(e) for e in ents):
                        agreed += 1
                    break

    # Check pairwise directional claims: "<A> ... left of / right of / above / below ... <B>"
    rel_patterns = (
        ("left_of", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?(?:to the\s+)?left of\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
        ("right_of", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?(?:to the\s+)?right of\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
        ("above", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?above\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
        ("below", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?(?:below|under|underneath)\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
    )
    for pred, pat in rel_patterns:
        for m in pat.finditer(low):
            ca = extract_coco_categories(m.group(1))
            cb = extract_coco_categories(m.group(2))
            if not ca or not cb:
                continue
            la, lb = next(iter(ca)), next(iter(cb))
            if la == lb or la not in by_label or lb not in by_label:
                continue
            checked += 1
            ok = False
            for ea in by_label[la]:
                for eb in by_label[lb]:
                    if pred == "left_of" and ea["centroid_xy"][0] < eb["centroid_xy"][0] + 0.03:
                        ok = True
                    elif pred == "right_of" and ea["centroid_xy"][0] > eb["centroid_xy"][0] - 0.03:
                        ok = True
                    elif pred == "above" and ea["centroid_xy"][1] < eb["centroid_xy"][1] + 0.03:
                        ok = True
                    elif pred == "below" and ea["centroid_xy"][1] > eb["centroid_xy"][1] - 0.03:
                        ok = True
            if ok:
                agreed += 1

    return {
        "checked": checked,
        "agreed": agreed,
        "agreement": round(agreed / checked, 4) if checked > 0 else None,
    }


def _score_depth_3d(text: str, ms: dict[str, Any]) -> dict[str, Any]:
    """Compare foreground/background & in-front-of/behind claims against Depth-Anything-V2 mask depth."""
    low = (text or "").lower()
    entities = [e for e in (ms.get("entities") or []) if "depth" in e]
    if not entities:
        return {"checked": 0, "agreed": 0, "agreement": None}

    by_label: dict[str, list[dict[str, Any]]] = {}
    for e in entities:
        by_label.setdefault(e["label"], []).append(e)

    checked = 0
    agreed = 0

    for sent in re.split(r"[.\n;]+", low):
        sent = sent.strip()
        if not sent:
            continue
        cats = extract_coco_categories(sent)
        if len(cats) == 1:
            cat = next(iter(cats))
            ents = by_label.get(cat)
            if not ents:
                continue
            if "foreground" in sent:
                checked += 1
                if any(float(e["depth"]["median"]) >= 0.45 for e in ents):
                    agreed += 1
            elif "background" in sent:
                checked += 1
                if any(float(e["depth"]["median"]) <= 0.55 for e in ents):
                    agreed += 1

    depth_pats = (
        ("in_front_of", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?in front of\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
        ("behind", re.compile(r"\b([a-z ]{2,24}?)\s+(?:is\s+|are\s+)?behind\s+(?:the\s+|a\s+|an\s+)?([a-z ]{2,24})\b")),
    )
    for pred, pat in depth_pats:
        for m in pat.finditer(low):
            ca = extract_coco_categories(m.group(1))
            cb = extract_coco_categories(m.group(2))
            if not ca or not cb:
                continue
            la, lb = next(iter(ca)), next(iter(cb))
            if la == lb or la not in by_label or lb not in by_label:
                continue
            checked += 1
            ok = False
            for ea in by_label[la]:
                for eb in by_label[lb]:
                    da, db = float(ea["depth"]["median"]), float(eb["depth"]["median"])
                    if pred == "in_front_of" and da >= db - 0.05:
                        ok = True
                    elif pred == "behind" and da <= db + 0.05:
                        ok = True
            if ok:
                agreed += 1

    return {
        "checked": checked,
        "agreed": agreed,
        "agreement": round(agreed / checked, 4) if checked > 0 else None,
    }


def _score_pose_and_orientation(text: str, ms: dict[str, Any]) -> dict[str, Any]:
    """Compare mentioned body pose against COCO 17-point keypoint pose classification."""
    low = (text or "").lower()
    gt_poses = {
        e["keypoints"]["pose_class"]
        for e in (ms.get("entities") or [])
        if e.get("keypoints") and e["keypoints"].get("pose_class") in POSE_KEYWORDS
    }
    if not gt_poses:
        return {"checked": 0, "agreed": 0, "agreement": None}

    mentioned: set[str] = set()
    for pose_cls, kws in POSE_KEYWORDS.items():
        if any(re.search(r"\b" + re.escape(kw) + r"\b", low) for kw in kws):
            mentioned.add(pose_cls)
    if not mentioned:
        return {"checked": 0, "agreed": 0, "agreement": None}

    agreed = len(mentioned & gt_poses)
    return {
        "checked": len(mentioned),
        "agreed": agreed,
        "agreement": round(agreed / len(mentioned), 4),
    }


def _score_associations(text: str, ms: dict[str, Any]) -> dict[str, Any]:
    """Check what fraction of COCO's high-confidence person<->object associations are captured."""
    assocs = [a for a in (ms.get("object_subject_associations") or []) if float(a.get("confidence", 0)) >= 0.65]
    if not assocs:
        return {"total": 0, "matched": 0, "recall": None}
    sents = [s.strip() for s in re.split(r"[.\n;]+", (text or "").lower()) if s.strip()]
    sent_cats = [extract_coco_categories(s) for s in sents]

    # Deduplicate by unique object_label linked to person
    unique_obj_labels = sorted({a["object_label"] for a in assocs})
    matched = 0
    for olab in unique_obj_labels:
        # Matched if person + object co-occur in the same sentence/thought line
        if any(("person" in cs and olab in cs) for cs in sent_cats):
            matched += 1
    return {
        "total": len(unique_obj_labels),
        "matched": matched,
        "recall": round(matched / len(unique_obj_labels), 4),
    }


def compare_output_to_coco_gt(
    text: str,
    ms: dict[str, Any],
    *,
    parsed: Optional[dict[str, Any]] = None,
    chain_scores: Optional[dict[str, Any]] = None,
    rejected: Optional[str] = None,
    pass1_text: Optional[str] = None,
    expected_depth: Optional[str] = None,
) -> dict[str, Any]:
    """Score one model output against ALL COCO-2017 multi-structural ground truth.

    Returns {"hard": {...}, "proxy": {...}, "structural": {...}}.
    """
    wordings = (parsed or {}).get("wordings") or {}
    questions = (parsed or {}).get("questions") or []
    caption_line = str(wordings.get("caption") or "")
    prompt_line = str(wordings.get("prompt") or "")
    tags_line = str(wordings.get("tags") or "")
    critique_line = str(wordings.get("critique") or "")

    # 1. HARD: COCO-80 object recall, precision, F1, hallucination rate
    gt_counts = ms.get("category_counts") or {}
    gt_cats = set(gt_counts.keys())
    pred_cats = extract_coco_categories(text)
    matched_cats = sorted(gt_cats & pred_cats)
    missed_cats = sorted(gt_cats - pred_cats)
    hallucinated_cats = sorted(pred_cats - gt_cats)

    obj_recall = round(len(matched_cats) / len(gt_cats), 4) if gt_cats else None
    obj_prec = round(len(matched_cats) / len(pred_cats), 4) if pred_cats else None
    obj_f1 = (
        round(2 * obj_prec * obj_recall / (obj_prec + obj_recall), 4)
        if (obj_prec is not None and obj_recall is not None and (obj_prec + obj_recall) > 0)
        else (0.0 if (obj_prec is not None and obj_recall is not None) else None)
    )
    halluc_rate = round(len(hallucinated_cats) / len(pred_cats), 4) if pred_cats else 0.0

    # 2. HARD: Exact counts (person + other objects)
    pred_counts = extract_explicit_counts(text, questions)
    gt_person_n = int(gt_counts.get("person", 0))
    pred_person_n = pred_counts.get("person")
    person_count_exact = (pred_person_n == gt_person_n) if pred_person_n is not None else None

    count_checked = 0
    count_exact = 0
    for cat, p_n in pred_counts.items():
        if cat in gt_counts:
            count_checked += 1
            if int(p_n) == int(gt_counts[cat]):
                count_exact += 1
    count_acc = round(count_exact / count_checked, 4) if count_checked > 0 else None

    # 3. HARD: 2D spatial relations & 3D depth agreement
    spatial_2d = _score_spatial_2d(text, ms)
    depth_3d = _score_depth_3d(text, ms)

    # 4. HARD: Primary subject fixation match
    prim_id = ms.get("primary_subject")
    prim_label = None
    if prim_id:
        ent = next((e for e in (ms.get("entities") or []) if e["entity_id"] == prim_id), None)
        prim_label = ent["label"] if ent else None
    opening_text = " ".join([
        caption_line,
        prompt_line,
        (parsed or {}).get("thoughts", [{}])[0].get("text", "") if (parsed or {}).get("thoughts") else text[:220],
    ])
    prim_matched = (prim_label in extract_coco_categories(opening_text)) if prim_label else None

    # 5. HARD: Object <-> subject association recall + keypoint pose agreement
    assoc_res = _score_associations(text, ms)
    pose_res = _score_pose_and_orientation(text, ms)

    # 6. HARD: 5-human-caption alignment
    human_joined = " ".join(ms.get("human_captions") or [])
    h_words = _content_words(human_joined)
    p_words = _content_words(caption_line or prompt_line or text)
    if h_words and p_words:
        inter = len(h_words & p_words)
        h_said = round(inter / len(h_words), 4)
        h_backed = round(inter / len(p_words), 4)
        h_f1 = round(2 * h_said * h_backed / (h_said + h_backed), 4) if (h_said + h_backed) > 0 else 0.0
    else:
        h_said = h_backed = h_f1 = None

    # 7. PROXY / RICHNESS: color retention, lighting/material specificity, T2I prompt safety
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

    # 8. STRUCTURAL invariants (PASS / FAIL)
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
        "hard": {
            "coco_object_recall": obj_recall,
            "coco_object_precision": obj_prec,
            "coco_object_f1": obj_f1,
            "coco_hallucination_rate": halluc_rate,
            "matched_objects": matched_cats,
            "missed_objects": missed_cats,
            "hallucinated_coco_objects": hallucinated_cats,
            "person_count_gt": gt_person_n,
            "person_count_pred": pred_person_n,
            "person_count_exact": person_count_exact,
            "count_checked": count_checked,
            "count_exact_accuracy": count_acc,
            "spatial_2d_checked": spatial_2d["checked"],
            "spatial_2d_agreement": spatial_2d["agreement"],
            "depth_3d_checked": depth_3d["checked"],
            "depth_3d_agreement": depth_3d["agreement"],
            "primary_subject_gt": prim_label,
            "primary_subject_matched": prim_matched,
            "assoc_total": assoc_res["total"],
            "assoc_recall": assoc_res["recall"],
            "pose_checked": pose_res["checked"],
            "pose_agreement": pose_res["agreement"],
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


def _mean_non_null(vals: Iterable[Any]) -> Optional[float]:
    nums = [float(v) for v in vals if v is not None]
    return round(sum(nums) / len(nums), 4) if nums else None


def aggregate_gt_comparisons(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate HARD, PROXY, and STRUCTURAL metrics across a shard or full split."""
    n = len(rows)
    if n == 0:
        return {"n": 0, "pass2_lucia": {}, "pass1_qwen": {}}

    def _agg(key: str) -> dict[str, Any]:
        comps = [r["gt_comparison"][key] for r in rows if r.get("gt_comparison") and r["gt_comparison"].get(key)]
        if not comps:
            return {}
        hard_keys = (
            "coco_object_recall", "coco_object_precision", "coco_object_f1",
            "coco_hallucination_rate", "person_count_exact", "count_exact_accuracy",
            "spatial_2d_agreement", "depth_3d_agreement", "primary_subject_matched",
            "assoc_recall", "pose_agreement", "human_caption_said", "human_caption_backed",
            "human_caption_f1",
        )
        proxy_keys = (
            "color_count_all", "color_count_caption", "color_count_prompt",
            "color_retention_vs_pass1", "prompt_color_retention_vs_pass1",
            "lighting_material_count", "t2i_vocab_clean",
        )
        struct_keys = (
            "schema_ok", "has_caption", "has_prompt", "has_tags", "has_critique",
            "zero_remarks", "zero_definitions", "word_count",
        )
        deep_crit = [c["structural"]["has_critique"] for c in comps if c["structural"].get("critique_expected")]
        return {
            "n": len(comps),
            "hard": {
                **{k: _mean_non_null(c["hard"].get(k) for c in comps) for k in hard_keys},
                "spatial_2d_claims_total": sum(int(c["hard"].get("spatial_2d_checked") or 0) for c in comps),
                "depth_3d_claims_total": sum(int(c["hard"].get("depth_3d_checked") or 0) for c in comps),
                "count_claims_total": sum(int(c["hard"].get("count_checked") or 0) for c in comps),
                "assoc_pairs_total": sum(int(c["hard"].get("assoc_total") or 0) for c in comps),
                "pose_claims_total": sum(int(c["hard"].get("pose_checked") or 0) for c in comps),
            },
            "proxy": {k: _mean_non_null(c["proxy"].get(k) for c in comps) for k in proxy_keys},
            "structural": {
                **{k: _mean_non_null(c["structural"].get(k) for c in comps) for k in struct_keys},
                "deep_rows_expected": len(deep_crit),
                "deep_rows_with_critique": sum(1 for v in deep_crit if v),
                "deep_critique_rate": _mean_non_null(deep_crit),
            },
        }

    top_halluc = Counter()
    top_missed = Counter()
    for r in rows:
        p2 = (r.get("gt_comparison") or {}).get("pass2_lucia") or {}
        for c in (p2.get("hard") or {}).get("hallucinated_coco_objects") or []:
            top_halluc[c] += 1
        for c in (p2.get("hard") or {}).get("missed_objects") or []:
            top_missed[c] += 1

    return {
        "n": n,
        "pass1_qwen": _agg("pass1_qwen"),
        "pass2_lucia": _agg("pass2_lucia"),
        "top_hallucinated_coco_classes": top_halluc.most_common(15),
        "top_missed_coco_classes": top_missed.most_common(15),
    }


def format_gt_audit_markdown(
    agg: dict[str, Any],
    title: str = "COCO Ground-Truth Comparator Audit",
    *,
    grounding_mode: str = "",
) -> str:
    """Render a clean side-by-side Pass-1 Qwen vs Pass-2 Lucia v1.2 Markdown table."""
    p1 = agg.get("pass1_qwen") or {}
    p2 = agg.get("pass2_lucia") or {}

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "n/a"
        return f"{100.0 * float(v):.2f}%" if pct else f"{float(v):.3f}"

    lines = [
        f"# {title}",
        "",
        f"- **Images audited**: `{agg.get('n', 0):,}`",
    ]
    if grounding_mode:
        lines.append(f"- **Writer grounding mode**: {grounding_mode}")
    lines += [
        "",
        "## HARD Ground-Truth Metrics (Anchored to COCO-2017 GT + Depth/Normals/Keypoints)",
        "",
        "| Metric | Pass 1 (Plain Qwen3.5-9B) | Pass 2 (Lucia 9B v1.2) |",
        "|---|---:|---:|",
    ]
    hard_rows = [
        ("COCO Object Recall", "coco_object_recall", True),
        ("COCO Object Precision", "coco_object_precision", True),
        ("COCO Object F1", "coco_object_f1", True),
        ("COCO Hallucination Rate (lower is better)", "coco_hallucination_rate", True),
        ("Exact Person Count Accuracy", "person_count_exact", True),
        ("Exact Object Count Accuracy", "count_exact_accuracy", True),
        ("2D Spatial Placement/Relation Agreement", "spatial_2d_agreement", True),
        ("3D Depth Order Agreement", "depth_3d_agreement", True),
        ("Primary Subject Fixation Match", "primary_subject_matched", True),
        ("Object-Subject Association Recall", "assoc_recall", True),
        ("Keypoint Pose Agreement", "pose_agreement", True),
        ("Human Caption Recall (said)", "human_caption_said", True),
        ("Human Caption Precision (backed)", "human_caption_backed", True),
        ("Human Caption F1", "human_caption_f1", True),
    ]
    for label, key, pct in hard_rows:
        lines.append(f"| {label} | {_fmt((p1.get('hard') or {}).get(key), pct)} | {_fmt((p2.get('hard') or {}).get(key), pct)} |")

    lines += [
        "",
        "## PROXY / Richness Metrics (Explicitly Separated from HARD GT)",
        "",
        "| Metric | Pass 1 (Plain Qwen3.5-9B) | Pass 2 (Lucia 9B v1.2) |",
        "|---|---:|---:|",
    ]
    proxy_rows = [
        ("Colors per Full Output", "color_count_all", False),
        ("Colors in `caption:` Line", "color_count_caption", False),
        ("Colors in `prompt:` Line", "color_count_prompt", False),
        ("Color Retention vs Pass 1 (All)", "color_retention_vs_pass1", True),
        ("Color Retention vs Pass 1 (`prompt:`)", "prompt_color_retention_vs_pass1", True),
        ("Lighting / Material Descriptors", "lighting_material_count", False),
        ("T2I Vocab Clean (`prompt:`)", "t2i_vocab_clean", True),
    ]
    for label, key, pct in proxy_rows:
        lines.append(f"| {label} | {_fmt((p1.get('proxy') or {}).get(key), pct)} | {_fmt((p2.get('proxy') or {}).get(key), pct)} |")

    s2 = p2.get("structural") or {}
    lines += [
        "",
        "## STRUCTURAL Invariants (Pass 2 Lucia 9B v1.2)",
        "",
        f"- **Schema valid (`full_ok` & accepted)**: `{_fmt(s2.get('schema_ok'), True)}`",
        f"- **Has `prompt:` line**: `{_fmt(s2.get('has_prompt'), True)}` | **Has `tags:`**: `{_fmt(s2.get('has_tags'), True)}`",
        f"- **Deep rows with accepted `critique:`**: `{s2.get('deep_rows_with_critique', 0):,} / {s2.get('deep_rows_expected', 0):,}` (`{_fmt(s2.get('deep_critique_rate'), True)}`)",
        f"- **Mean words per Pass-2 output**: `{_fmt(s2.get('word_count'), False)}` | **Zero task remarks**: `{_fmt(s2.get('zero_remarks'), True)}`",
    ]
    if agg.get("top_hallucinated_coco_classes"):
        top_h = ", ".join(f"{k} ({v})" for k, v in agg["top_hallucinated_coco_classes"][:10])
        lines.append(f"- **Top hallucinated COCO classes**: {top_h}")
    if agg.get("top_missed_coco_classes"):
        top_m = ", ".join(f"{k} ({v})" for k, v in agg["top_missed_coco_classes"][:10])
        lines.append(f"- **Top missed COCO classes**: {top_m}")
    lines.append("")
    return "\n".join(lines)
