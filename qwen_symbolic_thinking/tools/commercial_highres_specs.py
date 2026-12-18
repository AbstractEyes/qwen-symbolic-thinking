"""Shared deterministic contract for Commercial-Clean / Apache-2.0 High-Res + 3D-Edit datasets (`commercial_highres_v1`).

Single source of truth imported by BOTH:
  1. Colab Dual-Pass Lucia 9B v1.2 extractor (`commercial_highres_dual_extract.py`)
  2. RunPod CPU-pod volume packer (`gemini-mind/tools/runpod_pack_commercial_highres_v1.py`)

Guarantees 100% identical upstream shard picks, resolution/scale/safety filters, pixel-aligned
edit diff geometry, and `sample_id` / `pair_id` keys so Colab captions in
`AbstractPhil/qwen-thinking-images` join 1-to-1 onto packed Parquet shards on RunPod Global
Volume `thick_yellow_salamander`.

Strict License Policy (Commercial-Clean Only):
  - ONLY `apache_2_0`, `mit`, `cc0_cdla`, and `cc_by` datasets are permitted.
  - ZERO non-commercial (`CC-BY-NC`, `Qwen Research`, `FFHQ`, `SA-1B`, `LSDIR`, `COCO-NC`,
    `Pexels`, `ArchDaily`, `Mega-Liminal`) sources may ever enter this registry.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import zipfile
from typing import Any, Iterator, Optional, Sequence

import numpy as np
from PIL import Image

from ..extract import MAX_SIDE, bounded
from .multi_domain_dual_extract import (
    _truncate_clean,
    assign_deterministic_split,
    text_safety_reason,
)

# Strictly commercial-clean license tiers (hard-enforced by split builder & unit tests)
COMMERCIAL_CLEAN_TIERS: frozenset[str] = frozenset({"apache_2_0", "mit", "cc0_cdla", "cc_by"})

DEFAULT_CHV1_OUT_PREFIX = "extractions/commercial_highres_v1"
DEFAULT_CHV1_SPLIT_FOLDER = "rows/commercial_highres_v1"

# Upstream Hugging Face repositories (all verified live, ungated, commercial-clean)
COMMONCATALOG_REPO = "common-canvas/commoncatalog-cc-by"
OPENIMAGES_BBOX_REPO = "vikhyatk/openimages-bbox"
ABO_REPO = "huggingface/amazon-berkeley-objects"
PD12M_REPO = "Spawning/pd12m-full"
FASHIONPEDIA_REPO = "detection-datasets/fashionpedia"
FLICKR2K_REPO = "yangtao9009/Flickr2K"
NHR_EDIT_P1_REPO = "iitolstykh/NHR-Edit"
NHR_EDIT_P2_REPO = "iitolstykh/NHR-Edit-part2"
OMNIEDIT_REPO = "TIGER-Lab/OmniEdit-Filtered-1.2M"
APPLY_TEXTURE_REPO = "tarn59/apply_texture_qwen_image_edit_2509_dataset"
QWEN_DEEPFASHION_REPO = "AbstractPhil/qwen-deepfashion-fused"
QWEN_SYNTH_CHARS_REPO = "AbstractPhil/qwen-synth-characters-fused"
SDXL_QWEN_PHASE0_REPO = "AbstractPhil/sdxl-qwen-phase0"

SUPPORTED_CHV1_DATASETS: tuple[str, ...] = (
    "commoncatalog_sq",
    "commoncatalog_ar",
    "openimages_bbox",
    "abo_objects",
    "pd12m_highres",
    "pd12m_modern_w2",
    "fashionpedia_highres",
    "flickr2k_apache",
    "nhr_edit",
    "nhr_edit_w2",
    "omniedit_3d",
    "omniedit_w2",
    "omniedit_humans_w3",
    "qwen_deepfashion_fused",
    "qwen_synth_characters_fused",
    "sdxl_qwen_phase0",
    "apply_texture_qwen",
)

EDIT_PAIR_DATASETS: frozenset[str] = frozenset({
    "nhr_edit",
    "nhr_edit_w2",
    "omniedit_3d",
    "omniedit_w2",
    "omniedit_humans_w3",
    "apply_texture_qwen",
})

# Official 46 clothed apparel/accessory categories of detection-datasets/fashionpedia (CC BY 4.0)
FASHIONPEDIA_CATEGORIES: tuple[str, ...] = (
    "shirt, blouse",
    "top, t-shirt, sweatshirt",
    "sweater",
    "cardigan",
    "jacket",
    "vest",
    "pants",
    "shorts",
    "skirt",
    "coat",
    "dress",
    "jumpsuit",
    "cape",
    "glasses",
    "hat",
    "headband, head covering, hair accessory",
    "tie",
    "glove",
    "watch",
    "belt",
    "leg warmer",
    "tights, stockings",
    "sock",
    "shoe",
    "bag, wallet",
    "scarf",
    "umbrella",
    "hood",
    "collar",
    "lapel",
    "epaulette",
    "sleeve",
    "pocket",
    "neckline",
    "buckle",
    "zipper",
    "applique",
    "bead",
    "bow",
    "flower",
    "fringe",
    "ribbon",
    "rivet",
    "ruffle",
    "sequin",
    "tassel",
)

# OpenImages object labels rejected under Age-23+ / SFW policy
OPENIMAGES_BLOCKED_LABELS: frozenset[str] = frozenset({
    "boy",
    "girl",
    "infant",
    "baby",
    "toddler",
    "child",
    "swimwear",
    "brassiere",
    "lingerie",
    "underpants",
    "bikini",
    "miniskirt",
})

# OmniEdit 3D/mask-structural tasks (deliberately excludes painterly `style` transfers)
OMNIEDIT_3D_TASKS: frozenset[str] = frozenset({
    "addition",
    "removal",
    "swap",
    "attribute_modification",
    "env",
})

NONCOMMERCIAL_LIC_RE = re.compile(r"\b(nc|non[- ]?commercial|nd|no[- ]?deriv)\b", re.I)

# Exact verified deterministic shard picks (shared 1-to-1 by Colab & RunPod CPU packer)
PINNED_SHARDS: dict[str, tuple[str, ...]] = {
    "commoncatalog_sq": (
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part-00000-tid-6217004709699050820-27b7ba6e-e051-4949-a7d0-9573b234b3fd-52879-1-c000.parquet",
        "1/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part-00000-tid-3857855507321798535-575a8ac0-06f3-4419-ae6e-f7d5902b6443-93812-1-c000.parquet",
        "2/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part-00000-tid-4199678399723535428-578083d7-786e-4dd3-9205-306cdc637676-139727-1-c000.parquet",
        "3/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part-00000-tid-6980182878685363529-295490ab-134b-4657-ac06-fd8b8dd0650e-196478-1-c000.parquet",
        "3/least_dim_range=1024-2048/aspect_ratio_bucket=1-1/part-00001-tid-6980182878685363529-295490ab-134b-4657-ac06-fd8b8dd0650e-196479-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=1-1/part-00000-tid-8165740215232355866-97b3c06b-98f3-4ca4-b825-129af22f1d5a-67798-1-c000.parquet",
        "1/least_dim_range=2048-4096/aspect_ratio_bucket=1-1/part-00000-tid-3385208992255468243-60bb4926-ec73-4314-b6d3-cf5e1f8c46c0-105667-1-c000.parquet",
        "1/least_dim_range=2048-4096/aspect_ratio_bucket=1-1/part-00001-tid-3385208992255468243-60bb4926-ec73-4314-b6d3-cf5e1f8c46c0-105668-1-c000.parquet",
        "2/least_dim_range=2048-4096/aspect_ratio_bucket=1-1/part-00000-tid-2961930655878278774-c2d8a3e5-7422-4eeb-96d7-d8d5101de1ac-149285-1-c000.parquet",
        "2/least_dim_range=2048-4096/aspect_ratio_bucket=1-1/part-00001-tid-2961930655878278774-c2d8a3e5-7422-4eeb-96d7-d8d5101de1ac-149286-1-c000.parquet",
    ),
    "commoncatalog_ar": (
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=9-7/part-00000-tid-5141368735902203671-3d3f664a-a6ac-4fd5-99b8-0d0e13c6d9b4-67411-1-c000.parquet",
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=7-9/part-00000-tid-2070738967973441369-6678f4da-f038-4914-a268-a7f6090896ad-66796-1-c000.parquet",
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=13-19/part-00000-tid-4744704833575580603-ef566dad-25f0-4e7a-9415-752a32ab73df-57220-1-c000.parquet",
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=19-13/part-00000-tid-6635371541606778831-bc109d9c-faec-4fed-a5ca-81fcf4f08ec3-64025-1-c000.parquet",
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=13-18/part-00000-tid-6788610333251177415-200b26fd-7ec7-4ac9-857a-cdfc7823dce5-56235-1-c000.parquet",
        "0/least_dim_range=1024-2048/aspect_ratio_bucket=18-13/part-00000-tid-3372035232061077044-279950ff-40cf-495a-8ed2-1804e46f7455-63062-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=9-7/part-00000-tid-7987574045620905504-5c7871e1-a978-442d-a6c6-b0ea0b794152-74350-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=7-9/part-00000-tid-4733273814552424037-f90b2839-ed54-46a9-b0dc-0824302a4157-73927-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=13-19/part-00000-tid-4874455839739901370-f837cd26-dbb9-47a3-8bac-88c283bb67d7-69867-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=19-13/part-00000-tid-753673787427298539-4a281aed-35bf-4582-a885-a9daeeb1ef2e-72409-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=13-18/part-00000-tid-1244577582152672769-a893fb2b-a04a-4bae-9e1f-0ea2abea3f4b-68746-1-c000.parquet",
        "0/least_dim_range=2048-4096/aspect_ratio_bucket=18-13/part-00000-tid-5633958528057179522-ed8e4069-1f4b-423d-8c94-d41e7476b945-71986-1-c000.parquet",
    ),
    "openimages_bbox_val": tuple(f"data/validation-{i:05d}-of-00024.parquet" for i in range(4)),
    "openimages_bbox_train": tuple(f"data/train-{i:05d}-of-01103.parquet" for i in range(40)),
    "abo_objects": tuple(f"images_original/train-{i:05d}.parquet" for i in range(28)),
    "pd12m_highres": ("00155.tar", "00156.tar", "00157.tar", "00158.tar"),
    # Wave-2 Pure Apache/MIT/CC0 Base: 24 untouched PD12M shards filtered for modern full-color photography
    "pd12m_modern_w2": tuple(f"{i:05d}.tar" for i in range(159, 183)),
    "fashionpedia_highres": (
        "data/train-00000-of-00007-fe108070118553c3.parquet",
        "data/train-00001-of-00007-f41a5a9c38c9005b.parquet",
        "data/train-00002-of-00007-40bc8456894bcbcd.parquet",
        "data/train-00003-of-00007-9a99ff8dc572e02c.parquet",
        "data/train-00004-of-00007-f4e6f12cd2cedfea.parquet",
        "data/train-00005-of-00007-41d8dfe1edb6591e.parquet",
        "data/train-00006-of-00007-f41b0f2f4bbefac9.parquet",
        "data/val-00000-of-00001-0b29e85429788213.parquet",
    ),
    "flickr2k_apache": ("Flickr2K.zip",),
    # Tuple entries for NHR-Edit are `(repo_id, shard_path, part_tag)`
    "nhr_edit": (
        f"{NHR_EDIT_P2_REPO}::data-00036-of-00037.parquet::p2s36",
        f"{NHR_EDIT_P1_REPO}::data-00000-of-00036.parquet::p1s00",
        f"{NHR_EDIT_P2_REPO}::data-00000-of-00037.parquet::p2s00",
    ),
    # Wave-2 Pure Apache-2.0 NHR-Edit expansion: 6 disjoint shards (12k pairs = 24k imgs)
    "nhr_edit_w2": (
        f"{NHR_EDIT_P1_REPO}::data-00001-of-00036.parquet::p1s01",
        f"{NHR_EDIT_P2_REPO}::data-00001-of-00037.parquet::p2s01",
        f"{NHR_EDIT_P1_REPO}::data-00002-of-00036.parquet::p1s02",
        f"{NHR_EDIT_P2_REPO}::data-00002-of-00037.parquet::p2s02",
        f"{NHR_EDIT_P1_REPO}::data-00003-of-00036.parquet::p1s03",
        f"{NHR_EDIT_P2_REPO}::data-00003-of-00037.parquet::p2s03",
    ),
    # Task-balanced across all 5 structural 3D edit tasks + official dev holdout
    "omniedit_3d": (
        "data/dev-00000-of-00001.parquet",
        "data/train-00000-of-00571.parquet",  # addition
        "data/train-00001-of-00571.parquet",  # addition
        "data/train-00142-of-00571.parquet",  # removal
        "data/train-00143-of-00571.parquet",  # removal
        "data/train-00213-of-00571.parquet",  # swap
        "data/train-00214-of-00571.parquet",  # swap
        "data/train-00427-of-00571.parquet",  # attribute_modification
        "data/train-00428-of-00571.parquet",  # attribute_modification
        "data/train-00498-of-00571.parquet",  # env
        "data/train-00499-of-00571.parquet",  # env
    ),
    # Wave-2 MIT OmniEdit expansion: 10 disjoint shards balanced 2-per-task across all 5 structural 3D tasks
    "omniedit_w2": (
        "data/train-00002-of-00571.parquet",  # addition
        "data/train-00003-of-00571.parquet",  # addition
        "data/train-00144-of-00571.parquet",  # removal
        "data/train-00145-of-00571.parquet",  # removal
        "data/train-00215-of-00571.parquet",  # swap
        "data/train-00216-of-00571.parquet",  # swap
        "data/train-00429-of-00571.parquet",  # attribute_modification
        "data/train-00430-of-00571.parquet",  # attribute_modification
        "data/train-00500-of-00571.parquet",  # env
        "data/train-00501-of-00571.parquet",  # env
    ),
    # Wave-3 MIT OmniEdit Human Anatomy Focus: 20 disjoint shards (4 per task across all 5 tasks;
    # filtered strictly on edited_prompt_list for real adult human portraits, hands, poses & clothing!)
    "omniedit_humans_w3": (
        "data/train-00004-of-00571.parquet",  # addition
        "data/train-00005-of-00571.parquet",  # addition
        "data/train-00006-of-00571.parquet",  # addition
        "data/train-00007-of-00571.parquet",  # addition
        "data/train-00146-of-00571.parquet",  # removal
        "data/train-00147-of-00571.parquet",  # removal
        "data/train-00148-of-00571.parquet",  # removal
        "data/train-00149-of-00571.parquet",  # removal
        "data/train-00217-of-00571.parquet",  # swap
        "data/train-00218-of-00571.parquet",  # swap
        "data/train-00219-of-00571.parquet",  # swap
        "data/train-00220-of-00571.parquet",  # swap
        "data/train-00431-of-00571.parquet",  # attribute_modification
        "data/train-00432-of-00571.parquet",  # attribute_modification
        "data/train-00433-of-00571.parquet",  # attribute_modification
        "data/train-00434-of-00571.parquet",  # attribute_modification
        "data/train-00502-of-00571.parquet",  # env
        "data/train-00503-of-00571.parquet",  # env
        "data/train-00504-of-00571.parquet",  # env
        "data/train-00505-of-00571.parquet",  # env
    ),
    # Wave-3B Pure Apache-2.0 AbstractPhil/qwen-deepfashion-fused: 80 interleaved strided shards (~20k full-body adults)
    "qwen_deepfashion_fused": (
        "data/shard_r0_00000.part00.parquet", "data/shard_r1_00000.part00.parquet",
        "data/shard_r0_00005.part00.parquet", "data/shard_r1_00005.part00.parquet",
        "data/shard_r0_00011.part00.parquet", "data/shard_r1_00011.part00.parquet",
        "data/shard_r0_00017.part00.parquet", "data/shard_r1_00017.part00.parquet",
        "data/shard_r0_00023.part00.parquet", "data/shard_r1_00023.part00.parquet",
        "data/shard_r0_00029.part00.parquet", "data/shard_r1_00029.part00.parquet",
        "data/shard_r0_00035.part00.parquet", "data/shard_r1_00034.part00.parquet",
        "data/shard_r0_00041.part00.parquet", "data/shard_r1_00040.part00.parquet",
        "data/shard_r0_00046.part00.parquet", "data/shard_r1_00046.part00.parquet",
        "data/shard_r0_00051.part00.parquet", "data/shard_r1_00051.part01.parquet",
        "data/shard_r0_00056.part00.parquet", "data/shard_r1_00057.part00.parquet",
        "data/shard_r0_00062.part00.parquet", "data/shard_r1_00063.part00.parquet",
        "data/shard_r0_00068.part00.parquet", "data/shard_r1_00068.part00.parquet",
        "data/shard_r0_00074.part00.parquet", "data/shard_r1_00074.part00.parquet",
        "data/shard_r0_00080.part00.parquet", "data/shard_r1_00080.part00.parquet",
        "data/shard_r0_00086.part00.parquet", "data/shard_r1_00086.part00.parquet",
        "data/shard_r0_00092.part00.parquet", "data/shard_r1_00092.part00.parquet",
        "data/shard_r0_00097.part00.parquet", "data/shard_r1_00098.part00.parquet",
        "data/shard_r0_00103.part00.parquet", "data/shard_r1_00103.part00.parquet",
        "data/shard_r0_00109.part00.parquet", "data/shard_r1_00109.part00.parquet",
        "data/shard_r0_00115.part00.parquet", "data/shard_r1_00115.part00.parquet",
        "data/shard_r0_00121.part00.parquet", "data/shard_r1_00121.part00.parquet",
        "data/shard_r0_00126.part00.parquet", "data/shard_r1_00127.part00.parquet",
        "data/shard_r0_00132.part00.parquet", "data/shard_r1_00132.part00.parquet",
        "data/shard_r0_00138.part00.parquet", "data/shard_r1_00138.part00.parquet",
        "data/shard_r0_00143.part00.parquet", "data/shard_r1_00144.part00.parquet",
        "data/shard_r0_00149.part00.parquet", "data/shard_r1_00150.part00.parquet",
        "data/shard_r0_00155.part00.parquet", "data/shard_r1_00156.part00.parquet",
        "data/shard_r0_00161.part00.parquet", "data/shard_r1_00162.part00.parquet",
        "data/shard_r0_00167.part00.parquet", "data/shard_r1_00167.part00.parquet",
        "data/shard_r0_00173.part00.parquet", "data/shard_r1_00173.part00.parquet",
        "data/shard_r0_00179.part00.parquet", "data/shard_r1_00179.part00.parquet",
        "data/shard_r0_00185.part00.parquet", "data/shard_r1_00185.part00.parquet",
        "data/shard_r0_00190.part00.parquet", "data/shard_r1_00191.part00.parquet",
        "data/shard_r0_00196.part00.parquet", "data/shard_r1_00197.part00.parquet",
        "data/shard_r0_00202.part00.parquet", "data/shard_r1_00202.part00.parquet",
        "data/shard_r0_00208.part00.parquet", "data/shard_r1_00209.part00.parquet",
        "data/shard_r0_00214.part00.parquet", "data/shard_r1_00215.part00.parquet",
        "data/shard_r0_00220.part00.parquet", "data/shard_r1_00221.part00.parquet",
        "data/shard_r0_00226.part00.parquet", "data/shard_r1_00227.part00.parquet",
    ),
    # Wave-3C Pure Apache-2.0 AbstractPhil/qwen-synth-characters-fused: 80 interleaved strided shards (~12k adult portraits)
    "qwen_synth_characters_fused": (
        "data/shard_r0_00000.part00.parquet", "data/shard_r1_00000.part00.parquet",
        "data/shard_r0_00001.part01.parquet", "data/shard_r1_00001.part01.parquet",
        "data/shard_r0_00003.part00.parquet", "data/shard_r1_00003.part01.parquet",
        "data/shard_r0_00005.part00.parquet", "data/shard_r1_00005.part01.parquet",
        "data/shard_r0_00007.part00.parquet", "data/shard_r1_00007.part00.parquet",
        "data/shard_r0_00009.part00.parquet", "data/shard_r1_00010.part00.parquet",
        "data/shard_r0_00011.part00.parquet", "data/shard_r1_00011.part01.parquet",
        "data/shard_r0_00012.part01.parquet", "data/shard_r1_00013.part00.parquet",
        "data/shard_r0_00014.part01.parquet", "data/shard_r1_00015.part00.parquet",
        "data/shard_r0_00017.part00.parquet", "data/shard_r1_00017.part00.parquet",
        "data/shard_r0_00018.part01.parquet", "data/shard_r1_00020.part00.parquet",
        "data/shard_r0_00020.part00.parquet", "data/shard_r1_00023.part01.parquet",
        "data/shard_r0_00022.part01.parquet", "data/shard_r1_00025.part00.parquet",
        "data/shard_r0_00024.part00.parquet", "data/shard_r1_00027.part00.parquet",
        "data/shard_r0_00026.part00.parquet", "data/shard_r1_00028.part01.parquet",
        "data/shard_r0_00029.part00.parquet", "data/shard_r1_00030.part00.parquet",
        "data/shard_r0_00031.part00.parquet", "data/shard_r1_00032.part01.parquet",
        "data/shard_r0_00033.part00.parquet", "data/shard_r1_00034.part00.parquet",
        "data/shard_r0_00035.part00.parquet", "data/shard_r1_00035.part01.parquet",
        "data/shard_r0_00037.part00.parquet", "data/shard_r1_00037.part00.parquet",
        "data/shard_r0_00039.part01.parquet", "data/shard_r1_00039.part01.parquet",
        "data/shard_r0_00041.part00.parquet", "data/shard_r1_00041.part00.parquet",
        "data/shard_r0_00043.part01.parquet", "data/shard_r1_00042.part01.parquet",
        "data/shard_r0_00045.part01.parquet", "data/shard_r1_00044.part00.parquet",
        "data/shard_r0_00047.part01.parquet", "data/shard_r1_00045.part01.parquet",
        "data/shard_r0_00049.part00.parquet", "data/shard_r1_00047.part01.parquet",
        "data/shard_r0_00050.part01.parquet", "data/shard_r1_00049.part00.parquet",
        "data/shard_r0_00053.part00.parquet", "data/shard_r1_00051.part00.parquet",
        "data/shard_r0_00055.part00.parquet", "data/shard_r1_00053.part00.parquet",
        "data/shard_r0_00058.part00.parquet", "data/shard_r1_00055.part00.parquet",
        "data/shard_r0_00061.part00.parquet", "data/shard_r1_00058.part00.parquet",
        "data/shard_r0_00063.part01.parquet", "data/shard_r1_00060.part00.parquet",
        "data/shard_r0_00066.part00.parquet", "data/shard_r1_00063.part00.parquet",
        "data/shard_r0_00068.part00.parquet", "data/shard_r1_00067.part00.parquet",
        "data/shard_r0_00071.part00.parquet", "data/shard_r1_00069.part00.parquet",
        "data/shard_r0_00073.part00.parquet", "data/shard_r1_00072.part00.parquet",
        "data/shard_r0_00076.part00.parquet", "data/shard_r1_00075.part00.parquet",
        "data/shard_r0_00078.part00.parquet", "data/shard_r1_00077.part00.parquet",
        "data/shard_r0_00081.part00.parquet", "data/shard_r1_00080.part00.parquet",
        "data/shard_r0_00083.part00.parquet", "data/shard_r1_00083.part00.parquet",
    ),
    # Wave-3D Pure Apache-2.0 AbstractPhil/sdxl-qwen-phase0: 72 evenly-strided shards (~18.7k 1024px rows -> 15k clean)
    "sdxl_qwen_phase0": (
        "data/train-00000-of-00010.parquet", "data/train-00005-of-00010.parquet",
        "data/train-00009-of-00010.parquet", "data/train-shard_0-050e3d21bbaf.parquet",
        "data/train-shard_0-15dbd0eb1899.parquet", "data/train-shard_0-1caadb97add2.parquet",
        "data/train-shard_0-343c3b34d12f.parquet", "data/train-shard_0-3f5f7351cb2f.parquet",
        "data/train-shard_0-4c828e8241d9.parquet", "data/train-shard_0-4ff8f520e012.parquet",
        "data/train-shard_0-5386e259017b.parquet", "data/train-shard_0-5a5c196d55d4.parquet",
        "data/train-shard_0-5f97accfcc0b.parquet", "data/train-shard_0-7186e37411b2.parquet",
        "data/train-shard_0-817c04aa1ded.parquet", "data/train-shard_0-91ee9aa6b116.parquet",
        "data/train-shard_0-975b29478560.parquet", "data/train-shard_0-a3a1dd335182.parquet",
        "data/train-shard_0-b2056f40807d.parquet", "data/train-shard_0-be73b8871681.parquet",
        "data/train-shard_0-c7f293037007.parquet", "data/train-shard_0-cc4fa0d9e0aa.parquet",
        "data/train-shard_0-d2f84c378041.parquet", "data/train-shard_0-de997dc58c84.parquet",
        "data/train-shard_0-eacfba5a7b4c.parquet", "data/train-shard_1-08d43f03149d.parquet",
        "data/train-shard_1-10ce509dd4cd.parquet", "data/train-shard_1-1b8defe3f420.parquet",
        "data/train-shard_1-2898599d3363.parquet", "data/train-shard_1-30efc73104e3.parquet",
        "data/train-shard_1-3835e7fba401.parquet", "data/train-shard_1-40aa06a23304.parquet",
        "data/train-shard_1-4b355d424408.parquet", "data/train-shard_1-522eb23467b4.parquet",
        "data/train-shard_1-58e1004162b8.parquet", "data/train-shard_1-61330bf385ab.parquet",
        "data/train-shard_1-64d8954e7a0a.parquet", "data/train-shard_1-6c1c919c13d8.parquet",
        "data/train-shard_1-7fea0e835d92.parquet", "data/train-shard_1-8d5e67ba6ac4.parquet",
        "data/train-shard_1-9d7e98ea32d7.parquet", "data/train-shard_1-a331d3655943.parquet",
        "data/train-shard_1-b1b65fdd3fbc.parquet", "data/train-shard_1-c6ddc12aa6a7.parquet",
        "data/train-shard_1-d08d661102a1.parquet", "data/train-shard_1-e8d799f5fbe0.parquet",
        "data/train-shard_1-f273633b758a.parquet", "data/train-shard_1-fb843b97f727.parquet",
        "data/train-shard_2-0e979a7a3a68.parquet", "data/train-shard_2-17ed33906491.parquet",
        "data/train-shard_2-26dccab6f42e.parquet", "data/train-shard_2-2ccdb4f2034e.parquet",
        "data/train-shard_2-31bd5ecc6f3d.parquet", "data/train-shard_2-40a9531c969f.parquet",
        "data/train-shard_2-4ae1dcf19f9b.parquet", "data/train-shard_2-565d06b65195.parquet",
        "data/train-shard_2-64b9ccebdf9d.parquet", "data/train-shard_2-6f85e9a3dee8.parquet",
        "data/train-shard_2-79c9a554d2d4.parquet", "data/train-shard_2-822469bcf06c.parquet",
        "data/train-shard_2-865bb38aa8f8.parquet", "data/train-shard_2-9494ec4e5992.parquet",
        "data/train-shard_2-a79be641d814.parquet", "data/train-shard_2-b152769d6aa3.parquet",
        "data/train-shard_2-c4e23d0ef723.parquet", "data/train-shard_2-cd624ca108b7.parquet",
        "data/train-shard_2-d95ac6331688.parquet", "data/train-shard_2-df5f9968b672.parquet",
        "data/train-shard_2-e4dc66defa3f.parquet", "data/train-shard_2-e9a8218bad0f.parquet",
        "data/train-shard_2-f5f673b08412.parquet", "data/train-shard_2-fb67b7b86bca.parquet",
    ),
}

# Strict prompt-only human anatomy subject matcher (never matches pq_reasoning boilerplate!)
OMNIEDIT_HUMAN_ANATOMY_RE = re.compile(
    r"\b(woman|women|man|men|person|people|lady|gentleman|guy|couple|bride|groom|"
    r"chef|baker|doctor|nurse|teacher|worker|athlete|player|runner|dancer|singer|musician|"
    r"actor|actress|model|soldier|pilot|rider|hiker|cyclist|skater|surfer|portrait|"
    r"face|facial|smile|smiling|frown|expression|eyebrows?|eyelashes|lips|lipstick|mustache|beard|"
    r"hair|hairstyle|haircut|bangs|ponytail|braids|hands?|fingers?|arms?|shoulders?|torso|waist|legs?|"
    r"t-shirt|shirt|blouse|sweater|hoodie|jacket|coat|blazer|suit|dress|skirt|jeans|trousers|apron)\b",
    re.I,
)
OMNIEDIT_NONPHOTO_HUMAN_BLOCK_RE = re.compile(
    r"\b(anime|cartoon|comic|manga|illustration|painting|drawing|3d render|cgi|"
    r"statue|figurine|mannequin|doll|robot|skeleton|zombie|monster|alien|superhero|elf|orc)\b",
    re.I,
)


def passes_omniedit_human_anatomy_gate(instr: str) -> bool:
    """Return True if an OmniEdit instruction explicitly targets real adult human anatomy/portraits/apparel."""
    txt = str(instr or "").strip()
    if not txt:
        return False
    if text_safety_reason(txt) is not None:
        return False
    if OMNIEDIT_NONPHOTO_HUMAN_BLOCK_RE.search(txt) is not None:
        return False
    return OMNIEDIT_HUMAN_ANATOMY_RE.search(txt) is not None

CHV1_DATASET_SPECS: dict[str, dict[str, Any]] = {
    "commoncatalog_sq": {
        "repo": COMMONCATALOG_REPO,
        "source": "commoncatalog_sq",
        "group": "photo_square",
        "license": "CC BY 4.0 (CommonCatalog CC-BY native >=1024px 1:1 square)",
        "license_tier": "cc_by",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 1024,
        "max_aspect": 1.35,
        "wave1_quota": 12000,
        "is_edit_pair": False,
    },
    "commoncatalog_ar": {
        "repo": COMMONCATALOG_REPO,
        "source": "commoncatalog_ar",
        "group": "photo",
        "license": "CC BY 4.0 (CommonCatalog CC-BY native >=1024px multi-aspect)",
        "license_tier": "cc_by",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 1024,
        "max_aspect": 2.2,
        "wave1_quota": 18000,
        "is_edit_pair": False,
    },
    "openimages_bbox": {
        "repo": OPENIMAGES_BBOX_REPO,
        "source": "openimages_bbox",
        "group": "multi_object",
        "license": "CC BY 2.0 images / CC BY 4.0 annotations (OpenImages V7 601-class GT boxes)",
        "license_tier": "cc_by",
        "use_helper_caption": False,
        "val_fraction": None,  # uses official validation shards for val
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 25000,
        "is_edit_pair": False,
    },
    "abo_objects": {
        "repo": ABO_REPO,
        "source": "abo_objects",
        "group": "object_studio",
        "license": "CC BY 4.0 (Amazon Berkeley Objects studio high-res photography)",
        "license_tier": "cc_by",
        "use_helper_caption": False,
        "val_fraction": 0.05,
        "min_short_edge": 1000,
        "max_aspect": 2.0,
        "wave1_quota": 12000,
        "is_edit_pair": False,
    },
    "pd12m_highres": {
        "repo": PD12M_REPO,
        "source": "pd12m",
        "group": "photo_pd",
        "license": "CDLA-Permissive-2.0 / CC0 Public Domain (Spawning PD12M >=1024px)",
        "license_tier": "cc0_cdla",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 1024,
        "max_aspect": 2.2,
        "wave1_quota": 12000,
        "is_edit_pair": False,
    },
    "pd12m_modern_w2": {
        "repo": PD12M_REPO,
        "source": "pd12m_modern",
        "group": "photo_pd_modern",
        "license": "CDLA-Permissive-2.0 / CC0 Public Domain (Spawning PD12M >=1024px modern full-color filtered)",
        "license_tier": "cc0_cdla",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 1024,
        "max_aspect": 2.2,
        "wave1_quota": 22000,
        "is_edit_pair": False,
    },
    "fashionpedia_highres": {
        "repo": FASHIONPEDIA_REPO,
        "source": "fashionpedia",
        "group": "fashion_masked",
        "license": "CC BY 4.0 (Fashionpedia clothed apparel + 46-class GT bboxes, Age-23+ & SFW gated)",
        "license_tier": "cc_by",
        "use_helper_caption": False,
        "val_fraction": None,  # uses official val shard for val
        "min_short_edge": 640,
        "min_long_edge": 960,
        "max_aspect": 2.2,
        "wave1_quota": 8000,
        "is_edit_pair": False,
    },
    "flickr2k_apache": {
        "repo": FLICKR2K_REPO,
        "source": "flickr2k",
        "group": "texture_2k",
        "license": "Apache-2.0 (Flickr2K lossless 2K photography)",
        "license_tier": "apache_2_0",
        "use_helper_caption": False,
        "val_fraction": 0.05,
        "min_short_edge": 1024,
        "max_aspect": 2.3,
        "wave1_quota": 2650,
        "is_edit_pair": False,
    },
    "nhr_edit": {
        "repo": NHR_EDIT_P1_REPO,
        "source": "nhr_edit",
        "group": "edit_3d",
        "license": "Apache-2.0 (NoHumanRequired NHR-Edit native high-res edit pairs)",
        "license_tier": "apache_2_0",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 6000,  # pairs (= 12,000 linked src/dst rows)
        "is_edit_pair": True,
    },
    "nhr_edit_w2": {
        "repo": NHR_EDIT_P1_REPO,
        "source": "nhr_edit",
        "group": "edit_3d",
        "license": "Apache-2.0 (NoHumanRequired NHR-Edit Wave-2 disjoint high-res edit pairs)",
        "license_tier": "apache_2_0",
        "use_helper_caption": True,
        "val_fraction": 0.05,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 12000,  # pairs (= 24,000 linked src/dst rows)
        "is_edit_pair": True,
    },
    "omniedit_3d": {
        "repo": OMNIEDIT_REPO,
        "source": "omniedit_3d",
        "group": "edit_3d",
        "license": "MIT (TIGER-Lab OmniEdit-Filtered-1.2M structural 3D edit pairs, o_score>=8)",
        "license_tier": "mit",
        "use_helper_caption": False,
        "val_fraction": 0.04,  # plus official dev shard -> val
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 6000,  # pairs (= 12,000 linked src/dst rows)
        "is_edit_pair": True,
    },
    "omniedit_w2": {
        "repo": OMNIEDIT_REPO,
        "source": "omniedit_3d",
        "group": "edit_3d",
        "license": "MIT (TIGER-Lab OmniEdit-Filtered-1.2M Wave-2 disjoint 5-task 3D edit pairs, o_score>=8)",
        "license_tier": "mit",
        "use_helper_caption": False,
        "val_fraction": 0.05,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 6000,  # pairs (= 12,000 linked src/dst rows)
        "is_edit_pair": True,
    },
    "omniedit_humans_w3": {
        "repo": OMNIEDIT_REPO,
        "source": "omniedit_humans",
        "group": "human_anatomy_3d",
        "license": "MIT (TIGER-Lab OmniEdit-Filtered-1.2M Wave-3 adult human anatomy & portrait pairs, o>=8.5, pq>=9)",
        "license_tier": "mit",
        "use_helper_caption": False,
        "val_fraction": 0.05,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 10000,  # pairs (= 20,000 linked real-photo human-anatomy src/dst rows)
        "is_edit_pair": True,
    },
    "qwen_deepfashion_fused": {
        "repo": QWEN_DEEPFASHION_REPO,
        "source": "qwen_deepfashion_fused",
        "group": "human_fullbody_apache",
        "license": "Apache-2.0 (AbstractPhil/qwen-deepfashion-fused age-audited full-body adult fashion + Qwen3.5-4B/AnimeTIMM)",
        "license_tier": "apache_2_0",
        "use_helper_caption": False,  # feeds prebuilt Qwen3.5-4B + AnimeTIMM straight into Pass-2 visual_notes!
        "val_fraction": 0.04,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 20000,
        "is_edit_pair": False,
    },
    "qwen_synth_characters_fused": {
        "repo": QWEN_SYNTH_CHARS_REPO,
        "source": "qwen_synth_characters_fused",
        "group": "human_portrait_apache",
        "license": "Apache-2.0 (AbstractPhil/qwen-synth-characters-fused age-audited adult portraits + Qwen3.5-4B/AnimeTIMM)",
        "license_tier": "apache_2_0",
        "use_helper_caption": False,  # feeds prebuilt Qwen3.5-4B + AnimeTIMM straight into Pass-2 visual_notes!
        "val_fraction": 0.04,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 12000,
        "is_edit_pair": False,
    },
    "sdxl_qwen_phase0": {
        "repo": SDXL_QWEN_PHASE0_REPO,
        "source": "sdxl_qwen_phase0",
        "group": "general_1024_apache",
        "license": "Apache-2.0 (AbstractPhil/sdxl-qwen-phase0 native 1024px diverse scenes, Age-23+ & SFW gated)",
        "license_tier": "apache_2_0",
        "use_helper_caption": False,  # Pass-1 inspects pure 1024px pixels directly
        "val_fraction": 0.04,
        "min_short_edge": 768,
        "max_aspect": 2.2,
        "wave1_quota": 15000,
        "is_edit_pair": False,
    },
    "apply_texture_qwen": {
        "repo": APPLY_TEXTURE_REPO,
        "source": "apply_texture_qwen",
        "group": "edit_texture_3d",
        "license": "Apache-2.0 (Qwen-Image-Edit-2509 1080p geometry-locked texture transfer triplets)",
        "license_tier": "apache_2_0",
        "use_helper_caption": True,
        "val_fraction": 0.08,
        "min_short_edge": 1024,
        "max_aspect": 2.2,
        "wave1_quota": 385,  # pairs (= 770 linked src/dst rows)
        "is_edit_pair": True,
    },
}

assert all(v["license_tier"] in COMMERCIAL_CLEAN_TIERS for v in CHV1_DATASET_SPECS.values())

# Anti-vintage / archival-artifact filters for `pd12m_modern_w2` (keeps modern full-color Wikimedia/iNaturalist photos)
PD12M_VINTAGE_CAPTION_RE = re.compile(
    r"\b("
    r"black and white|black-and-white|grayscale|greyscale|monochrome|sepia|"
    r"daguerreotype|ambrotype|tintype|old photo|vintage photo|archival|historical photo|"
    r"silver coin|gold coin|bronze coin|copper coin|coin|medal|medallion|token|banknote|"
    r"postage stamp|stamp|postcard|herbarium|specimen|barcode|catalog|plate no|"
    r"framed in a photo frame|picture frame|photo frame|oil on canvas|oil painting|watercolor|"
    r"etching|engraving|woodcut|lithograph|manuscript|parchment|calligraphy|inscription|"
    r"diagram|schematic|chart|map of|18th century|19th century|1[5678]\d\d|19[0-4]\d"
    r")\b",
    re.I,
)
PD12M_MUSEUM_SOURCE_RE = re.compile(
    r"(museum|heritage|library|archive|fotothek|entomology|rijksmuseum|smithsonian|gallery)",
    re.I,
)


def passes_pd12m_modern_color_gate(
    im: Image.Image,
    caption: str = "",
    meta: Optional[dict[str, Any]] = None,
) -> bool:
    """Reject B&W/sepia archival scans, coins, museum specimen cards, and framed paintings from PD12M."""
    if caption and PD12M_VINTAGE_CAPTION_RE.search(caption):
        return False
    if isinstance(meta, dict):
        src = str(meta.get("source") or "")
        if src and PD12M_MUSEUM_SOURCE_RE.search(src):
            return False
        title = str(meta.get("title") or "")
        if title and PD12M_VINTAGE_CAPTION_RE.search(title):
            return False
    arr = np.asarray(im.resize((64, 64), Image.BILINEAR).convert("RGB"), dtype=np.float32)
    cmax = arr.max(axis=2)
    cmin = arr.min(axis=2)
    chroma = cmax - cmin
    # Reject grayscale / monochrome / near-flat scans
    if float(chroma.mean()) < 10.5 or float(np.percentile(chroma, 90)) < 24.0:
        return False
    sat = chroma / np.maximum(cmax, 1.0)
    if float(sat.mean()) < 0.085:
        return False
    # Reject sepia monochrome scans (R consistently > G > B with almost no blue-green or red-green variance)
    rg = arr[:, :, 0] - arr[:, :, 1]
    gb = arr[:, :, 1] - arr[:, :, 2]
    if float((rg >= 0).mean()) > 0.96 and float((gb >= 0).mean()) > 0.96 and float(np.std(rg - gb)) < 8.5:
        return False
    # Reject uniform white-card (coins/specimens) or black-border archival scans across all 4 edges
    border = np.concatenate(
        [arr[:2, :, :].reshape(-1, 3), arr[-2:, :, :].reshape(-1, 3), arr[:, :2, :].reshape(-1, 3), arr[:, -2:, :].reshape(-1, 3)],
        axis=0,
    )
    white_border = float((border > 240.0).all(axis=1).mean())
    black_border = float((border < 15.0).all(axis=1).mean())
    if white_border > 0.82 or black_border > 0.88:
        return False
    return True


# ---------------------------------------------------------------------------
# Filter helpers, license verification, GT box normalization, and edit diff geometry
# ---------------------------------------------------------------------------

def is_commercial_license_name(lic_name: Any) -> bool:
    """Reject any per-row Flickr/upstream license string containing NC or ND clauses."""
    s = str(lic_name or "").strip()
    if not s:
        return True
    return NONCOMMERCIAL_LIC_RE.search(s) is None


def passes_resolution_gate(
    w: int,
    h: int,
    *,
    min_short_edge: int = 768,
    min_long_edge: int = 0,
    max_aspect: float = 2.3,
) -> bool:
    if w <= 0 or h <= 0:
        return False
    short_e, long_e = (w, h) if w <= h else (h, w)
    if short_e < int(min_short_edge):
        return False
    if min_long_edge and long_e < int(min_long_edge):
        return False
    if (long_e / max(short_e, 1)) > float(max_aspect):
        return False
    return True


def normalize_openimages_objects(raw_objs: Any, width: int, height: int) -> tuple[bool, list[dict[str, Any]]]:
    """Screen OpenImages-bbox objects for Age-23+/SFW safety and scale compliance.

    Returns `(safe_ok, kept_scale_compliant_boxes)`. Supports both list-of-dicts and dict-of-lists.
    """
    records: list[dict[str, Any]] = []
    if isinstance(raw_objs, list):
        records = [x for x in raw_objs if isinstance(x, dict)]
    elif isinstance(raw_objs, dict):
        labels = raw_objs.get("label") or []
        n = len(labels)
        for i in range(n):
            records.append({k: (v[i] if isinstance(v, list) and i < len(v) else None) for k, v in raw_objs.items()})
    if not records:
        return True, []

    kept: list[dict[str, Any]] = []
    for rec in records:
        lbl = str(rec.get("label") or "").strip()
        low = lbl.lower()
        if not lbl:
            continue
        if low in OPENIMAGES_BLOCKED_LABELS or text_safety_reason(lbl) is not None:
            return False, []
        if rec.get("is_depiction") is True:
            continue
        try:
            x0 = max(0.0, min(1.0, float(rec["xmin"])))
            y0 = max(0.0, min(1.0, float(rec["ymin"])))
            x1 = max(0.0, min(1.0, float(rec["xmax"])))
            y1 = max(0.0, min(1.0, float(rec["ymax"])))
        except (KeyError, TypeError, ValueError):
            continue
        bw, bh = x1 - x0, y1 - y0
        area_frac = bw * bh
        min_px = min(bw * width, bh * height)
        if bw <= 0.0 or bh <= 0.0 or area_frac < 0.015 or area_frac > 0.85 or min_px < 48.0:
            continue
        kept.append({
            "label": lbl,
            "bbox_xyxy_norm": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
            "area_frac": round(area_frac, 4),
            "is_occluded": bool(rec.get("is_occluded", False)),
            "is_truncated": bool(rec.get("is_truncated", False)),
            "is_group_of": bool(rec.get("is_group_of", False)),
        })
    kept.sort(key=lambda b: b["area_frac"], reverse=True)
    return True, kept[:12]


def normalize_fashionpedia_objects(raw_objs: Any, width: int, height: int) -> list[dict[str, Any]]:
    """Convert Fashionpedia `objects` struct into normalized scale-compliant GT garment boxes."""
    if not isinstance(raw_objs, dict) or width <= 0 or height <= 0:
        return []
    cats = raw_objs.get("category") or []
    bboxes = raw_objs.get("bbox") or []
    kept: list[dict[str, Any]] = []
    for cid, bb in zip(cats, bboxes):
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in bb]
            ci = int(cid)
        except (TypeError, ValueError):
            continue
        # Handle either xyxy or xywh safely (Fashionpedia HF parquet stores xyxy pixel coords)
        if x1 <= x0 or y1 <= y0:
            x1, y1 = x0 + max(x1, 0.0), y0 + max(y1, 0.0)
        nx0 = max(0.0, min(1.0, x0 / width))
        ny0 = max(0.0, min(1.0, y0 / height))
        nx1 = max(0.0, min(1.0, x1 / width))
        ny1 = max(0.0, min(1.0, y1 / height))
        bw, bh = nx1 - nx0, ny1 - ny0
        area_frac = bw * bh
        min_px = min(bw * width, bh * height)
        if area_frac < 0.015 or min_px < 40.0:
            continue
        label = FASHIONPEDIA_CATEGORIES[ci] if 0 <= ci < len(FASHIONPEDIA_CATEGORIES) else f"cat_{ci}"
        kept.append({
            "label": label,
            "category_id": ci,
            "bbox_xyxy_norm": [round(nx0, 4), round(ny0, 4), round(nx1, 4), round(ny1, 4)],
            "area_frac": round(area_frac, 4),
        })
    kept.sort(key=lambda b: b["area_frac"], reverse=True)
    return kept[:12]


def compute_edit_diff_geometry(
    src_im: Image.Image,
    dst_im: Image.Image,
    *,
    depth_src: Optional[np.ndarray] = None,
    depth_dst: Optional[np.ndarray] = None,
    diff_thresh: float = 0.08,
) -> dict[str, Any]:
    """Compute pixel-aligned counterfactual diff-mask & 3D depth-delta stats between source and edited images.

    Directly measures whether an edit pair is localized (`0.015 <= diff_area_frac <= 0.65`) and
    provides normalized edit-region bounding box + background stability + 3D depth delta for
    `CoreImprint3D` / `ZeroBornSceneBlobBridge` / `MaskExperts` supervision.
    """
    # Compare at 256px max side for fast, exact, noise-robust spatial diff estimation
    sw, sh = src_im.size
    dw, dh = dst_im.size
    tw = min(256, min(sw, dw))
    th = max(16, int(round(tw * (sh / max(sw, 1)))))
    if th > 256:
        th = 256
        tw = max(16, int(round(th * (sw / max(sh, 1)))))

    a = np.asarray(src_im.convert("RGB").resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(dst_im.convert("RGB").resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    l1_map = np.abs(a - b).mean(axis=2)  # [th, tw] in [0, 1]
    mask = l1_map > float(diff_thresh)
    area_frac = float(mask.mean())
    mean_l1_all = float(l1_map.mean())
    p95_l1 = float(np.percentile(l1_map, 95))

    if mask.any():
        ys, xs = np.where(mask)
        x0 = float(xs.min()) / tw
        y0 = float(ys.min()) / th
        x1 = float(xs.max() + 1) / tw
        y1 = float(ys.max() + 1) / th
        cx = float(xs.mean()) / tw
        cy = float(ys.mean()) / th
        bbox = [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]
        centroid = [round(cx, 4), round(cy, 4)]
        bg_vals = l1_map[~mask]
        bg_stab = float(bg_vals.mean()) if bg_vals.size > 0 else 0.0
    else:
        bbox = [0.0, 0.0, 0.0, 0.0]
        centroid = [0.5, 0.5]
        bg_stab = mean_l1_all

    # Classify scale regime matching our Scale-Compliant Masking Laws
    if area_frac < 0.015:
        scale_band = "tiny_or_noop"
    elif area_frac < 0.08:
        scale_band = "small"
    elif area_frac < 0.25:
        scale_band = "medium"
    elif area_frac <= 0.65:
        scale_band = "large"
    else:
        scale_band = "global"

    out: dict[str, Any] = {
        "src_size": [int(sw), int(sh)],
        "dst_size": [int(dw), int(dh)],
        "same_size": bool(sw == dw and sh == dh),
        "diff_area_frac": round(area_frac, 4),
        "mean_l1": round(mean_l1_all, 4),
        "p95_l1": round(p95_l1, 4),
        "bg_stability_l1": round(bg_stab, 4),
        "diff_bbox_xyxy_norm": bbox,
        "diff_centroid_xy": centroid,
        "scale_band": scale_band,
        "is_localized_edit": bool(0.015 <= area_frac <= 0.65 and bg_stab < 0.06),
    }

    if depth_src is not None and depth_dst is not None:
        ds = np.asarray(depth_src, dtype=np.float32)
        dd = np.asarray(depth_dst, dtype=np.float32)
        if ds.shape != dd.shape:
            dd_im = Image.fromarray(np.clip(dd * 255.0, 0, 255).astype(np.uint8)).resize(
                (ds.shape[1], ds.shape[0]), Image.BILINEAR
            )
            dd = np.asarray(dd_im, dtype=np.float32) / 255.0
        d_diff = np.abs(ds - dd)
        out["depth_delta_mean"] = round(float(d_diff.mean()), 4)
        out["depth_delta_p95"] = round(float(np.percentile(d_diff, 95)), 4)
        # Depth delta specifically inside the pixel edit mask
        if mask.any():
            m_im = Image.fromarray((mask.astype(np.uint8) * 255)).resize((ds.shape[1], ds.shape[0]), Image.NEAREST)
            m_d = np.asarray(m_im) > 127
            if m_d.any():
                out["depth_delta_in_mask"] = round(float(d_diff[m_d].mean()), 4)
                out["depth_delta_out_mask"] = round(float(d_diff[~m_d].mean()), 4) if (~m_d).any() else 0.0
    return out


def _open_image_bytes(raw: Any) -> Optional[tuple[Image.Image, bytes]]:
    img_bytes = raw.get("bytes") if isinstance(raw, dict) else raw
    if not img_bytes or not isinstance(img_bytes, (bytes, bytearray)):
        return None
    try:
        im = Image.open(io.BytesIO(img_bytes))
        im.load()
        return im.convert("RGB"), bytes(img_bytes)
    except Exception:
        return None


def _sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Offline-testable local shard iterators (shared by Colab extractor & RunPod packer)
# ---------------------------------------------------------------------------

def iter_commoncatalog_parquet(
    remote_path: str,
    local_path: str,
    *,
    dataset: str = "commoncatalog_sq",
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS[dataset]
    skip = resumed_ids or set()
    pf = pq.ParquetFile(local_path)
    want = ("photoid", "width", "height", "licensename", "blip2_caption", "title", "usertags", "description", "status", "sha256", "jpg")
    cols = [c for c in want if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            if "status" in r and r["status"] and str(r["status"]).lower() != "success":
                continue
            if not is_commercial_license_name(r.get("licensename")):
                continue
            pid = str(r.get("photoid") or "").strip()
            if not pid:
                continue
            sid = f"ccby-{pid}"
            if sid in skip:
                continue
            screen_txt = " ".join(str(r.get(k) or "") for k in ("blip2_caption", "title", "usertags", "description"))
            if text_safety_reason(screen_txt) is not None:
                continue
            opened = _open_image_bytes(r.get("jpg"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            im = bounded(im0, max_side) if max_side else im0
            cap = _truncate_clean(str(r.get("blip2_caption") or ""), max_chars=500)
            split = assign_deterministic_split(dataset, pid, float(spec["val_fraction"]))
            item = {
                "sample_id": sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": pid,
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [cap] if cap else [],
                "use_helper_caption": bool(spec["use_helper_caption"] and cap),
                "metadata": {
                    "photoid": pid,
                    "width": w,
                    "height": h,
                    "licensename": str(r.get("licensename") or "CC BY"),
                    "sha256": str(r.get("sha256") or _sha16(raw_b)),
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": COMMONCATALOG_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "jpg",
                },
            }
            yield item, im
        row_off += len(rows)


def iter_openimages_bbox_parquet(
    remote_path: str,
    local_path: str,
    *,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    min_objects: int = 2,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS["openimages_bbox"]
    skip = resumed_ids or set()
    base = os.path.basename(remote_path)
    is_val = base.startswith("validation-")
    split = "val" if is_val else "train"
    up_split = "validation" if is_val else "train"
    m = re.search(r"(\d+)-of-", base)
    shard_num = m.group(1) if m else "00000"

    pf = pq.ParquetFile(local_path)
    cols = [c for c in ("image", "objects") if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            sid = f"oibbox-{up_split[:3]}-{shard_num}-{gi:05d}"
            if sid in skip:
                continue
            opened = _open_image_bytes(r.get("image"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            safe_ok, boxes = normalize_openimages_objects(r.get("objects"), w, h)
            if not safe_ok or len(boxes) < int(min_objects):
                continue
            im = bounded(im0, max_side) if max_side else im0
            uniq_labels = sorted({b["label"] for b in boxes})
            item = {
                "sample_id": sid,
                "dataset": "openimages_bbox",
                "source": spec["source"],
                "source_id": f"{up_split}/{shard_num}/{gi:05d}",
                "split": split,
                "upstream_split": up_split,
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                    "num_gt_boxes": len(boxes),
                    "gt_labels": uniq_labels,
                    "gt_boxes": boxes,
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": OPENIMAGES_BBOX_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "image",
                },
            }
            yield item, im
        row_off += len(rows)


def iter_abo_parquet(
    remote_path: str,
    local_path: str,
    *,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS["abo_objects"]
    skip = resumed_ids or set()
    pf = pq.ParquetFile(local_path)
    cols = [c for c in ("image", "image_id", "height", "width", "path") if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            iid = str(r.get("image_id") or "").strip() or f"{os.path.basename(remote_path)}_{gi}"
            sid = f"abo-{iid}"
            if sid in skip:
                continue
            opened = _open_image_bytes(r.get("image"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            im = bounded(im0, max_side) if max_side else im0
            split = assign_deterministic_split("abo_objects", iid, float(spec["val_fraction"]))
            item = {
                "sample_id": sid,
                "dataset": "abo_objects",
                "source": spec["source"],
                "source_id": iid,
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {
                    "image_id": iid,
                    "path": str(r.get("path") or ""),
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": ABO_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "image",
                },
            }
            yield item, im
        row_off += len(rows)


def iter_pd12m_tar(
    remote_path: str,
    local_path: str,
    *,
    dataset: str = "pd12m_highres",
    modern_color_only: bool = False,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    spec = CHV1_DATASET_SPECS[dataset]
    skip = resumed_ids or set()
    pending_img: dict[str, bytes] = {}
    pending_cap: dict[str, str] = {}
    pending_meta: dict[str, dict[str, Any]] = {}

    def _emit(stem: str) -> Optional[tuple[dict[str, Any], Image.Image]]:
        raw_b = pending_img.pop(stem, None)
        cap = pending_cap.pop(stem, "")
        meta_j = pending_meta.pop(stem, {})
        if not raw_b:
            return None
        sid = f"pd12m-{stem}"
        if sid in skip:
            return None
        cap_clean = _truncate_clean(cap or str(meta_j.get("caption") or ""), max_chars=500)
        if text_safety_reason(cap_clean) is not None:
            return None
        opened = _open_image_bytes(raw_b)
        if opened is None:
            return None
        im0, raw_bytes = opened
        w, h = im0.size
        if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
            return None
        if modern_color_only and not passes_pd12m_modern_color_gate(im0, caption=cap_clean, meta=meta_j):
            return None
        im = bounded(im0, max_side) if max_side else im0
        split = assign_deterministic_split(dataset, stem, float(spec["val_fraction"]))
        item = {
            "sample_id": sid,
            "dataset": dataset,
            "source": spec["source"],
            "source_id": stem,
            "split": split,
            "upstream_split": "train",
            "license": spec["license"],
            "license_tier": spec["license_tier"],
            "group": spec["group"],
            "human_captions": [cap_clean] if cap_clean else [],
            "use_helper_caption": bool(spec["use_helper_caption"] and cap_clean),
            "metadata": {
                "stem": stem,
                "tar_path": remote_path,
                "width": w,
                "height": h,
                "sha256": _sha16(raw_bytes),
                **({"modern_color_gated": True} if modern_color_only else {}),
            },
            "image_spec": {
                "kind": "wds_tar_member",
                "repo": PD12M_REPO,
                "repo_type": "dataset",
                "path": remote_path,
                "member": f"{stem}.jpg",
            },
        }
        return item, im

    with tarfile.open(local_path, mode="r:*") as tf:
        last_stem: Optional[str] = None
        for member in tf:
            if not member.isfile():
                continue
            bn = os.path.basename(member.name)
            stem, ext = os.path.splitext(bn)
            ext_l = ext.lower()
            if last_stem is not None and stem != last_stem and last_stem in pending_img:
                res = _emit(last_stem)
                if res is not None:
                    yield res
            last_stem = stem
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            if ext_l in (".jpg", ".jpeg", ".png", ".webp"):
                pending_img[stem] = data
            elif ext_l == ".txt":
                pending_cap[stem] = data.decode("utf-8", errors="replace").strip()
            elif ext_l == ".json":
                try:
                    pending_meta[stem] = json.loads(data.decode("utf-8", errors="replace"))
                except Exception:
                    pass
        for rem_stem in list(pending_img.keys()):
            res = _emit(rem_stem)
            if res is not None:
                yield res


def iter_fashionpedia_parquet(
    remote_path: str,
    local_path: str,
    *,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    min_objects: int = 2,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS["fashionpedia_highres"]
    skip = resumed_ids or set()
    is_val = os.path.basename(remote_path).startswith("val-")
    split = "val" if is_val else "train"
    pf = pq.ParquetFile(local_path)
    cols = [c for c in ("image_id", "image", "width", "height", "objects") if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            iid = str(r.get("image_id") or f"{gi}")
            sid = f"fashionpedia-{iid}"
            if sid in skip:
                continue
            opened = _open_image_bytes(r.get("image"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(
                w,
                h,
                min_short_edge=spec["min_short_edge"],
                min_long_edge=spec.get("min_long_edge", 0),
                max_aspect=spec["max_aspect"],
            ):
                continue
            boxes = normalize_fashionpedia_objects(r.get("objects"), w, h)
            if len(boxes) < int(min_objects):
                continue
            im = bounded(im0, max_side) if max_side else im0
            item = {
                "sample_id": sid,
                "dataset": "fashionpedia_highres",
                "source": spec["source"],
                "source_id": iid,
                "split": split,
                "upstream_split": "val" if is_val else "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {
                    "image_id": iid,
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                    "num_gt_boxes": len(boxes),
                    "gt_labels": sorted({b["label"] for b in boxes}),
                    "gt_boxes": boxes,
                    "requires_post_caption_safety_gate": True,
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": FASHIONPEDIA_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "image",
                },
            }
            yield item, im
        row_off += len(rows)


def iter_flickr2k_zip(
    remote_path: str,
    local_path: str,
    *,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    spec = CHV1_DATASET_SPECS["flickr2k_apache"]
    skip = resumed_ids or set()
    img_exts = (".png", ".jpg", ".jpeg", ".webp")
    with zipfile.ZipFile(local_path) as zf:
        members = sorted(
            n for n in zf.namelist()
            if n.lower().endswith(img_exts) and not n.startswith("__MACOSX") and not os.path.basename(n).startswith("._")
        )
        for member in members:
            stem = os.path.splitext(os.path.basename(member))[0]
            sid = f"flickr2k-{stem}"
            if sid in skip:
                continue
            opened = _open_image_bytes(zf.read(member))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            im = bounded(im0, max_side) if max_side else im0
            split = assign_deterministic_split("flickr2k_apache", stem, float(spec["val_fraction"]))
            item = {
                "sample_id": sid,
                "dataset": "flickr2k_apache",
                "source": spec["source"],
                "source_id": stem,
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {
                    "member": member,
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                    "requires_post_caption_safety_gate": True,
                },
                "image_spec": {
                    "kind": "zip_member",
                    "repo": FLICKR2K_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "member": member,
                },
            }
            yield item, im


def iter_nhr_edit_parquet(
    repo_id: str,
    remote_path: str,
    part_tag: str,
    local_path: str,
    *,
    dataset: str = "nhr_edit",
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    min_diff_area: float = 0.008,
) -> Iterator[tuple[dict[str, Any], Image.Image, dict[str, Any], Image.Image]]:
    """Stream verified high-res pixel-aligned Apache-2.0 edit pairs `(src_item, src_im, dst_item, dst_im)`."""
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS[dataset]
    skip = resumed_ids or set()
    pf = pq.ParquetFile(local_path)
    want = (
        "sample_id", "source_image", "edited_image", "edit_instruction", "category",
        "kind", "style", "original_prompt", "original_seed", "composite_group_id", "img_width", "img_height",
    )
    cols = [c for c in want if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            raw_sid = str(r.get("sample_id") or gi)
            pair_id = f"nhredit-{part_tag}-{raw_sid}"
            src_sid = f"{pair_id}-src"
            dst_sid = f"{pair_id}-dst"
            if src_sid in skip and dst_sid in skip:
                continue
            instr = _truncate_clean(str(r.get("edit_instruction") or ""), max_chars=400)
            orig_p = _truncate_clean(str(r.get("original_prompt") or ""), max_chars=500)
            if not instr:
                continue
            if text_safety_reason(f"{instr} {orig_p}") is not None:
                continue
            s_open = _open_image_bytes(r.get("source_image"))
            d_open = _open_image_bytes(r.get("edited_image"))
            if s_open is None or d_open is None:
                continue
            s_im0, s_b = s_open
            d_im0, d_b = d_open
            sw, sh = s_im0.size
            dw, dh = d_im0.size
            if (sw, sh) != (dw, dh):
                continue
            if not passes_resolution_gate(sw, sh, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            diff_geom = compute_edit_diff_geometry(s_im0, d_im0)
            if diff_geom["diff_area_frac"] < float(min_diff_area):
                continue
            # Split by original_seed (Wave-2) / composite_group_id (Wave-1) so sibling edits never leak across train/val!
            if dataset != "nhr_edit" and r.get("original_seed") is not None:
                grp_key = str(r.get("original_seed"))
            else:
                grp_key = str(r.get("composite_group_id") if r.get("composite_group_id") is not None else raw_sid)
            split = assign_deterministic_split("nhr_edit", grp_key, float(spec["val_fraction"]))
            s_im = bounded(s_im0, max_side) if max_side else s_im0
            d_im = bounded(d_im0, max_side) if max_side else d_im0

            shared_meta = {
                "pair_id": pair_id,
                "edit_instruction": instr,
                "edit_category": str(r.get("category") or ""),
                "edit_kind": str(r.get("kind") or ""),
                "style": str(r.get("style") or ""),
                "composite_group_id": grp_key,
                "width": sw,
                "height": sh,
                "edit_diff_geometry": diff_geom,
                "requires_post_caption_safety_gate": True,
            }
            src_item = {
                "sample_id": src_sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": f"{part_tag}/{raw_sid}/src",
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [orig_p] if orig_p else [],
                "use_helper_caption": bool(orig_p),
                "metadata": {**shared_meta, "pair_role": "source", "sha256": _sha16(s_b)},
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": repo_id,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "source_image",
                },
            }
            dst_item = {
                "sample_id": dst_sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": f"{part_tag}/{raw_sid}/dst",
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],  # photo-only on edited result so VLM observes exact post-edit truth
                "use_helper_caption": False,
                "metadata": {**shared_meta, "pair_role": "edited", "sha256": _sha16(d_b)},
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": repo_id,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "edited_image",
                },
            }
            yield src_item, s_im, dst_item, d_im
        row_off += len(rows)


def iter_omniedit_parquet(
    remote_path: str,
    local_path: str,
    *,
    dataset: str = "omniedit_3d",
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    min_o_score: float = 8.0,
    min_pq_score: float = 8.0,
    min_diff_area: float = 0.008,
    human_anatomy_only: bool = False,
) -> Iterator[tuple[dict[str, Any], Image.Image, dict[str, Any], Image.Image]]:
    """Stream quality-filtered, 3D-structural MIT edit pairs from OmniEdit-Filtered-1.2M."""
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS[dataset]
    skip = resumed_ids or set()
    is_dev = os.path.basename(remote_path).startswith("dev-")
    use_human_gate = bool(human_anatomy_only or dataset == "omniedit_humans_w3")
    eff_min_o = max(float(min_o_score), 8.5) if use_human_gate else float(min_o_score)
    eff_min_pq = max(float(min_pq_score), 9.0) if use_human_gate else float(min_pq_score)
    pf = pq.ParquetFile(local_path)
    want = ("omni_edit_id", "task", "src_img", "edited_img", "edited_prompt_list", "width", "height", "sc_score_1", "sc_score_2", "pq_score", "o_score")
    cols = [c for c in want if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            task = str(r.get("task") or "").strip().lower()
            if task not in OMNIEDIT_3D_TASKS:
                continue
            try:
                o_sc = float(r.get("o_score") or 0.0)
                pq_sc = float(r.get("pq_score") or 0.0)
            except (TypeError, ValueError):
                continue
            if o_sc < eff_min_o or pq_sc < eff_min_pq:
                continue
            oid = str(r.get("omni_edit_id") or f"{os.path.basename(remote_path)}_{gi}").strip()
            pair_id = f"omniedit-{oid}"
            src_sid = f"{pair_id}-src"
            dst_sid = f"{pair_id}-dst"
            if src_sid in skip and dst_sid in skip:
                continue
            plist = r.get("edited_prompt_list") or []
            all_prompts = " ".join(str(x) for x in plist) if isinstance(plist, list) else str(plist)
            instr = _truncate_clean(str(plist[0] if isinstance(plist, list) and plist else plist), max_chars=400)
            if not instr or text_safety_reason(instr) is not None:
                continue
            if use_human_gate and not passes_omniedit_human_anatomy_gate(all_prompts):
                continue
            s_open = _open_image_bytes(r.get("src_img"))
            d_open = _open_image_bytes(r.get("edited_img"))
            if s_open is None or d_open is None:
                continue
            s_im0, s_b = s_open
            d_im0, d_b = d_open
            sw, sh = s_im0.size
            dw, dh = d_im0.size
            if not passes_resolution_gate(sw, sh, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            if not passes_resolution_gate(dw, dh, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue
            ar_s = sw / max(sh, 1)
            ar_d = dw / max(dh, 1)
            if abs(ar_s / max(ar_d, 1e-6) - 1.0) > 0.10:
                continue
            if (sw, sh) != (dw, dh):
                tw, th = min(sw, dw), min(sh, dh)
                if (sw, sh) != (tw, th):
                    s_im0 = s_im0.resize((tw, th), Image.LANCZOS)
                if (dw, dh) != (tw, th):
                    d_im0 = d_im0.resize((tw, th), Image.LANCZOS)
                sw, sh = tw, th
            diff_geom = compute_edit_diff_geometry(s_im0, d_im0)
            if diff_geom["diff_area_frac"] < float(min_diff_area):
                continue
            split = "val" if is_dev else assign_deterministic_split("omniedit_3d", oid, float(spec["val_fraction"]))
            s_im = bounded(s_im0, max_side) if max_side else s_im0
            d_im = bounded(d_im0, max_side) if max_side else d_im0

            shared_meta = {
                "pair_id": pair_id,
                "edit_instruction": instr,
                "edit_task": task,
                "o_score": round(o_sc, 3),
                "pq_score": round(pq_sc, 3),
                "width": sw,
                "height": sh,
                "edit_diff_geometry": diff_geom,
                "requires_post_caption_safety_gate": True,
            }
            src_item = {
                "sample_id": src_sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": f"{oid}/src",
                "split": split,
                "upstream_split": "dev" if is_dev else "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {**shared_meta, "pair_role": "source", "sha256": _sha16(s_b)},
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": OMNIEDIT_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "src_img",
                },
            }
            dst_item = {
                "sample_id": dst_sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": f"{oid}/dst",
                "split": split,
                "upstream_split": "dev" if is_dev else "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [],
                "use_helper_caption": False,
                "metadata": {**shared_meta, "pair_role": "edited", "sha256": _sha16(d_b)},
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": OMNIEDIT_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "edited_img",
                },
            }
            yield src_item, s_im, dst_item, d_im
        row_off += len(rows)


def build_apply_texture_triplet_specs(repo_files: Sequence[str]) -> list[dict[str, str]]:
    """Match 1-to-1 `(control_object, control_texture, output)` triplets from apply_texture_qwen repo."""
    objs = {
        os.path.splitext(os.path.basename(f))[0]: f
        for f in repo_files
        if f.startswith("dataset/control_object/") and f.lower().endswith(".png")
    }
    texs = {
        os.path.splitext(os.path.basename(f))[0]: f
        for f in repo_files
        if f.startswith("dataset/control_texture/") and f.lower().endswith(".png")
    }
    outs = {
        os.path.splitext(os.path.basename(f))[0]: f
        for f in repo_files
        if f.startswith("dataset/output/") and f.lower().endswith(".png")
    }
    triplets: list[dict[str, str]] = []
    for stem in sorted(set(objs) & set(outs)):
        parts = stem.split("___", 1)
        obj_name = parts[0].replace("_", " ").strip()
        tex_name = parts[1].replace("_", " ").strip() if len(parts) == 2 else "target material"
        triplets.append({
            "stem": stem,
            "object_name": obj_name,
            "texture_name": tex_name,
            "edit_instruction": f"Apply {tex_name} surface texture and material onto the {obj_name} while preserving its exact 3D shape and lighting.",
            "control_object": objs[stem],
            "control_texture": texs.get(stem, ""),
            "output": outs[stem],
        })
    return triplets


_ANIMETIMM_META_DROP: frozenset[str] = frozenset({
    "1girl", "1boy", "2girls", "2boys", "3girls", "3boys", "solo", "general",
    "sensitive", "questionable", "explicit", "nsfw", "sfw", "realistic",
    "photorealistic", "photo (medium)", "looking at viewer", "simple background",
})


def clean_animetimm_visual_tags(raw_tags: str, *, max_tags: int = 24) -> str:
    """Keep concrete visual/garment/pose tags from AnimeTIMM while stripping booru meta/rating tokens."""
    parts = [p.strip() for p in str(raw_tags or "").split(",") if p.strip()]
    kept: list[str] = []
    seen: set[str] = set()
    for p in parts:
        pl = p.lower()
        if pl in _ANIMETIMM_META_DROP or pl in seen:
            continue
        if text_safety_reason(pl) is not None:
            continue
        seen.add(pl)
        kept.append(p)
        if len(kept) >= int(max_tags):
            break
    return ", ".join(kept)


def build_qwen_fused_visual_notes(
    caption_qwen35_4b: str,
    caption_animetimm: str,
    prompt_fused: str = "",
) -> str:
    """Combine pre-extracted Qwen3.5-4B visual caption + clean AnimeTIMM tags for fast Pass-2 Lucia 9B grounding."""
    q4 = _truncate_clean(str(caption_qwen35_4b or "").strip(), max_chars=750)
    pf = _truncate_clean(str(prompt_fused or "").strip(), max_chars=450)
    tags = clean_animetimm_visual_tags(caption_animetimm, max_tags=24)
    chunks: list[str] = []
    if q4:
        chunks.append(q4)
    elif pf:
        chunks.append(pf)
    if tags:
        chunks.append(f"Visual tags (AnimeTIMM): {tags}.")
    return " ".join(chunks).strip()


def iter_qwen_fused_parquet(
    remote_path: str,
    local_path: str,
    *,
    dataset: str = "qwen_deepfashion_fused",
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
    min_expected_age: float = 23.0,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    """Stream age-audited Apache-2.0 images from `qwen-deepfashion-fused` / `qwen-synth-characters-fused`.

    Populates `item["prebuilt_pass1_text"]` from existing `caption_qwen35_4b` + cleaned `caption_animetimm`
    so the Colab Lucia 9B v1.2 extractor can skip Pass-1 completely (~1.7x faster) while staying pixel-grounded.
    """
    import pyarrow.parquet as pq

    if dataset not in ("qwen_deepfashion_fused", "qwen_synth_characters_fused"):
        raise ValueError(f"Unsupported qwen-fused dataset={dataset!r}")
    spec = CHV1_DATASET_SPECS[dataset]
    repo_id = spec["repo"]
    sid_prefix = "qdf" if dataset == "qwen_deepfashion_fused" else "qsc"
    skip = resumed_ids or set()

    pf = pq.ParquetFile(local_path)
    want = (
        "id", "image", "image_width", "image_height", "gender", "age_band", "race",
        "caption_qwen35_4b", "caption_animetimm", "prompt_fused", "age_audit",
        "tasks_json", "fusion_confidence",
    )
    cols = [c for c in want if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            raw_id = str(r.get("id") or f"{os.path.basename(remote_path)}_{gi}").strip()
            sid = f"{sid_prefix}-{raw_id}"
            if sid in skip:
                continue

            # Double-check existing age_audit JSON (must pass & expected_age >= 23.0)
            aa_raw = r.get("age_audit")
            aa_obj: dict[str, Any] = {}
            if isinstance(aa_raw, str) and aa_raw.strip():
                try:
                    aa_obj = json.loads(aa_raw)
                except Exception:
                    aa_obj = {}
            elif isinstance(aa_raw, dict):
                aa_obj = aa_raw
            if aa_obj:
                if str(aa_obj.get("decision") or "").lower() != "pass":
                    continue
                exp_age = aa_obj.get("expected_age")
                if exp_age is not None:
                    try:
                        if float(exp_age) < float(min_expected_age):
                            continue
                    except (TypeError, ValueError):
                        pass

            q4 = str(r.get("caption_qwen35_4b") or "").strip()
            at = str(r.get("caption_animetimm") or "").strip()
            pf_txt = str(r.get("prompt_fused") or "").strip()
            if text_safety_reason(q4) is not None or text_safety_reason(pf_txt) is not None:
                continue

            opened = _open_image_bytes(r.get("image"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue

            # Optional normalized GT bounding boxes from tasks_json["bbox_grounding"]
            gt_boxes: list[dict[str, Any]] = []
            tj_raw = r.get("tasks_json")
            if isinstance(tj_raw, str) and tj_raw.strip():
                try:
                    tj = json.loads(tj_raw)
                    dets = ((tj.get("bbox_grounding") or {}).get("detections") or []) if isinstance(tj, dict) else []
                    for d in dets[:16]:
                        lbl = str(d.get("label") or "").strip().lower()
                        bx = d.get("box") or []
                        sc = float(d.get("score") or 0.0)
                        if lbl and len(bx) == 4 and sc >= 0.35:
                            x1, y1, x2, y2 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in bx]
                            if x2 > x1 and y2 > y1:
                                gt_boxes.append({"label": lbl, "bbox_xyxy_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)], "score": round(sc, 3)})
                except Exception:
                    gt_boxes = []

            visual_notes = build_qwen_fused_visual_notes(q4, at, pf_txt)
            split = assign_deterministic_split(dataset, raw_id, float(spec["val_fraction"]))
            im = bounded(im0, max_side) if max_side else im0
            item = {
                "sample_id": sid,
                "dataset": dataset,
                "source": spec["source"],
                "source_id": raw_id,
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [q4] if q4 else [],
                "use_helper_caption": False,
                "prebuilt_pass1_text": visual_notes,
                "metadata": {
                    "raw_id": raw_id,
                    "gender": str(r.get("gender") or ""),
                    "age_band": str(r.get("age_band") or ""),
                    "race": str(r.get("race") or ""),
                    "age_audit": aa_obj,
                    "fusion_confidence": r.get("fusion_confidence"),
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                    "has_prebuilt_qwen4b_animetimm": bool(visual_notes),
                    "num_gt_boxes": len(gt_boxes),
                    **({"gt_boxes": gt_boxes} if gt_boxes else {}),
                    "requires_post_caption_safety_gate": True,
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": repo_id,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "image",
                },
            }
            yield item, im
        row_off += len(rows)


def iter_sdxl_qwen_phase0_parquet(
    remote_path: str,
    local_path: str,
    *,
    max_side: Optional[int] = MAX_SIDE,
    resumed_ids: Optional[set[str]] = None,
) -> Iterator[tuple[dict[str, Any], Image.Image]]:
    """Stream native 1024px Apache-2.0 diverse scenes from `AbstractPhil/sdxl-qwen-phase0`.

    Enforces caption safety pre-filtering + resolution gate and flags every row for
    post-caption Lucia 9B Age-23+/SFW verification (`use_helper_caption=False` so Pass-1
    inspects pure pixels). Skips reading `aleph_address` embeddings to keep memory low.
    """
    import pyarrow.parquet as pq

    spec = CHV1_DATASET_SPECS["sdxl_qwen_phase0"]
    stem = os.path.splitext(os.path.basename(remote_path))[0]
    skip = resumed_ids or set()

    pf = pq.ParquetFile(local_path)
    cols = [c for c in ("image", "caption") if c in pf.schema_arrow.names]
    row_off = 0
    for rg in range(pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=cols).to_pylist()
        for li, r in enumerate(rows):
            gi = row_off + li
            raw_id = f"{stem}_{gi}"
            sid = f"sqp0-{raw_id}"
            if sid in skip:
                continue

            cap = str(r.get("caption") or "").strip()
            if cap and text_safety_reason(cap) is not None:
                continue

            opened = _open_image_bytes(r.get("image"))
            if opened is None:
                continue
            im0, raw_b = opened
            w, h = im0.size
            if not passes_resolution_gate(w, h, min_short_edge=spec["min_short_edge"], max_aspect=spec["max_aspect"]):
                continue

            split = assign_deterministic_split("sdxl_qwen_phase0", raw_id, float(spec["val_fraction"]))
            im = bounded(im0, max_side) if max_side else im0
            item = {
                "sample_id": sid,
                "dataset": "sdxl_qwen_phase0",
                "source": spec["source"],
                "source_id": raw_id,
                "split": split,
                "upstream_split": "train",
                "license": spec["license"],
                "license_tier": spec["license_tier"],
                "group": spec["group"],
                "human_captions": [cap] if cap else [],
                "use_helper_caption": False,
                "metadata": {
                    "raw_id": raw_id,
                    "source_prompt": _truncate_clean(cap, max_chars=400) if cap else "",
                    "width": w,
                    "height": h,
                    "sha256": _sha16(raw_b),
                    "requires_post_caption_safety_gate": True,
                },
                "image_spec": {
                    "kind": "hf_parquet",
                    "repo": SDXL_QWEN_PHASE0_REPO,
                    "repo_type": "dataset",
                    "path": remote_path,
                    "row_index": gi,
                    "column": "image",
                },
            }
            yield item, im
        row_off += len(rows)


