"""Tests for relational_edit_synth (pure-Apache Qwen-Image-2512 + Qwen-Image-Edit-2511 extractor)."""
from __future__ import annotations

import json
import math
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from qwen_symbolic_thinking.tools import multi_domain_dual_extract as mdd
from qwen_symbolic_thinking.tools import relational_edit_synth as res


def _solid_with_patch(w: int, h: int, bg=(120, 130, 140), patch=None, patch_color=(240, 60, 40)) -> Image.Image:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = bg
    if patch is not None:
        x0, y0, x1, y1 = patch
        arr[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = patch_color
    return Image.fromarray(arr)


def test_curated_blueprints_and_apache_model_pins():
    assert len(res.CURATED_MIRROR_BLUEPRINTS) == 8
    keys = [b["scene_key"] for b in res.CURATED_MIRROR_BLUEPRINTS]
    assert len(keys) == len(set(keys))
    assert "storybook_pet_bus_flagship" in keys

    # Strictly Apache-2.0 upstream models (never Qwen-Image-2.1 license:other!)
    for mid in (
        res.BASE_T2I_MODEL_ID,
        res.EDIT_MODEL_ID,
        res.LIGHTNING_T2I_LORA_REPO,
        res.LIGHTNING_EDIT_LORA_REPO,
        res.MULTI_ANGLE_LORA_REPO,
    ):
        assert "2.1" not in mid
        assert "2512" in mid or "2511" in mid

    # Official ModelTC Lightning scheduler parameters
    assert res.LIGHTNING_SCHEDULER_CONFIG["shift_terminal"] is None
    assert math.isclose(res.LIGHTNING_SCHEDULER_CONFIG["base_shift"], math.log(3), rel_tol=1e-6)
    assert res.LIGHTNING_SCHEDULER_CONFIG["time_shift_type"] == "exponential"

    for bp in res.CURATED_MIRROR_BLUEPRINTS:
        assert bp["aspect"] in res.ASPECT_BUCKETS
        assert mdd.text_safety_reason(bp["base_prompt"]) is None
        assert len(bp["edits"]) >= 3
        for op in bp["edits"]:
            assert op["expected_region"] in res.NAMED_EDIT_REGIONS
            assert op["op_type"] in {
                "style_spectrum",
                "spatial_add",
                "spatial_swap",
                "spatial_remove",
                "mobility_3d",
                "optics_shift",
                "camera_angle",
            }
            assert mdd.text_safety_reason(op["instruction"]) is None


def test_select_offload_mode_tiers():
    assert res._select_offload_mode(96.0) == "none"
    assert res._select_offload_mode(80.0) == "none"
    assert res._select_offload_mode(48.0) == "model"
    assert res._select_offload_mode(40.0) == "sequential"
    assert res._select_offload_mode(24.0) == "sequential"


def test_build_blueprint_from_apache_scenedoc_filters_and_branches():
    human_row = {
        "sample_id": "qdf_0001",
        "dataset": "qwen_deepfashion_fused",
        "license_tier": "apache_2_0",
        "rejected": "",
        "prompt": "Full-body portrait of a 30-year-old woman wearing a navy wool trench coat on a city street.",
        "text": "see: a 30-year-old woman in a navy wool trench coat standing on a city sidewalk\nlight: soft overcast daylight",
        "metadata": {"width": 896, "height": 1152},
    }
    bp_h = res.build_blueprint_from_apache_scenedoc(human_row, idx=0, max_edits=3)
    assert bp_h is not None
    assert bp_h["aspect"] == "3:4"
    assert [e["op_type"] for e in bp_h["edits"]] == ["style_spectrum", "mobility_3d", "optics_shift"]

    obj_row = {
        "sample_id": "f2k_0042",
        "dataset": "flickr2k_apache",
        "license_tier": "apache_2_0",
        "rejected": None,
        "prompt": "A handmade red stoneware pitcher resting on a wooden kitchen table.",
        "text": "see: a red stoneware pitcher on a wooden kitchen table\nlight: soft morning window light",
        "metadata": {"width": 1600, "height": 1000},
    }
    bp_o = res.build_blueprint_from_apache_scenedoc(obj_row, idx=1, max_edits=3)
    assert bp_o is not None
    assert bp_o["aspect"] == "4:3"
    assert [e["op_type"] for e in bp_o["edits"]] == ["style_spectrum", "spatial_add", "optics_shift"]
    assert "red stoneware pitcher" in bp_o["edits"][0]["target_entity"]

    # Must reject CC-BY, NC, rejected rows, and unsafe/minor text
    assert res.build_blueprint_from_apache_scenedoc({**obj_row, "license_tier": "cc_by"}) is None
    assert res.build_blueprint_from_apache_scenedoc({**obj_row, "license_tier": "non_commercial"}) is None
    assert res.build_blueprint_from_apache_scenedoc({**obj_row, "rejected": "too_small"}) is None
    assert res.build_blueprint_from_apache_scenedoc({**human_row, "prompt": "A smiling child playing in a park"}) is None


def test_evaluate_relational_edit_pair_gates():
    base = _solid_with_patch(256, 256, bg=(100, 110, 120))

    # 1. Localized edit hitting tabletop_left cleanly -> PASS
    edit_ok = _solid_with_patch(256, 256, bg=(100, 110, 120), patch=(0.15, 0.50, 0.35, 0.75), patch_color=(240, 80, 40))
    ev_ok = res.evaluate_relational_edit_pair(base, edit_ok, op_type="style_spectrum", expected_region="tabletop_left")
    assert ev_ok["gate_passed"] is True, ev_ok
    assert ev_ok["edit_point_centroid_hit"] is True
    assert ev_ok["bg_stability_l1"] < 0.01

    # 2. Identical image -> FAIL noop_edit
    ev_noop = res.evaluate_relational_edit_pair(base, base, op_type="style_spectrum", expected_region="center")
    assert ev_noop["gate_passed"] is False
    assert str(ev_noop["reject_reason"]).startswith("noop_edit")

    # 3. Missed expected edit region (edited on far right when expecting tabletop_left) -> FAIL missed_edit_point
    edit_miss = _solid_with_patch(256, 256, bg=(100, 110, 120), patch=(0.72, 0.50, 0.92, 0.75), patch_color=(240, 80, 40))
    ev_miss = res.evaluate_relational_edit_pair(base, edit_miss, op_type="spatial_swap", expected_region="tabletop_left")
    assert ev_miss["gate_passed"] is False
    assert str(ev_miss["reject_reason"]).startswith("missed_edit_point")

    # 4a. Subtle background shift everywhere (below mask threshold 0.08 but above bg_l1 limit 0.055) -> FAIL localized_bg_drift
    edit_drift = _solid_with_patch(256, 256, bg=(117, 127, 137), patch=(0.15, 0.50, 0.35, 0.75), patch_color=(255, 20, 20))
    ev_drift = res.evaluate_relational_edit_pair(base, edit_drift, op_type="style_spectrum", expected_region="tabletop_left")
    assert ev_drift["gate_passed"] is False
    assert str(ev_drift["reject_reason"]).startswith("localized_bg_drift"), ev_drift

    # 4b. Large global shift everywhere -> FAIL overbroad_edit
    edit_broad = _solid_with_patch(256, 256, bg=(145, 155, 165), patch=(0.15, 0.50, 0.35, 0.75), patch_color=(255, 20, 20))
    ev_broad = res.evaluate_relational_edit_pair(base, edit_broad, op_type="style_spectrum", expected_region="tabletop_left")
    assert ev_broad["gate_passed"] is False
    assert str(ev_broad["reject_reason"]).startswith("overbroad_edit"), ev_broad

    # 5. Optics shift: passes with correlated depth, fails with scrambled depth
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) / 64.0
    d_base = 0.6 * yy + 0.4 * xx
    edit_light = _solid_with_patch(256, 256, bg=(180, 140, 90))
    ev_opt_ok = res.evaluate_relational_edit_pair(
        base, edit_light, op_type="optics_shift", expected_region="global", depth_base=d_base, depth_edit=d_base * 0.98 + 0.01
    )
    assert ev_opt_ok["gate_passed"] is True
    assert ev_opt_ok["depth_corr_global"] >= 0.99

    d_bad = 1.0 - d_base
    ev_opt_bad = res.evaluate_relational_edit_pair(
        base, edit_light, op_type="optics_shift", expected_region="global", depth_base=d_base, depth_edit=d_bad
    )
    assert ev_opt_bad["gate_passed"] is False
    assert str(ev_opt_bad["reject_reason"]).startswith("optics_geometry_drift")

    # 6. Camera angle: accepts substantive shift
    ev_cam = res.evaluate_relational_edit_pair(base, edit_light, op_type="camera_angle", expected_region="global")
    assert ev_cam["gate_passed"] is True


def test_visual_diff_overlay_and_contact_sheet():
    base = _solid_with_patch(256, 192, bg=(90, 100, 110))
    edit = _solid_with_patch(256, 192, bg=(90, 100, 110), patch=(0.25, 0.25, 0.60, 0.70), patch_color=(240, 180, 50))
    ov = res.render_diff_overlay(base, edit, [0.25, 0.25, 0.60, 0.70])
    assert ov.size == (256, 192)
    sheet = res.make_relational_contact_sheet([[(base, "BASE test"), (edit, "PASS style"), (ov, "MASK hit=1")]], title="pilot")
    assert sheet.width > 800 and sheet.height > 300


def test_build_relational_edit_queue_dag_and_schema():
    q = res.build_relational_edit_queue()
    names = [s["name"] for s in q]
    assert len(names) == len(set(names))
    assert names[0] == "RE_pilot_curated_lightning_v1"
    assert names[1] == "RE_pilot_curated_fullcfg_v1"
    assert "RE_apache_scenedoc_wave1_00" in names
    for s in q:
        assert s["kind"] == "tool"
        assert s["needs"] == "0.1.92"
        assert s["tool"]["module"] == "relational_edit_synth"
        args = s["tool"]["args"]
        assert args["out_repo"] == res.PREP_DATASET_REPO
        assert args["repo_type"] == "dataset"
        assert "2.1" not in json.dumps(s)
        for dep in s.get("waits_for_runs") or []:
            assert dep in names[: names.index(s["name"])]


def test_run_end_to_end_mocked_and_spill_fallback(monkeypatch, tmp_path):
    import contextlib
    import sys

    class _FakeGen:
        def __init__(self, device="cpu"):
            self.device = device

        def manual_seed(self, s):
            return self

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _i: types.SimpleNamespace(total_memory=96 * (1024 ** 3)),
            empty_cache=lambda: None,
        ),
        Generator=_FakeGen,
        inference_mode=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    base_im = _solid_with_patch(256, 256, bg=(100, 110, 120))
    edit_im = _solid_with_patch(256, 256, bg=(100, 110, 120), patch=(0.25, 0.25, 0.65, 0.65), patch_color=(230, 80, 40))

    class FakeT2I:
        def __call__(self, **kw):
            return types.SimpleNamespace(images=[base_im])

    class FakeEdit:
        def __call__(self, image, prompt, width=None, height=None, **kw):
            assert isinstance(image, list) and len(image) == 1
            assert width == 256 and height == 256
            assert prompt.startswith("[LOCK]")
            return types.SimpleNamespace(images=[edit_im])

    monkeypatch.setattr(res, "_load_t2i_pipeline", lambda *a, **k: FakeT2I())
    monkeypatch.setattr(res, "_load_edit_pipeline", lambda *a, **k: FakeEdit())

    ship_calls = []

    def fake_ship(folder, path_in_repo, message, repo="", retries=8, repo_type="dataset", sleep=None):
        ship_calls.append(repo)
        if len(ship_calls) == 1:
            return None  # Simulate 429 on primary repo -> triggers spill fallback!
        return f"https://huggingface.co/datasets/{repo}/commit/abc123"

    monkeypatch.setattr(res.hub, "ship", fake_ship)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub.HfApi, "create_repo", lambda *a, **k: None)

    custom_bp = [
        {
            "scene_key": "unit_test_scene",
            "domain_mirror": "mirror_coco_tabletop",
            "aspect": "1:1",
            "base_prompt": "A ceramic mug centered on an oak table.",
            "base_scenedoc": "see: a ceramic mug centered on an oak table",
            "edits": [
                {
                    "op_id": "style_mug_glass",
                    "op_type": "style_spectrum",
                    "target_entity": "ceramic mug",
                    "expected_region": "center",
                    "instruction": "Change ONLY the ceramic mug into frosted cobalt glass.",
                    "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "mug", "to": "frosted cobalt glass"},
                }
            ],
        }
    ]
    summary = res.run(
        seed_source="inline",
        custom_blueprints=custom_bp,
        depth_model_id=None,
        instruction_prefix="[LOCK]",
        out_dir=str(tmp_path),
        out_repo=res.PREP_DATASET_REPO,
        spill_repos=("AbstractPhil/qwen-image-edit-extractions-prep-spill-1",),
        do_ship=True,
        tag="RE_unit_mock",
    )
    assert summary["scenes"] == 1
    assert summary["edits_passed"] == 1
    assert summary["pass_rate"] == 1.0
    assert summary["shipped_repo"] == "AbstractPhil/qwen-image-edit-extractions-prep-spill-1"
    assert ship_calls == [res.PREP_DATASET_REPO, "AbstractPhil/qwen-image-edit-extractions-prep-spill-1"]
    assert (tmp_path / "RE_unit_mock" / "sheet_grid.png").exists()
    assert (tmp_path / "RE_unit_mock" / "records.jsonl").exists()
    assert (tmp_path / "RE_unit_mock" / "audit.md").exists()
