"""Comprehensive unit tests for Lane A edit extraction hardening:
- queue.py: coalesced marker caching, stale-started lease recovery, skip_blocked scheduling,
  exponential wait backoff, low-water warnings, inspect_queue, reclaim_stale_markers, append_specs_to_queue
- queue_status.py: CLI inspect / reclaim-stale / feed (dry-run default)
- edit_quality.py & relational_edit_synth.py: collapse/noise/border gates, speckle-robust edit_bbox,
  edit_family/edit_subtask/avoid_terms, fused multi-LoRA, aspect-bucket T2I batching,
  same-source star-burst batching + bleed guard, inline auto-retry, and pipeline cache reuse.
"""
from __future__ import annotations

import contextlib
import copy
import json
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from qwen_symbolic_thinking import queue
from qwen_symbolic_thinking.tools import edit_quality as eq
from qwen_symbolic_thinking.tools import queue_status
from qwen_symbolic_thinking.tools import relational_edit_synth as res


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic test images
# ---------------------------------------------------------------------------

def _textured_base(w: int = 256, h: int = 256) -> Image.Image:
    """Smooth natural-like gradient + soft shapes (realistic std & low 3x3 HF energy)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 90.0 + 70.0 * (xx / max(w - 1, 1)) + 20.0 * np.sin(yy / 18.0)
    g = 110.0 + 50.0 * (yy / max(h - 1, 1)) + 15.0 * np.cos(xx / 22.0)
    b = 130.0 - 40.0 * (xx / max(w - 1, 1))
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _with_patch(base: Image.Image, box=(0.25, 0.25, 0.65, 0.65), color=(235, 70, 45)) -> Image.Image:
    arr = np.asarray(base.convert("RGB")).copy()
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    arr[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = color
    return Image.fromarray(arr)


class _MemHub:
    def __init__(self, lane: str, specs: list, markers: dict | None = None, files=()):
        self.lane = lane
        self.specs = copy.deepcopy(specs)
        self.markers = copy.deepcopy(markers or {})
        self.files = set(files)
        self.fetches: list[str] = []

    def fresh(self, path: str, repo: str, repo_type: str = "model"):
        self.fetches.append(path)
        if path == f"runs/queue_{self.lane}.json":
            return copy.deepcopy(self.specs)
        if path.startswith("runs/done/") and path.endswith(".json"):
            name = path[len("runs/done/") : -len(".json")]
            return copy.deepcopy(self.markers.get(name))
        return None

    def repo_files(self, repo: str, repo_type: str = "model"):
        return {f"runs/done/{n}.json" for n in self.markers} | self.files

    def mark(self, name: str, payload: dict, repo: str, out_dir: str, repo_type: str = "model"):
        self.markers[name] = json.loads(json.dumps(payload, default=str))


# ---------------------------------------------------------------------------
# 1. Queue Reliability, Marker Coalescing, Stale Lease Recovery, skip_blocked
# ---------------------------------------------------------------------------

def test_queue_coalesces_marker_fetches_and_caches_done_markers(monkeypatch):
    """3 specs waiting on the same dep must fetch its marker ONCE per poll, not 3x!"""
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    specs = [
        {"name": "dep_a", "kind": "tool", "tool": {"module": "fake_q_tool", "args": {}}},
        {"name": "w1", "kind": "tool", "waits_for_runs": ["dep_a"], "tool": {"module": "fake_q_tool", "args": {}}},
        {"name": "w2", "kind": "tool", "waits_for_runs": ["dep_a"], "tool": {"module": "fake_q_tool", "args": {}}},
        {"name": "w3", "kind": "tool", "waits_for_runs": ["dep_a"], "tool": {"module": "fake_q_tool", "args": {}}},
    ]
    hub = _MemHub("relational_edit_v1", specs, markers={"dep_a": {"status": "started", "started": now_iso}})
    monkeypatch.setattr(queue, "runnable_here", lambda _s: True)
    monkeypatch.setattr(queue, "_fresh", hub.fresh)
    monkeypatch.setattr(queue, "_repo_files", hub.repo_files)
    monkeypatch.setattr(queue, "_mark", hub.mark)

    polls = {"n": 0}
    sleeps: list[float] = []

    def fake_sleep(s):
        sleeps.append(s)
        polls["n"] += 1
        if polls["n"] >= 3:
            # Stop after 3 wait polls by advancing clock past wait_hours
            clock["t"] += 100000.0

    clock = {"t": 1000.0}
    monkeypatch.setattr(queue.time, "time", lambda: clock["t"])
    monkeypatch.setattr(queue.time, "sleep", fake_sleep)

    ran = queue.run_queue(
        "relational_edit_v1",
        repo="owner/prep",
        repo_type="dataset",
        idle_minutes=0,
        poll_s=30,
        max_poll_s=120,
        wait_hours=1.0,
        stale_started_minutes=90,
        reclaim_stale=True,
        skip_blocked=True,
    )
    assert ran == []
    dep_fetches = [p for p in hub.fetches if p == "runs/done/dep_a.json"]
    # 4 loop iterations (3 sleeps + final timeout check) => AT MOST 4 fetches (1 per poll), NEVER 12-16!
    assert len(dep_fetches) == 4, f"Expected 1 fetch per poll, got {len(dep_fetches)}"
    # Backoff grows: 30 -> 45 -> 68
    assert sleeps == [30, 45, 68], sleeps


def test_queue_reclaims_stale_started_lease_and_unblocks_dependents(monkeypatch, capsys):
    """A stuck `started` marker older than stale_started_minutes is auto-reclaimed, unblocking downstream runs!"""
    fake_mod = types.ModuleType("qwen_symbolic_thinking.tools.fake_q_tool")
    executed = []
    fake_mod.run = lambda **kw: (executed.append(kw["tag"]) or {"ok": True})
    monkeypatch.setitem(sys.modules, "qwen_symbolic_thinking.tools.fake_q_tool", fake_mod)

    stale_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(timespec="seconds")
    specs = [
        {"name": "RE_pilot_curated_lightning_v1", "kind": "tool", "tool": {"module": "fake_q_tool", "args": {}}},
        {"name": "RE_wave1_00", "kind": "tool", "waits_for_runs": ["RE_pilot_curated_lightning_v1"], "tool": {"module": "fake_q_tool", "args": {}}},
    ]
    hub = _MemHub(
        "relational_edit_v1",
        specs,
        markers={"RE_pilot_curated_lightning_v1": {"status": "started", "started": stale_ts, "host": "dead-colab-vm"}},
    )
    monkeypatch.setattr(queue, "runnable_here", lambda _s: True)
    monkeypatch.setattr(queue, "_fresh", hub.fresh)
    monkeypatch.setattr(queue, "_repo_files", hub.repo_files)
    monkeypatch.setattr(queue, "_mark", hub.mark)
    monkeypatch.setattr(queue.time, "sleep", lambda _s: None)

    ran = queue.run_queue(
        "relational_edit_v1",
        repo="owner/prep",
        repo_type="dataset",
        idle_minutes=0,
        poll_s=0,
        stale_started_minutes=90,
        reclaim_stale=True,
        skip_blocked=True,
        low_water_warn=2,
    )
    assert ran == ["RE_pilot_curated_lightning_v1", "RE_wave1_00"]
    assert executed == ["RE_pilot_curated_lightning_v1", "RE_wave1_00"]
    assert hub.markers["RE_pilot_curated_lightning_v1"]["status"] == "done"
    assert hub.markers["RE_wave1_00"]["status"] == "done"
    out = capsys.readouterr().out
    assert "RECLAIMING stale started lease for RE_pilot_curated_lightning_v1" in out
    assert "LOW-WATER WARNING" in out


def test_queue_skip_blocked_runs_unblocked_spec_immediately(monkeypatch):
    """When head spec waits on a fresh active dependency, skip_blocked=True runs the unblocked spec behind it."""
    fake_mod = types.ModuleType("qwen_symbolic_thinking.tools.fake_q_tool")
    fake_mod.run = lambda **kw: {"ok": True}
    monkeypatch.setitem(sys.modules, "qwen_symbolic_thinking.tools.fake_q_tool", fake_mod)

    fresh_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(timespec="seconds")
    specs = [
        {"name": "blocked_wave", "kind": "tool", "waits_for_runs": ["other_machine_run"], "tool": {"module": "fake_q_tool", "args": {}}},
        {"name": "independent_wave", "kind": "tool", "tool": {"module": "fake_q_tool", "args": {}}},
    ]
    hub = _MemHub("relational_edit_v1", specs, markers={"other_machine_run": {"status": "started", "started": fresh_ts}})
    monkeypatch.setattr(queue, "runnable_here", lambda _s: True)
    monkeypatch.setattr(queue, "_fresh", hub.fresh)
    monkeypatch.setattr(queue, "_repo_files", hub.repo_files)
    monkeypatch.setattr(queue, "_mark", hub.mark)
    monkeypatch.setattr(queue.time, "sleep", lambda _s: None)

    ran = queue.run_queue(
        "relational_edit_v1",
        repo="owner/prep",
        repo_type="dataset",
        idle_minutes=0,
        poll_s=0,
        wait_hours=0.0,
        stale_started_minutes=90,
        reclaim_stale=True,
        skip_blocked=True,
    )
    assert ran == ["independent_wave"]
    assert hub.markers["independent_wave"]["status"] == "done"
    assert "blocked_wave" not in hub.markers


def test_inspect_reclaim_and_feed_helpers_and_cli(monkeypatch, tmp_path, capsys):
    now_t = 1_800_000_000.0
    stale_iso = datetime.fromtimestamp(now_t - 7200, timezone.utc).isoformat(timespec="seconds")
    fresh_iso = datetime.fromtimestamp(now_t - 300, timezone.utc).isoformat(timespec="seconds")
    specs = [
        {"name": "done_run", "kind": "tool", "tool": {"module": "relational_edit_synth", "args": {}}},
        {"name": "stale_run", "kind": "tool", "tool": {"module": "relational_edit_synth", "args": {}}},
        {"name": "live_run", "kind": "tool", "tool": {"module": "relational_edit_synth", "args": {}}},
        {"name": "blocked_run", "kind": "tool", "waits_for_runs": ["live_run"], "tool": {"module": "relational_edit_synth", "args": {}}},
    ]
    hub = _MemHub(
        "relational_edit_v1",
        specs,
        markers={
            "done_run": {"status": "done", "tool": {"edits_passed": 20, "edits_total": 24, "pass_rate": 0.833, "elapsed_s": 120}},
            "stale_run": {"status": "started", "started": stale_iso, "host": "dead-g4"},
            "live_run": {"status": "started", "started": fresh_iso, "host": "live-a100"},
        },
    )

    info = queue.inspect_queue(
        "relational_edit_v1",
        repo="owner/prep",
        repo_type="dataset",
        stale_started_minutes=90,
        low_water=2,
        read=hub.fresh,
        list_files=hub.repo_files,
        now=now_t,
    )
    assert info["counts"] == {"done": 1, "running": 1, "stale": 1, "failed": 0, "pending": 0, "blocked": 1, "held_failed_dep": 0}
    assert info["stale_specs"] == ["stale_run"]
    assert info["low_water_alert"] is True
    report = queue_status.format_inspection_report(info)
    assert "STALE LEASES" in report and "LOW-WATER" in report and "done_run" in report

    # Dry-run reclaim leaves marker untouched; apply marks it failed
    dry = queue.reclaim_stale_markers(
        "relational_edit_v1", repo="owner/prep", repo_type="dataset",
        stale_started_minutes=90, dry_run=True, read=hub.fresh, list_files=hub.repo_files, mark_fn=hub.mark, now=now_t,
    )
    assert len(dry) == 1 and dry[0]["action"] == "dry_run"
    assert hub.markers["stale_run"]["status"] == "started"

    applied = queue.reclaim_stale_markers(
        "relational_edit_v1", repo="owner/prep", repo_type="dataset",
        stale_started_minutes=90, dry_run=False, out_dir=str(tmp_path),
        read=hub.fresh, list_files=hub.repo_files, mark_fn=hub.mark, now=now_t,
    )
    assert len(applied) == 1 and applied[0]["action"] == "marked_failed"
    assert hub.markers["stale_run"]["status"] == "failed"
    assert "reclaimed_stale_lease" in hub.markers["stale_run"]["error"]

    # Feed deduplicates existing names and appends new validated specs
    uploaded = []
    res_feed = queue.append_specs_to_queue(
        "relational_edit_v1",
        [
            {"name": "done_run", "kind": "tool"},
            {"name": "new_wave_99", "kind": "tool", "tool": {"module": "relational_edit_synth", "args": {}}},
        ],
        repo="owner/prep",
        repo_type="dataset",
        dry_run=False,
        out_dir=str(tmp_path),
        read=hub.fresh,
        upload_fn=lambda lp, path, r, rt: uploaded.append((path, json.loads(Path(lp).read_text()))),
    )
    assert res_feed["added"] == ["new_wave_99"]
    assert res_feed["skipped_existing"] == ["done_run"]
    assert res_feed["total_after"] == 5
    assert len(uploaded) == 1 and len(uploaded[0][1]) == 5


# ---------------------------------------------------------------------------
# 2. Quality Gate, Collapse/Noise/Border Checks, Speckle-Immune edit_bbox, avoid_terms
# ---------------------------------------------------------------------------

def test_edit_quality_integrity_and_speckle_robust_bbox():
    base = _textured_base(256, 256)

    # Valid localized edit -> PASS
    good = _with_patch(base, box=(0.22, 0.25, 0.58, 0.65), color=(235, 65, 45))
    ev_good = res.evaluate_relational_edit_pair(base, good, op_type="style_spectrum", expected_region="center")
    assert ev_good["gate_passed"] is True, ev_good
    assert ev_good["diff_l1"] > 0.01
    assert ev_good["bg_preservation_l1"] < 0.01
    assert 0.18 <= ev_good["edit_bbox"][0] <= 0.28 and 0.52 <= ev_good["edit_bbox"][2] <= 0.64

    # Single-pixel compression speckles at corners MUST NOT blow up edit_bbox!
    speckled_arr = np.asarray(good).copy()
    speckled_arr[2, 2] = (255, 255, 255)
    speckled_arr[253, 253] = (0, 0, 0)
    speckled = Image.fromarray(speckled_arr)
    bbox_info = eq.extract_clean_edit_bbox(base, speckled)
    assert bbox_info["edit_bbox"][0] > 0.15 and bbox_info["edit_bbox"][2] < 0.70, bbox_info

    # Pure-black collapse -> FAIL collapse_flat even for optics_shift / camera_angle!
    black = Image.new("RGB", (256, 256), (0, 0, 0))
    ev_black = res.evaluate_relational_edit_pair(base, black, op_type="optics_shift", expected_region="global")
    assert ev_black["gate_passed"] is False
    assert str(ev_black["reject_reason"]).startswith("collapse_"), ev_black

    # Pure-white collapse -> FAIL collapse_flat
    white = Image.new("RGB", (256, 256), (255, 255, 255))
    ev_white = res.evaluate_relational_edit_pair(base, white, op_type="camera_angle", expected_region="global")
    assert ev_white["gate_passed"] is False
    assert str(ev_white["reject_reason"]).startswith("collapse_"), ev_white

    # Pure random noise explosion -> FAIL noise_explosion
    rng = np.random.default_rng(123)
    noise = Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8))
    ev_noise = res.evaluate_relational_edit_pair(base, noise, op_type="optics_shift", expected_region="global")
    assert ev_noise["gate_passed"] is False
    assert str(ev_noise["reject_reason"]).startswith("noise_explosion"), ev_noise

    # Unwanted black letterbox borders on all 4 edges -> FAIL border_artifact
    bord_arr = np.asarray(good).copy()
    bord_arr[:12, :] = 0
    bord_arr[-12:, :] = 0
    bord_arr[:, :12] = 0
    bord_arr[:, -12:] = 0
    ev_bord = res.evaluate_relational_edit_pair(base, Image.fromarray(bord_arr), op_type="optics_shift", expected_region="global")
    assert ev_bord["gate_passed"] is False
    assert str(ev_bord["reject_reason"]).startswith("border_artifact"), ev_bord


def test_edit_taxonomy_and_verified_absent_avoid_terms():
    assert eq.classify_edit_taxonomy("spatial_remove") == ("spatial", "spatial_remove")
    assert eq.classify_edit_taxonomy("optics_shift", tier="tier2_style9", op_id="w7_s9_polymer_claymation") == ("style", "style9_medium")
    assert eq.classify_edit_taxonomy("optics_shift", scenedoc_delta={"facet": "LIGHT"}) == ("optics", "optics_relight")
    assert eq.classify_edit_taxonomy("camera_angle") == ("camera", "camera_angle")

    # spatial_remove -> concrete entity terms, generic placeholders rejected
    rem_terms = eq.extract_avoid_terms("spatial_remove", target_entity="the glossy red apple")
    assert "glossy red apple" in rem_terms and "red apple" in rem_terms
    assert eq.extract_avoid_terms("spatial_remove", target_entity="the most prominent foreground object") == []

    # Compound removal splits cleanly
    comp_terms = eq.extract_avoid_terms("spatial_remove", target_entity="open linen notebook and brass pen")
    assert "open linen notebook" in comp_terms and "brass pen" in comp_terms

    # style9 monochrome & anime -> opposite medium cues
    bw_terms = eq.extract_avoid_terms("optics_shift", tier="tier2_style9", op_id="s9_pure_trix_bw_monochrome",
                                      instruction="Render strictly in pure 100% black-and-white 35mm Tri-X monochrome film.")
    assert "color" in bw_terms and "colorful" in bw_terms
    anime_terms = eq.extract_avoid_terms("optics_shift", tier="tier2_style9", op_id="s9_theatrical_2d_cel_anime",
                                         instruction="Render as theatrical 2D cel-shaded anime key visual.")
    assert "photorealistic" in anime_terms

    # One-way hand_repair
    hr_terms = eq.extract_avoid_terms("hand_repair", direction="repair_to_base")
    assert "extra fingers" in hr_terms and "fused fingers" in hr_terms


# ---------------------------------------------------------------------------
# 3. Fused LoRA, Same-Source Star-Burst Batching, Inline Auto-Retry & Pipeline Cache
# ---------------------------------------------------------------------------

def test_fuse_and_unload_lora_strips_peft_wrappers():
    events = []

    class FakePipe:
        def load_lora_weights(self, repo, weight_name=None, token=None):
            events.append(("load", repo, weight_name))

        def fuse_lora(self, lora_scale=1.0):
            events.append(("fuse", lora_scale))

        def unload_lora_weights(self):
            events.append(("unload",))

    ok = res._fuse_and_unload_lora(FakePipe(), "repo/a", "w.safetensors", 0.9, None)
    assert ok is True
    assert events == [("load", "repo/a", "w.safetensors"), ("fuse", 0.9), ("unload",)]


def test_relational_edit_synth_same_source_batching_inline_retry_and_cache(monkeypatch, tmp_path):
    class _FakeGen:
        def __init__(self, device="cpu"):
            self.seed = 0

        def manual_seed(self, s):
            self.seed = int(s)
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
    res.clear_pipeline_cache()

    base_im = _textured_base(256, 256)
    good_a = _with_patch(base_im, box=(0.22, 0.22, 0.62, 0.62), color=(240, 60, 40))
    good_b = _with_patch(base_im, box=(0.10, 0.45, 0.45, 0.85), color=(40, 180, 240))

    edit_calls = []
    load_count = {"edit": 0}

    class FakeEditBatchPipe:
        def __call__(self, image, prompt, width=None, height=None, generator=None, **kw):
            edit_calls.append(("batch" if isinstance(prompt, list) else "single", len(image), prompt))
            if isinstance(prompt, list):
                # Same-source batch: returns noop for prompt 0 on initial call (triggers inline retry!), valid for prompt 1
                assert len(image) == 1  # Encoded base_im ONCE!
                return types.SimpleNamespace(images=[base_im, good_b])
            # Single call: either bleed-check for initial seed OR retry seed (+7919) -> return valid edit!
            if generator.seed > 5000:
                return types.SimpleNamespace(images=[good_a])
            return types.SimpleNamespace(images=[base_im])

    def fake_load_edit(*a, **k):
        load_count["edit"] += 1
        return FakeEditBatchPipe()

    monkeypatch.setattr(res, "_load_t2i_pipeline", lambda *a, **k: (lambda **kw: types.SimpleNamespace(images=[base_im])))
    monkeypatch.setattr(res, "_load_edit_pipeline", fake_load_edit)
    monkeypatch.setattr(res, "_load_reused_bases", lambda bps, **kw: ({bps[0]["scene_key"]: base_im}, {bps[0]["scene_key"]: "images/s__base.webp"}))

    bp = [
        {
            "scene_key": "star_scene",
            "domain_mirror": "mirror_coco_tabletop",
            "aspect": "1:1",
            "base_prompt": "A glossy red apple and terracotta mug on an oak table.",
            "base_scenedoc": "see: a glossy red apple and terracotta mug",
            "edits": [
                {
                    "op_id": "rem_apple",
                    "op_type": "spatial_remove",
                    "target_entity": "the glossy red apple",
                    "expected_region": "center",
                    "instruction": "Remove ONLY the glossy red apple.",
                    "scenedoc_delta": {"facet": "LAYOUT", "field": "object_remove", "entity": "glossy red apple", "to": "removed"},
                },
                {
                    "op_id": "style_mug",
                    "op_type": "style_spectrum",
                    "target_entity": "terracotta mug",
                    "expected_region": "tabletop_left",
                    "instruction": "Change ONLY the terracotta mug into blue glass.",
                    "scenedoc_delta": {"facet": "OPTICS", "field": "object_material", "entity": "mug", "to": "blue glass"},
                },
            ],
        }
    ]

    # Run 1 (reusing base): same-source batch executes with 1 image, inline retry recovers rem_apple!
    s1 = res.run(
        seed_source="inline",
        custom_blueprints=bp,
        reuse_base_from_tag="RE_prev",
        depth_model_id=None,
        edit_batch_size=2,
        max_retries=1,
        reuse_pipeline_cache=True,
        out_dir=str(tmp_path),
        do_ship=False,
        tag="RE_star_1",
    )
    assert s1["edits_passed"] == 2 and s1["edits_total"] == 2
    assert s1["edits_retried"] == 1 and s1["edits_recovered_by_retry"] == 1
    assert any(c[0] == "batch" and c[1] == 1 for c in edit_calls), edit_calls

    recs = [json.loads(ln) for ln in (tmp_path / "RE_star_1" / "records.jsonl").read_text().splitlines() if ln.strip()]
    ed0 = recs[0]["edits"][0]
    assert ed0["edit_family"] == "spatial" and ed0["edit_subtask"] == "spatial_remove"
    assert "glossy red apple" in ed0["avoid_terms"]
    assert ed0["retry_count"] == 1
    assert len(ed0["edit_bbox"]) == 4 and ed0["diff_l1"] > 0

    # Run 2 (consecutive reuse_base_from_tag): MUST hit pipeline cache -> load_count["edit"] stays 1!
    res.run(
        seed_source="inline",
        custom_blueprints=bp,
        reuse_base_from_tag="RE_prev",
        depth_model_id=None,
        edit_batch_size=2,
        max_retries=1,
        reuse_pipeline_cache=True,
        out_dir=str(tmp_path),
        do_ship=False,
        tag="RE_star_2",
    )
    assert load_count["edit"] == 1, f"Expected pipeline cache hit (1 load), got {load_count['edit']}"
    res.clear_pipeline_cache()


def test_auto_vram_batch_sizes_and_warning_free_edit_kwargs():
    # Auto-VRAM batch sizing tiers
    assert res._select_default_batch_sizes(95.6, quant="bf16") == (4, 3)
    assert res._select_default_batch_sizes(80.0, quant="bf16") == (2, 2)
    assert res._select_default_batch_sizes(80.0, quant="fp8") == (4, 2)
    assert res._select_default_batch_sizes(48.0, quant="bf16") == (1, 1)

    base_im = _textured_base(128, 128)
    # Non-guidance-distilled Lightning edit (true_cfg_scale=1.0, guidance_scale=1.0): MUST omit negative_prompt & guidance_scale!
    plain_pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(config=types.SimpleNamespace(guidance_embeds=False)))
    kw_lightning = res._build_edit_call_kwargs(
        plain_pipe,
        img_arg=[base_im],
        prompt_arg="Change mug to blue.",
        batch_size=1,
        bw=128,
        bh=128,
        edit_accepts_wh=True,
        edit_steps=8,
        edit_true_cfg=1.0,
        edit_guidance_scale=1.0,
        edit_negative_prompt=" ",
        generator=None,
    )
    assert "negative_prompt" not in kw_lightning
    assert "guidance_scale" not in kw_lightning
    assert kw_lightning["true_cfg_scale"] == 1.0

    # Full-CFG edit (true_cfg_scale=4.0) + guidance-distilled model: MUST forward both!
    distilled_pipe = types.SimpleNamespace(transformer=types.SimpleNamespace(config=types.SimpleNamespace(guidance_embeds=True)))
    kw_cfg = res._build_edit_call_kwargs(
        distilled_pipe,
        img_arg=[[base_im]] * 3,
        prompt_arg=["p1", "p2", "p3"],
        batch_size=3,
        bw=128,
        bh=128,
        edit_accepts_wh=True,
        edit_steps=20,
        edit_true_cfg=4.0,
        edit_guidance_scale=1.0,
        edit_negative_prompt="blurry",
        generator=None,
    )
    assert kw_cfg["negative_prompt"] == ["blurry", "blurry", "blurry"]
    assert kw_cfg["guidance_scale"] == 1.0


def test_same_source_batch_caches_nested_layout_after_single_list_rejects():
    base_im = _textured_base(128, 128)
    good_a = _with_patch(base_im, box=(0.2, 0.2, 0.5, 0.5), color=(230, 50, 40))
    good_b = _with_patch(base_im, box=(0.5, 0.5, 0.8, 0.8), color=(40, 190, 230))
    seen_shapes = []

    class _FakeGen:
        def __init__(self, device="cpu"):
            self.seed = 0

        def manual_seed(self, s):
            self.seed = int(s)
            return self

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        Generator=_FakeGen,
        inference_mode=contextlib.nullcontext,
    )

    class NestedOnlyPipe:
        def __call__(self, image, prompt, **kw):
            assert "negative_prompt" not in kw and "guidance_scale" not in kw
            if isinstance(prompt, list):
                if len(image) == 1:
                    seen_shapes.append("single_list_fail")
                    raise ValueError("Cannot duplicate image of batch size 1 to 2 text prompts")
                seen_shapes.append("nested_list_ok")
                return types.SimpleNamespace(images=[good_a, good_b])
            seen_shapes.append("single_ref")
            return types.SimpleNamespace(images=[good_a])

    pipe = NestedOnlyPipe()
    # Call 1 probes single_list -> falls through to nested_list -> verifies independence -> caches nested_list!
    out1, ok1 = res._run_same_source_edit_batch(
        pipe, base_im=base_im, instructions=["a", "b"], seed_vals=[1, 2],
        bw=128, bh=128, edit_accepts_wh=False, edit_steps=8, edit_true_cfg=1.0,
        edit_guidance_scale=1.0, edit_negative_prompt=" ", allow_batched=True, torch_mod=fake_torch,
    )
    assert ok1 is True and len(out1) == 2
    assert getattr(pipe, "_re_same_src_img_mode") == "nested_list"

    # Call 2 jumps straight to cached nested_list without retrying single_list or running bleed ref again!
    seen_shapes.clear()
    out2, ok2 = res._run_same_source_edit_batch(
        pipe, base_im=base_im, instructions=["a", "b"], seed_vals=[3, 4],
        bw=128, bh=128, edit_accepts_wh=False, edit_steps=8, edit_true_cfg=1.0,
        edit_guidance_scale=1.0, edit_negative_prompt=" ", allow_batched=True, torch_mod=fake_torch,
    )
    assert ok2 is True and len(out2) == 2
    assert seen_shapes == ["nested_list_ok"]


def test_clear_pipeline_cache_evicts_to_cpu_and_place_oom_recovery():
    moved = []

    class FakePipe:
        def __init__(self, fail_cuda: bool = False):
            self.fail_cuda = fail_cuda
            self.offloaded = False

        def to(self, device=None, dtype=None):
            moved.append((device, dtype))
            if self.fail_cuda and device == "cuda":
                class OutOfMemoryError(RuntimeError):
                    pass
                raise OutOfMemoryError("CUDA out of memory")
            return self

        def enable_model_cpu_offload(self):
            self.offloaded = True

    res.clear_pipeline_cache()
    p_old = FakePipe()
    res._PIPELINE_CACHE["edit"] = (("k1",), p_old)
    res.clear_pipeline_cache()
    assert ("cpu", None) in moved, moved
    assert not res._PIPELINE_CACHE

    # On OOM during resident pipe.to('cuda'), _place_pipeline evicts to CPU and falls back to model CPU offload!
    moved.clear()
    p_oom = FakePipe(fail_cuda=True)
    res._place_pipeline(p_oom, "none")
    assert p_oom.offloaded is True
    assert any(d == "cpu" for d, _ in moved), moved


def test_load_reused_bases_local_first_and_parallel_https(tmp_path, monkeypatch):
    import io as _io
    import urllib.request
    import huggingface_hub

    # Prepare one local base in sibling tag folder and one remote base served via mocked HTTPS
    prev_dir = tmp_path / "RE_base_tag" / "images"
    prev_dir.mkdir(parents=True)
    im_local = _textured_base(64, 64)
    im_local.save(prev_dir / "sc_local__base.webp", format="WEBP", quality=90)

    im_remote = _textured_base(64, 64)
    buf = _io.BytesIO()
    im_remote.save(buf, format="WEBP", quality=90)
    remote_bytes = buf.getvalue()

    im_fb = _textured_base(64, 64)
    fb_path = tmp_path / "hub_cached_fb.webp"
    im_fb.save(fb_path, format="WEBP", quality=90)

    monkeypatch.setattr(res.hub, "token", lambda: "hf_test_tok")

    https_urls = []
    hub_calls = []

    class _FakeResp:
        def __init__(self, content: bytes):
            self._content = content

        def read(self):
            return self._content

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        https_urls.append(url)
        if "sc_remote__base.webp" in url:
            return _FakeResp(remote_bytes)
        raise RuntimeError("simulated HTTP 503")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, filename, **kw: (hub_calls.append(filename), str(fb_path))[1],
    )

    run_dir = tmp_path / "RE_star_tag"
    bps = [
        {"scene_key": "sc_local"},
        {"scene_key": "sc_remote"},
        {"scene_key": "sc_fallback"},
    ]
    ims, rels = res._load_reused_bases(
        bps,
        reuse_base_from_tag="RE_base_tag",
        out_repo="AbstractPhil/qwen-image-edit-extractions-prep",
        repo_type="dataset",
        out_prefix="extractions/relational_edit_v1",
        run_dir=run_dir,
        webp_quality=90,
        max_workers=4,
    )
    assert set(ims.keys()) == {"sc_local", "sc_remote", "sc_fallback"}
    assert rels["sc_local"] == "images/sc_local__base.webp"
    assert (run_dir / "images/sc_local__base.webp").is_file()
    assert (run_dir / "images/sc_remote__base.webp").read_bytes() == remote_bytes
    assert (run_dir / "images/sc_fallback__base.webp").is_file()
    # Local file must NOT hit HTTPS or hf_hub_download; remote file must NOT hit hf_hub_download!
    assert not any("sc_local" in u for u in https_urls)
    assert any("sc_remote" in u for u in https_urls)
    assert len(hub_calls) == 1 and "sc_fallback" in hub_calls[0]
