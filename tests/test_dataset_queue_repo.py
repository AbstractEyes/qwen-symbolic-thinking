"""Tests for dataset-repo queue & extraction marker routing (v0.1.84) and extraction notebooks."""
import json
import sys
import types
from pathlib import Path

import pytest

from qwen_symbolic_thinking import EXTRACTION_REPO, REPO, __version__, queue
from qwen_symbolic_thinking.tools import build_split, migrate_extraction_queue

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def test_version_and_extraction_repo_distinct_from_model_repo():
    assert __version__ == "0.1.95"
    assert EXTRACTION_REPO == "AbstractPhil/qwen-thinking-images"
    assert EXTRACTION_REPO != REPO


def test_queue_threads_dataset_repo_type_through_all_hub_calls(monkeypatch, tmp_path):
    calls = []
    fake_mod = types.ModuleType("qwen_symbolic_thinking.tools.fake_ds_tool")
    fake_mod.run = lambda **kw: {"ok": True, "repo": kw["repo"], "tag": kw["tag"]}
    monkeypatch.setitem(sys.modules, "qwen_symbolic_thinking.tools.fake_ds_tool", fake_mod)

    spec = {"name": "MD12_test", "kind": "tool", "tool": {"module": "fake_ds_tool", "args": {}}}
    queue_file = tmp_path / "queue.json"
    queue_file.write_text(json.dumps([spec]), encoding="utf-8")

    # Patch huggingface_hub calls inside queue helpers
    import huggingface_hub

    def fake_dl(repo_id, filename, repo_type="model", token=None, force_download=False):
        calls.append(("download", repo_id, filename, repo_type))
        if filename == "runs/queue_ds_lane.json":
            return str(queue_file)
        raise FileNotFoundError(filename)

    uploaded = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, repo_id, repo_type="model"):
            calls.append(("list", repo_id, repo_type))
            return [u[1] for u in uploaded]

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model", commit_message=""):
            calls.append(("upload", repo_id, path_in_repo, repo_type))
            uploaded.append((repo_id, path_in_repo, repo_type))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(queue.time, "sleep", lambda _s: None)

    ran = queue.run_queue(
        "ds_lane",
        repo=EXTRACTION_REPO,
        out_dir=str(tmp_path / "runs"),
        idle_minutes=0,
        poll_s=0,
        repo_type="dataset",
    )
    assert ran == ["MD12_test"]
    assert all(c[-1] == "dataset" for c in calls), calls
    assert uploaded == [
        (EXTRACTION_REPO, "runs/done/MD12_test.json", "dataset"),
        (EXTRACTION_REPO, "runs/done/MD12_test.json", "dataset"),
    ]


def test_migrate_collect_detects_in_flight_started_and_blocks_without_force():
    src_files = {
        "runs/queue_multi_domain_dual_v12.json",
        "runs/done/MD12_docci_train.json",
        "runs/done/MD12_ffhq_02.json",
        "runs/done/B_pictures_synth.json",
    }
    docs = {
        "runs/queue_multi_domain_dual_v12.json": [
            {"name": "MD12_docci_train", "kind": "tool"},
            {"name": "MD12_ffhq_02", "kind": "tool"},
        ],
        "runs/done/MD12_docci_train.json": {"status": "done"},
        "runs/done/MD12_ffhq_02.json": {"status": "started"},
    }
    paths, started = migrate_extraction_queue.collect_lane_paths(
        ["multi_domain_dual_v12"], src_files=src_files, read_json=docs.get
    )
    assert "runs/done/B_pictures_synth.json" not in paths
    assert set(paths) == {
        "runs/queue_multi_domain_dual_v12.json",
        "runs/done/MD12_docci_train.json",
        "runs/done/MD12_ffhq_02.json",
    }
    assert started == [("MD12_ffhq_02", "multi_domain_dual_v12")]


def test_extraction_notebooks_target_dataset_repo_and_v0185():
    for nb_name in (
        "commercial_highres_dual_lucia_v12_9b.ipynb",
        "multi_domain_dual_lucia_v12_9b.ipynb",
        "coco_gap_dual_gt_lucia_v12_9b.ipynb",
        "reextract_lucia_v12_9b.ipynb",
    ):
        nb = json.loads((NB_DIR / nb_name).read_text(encoding="utf-8"))
        src = "\n".join("".join(c.get("source") or []) for c in nb["cells"])
        assert "qwen-symbolic-thinking@v0.1.95" in src, nb_name
        assert "EXTRACTION_REPO" in src, nb_name
        assert 'QUEUE_REPO_TYPE = "dataset"' in src, nb_name
        assert "repo=QUEUE_REPO, repo_type=QUEUE_REPO_TYPE" in src, nb_name
        assert "run_queue(LANE, repo=REPO," not in src, nb_name


def test_relational_edit_notebook_valid_ast_and_prep_repo():
    import ast

    nb = json.loads((NB_DIR / "qwen_relational_edit_synth.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source") or []) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 3
    for i, code in enumerate(code_cells):
        ast.parse(code, filename=f"qwen_relational_edit_synth.ipynb#cell{i}")
    full_src = "\n".join(code_cells)
    assert "qwen-symbolic-thinking@v0.1.95" in full_src
    assert "PREP_DATASET_REPO" in full_src
    assert 'LANE = "relational_edit_v1"' in full_src
    assert 'QUEUE_REPO_TYPE = "dataset"' in full_src
    assert "QwenImageEditPlusPipeline" in full_src


def test_build_split_accepts_marker_repo_type():
    import inspect
    sig = inspect.signature(build_split.run)
    assert "marker_repo_type" in sig.parameters
