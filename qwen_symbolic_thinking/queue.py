"""A lane works through a queue of runs kept on the Hub, so a card runs unattended and new runs can be added while it works.

    from qwen_symbolic_thinking.queue import run_queue
    run_queue("lane1")

The queue is runs/queue_<lane>.json in the project repo: a list of specs, each {"name", "kind": "train" | "synth" |
"throughput" | "extract" | "pe" | "screen" | "tool", ...}. A train spec trains (its "train" keys go to train.run) and then screens the adapter (its "screen" keys go
to screen.run, with the trained model's forms by default; "screen": false runs no screen, and with "do_ship": false among its
"train" keys such a run leaves nothing on the Hub but its marker, which holds the training's summary). A synth spec generates synthetic items (synth.generate). A
throughput spec measures rows an hour by batch size (screen.throughput, with an adapter when given). An extract spec writes
whole rows for a manifest's pictures with the trained model (extract.run; its "extract" keys). A pe spec has one of the Qwen-Image 2.1
prompt enhancers read a manifest's pictures or rewrite the seeds' prompts (pe.run; its "pe" keys). A screen spec screens a model, with
an adapter when given, without training (screen.run; its "screen" keys: models, adapter, forms, ...). A tool spec runs a diagnostic of
the tools package by name ({"module": <name under tools/>, "args": {...}}; its run() takes the args, the run's name as tag and the
repo, and its result goes into the marker). A train spec may name runs
under "after": extract specs and tool specs (such as the read of how far the adapter moved the model, tools.keep_read) run as soon as
its screen ends, each reading the adapter it trained (the project repo, <path_in_repo>/final) with the trained model, so a card can
train, screen and take the held-out reads unattended. Each run
leaves runs/done/<name>.json on the Hub (started, then done or failed, with the summaries); a spec whose marker exists is
skipped unless it says "retry", or unless it is a resumable train spec ("train": {"resume": true}) or checkpointed tool
spec ("tool": {"args": {"resume_from_hub": true, "checkpoint_every": N}}) whose marker still says started (its machine ended
mid-run; it continues from its saved state, resume.py or Hub chunk checkpoints). A spec may say "waits_for": [paths in the project repo]; until they all exist it waits, unmarked,
and the lane runs nothing past it (two lanes can share one build this way). When the queue is empty the lane waits for new specs,
polling every minute, and leaves after idle_minutes without any.

A failed run leaves a marker that says failed, and the lane goes on to the next spec. Two keys (from 0.1.68) let a run's result
hold others back:
- "stop_if" on a train spec, {"steady_s_per_step": x, "peak_gb": y, "after_step": n}: once the training ends, its steady pace
  (the seconds a step over the steps after step n, read from its own step log) and its peak GPU memory are compared with the
  limits; past either, the run's marker says failed, with the reason in plain words, and its screen and reads do not run (the
  smoke that measures a long training before it starts carries it).
- "waits_for_runs": [names of other runs]: the spec starts only once every named run's marker says done. While one has no
  marker yet, or says started, the spec waits as it would for its "waits_for" paths; once one says failed, the spec is held back
  for good (never started, never marked) and the lane goes on with the specs that do not wait for that run. It starts once that
  run's marker says done (the run run again and passed), or once its "waits_for_runs" names the run that replaces it.
A spec without these keys runs as before."""
from __future__ import annotations

import json
import os
import socket
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

from . import REPO, __version__
from .hub import token, transient, with_retries

DEFAULT_SCREEN = {"inputs": "hub:screens/inputs/screen_v1.json", "forms": ("full", "short", "spec_full"), "batch": 4,
                  "max_new_tokens": 700}


def _fresh(path_in_repo: str, repo: str, repo_type: str = "model"):
    """A JSON file of the queue repo read fresh, or None when it is not there (the Hub's passing faults are waited out
    first, so a rate limit is not read as an empty queue)."""
    from huggingface_hub import hf_hub_download
    try:
        local = with_retries(lambda: hf_hub_download(repo, path_in_repo, repo_type=repo_type, token=token(), force_download=True),
                             f"read {path_in_repo}")
    except Exception:
        return None
    with open(local, encoding="utf-8") as fh:
        return json.load(fh)


def _repo_files(repo: str, repo_type: str = "model") -> set:
    """The queue repo's file list (the Hub's passing faults waited out: hub.with_retries)."""
    from huggingface_hub import HfApi
    if repo_type == "model":
        return set(with_retries(lambda: HfApi(token=token()).list_repo_files(repo), "list the repo's files"))
    return set(with_retries(lambda: HfApi(token=token()).list_repo_files(repo, repo_type=repo_type), "list the repo's files"))


def _markers(repo: str, files=None, repo_type: str = "model") -> dict:
    if files is None:
        files = _repo_files(repo) if repo_type == "model" else _repo_files(repo, repo_type=repo_type)
    return {f[len("runs/done/"):-5]: f for f in files if f.startswith("runs/done/") and f.endswith(".json")}


def missing_inputs(spec: dict, files) -> list:
    """The queue-repo paths a spec waits for that are not there yet: its "waits_for", a list of paths such as the training set
    another lane builds. A spec with one missing stays in the queue unmarked (its name is not burnt) until they all exist."""
    return [p for p in spec.get("waits_for") or [] if str(p).strip("/") not in files]


def _mark(name: str, payload: dict, repo: str, out_dir: str, repo_type: str = "model") -> None:
    from huggingface_hub import HfApi
    os.makedirs(out_dir, exist_ok=True)
    local = os.path.join(out_dir, f"{name}.json")
    with open(local, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, default=str)
    try:
        with_retries(lambda: HfApi(token=token()).upload_file(path_or_fileobj=local, path_in_repo=f"runs/done/{name}.json", repo_id=repo,
                                                              repo_type=repo_type, commit_message=f"run {name}: {payload.get('status')}"),
                     f"marker {name}")
    except Exception as e:      # a marker that cannot be written never stops the lane; the local copy stays in out_dir
        print(f"  marker upload gave up ({type(e).__name__}: {str(e)[:120]}); the marker stays in {local}", flush=True)


def steady_pace(log: list, after_step: int) -> dict | None:
    """The seconds a step of a training after step `after_step`, from its own step log (train.progress's records: the step and
    the seconds spent at each log step): from the last record at or before after_step (or the first record, when none is) to the
    last record. None when no step was logged past that start."""
    recs = [r for r in log or [] if isinstance(r, dict) and r.get("step") is not None and r.get("spent_s") is not None]
    if not recs:
        return None
    before = [r for r in recs if r["step"] <= after_step]
    start, end = (before[-1] if before else recs[0]), recs[-1]
    if end["step"] <= start["step"]:
        return None
    return {"from_step": int(start["step"]), "to_step": int(end["step"]),
            "s_per_step": round((float(end["spent_s"]) - float(start["spent_s"])) / (end["step"] - start["step"]), 3)}


def smoke_verdict(log: list, peak_gb, stop_if: dict) -> dict:
    """A finished training read against its "stop_if" limits: {"passed", "steady_s_per_step", "from_step", "to_step", "peak_gb",
    "limits", "reason"}. Past the pace limit (or a pace that cannot be read) or past the peak limit it fails, and the reason says
    so in plain words. A peak that was not measured (no GPU) is not held against it."""
    after = int(stop_if.get("after_step") or 0)
    pace_limit, peak_limit = stop_if.get("steady_s_per_step"), stop_if.get("peak_gb")
    pace = steady_pace(log, after)
    why = []
    if pace_limit is not None:
        if pace is None:
            why.append(f"its steady pace could not be read (no step was logged after step {after})")
        elif pace["s_per_step"] > float(pace_limit):
            why.append(f"its steady pace was {pace['s_per_step']} s a step (steps {pace['from_step'] + 1}-{pace['to_step']}), "
                       f"above its limit of {pace_limit} s a step")
    if peak_limit is not None and peak_gb is not None and float(peak_gb) > float(peak_limit):
        why.append(f"its peak GPU memory was {peak_gb} GB, above its limit of {peak_limit} GB")
    return {"passed": not why, "steady_s_per_step": pace["s_per_step"] if pace else None,
            "from_step": pace["from_step"] if pace else None, "to_step": pace["to_step"] if pace else None, "peak_gb": peak_gb,
            "limits": dict(stop_if),
            "reason": None if not why else ("stopped by its limits: " + "; and ".join(why) + ". The runs that wait for it "
                                            "(waits_for_runs) do not start unless it is run again and passes.")}


def _parse_iso_utc(value) -> float | None:
    """Parse an ISO-8601 UTC timestamp string (with Z or +00:00) into POSIX seconds, or None if invalid."""
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def marker_age_seconds(marker: dict | None, now: float | None = None) -> float | None:
    """Seconds since a marker's latest heartbeat (or started timestamp), or None if unavailable."""
    if not isinstance(marker, dict):
        return None
    ts = _parse_iso_utc(marker.get("heartbeat")) or _parse_iso_utc(marker.get("started"))
    if ts is None:
        return None
    cur = time.time() if now is None else float(now)
    return max(0.0, cur - ts)


def is_stale_started(marker: dict | None, stale_minutes: float | None, now: float | None = None) -> bool:
    """True when a marker is still `status == 'started'` and its lease expired or age >= stale_minutes."""
    if not isinstance(marker, dict) or marker.get("status") != "started":
        return False
    cur = time.time() if now is None else float(now)
    exp = _parse_iso_utc(marker.get("lease_expires_at"))
    if exp is not None and cur >= exp:
        return True
    if stale_minutes is None:
        return False
    age = marker_age_seconds(marker, now=cur)
    return age is not None and age >= float(stale_minutes) * 60.0


def _started_payload(spec: dict, lane: str, started: str, lease_ttl_s: float | None = None) -> dict:
    payload = {
        "status": "started",
        "lane": lane,
        "started": started,
        "heartbeat": started,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "spec": spec,
    }
    if lease_ttl_s is not None and lease_ttl_s > 0:
        dt_start = datetime.fromisoformat(started)
        payload["lease_ttl_s"] = int(lease_ttl_s)
        payload["lease_expires_at"] = (dt_start + timedelta(seconds=float(lease_ttl_s))).isoformat(timespec="seconds")
    return payload


class _MarkerHeartbeat:
    """Best-effort daemon thread refreshing `heartbeat` on an active `started` marker without blocking the GPU."""

    def __init__(self, name: str, base_payload: dict, repo: str, out_dir: str, repo_type: str,
                 interval_s: float, lease_ttl_s: float | None = None):
        self._name = name
        self._base = dict(base_payload)
        self._repo = repo
        self._out_dir = out_dir
        self._repo_type = repo_type
        self._interval_s = max(1.0, float(interval_s))
        self._lease_ttl_s = lease_ttl_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"qst-hb-{name[:24]}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.isoformat(timespec="seconds")
            payload = dict(self._base)
            payload["heartbeat"] = now_iso
            if self._lease_ttl_s is not None and self._lease_ttl_s > 0:
                payload["lease_ttl_s"] = int(self._lease_ttl_s)
                payload["lease_expires_at"] = (now_dt + timedelta(seconds=float(self._lease_ttl_s))).isoformat(timespec="seconds")
            try:
                if self._repo_type == "model":
                    _mark(self._name, payload, self._repo, self._out_dir)
                else:
                    _mark(self._name, payload, self._repo, self._out_dir, repo_type=self._repo_type)
            except Exception:
                pass


def run_spec(spec: dict, lane: str, repo: str, out_dir: str, repo_type: str = "model",
             heartbeat_s: float | None = None, lease_ttl_s: float | None = None) -> dict:
    name = spec["name"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start_payload = _started_payload(spec, lane, started, lease_ttl_s=lease_ttl_s)
    if repo_type == "model":
        _mark(name, start_payload, repo, out_dir)
    else:
        _mark(name, start_payload, repo, out_dir, repo_type=repo_type)
    hb = None
    if heartbeat_s is not None and float(heartbeat_s) > 0:
        hb = _MarkerHeartbeat(name, start_payload, repo, out_dir, repo_type, float(heartbeat_s), lease_ttl_s=lease_ttl_s)
        hb.start()
    try:
        result = {"status": "done", "lane": lane, "started": started, "spec": spec}
        if spec["kind"] == "train":
            from . import screen, train
            t = train.run(**spec["train"], tag=name, repo=repo)
            result["train"] = {k: v for k, v in t.items() if k not in ("log", "env")}
            if spec.get("stop_if"):                  # a smoke's limits: past them the run fails and its waiters stay held back
                result["stop"] = smoke_verdict(t.get("log") or [], t.get("peak_gpu_gb"), spec["stop_if"])
                if not result["stop"]["passed"]:
                    result["status"], result["error"] = "failed", result["stop"]["reason"]
                    result["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    return result
            if spec.get("screen") is False:          # "screen": false: no screen (a smoke run that measures the training only)
                result["screen"] = None
                result["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                return result
            s = dict(DEFAULT_SCREEN, **spec.get("screen", {}))
            s["forms"] = tuple(s["forms"])
            s.setdefault("system", spec["train"].get("system"))     # an arm trained with a system prompt is screened with it
            for key in ("trust_remote_code", "revision", "image_settings", "keys"):   # an arm is screened on its own code, picture budget and keys
                if spec["train"].get(key) is not None:
                    s.setdefault(key, spec["train"][key])
            if t.get("full"):                                        # a full fine-tune: the trained folder is the model
                result["screen"] = screen.run(models=[t["adapter_dir"]], tag=name, repo=repo, **s)
            else:
                result["screen"] = screen.run(models=[spec["train"].get("model_id", "Qwen/Qwen3.5-9B")], adapter=t["adapter_dir"], tag=name, repo=repo, **s)
        elif spec["kind"] == "synth":
            from . import synth
            s = synth.generate(**spec["synth"], tag=name, repo=repo)
            result["synth"] = {k: v for k, v in s.items() if k != "env"}
        elif spec["kind"] == "throughput":
            from . import screen
            t = dict(spec["throughput"])
            if "batches" in t:
                t["batches"] = tuple(t["batches"])
            result["throughput"] = screen.throughput(**t, tag=name, repo=repo)
        elif spec["kind"] == "extract":
            from . import extract
            x = dict(spec["extract"])
            for key in ("sources", "exclude", "helpers"):
                if key in x and x[key] is not None:
                    x[key] = tuple(x[key])
            result["extract"] = {k: v for k, v in extract.run(**x, tag=name).items() if k not in ("env", "library_notes")}
        elif spec["kind"] == "screen":
            from . import screen
            s = dict(DEFAULT_SCREEN, **spec["screen"])
            s["forms"] = tuple(s["forms"])
            s.setdefault("models", ["Qwen/Qwen3.5-9B"])
            result["screen"] = screen.run(tag=name, repo=repo, **s)
        elif spec["kind"] == "pe":
            from . import pe
            p = dict(spec["pe"])
            for key in ("sources", "exclude"):
                if key in p and p[key] is not None:
                    p[key] = tuple(p[key])
            result["pe"] = {k: v for k, v in pe.run(**p, tag=name).items() if k not in ("env", "library_notes")}
        elif spec["kind"] == "tool":      # a diagnostic of the tools package: {"module": <name under tools/>, "args": {...}}
            from importlib import import_module
            t = spec["tool"]
            module = import_module(f".tools.{t['module']}", package=__package__)
            result["tool"] = module.run(**t.get("args", {}), tag=name, repo=repo)
        else:
            raise ValueError(f"unknown kind {spec['kind']!r}")
        result["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return result
    finally:
        if hb is not None:
            hb.stop()


def after_specs(spec: dict, path_in_repo: str, repo: str = REPO) -> list:
    """The runs a train spec names under "after", made whole: each an extract spec or a tool spec reading what the training
    shipped, with its system prompt when it had one (an extract run): for a LoRA, adapter = the project repo and
    adapter_subfolder = <path_in_repo>/final on the model it trained; for a full fine-tune (rank 0), model_id =
    hub:<path_in_repo>/final and no adapter. For a tool run the keys go into its "args" (model_id, adapter, adapter_subfolder:
    the read of how far an adapter moved the model, tools.keep_read, takes them). A key the entry sets itself is kept. Only
    extract and tool runs may follow a training."""
    out = []
    train = spec.get("train") or {}
    full = train.get("rank", 32) == 0
    final = f"{path_in_repo.strip('/')}/final"

    def fill(x: dict) -> dict:
        if full:
            x.setdefault("model_id", f"hub:{final}")
            x.setdefault("adapter", None)
        else:
            x.setdefault("model_id", train.get("model_id", "Qwen/Qwen3.5-9B"))
            x.setdefault("adapter", repo)
            x.setdefault("adapter_subfolder", final)
        return x

    for entry in spec.get("after") or []:
        kind = entry.get("kind")
        if kind == "extract":
            x = fill(dict(entry["extract"]))
            for key in ("system", "trust_remote_code", "revision", "image_settings"):
                if train.get(key) is not None:
                    x.setdefault(key, train[key])
            out.append({**entry, "extract": x})
        elif kind == "tool":
            t = dict(entry["tool"])
            t["args"] = fill(dict(t.get("args") or {}))
            out.append({**entry, "tool": t})
        else:
            raise ValueError(f"after {entry.get('name')!r}: only extract and tool runs follow a training, not {kind!r}")
    return out


def _version(text: str) -> tuple:
    return tuple(int(x) for x in str(text).strip().lstrip("v").split(".")[:3])


def runnable_here(spec: dict) -> bool:
    """Whether this lane can run a spec: one that says it "needs" a newer package version, or a transformers release this lane
    does not have (transformers_fits), is left in the queue for a lane that has it (no marker is written, so nothing is burnt)."""
    needs = spec.get("needs")
    try:
        fits = needs is None or _version(needs) <= _version(__version__)
    except ValueError:
        fits = True
    return fits and transformers_fits(spec)


def _transformers_version() -> str:
    try:
        from importlib.metadata import version
        return version("transformers")
    except Exception:
        return ""


def transformers_fits(spec: dict, installed: str | None = None) -> bool:
    """Whether the installed transformers (or installed, when given) fits a spec's "transformers" requirement, a version
    specifier: "==4.57.6" for the families whose repository code was built on that release (see family). A spec without one
    runs on transformers 5 or later, so a lane installed on the older release takes only the runs that ask for it. Without
    transformers installed, or with a specifier that does not parse, nothing holds the spec back."""
    installed = installed or _transformers_version()
    if not installed:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        return SpecifierSet(spec.get("transformers") or ">=5").contains(installed, prereleases=True)
    except Exception:
        return True


def _make_poll_reader(repo_type: str, poll_cache: dict, done_cache: dict, base_read=None):
    """Build a 2-arg marker reader coalescing duplicate fetches within a poll and caching immutable `done` markers."""
    def _read(path_in_repo: str, r: str):
        if path_in_repo in done_cache:
            return done_cache[path_in_repo]
        if path_in_repo in poll_cache:
            return poll_cache[path_in_repo]
        if base_read is not None:
            marker = base_read(path_in_repo, r)
        elif repo_type == "model":
            marker = _fresh(path_in_repo, r)
        else:
            marker = _fresh(path_in_repo, r, repo_type=repo_type)
        poll_cache[path_in_repo] = marker
        if isinstance(marker, dict) and marker.get("status") == "done":
            done_cache[path_in_repo] = marker
        return marker
    return _read


def resumes(spec: dict, repo: str, read=None, repo_type: str = "model",
            stale_started_minutes: float | None = None, reclaim_stale: bool = False,
            now: float | None = None) -> bool:
    """Whether a train spec with resume on ("train": {"resume": true}), a resumable tool spec
    ("tool": {"args": {"resume_from_hub": true, "checkpoint_every": N}}), or (when reclaim_stale=True
    and stale_started_minutes is set) ANY spec with an expired/stale `started` lease runs again although
    it has a marker. read: the marker reader (queue._fresh, looked up at the call)."""
    kind = spec.get("kind")
    if kind == "train":
        can_resume = bool((spec.get("train") or {}).get("resume"))
    elif kind == "tool":
        t_args = (spec.get("tool") or {}).get("args") or {}
        can_resume = bool(t_args.get("resume_from_hub") and t_args.get("checkpoint_every"))
    else:
        can_resume = False
    check_stale = bool(reclaim_stale and stale_started_minutes is not None)
    if not can_resume and not check_stale:
        return False
    if read is not None or repo_type == "model":
        marker = (read or _fresh)(f"runs/done/{spec['name']}.json", repo)
    else:
        marker = _fresh(f"runs/done/{spec['name']}.json", repo, repo_type=repo_type)
    if not isinstance(marker, dict) or marker.get("status") != "started":
        return False
    if can_resume:
        return True
    return is_stale_started(marker, stale_started_minutes, now=now)


def run_states(spec: dict, markers: dict, repo: str, outcomes: dict | None = None, read=None, repo_type: str = "model") -> dict:
    """The state of each run a spec waits for ("waits_for_runs"): "done", "failed", "started", or None (no marker yet, or one
    that could not be read this poll). A run this lane ran in this process is read from outcomes; another from its marker (read:
    the marker reader, queue._fresh, looked up at the call); a run without a marker is not fetched."""
    out = {}
    for name in spec.get("waits_for_runs") or []:
        if outcomes and name in outcomes:
            out[name] = outcomes[name]
        elif name in markers:
            if read is not None or repo_type == "model":
                marker = (read or _fresh)(f"runs/done/{name}.json", repo)
            else:
                marker = _fresh(f"runs/done/{name}.json", repo, repo_type=repo_type)
            out[name] = marker.get("status") if isinstance(marker, dict) else None
        else:
            out[name] = None
    return out


def _run_marked(spec: dict, lane: str, repo: str, out_dir: str, repo_type: str = "model",
                heartbeat_s: float | None = None, lease_ttl_s: float | None = None) -> dict:
    """One spec, start to marker: started, then done (with the summaries) or failed (with the error)."""
    print(f"\n[{lane}] == {spec['name']} ({spec['kind']}) at {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC", flush=True)
    try:
        extra = {}
        if heartbeat_s is not None:
            extra["heartbeat_s"] = heartbeat_s
        if lease_ttl_s is not None:
            extra["lease_ttl_s"] = lease_ttl_s
        if repo_type == "model":
            result = run_spec(spec, lane, repo, out_dir, **extra)
        else:
            result = run_spec(spec, lane, repo, out_dir, repo_type=repo_type, **extra)
    except Exception as e:
        tb_tail = traceback.format_exc()[-3000:]
        result = {"status": "failed", "lane": lane, "spec": spec, "error": f"{type(e).__name__}: {str(e)[:500]}",
                  "traceback": tb_tail}
        print(f"[{lane}] FAILED {spec['name']}: {result['error']}", flush=True)
        # Release stack frames immediately so a failed GPU run never pins 40-55 GB of zombie tensors in VRAM!
        try:
            if e.__traceback__ is not None:
                traceback.clear_frames(e.__traceback__)
        except Exception:
            pass
        try:
            import gc as _gc
            _gc.collect()
            _gc.collect()
            import torch as _torch
            if _torch.cuda.is_available():
                _torch.cuda.synchronize()
                _torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        if result.get("status") == "failed":     # a run that judged its own result (a smoke past its limits)
            print(f"[{lane}] FAILED {spec['name']}: {result.get('error')}", flush=True)
    if repo_type == "model":
        _mark(spec["name"], result, repo, out_dir)
    else:
        _mark(spec["name"], result, repo, out_dir, repo_type=repo_type)
    return result


def _missing_for_spec(spec: dict, files, dep_states: dict, poll_cache: dict,
                      stale_started_minutes: float | None = None) -> list:
    missing = missing_inputs(spec, files)
    for n, st in dep_states.items():
        if st != "done":
            label = st or "none yet"
            if st == "started" and stale_started_minutes is not None:
                m = poll_cache.get(f"runs/done/{n}.json")
                if is_stale_started(m, stale_started_minutes):
                    age_m = (marker_age_seconds(m) or 0.0) / 60.0
                    label = f"started, STALE ~{age_m:.0f}m"
            missing.append(f"run {n} to finish done (its marker: {label})")
    return missing


def run_queue(lane: str, repo: str = REPO, out_dir: str = "/content/runs", idle_minutes: int = 45, poll_s: int = 60,
              wait_hours: float = 12.0, repo_type: str = "model", *,
              stale_started_minutes: float | None = None,
              reclaim_stale: bool = True,
              skip_blocked: bool = False,
              max_poll_s: int | None = None,
              heartbeat_s: float | None = None,
              low_water_warn: int = 0,
              keepalive_s: float = 0.0) -> list:
    """Work through runs/queue_<lane>.json until it is empty for idle_minutes; returns the names run.

    Hardened queue options (opt-in defaults preserve strict FIFO behavior for existing training lanes):
      - Coalesces duplicate marker fetches within each poll cycle and caches immutable `done` markers permanently.
      - `stale_started_minutes` (+ `reclaim_stale=True`): auto-reclaims abandoned `started` leases older than N minutes
        (e.g. after a Colab disconnect/restart) so dependent waves never deadlock forever.
      - `skip_blocked=True`: scans `todo` in queue order and runs the first unblocked spec instead of head-of-line
        blocking the GPU behind a single waiting spec.
      - `max_poll_s`: exponential wait backoff (1.5x per unchanged wait cycle, capped at `max_poll_s`) reducing HF Hub polling.
      - `heartbeat_s`: periodic best-effort `started` marker heartbeat while a spec executes.
      - `low_water_warn`: logs a clear low-water alert when runnable remaining specs <= N before hitting idle timeout.
      - `keepalive_s`: logs periodic UTC keepalive ticks during long wait/idle stretches.
    """
    ran, idle_since, wait_since, waited_on = [], None, None, None
    outcomes, told_held, done_cache = {}, set(), {}
    warned_low_water_count: int | None = None
    last_keepalive = time.time()
    wait_polls = 0
    lease_ttl_s = (float(stale_started_minutes) * 60.0) if (stale_started_minutes and stale_started_minutes > 0) else None

    while True:
        try:
            if repo_type == "model":
                specs = _fresh(f"runs/queue_{lane}.json", repo) or []
                files = _repo_files(repo)
            else:
                specs = _fresh(f"runs/queue_{lane}.json", repo, repo_type=repo_type) or []
                files = _repo_files(repo, repo_type=repo_type)
        except Exception as e:      # the Hub still not answering after with_retries' waits: poll again, never leave on it
            if not transient(e):
                raise
            print(f"[{lane}] the Hub is not answering ({type(e).__name__}); polling again in {poll_s} s", flush=True)
            time.sleep(poll_s)
            continue

        markers = _markers(repo, files) if repo_type == "model" else _markers(repo, files, repo_type=repo_type)
        poll_cache: dict = {}
        read_marker = _make_poll_reader(repo_type, poll_cache, done_cache)

        todo = []
        reclaimed_names = set()
        for s in specs:
            if not runnable_here(s):
                continue
            name = s["name"]
            if name not in markers or s.get("retry"):
                todo.append(s)
                continue
            if name in outcomes:
                # Completed or failed in this process; never re-reclaim on stale cache lag.
                continue
            if resumes(s, repo, read=read_marker, repo_type=repo_type,
                       stale_started_minutes=stale_started_minutes, reclaim_stale=reclaim_stale):
                m = poll_cache.get(f"runs/done/{name}.json")
                if stale_started_minutes is not None and reclaim_stale and is_stale_started(m, stale_started_minutes):
                    reclaimed_names.add(name)
                todo.append(s)

        kept, states = [], {}
        for s in todo:                   # a spec waiting for runs: held back for good once one of them failed
            if s.get("waits_for_runs"):
                states[s["name"]] = run_states(s, markers, repo, outcomes, read=read_marker, repo_type=repo_type)
                failed = [n for n, st in states[s["name"]].items() if st == "failed"]
                if failed:
                    if s["name"] not in told_held:
                        told_held.add(s["name"])
                        print(f"[{lane}] {s['name']} is held back and does not start: the run it waits for "
                              f"({', '.join(failed)}) failed; its marker says why", flush=True)
                    continue
            kept.append(s)
        todo = kept

        chosen = None
        blocked_info = []
        if todo:
            if skip_blocked:
                for cand in todo:
                    miss = _missing_for_spec(cand, files, states.get(cand["name"], {}), poll_cache, stale_started_minutes)
                    if not miss:
                        chosen = cand
                        break
                    blocked_info.append((cand["name"], miss))
            else:
                miss0 = _missing_for_spec(todo[0], files, states.get(todo[0]["name"], {}), poll_cache, stale_started_minutes)
                if not miss0:
                    chosen = todo[0]
                else:
                    blocked_info.append((todo[0]["name"], miss0))

        if todo and chosen is None:
            head_name, head_missing = blocked_info[0]
            if wait_since is None:
                wait_since = time.time()
                wait_polls = 0
            if waited_on != (head_name, head_missing):
                waited_on = (head_name, head_missing)
                wait_polls = 0
                extra_n = f" (+{len(blocked_info) - 1} other blocked)" if len(blocked_info) > 1 else ""
                print(f"[{lane}] {head_name} waits for {head_missing}{extra_n}", flush=True)
            now_t = time.time()
            if now_t - wait_since > wait_hours * 3600:
                print(f"[{lane}] {head_name} still waits for {head_missing} after {wait_hours} h; leaving", flush=True)
                return ran
            if keepalive_s > 0 and (now_t - last_keepalive) >= keepalive_s:
                last_keepalive = now_t
                print(f"[{lane}] keepalive {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC | "
                      f"waiting {(now_t - wait_since)/60:.1f}m on {head_name}", flush=True)
            sleep_s = poll_s
            if max_poll_s is not None and poll_s > 0:
                sleep_s = min(int(max_poll_s), int(round(poll_s * (1.5 ** min(wait_polls, 8)))))
            wait_polls += 1
            time.sleep(sleep_s)
            continue

        wait_since, waited_on, wait_polls = None, None, 0
        if not todo:
            now_t = time.time()
            if idle_since is None:
                idle_since = now_t
                print(f"[{lane}] queue empty; waiting up to {idle_minutes} min for new runs", flush=True)
            if now_t - idle_since > idle_minutes * 60:
                print(f"[{lane}] nothing new for {idle_minutes} min; leaving", flush=True)
                return ran
            if keepalive_s > 0 and (now_t - last_keepalive) >= keepalive_s:
                last_keepalive = now_t
                rem_m = max(0.0, idle_minutes - (now_t - idle_since) / 60.0)
                print(f"[{lane}] keepalive {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC | "
                      f"queue empty, {rem_m:.1f}m left before idle exit", flush=True)
            time.sleep(poll_s)
            continue

        idle_since = None
        spec = chosen
        if spec["name"] in reclaimed_names:
            m_old = poll_cache.get(f"runs/done/{spec['name']}.json") or {}
            age_m = (marker_age_seconds(m_old) or 0.0) / 60.0
            print(f"[{lane}] RECLAIMING stale started lease for {spec['name']} "
                  f"(age={age_m:.1f}m >= {stale_started_minutes}m, old_host={m_old.get('host', '?')})", flush=True)
        if low_water_warn > 0:
            runnable_left = sum(
                1 for cand in todo
                if not _missing_for_spec(cand, files, states.get(cand["name"], {}), poll_cache, stale_started_minutes)
            )
            if runnable_left <= low_water_warn and warned_low_water_count != runnable_left:
                warned_low_water_count = runnable_left
                print(f"[{lane}] LOW-WATER WARNING: only {runnable_left} unblocked spec(s) remaining in queue "
                      f"(<= {low_water_warn}); feed next wave soon to avoid idle timeout!", flush=True)
            elif runnable_left > low_water_warn:
                warned_low_water_count = None

        run_kw = {}
        if heartbeat_s is not None:
            run_kw["heartbeat_s"] = heartbeat_s
        if lease_ttl_s is not None:
            run_kw["lease_ttl_s"] = lease_ttl_s
        if repo_type == "model":
            result = _run_marked(spec, lane, repo, out_dir, **run_kw)
        else:
            result = _run_marked(spec, lane, repo, out_dir, repo_type=repo_type, **run_kw)
        ran.append(spec["name"])
        outcomes[spec["name"]] = result["status"]
        if result["status"] == "done":
            done_cache[f"runs/done/{spec['name']}.json"] = result
        last_keepalive = time.time()

        if result["status"] == "done" and spec["kind"] == "train" and spec.get("after"):
            try:
                markers = _markers(repo) if repo_type == "model" else _markers(repo, repo_type=repo_type)
            except Exception as e:  # a follow-up of a training just done has no marker unless retried by hand
                if not transient(e):
                    raise
                markers = {}
            for follow in after_specs(spec, result["train"]["path_in_repo"], repo):
                if follow["name"] in markers and not follow.get("retry"):
                    print(f"[{lane}] {follow['name']} already has a marker; skipped", flush=True)
                    continue
                if repo_type == "model":
                    res_f = _run_marked(follow, lane, repo, out_dir, **run_kw)
                else:
                    res_f = _run_marked(follow, lane, repo, out_dir, repo_type=repo_type, **run_kw)
                outcomes[follow["name"]] = res_f["status"]
                if res_f["status"] == "done":
                    done_cache[f"runs/done/{follow['name']}.json"] = res_f
                ran.append(follow["name"])


def inspect_queue(lane: str, repo: str = REPO, repo_type: str = "model",
                  stale_started_minutes: float = 90.0, low_water: int = 2,
                  read=None, list_files=None, now: float | None = None) -> dict:
    """Inspect a lane's queue & marker states in a single coalesced pass (zero duplicate Hub downloads)."""
    if list_files is not None:
        files = set(list_files(repo))
    else:
        files = _repo_files(repo) if repo_type == "model" else _repo_files(repo, repo_type=repo_type)
    if read is not None:
        specs = read(f"runs/queue_{lane}.json", repo) or []
    elif repo_type == "model":
        specs = _fresh(f"runs/queue_{lane}.json", repo) or []
    else:
        specs = _fresh(f"runs/queue_{lane}.json", repo, repo_type=repo_type) or []

    markers = _markers(repo, files) if repo_type == "model" else _markers(repo, files, repo_type=repo_type)
    poll_cache: dict = {}
    done_cache: dict = {}
    read_m = _make_poll_reader(repo_type, poll_cache, done_cache, base_read=read)

    rows = []
    counts = {"done": 0, "running": 0, "stale": 0, "failed": 0, "pending": 0, "blocked": 0, "held_failed_dep": 0}
    for s in specs:
        name = s["name"]
        m = read_m(f"runs/done/{name}.json", repo) if name in markers else None
        status = (m or {}).get("status")
        age_s = marker_age_seconds(m, now=now) if m else None
        age_m = (age_s / 60.0) if age_s is not None else None
        is_stale = is_stale_started(m, stale_started_minutes, now=now)
        dep_states = run_states(s, markers, repo, read=read_m, repo_type=repo_type) if s.get("waits_for_runs") else {}
        miss_files = missing_inputs(s, files)
        miss_deps = [n for n, st in dep_states.items() if st != "done"]
        failed_deps = [n for n, st in dep_states.items() if st == "failed"]

        if status == "done" and not s.get("retry"):
            state = "done"
        elif status == "failed" and not s.get("retry"):
            state = "failed"
        elif status == "started":
            state = "stale" if is_stale else "running"
        elif failed_deps:
            state = "held_failed_dep"
        elif miss_files or miss_deps:
            state = "blocked"
        else:
            state = "pending"
        counts[state] += 1
        rows.append({
            "name": name,
            "kind": s.get("kind"),
            "state": state,
            "marker_status": status,
            "age_min": round(age_m, 1) if age_m is not None else None,
            "host": (m or {}).get("host"),
            "missing_files": miss_files,
            "missing_deps": miss_deps,
            "failed_deps": failed_deps,
            "tool_summary": (m or {}).get("tool") if isinstance((m or {}).get("tool"), dict) else None,
            "error": (m or {}).get("error"),
        })

    runnable_now = counts["pending"] + counts["stale"]
    return {
        "lane": lane,
        "repo": repo,
        "repo_type": repo_type,
        "total_specs": len(specs),
        "counts": counts,
        "runnable_now": runnable_now,
        "low_water_alert": runnable_now <= int(low_water),
        "stale_specs": [r["name"] for r in rows if r["state"] == "stale"],
        "rows": rows,
    }


def reclaim_stale_markers(lane: str, repo: str = REPO, repo_type: str = "model",
                          stale_started_minutes: float = 90.0, *,
                          dry_run: bool = True, out_dir: str = "/tmp/qst_reclaim",
                          mark_status: str = "failed",
                          read=None, list_files=None, mark_fn=None, now: float | None = None) -> list[dict]:
    """Detect stale `started` markers in `lane` and (when dry_run=False) mark them failed so leases are freed cleanly."""
    info = inspect_queue(lane, repo=repo, repo_type=repo_type, stale_started_minutes=stale_started_minutes,
                         read=read, list_files=list_files, now=now)
    reclaimed = []
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in info["rows"]:
        if r["state"] != "stale":
            continue
        rec = {
            "name": r["name"],
            "age_min": r["age_min"],
            "old_host": r["host"],
            "action": "dry_run" if dry_run else f"marked_{mark_status}",
        }
        if not dry_run:
            payload = {
                "status": mark_status,
                "lane": lane,
                "reclaimed_at": now_iso,
                "error": f"reclaimed_stale_lease: marker stuck in started for {r['age_min']} min (threshold={stale_started_minutes} min)",
            }
            fn = mark_fn or _mark
            if mark_fn is not None or repo_type == "model":
                fn(r["name"], payload, repo, out_dir)
            else:
                fn(r["name"], payload, repo, out_dir, repo_type=repo_type)
        reclaimed.append(rec)
    return reclaimed


def append_specs_to_queue(lane: str, new_specs: list[dict], repo: str = REPO, repo_type: str = "model", *,
                          dry_run: bool = True, out_dir: str = "/tmp/qst_feed",
                          read=None, upload_fn=None) -> dict:
    """Validate, deduplicate, and safely append new specs to `runs/queue_<lane>.json`."""
    if read is not None:
        current = read(f"runs/queue_{lane}.json", repo) or []
    elif repo_type == "model":
        current = _fresh(f"runs/queue_{lane}.json", repo) or []
    else:
        current = _fresh(f"runs/queue_{lane}.json", repo, repo_type=repo_type) or []

    existing_names = {s["name"] for s in current if isinstance(s, dict) and s.get("name")}
    added, skipped = [], []
    for s in new_specs:
        if not isinstance(s, dict) or not s.get("name") or not s.get("kind"):
            raise ValueError(f"Invalid queue spec (requires dict with 'name' and 'kind'): {s!r}")
        if s["name"] in existing_names:
            skipped.append(s["name"])
            continue
        existing_names.add(s["name"])
        current.append(s)
        added.append(s["name"])

    if not dry_run and added:
        os.makedirs(out_dir, exist_ok=True)
        local = os.path.join(out_dir, f"queue_{lane}.json")
        with open(local, "w", encoding="utf-8") as fh:
            json.dump(current, fh, indent=2)
            fh.write("\n")
        if upload_fn is not None:
            upload_fn(local, f"runs/queue_{lane}.json", repo, repo_type)
        else:
            from huggingface_hub import HfApi
            with_retries(
                lambda: HfApi(token=token()).upload_file(
                    path_or_fileobj=local,
                    path_in_repo=f"runs/queue_{lane}.json",
                    repo_id=repo,
                    repo_type=repo_type,
                    commit_message=f"queue {lane}: append {len(added)} spec(s): {', '.join(added[:4])}",
                ),
                f"update queue_{lane}",
            )
    return {
        "lane": lane,
        "repo": repo,
        "dry_run": dry_run,
        "added": added,
        "skipped_existing": skipped,
        "total_after": len(current),
    }

