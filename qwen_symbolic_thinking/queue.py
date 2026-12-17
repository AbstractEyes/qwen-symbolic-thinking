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
import time
import traceback
from datetime import datetime, timezone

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


def run_spec(spec: dict, lane: str, repo: str, out_dir: str, repo_type: str = "model") -> dict:
    name = spec["name"]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if repo_type == "model":
        _mark(name, {"status": "started", "lane": lane, "started": started, "spec": spec}, repo, out_dir)
    else:
        _mark(name, {"status": "started", "lane": lane, "started": started, "spec": spec}, repo, out_dir, repo_type=repo_type)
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


def resumes(spec: dict, repo: str, read=None, repo_type: str = "model") -> bool:
    """Whether a train spec with resume on ("train": {"resume": true}) or a resumable tool spec
    ("tool": {"args": {"resume_from_hub": true, "checkpoint_every": N}}) runs again although it
    has a marker: its marker still says started, so the machine that ran it ended mid-run, and
    the run continues from its saved state (resume.py or Hub chunk checkpoints). A run still
    going on another machine has the same marker, so a lane's queue runs on one machine at a
    time. read: the marker reader (queue._fresh, looked up at the call)."""
    kind = spec.get("kind")
    if kind == "train":
        can_resume = bool((spec.get("train") or {}).get("resume"))
    elif kind == "tool":
        t_args = (spec.get("tool") or {}).get("args") or {}
        can_resume = bool(t_args.get("resume_from_hub") and t_args.get("checkpoint_every"))
    else:
        can_resume = False
    if not can_resume:
        return False
    if read is not None or repo_type == "model":
        marker = (read or _fresh)(f"runs/done/{spec['name']}.json", repo)
    else:
        marker = _fresh(f"runs/done/{spec['name']}.json", repo, repo_type=repo_type)
    return isinstance(marker, dict) and marker.get("status") == "started"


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


def _run_marked(spec: dict, lane: str, repo: str, out_dir: str, repo_type: str = "model") -> dict:
    """One spec, start to marker: started, then done (with the summaries) or failed (with the error)."""
    print(f"\n[{lane}] == {spec['name']} ({spec['kind']}) at {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC", flush=True)
    try:
        if repo_type == "model":
            result = run_spec(spec, lane, repo, out_dir)
        else:
            result = run_spec(spec, lane, repo, out_dir, repo_type=repo_type)
    except Exception as e:
        result = {"status": "failed", "lane": lane, "spec": spec, "error": f"{type(e).__name__}: {str(e)[:500]}",
                  "traceback": traceback.format_exc()[-3000:]}
        print(f"[{lane}] FAILED {spec['name']}: {result['error']}", flush=True)
    else:
        if result.get("status") == "failed":     # a run that judged its own result (a smoke past its limits)
            print(f"[{lane}] FAILED {spec['name']}: {result.get('error')}", flush=True)
    if repo_type == "model":
        _mark(spec["name"], result, repo, out_dir)
    else:
        _mark(spec["name"], result, repo, out_dir, repo_type=repo_type)
    return result


def run_queue(lane: str, repo: str = REPO, out_dir: str = "/content/runs", idle_minutes: int = 45, poll_s: int = 60,
              wait_hours: float = 12.0, repo_type: str = "model") -> list:
    """Work through runs/queue_<lane>.json until it is empty for idle_minutes; returns the names run. The specs run in queue
    order: when the next one waits for inputs another lane builds ("waits_for"), the lane polls for them for up to wait_hours,
    whatever idle_minutes says, and runs nothing past it meanwhile; a spec whose "waits_for_runs" names a run that failed is held
    back (never started, never marked) and the lane goes on with the rest. Pass repo_type="dataset" when the queue and its
    runs/done markers live in a dataset repo (such as AbstractPhil/qwen-thinking-images) rather than the text-model LoRA repo."""
    ran, idle_since, wait_since, waited_on = [], None, None, None
    outcomes, told_held = {}, set()      # the runs this process ran, by name: their status; the held-back specs already reported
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
        todo = [
            s for s in specs
            if (
                s["name"] not in markers
                or s.get("retry")
                or (resumes(s, repo) if repo_type == "model" else resumes(s, repo, repo_type=repo_type))
            )
            and runnable_here(s)
        ]
        kept, states = [], {}
        for s in todo:                   # a spec waiting for runs: held back for good once one of them failed
            if s.get("waits_for_runs"):
                if repo_type == "model":
                    states[s["name"]] = run_states(s, markers, repo, outcomes)
                else:
                    states[s["name"]] = run_states(s, markers, repo, outcomes, repo_type=repo_type)
                failed = [n for n, st in states[s["name"]].items() if st == "failed"]
                if failed:
                    if s["name"] not in told_held:
                        told_held.add(s["name"])
                        print(f"[{lane}] {s['name']} is held back and does not start: the run it waits for "
                              f"({', '.join(failed)}) failed; its marker says why", flush=True)
                    continue
            kept.append(s)
        todo = kept
        missing = missing_inputs(todo[0], files) if todo else []
        missing += [f"run {n} to finish done (its marker: {st or 'none yet'})"
                    for n, st in (states.get(todo[0]["name"], {}) if todo else {}).items() if st != "done"]
        if missing:
            if wait_since is None:
                wait_since = time.time()
            if waited_on != (todo[0]["name"], missing):
                waited_on = (todo[0]["name"], missing)
                print(f"[{lane}] {todo[0]['name']} waits for {missing}", flush=True)
            if time.time() - wait_since > wait_hours * 3600:
                print(f"[{lane}] {todo[0]['name']} still waits for {missing} after {wait_hours} h; leaving", flush=True)
                return ran
            time.sleep(poll_s)
            continue
        wait_since, waited_on = None, None
        if not todo:
            if idle_since is None:
                idle_since = time.time()
                print(f"[{lane}] queue empty; waiting up to {idle_minutes} min for new runs", flush=True)
            if time.time() - idle_since > idle_minutes * 60:
                print(f"[{lane}] nothing new for {idle_minutes} min; leaving", flush=True)
                return ran
            time.sleep(poll_s)
            continue
        idle_since = None
        spec = todo[0]
        result = _run_marked(spec, lane, repo, out_dir) if repo_type == "model" else _run_marked(spec, lane, repo, out_dir, repo_type=repo_type)
        ran.append(spec["name"])
        outcomes[spec["name"]] = result["status"]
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
                res_f = _run_marked(follow, lane, repo, out_dir) if repo_type == "model" else _run_marked(follow, lane, repo, out_dir, repo_type=repo_type)
                outcomes[follow["name"]] = res_f["status"]
                ran.append(follow["name"])
