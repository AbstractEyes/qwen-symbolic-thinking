"""Extraction: the trained model writes whole rows for the pictures of a manifest (the qwen-thinking-images list), each row
audited and shipped.

    from qwen_symbolic_thinking.extract import run
    run(manifest="hub:AbstractPhil/qwen-thinking-images/manifest_v1.jsonl", adapter="AbstractPhil/qwen3.5-9b-think-symbolic-image",
        per_source=250, tag="pilot")

A manifest row names its picture by a locator: a url (with fallbacks), a row of a parquet shard on the Hub (the image column),
a file on the Hub, a member of a zip on the Hub, or a keyed row of a Hub dataset split. Pictures are fetched in groups so a
shard or a zip is downloaded once. Each picture is asked for the whole row at the depth the manifest plans for it; the answer
is parsed, scored (chain.score, with the row's captions as the grounding hint when it has any) and audited the way the
synthetic rows were (form, depth, no definitions, no remarks, no stray lines; grounding gates only where captions exist)."""
from __future__ import annotations

import collections
import gc
import hashlib
import io
import json
import os
import threading
import time
import zipfile
from collections.abc import Mapping
from datetime import datetime, timezone

from . import __version__, chain, family, prompts
from .hub import token
from .screen import LIBRARY_NOTES, fast_path_note, generate, load_model, preflight
from .synth import audit

DEPTHS = {"quick": "simple", "closer": "medium", "long": "deep"}
CAPTION_KEYS_IGNORED = ("vlm_0.8b_json", "animetimm_json")      # structured JSON captions are not grounding text
MAX_SIDE = 1024          # a picture's longer side at most this many pixels before the processor (a 4,000 px portrait made batch 64 run out of memory)
HELPERS = {"caption": "Helper caption", "tags": "Helper tags"}   # the lines an extraction may add after the ask, in this order
TAGS_KEY = "animetimm_json"      # the booru tagger's structured caption, the source of the tags line


def load_manifest(manifest: str) -> list:
    """Rows of a manifest: a local jsonl path, hub:<repo>/<path> (a dataset repo), or repo:<path> (a file of the project repo,
    hub.REPO: the private twin when QST_REPO names it)."""
    if manifest.startswith("hub:"):
        from huggingface_hub import hf_hub_download
        parts = manifest[4:].split("/")
        manifest = hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]), repo_type="dataset", token=token())
    elif manifest.startswith("repo:"):
        from huggingface_hub import hf_hub_download
        from .hub import REPO
        manifest = hf_hub_download(REPO, manifest[5:], repo_type="model", token=token())
    with open(manifest, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def hint_of(row: dict) -> str:
    """The grounding text of a manifest row: every plain-text caption it carries, joined."""
    caps = row.get("captions") or {}
    return " ".join(str(v) for k, v in caps.items() if k not in CAPTION_KEYS_IGNORED and isinstance(v, str) and v.strip())


def tag_line(raw) -> str:
    """A structured caption (the booru tagger's JSON: subjects with their attributes, actions, setting) as one line,
    'girl (solo) · pants (blue) · jeans · doing: standing'; empty when there is none or it does not parse."""
    try:
        d = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ""
    if not isinstance(d, dict):
        return ""
    parts = []
    for sub in d.get("subjects") or []:
        if isinstance(sub, dict):
            name = str(sub.get("name") or "").strip()
            attrs = ", ".join(str(a).strip() for a in sub.get("attributes") or [] if str(a).strip())
            if name:
                parts.append(f"{name} ({attrs})" if attrs else name)
        elif str(sub).strip():
            parts.append(str(sub).strip())
    actions = [str(a).strip() for a in d.get("actions") or [] if str(a).strip()]
    if actions:
        parts.append("doing: " + ", ".join(actions))
    setting = str(d.get("setting") or "").strip()
    if setting and setting != "unknown":
        parts.append("setting: " + setting)
    return " · ".join(parts)


def helper_lines(row: dict, helpers: tuple) -> dict:
    """The helper lines a manifest row gives, {kind: text}, for the kinds asked that it has: 'caption' (its plain-text captions,
    as hint_of joins them) and 'tags' (the booru tagger's structured caption as one line)."""
    out = {}
    for kind in helpers:
        if kind not in HELPERS:
            raise ValueError(f"unknown helper {kind!r}: one of {sorted(HELPERS)}")
        text = hint_of(row) if kind == "caption" else tag_line((row.get("captions") or {}).get(TAGS_KEY))
        if text.strip():
            out[kind] = text.strip()
    return out


def with_helpers(ask: str, lines: dict) -> str:
    """The ask with the helper lines after it, one a line: 'Helper caption: ...', then 'Helper tags: ...'."""
    return ask + "".join(f"\n{HELPERS[k]}: {lines[k]}" for k in HELPERS if k in lines)


def row_depth(row: dict, depth_field: str = "depth_plan") -> str:
    """The chain depth ('simple', 'medium', 'deep') for a manifest row, read from depth_field (falling back to depth_plan)."""
    raw = row.get(depth_field) if depth_field else None
    if not raw:
        raw = row.get("depth_plan")
    return DEPTHS.get(raw, "medium")


def ask_for(row: dict, helpers: tuple | None = None, ask_suffix: str | None = None, depth_field: str = "depth_plan") -> str:
    """The ask one manifest row is given: the trained ask at the row's planned depth, then ask_suffix as written (a leading space
    continues the ask's line, a newline starts a line of its own), then the helper lines when helpers are asked for."""
    ask = prompts.full(row_depth(row, depth_field)) + (ask_suffix or "")
    return with_helpers(ask, helper_lines(row, helpers)) if helpers else ask


def bounded(im, max_side: int = MAX_SIDE):
    """The picture with its longer side at most max_side (in place when it is larger)."""
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return im


def _image_from_bytes(b: bytes, max_side: int = MAX_SIDE):
    from PIL import Image
    return bounded(Image.open(io.BytesIO(b)).convert("RGB"), max_side)


def _image_from_file(path: str, max_side: int = MAX_SIDE):
    """A picture file decoded the way its bytes would be (_image_from_bytes): opened, converted to RGB, bounded."""
    from PIL import Image
    with Image.open(path) as im:
        return bounded(im.convert("RGB"), max_side)


def _stored_name(cache_dir: str, key) -> str:
    """The path of a picture's file in the cache folder, named by its locator (key)."""
    name = "lazy_" + hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24] + ".img"
    return os.path.join(cache_dir, name)


class PictureStoreError(Exception):
    """A picture's file could not be written to the cache folder (a full disk, for example). Not a fault of the picture: the
    fetch stops here instead of dropping the picture, so a run never trains on a smaller set that nobody chose."""


def _write_file(path: str, b: bytes) -> None:
    """Write bytes to path through a .part file and os.replace, so a process killed mid-write leaves no partial file under the
    final name; a failed write leaves no .part file and raises PictureStoreError naming the path and the OS error."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.part"
    try:
        with open(tmp, "wb") as fh:
            fh.write(b)
        os.replace(tmp, path)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise PictureStoreError(f"could not write the picture file {path}: {e}") from e


def _stored(cache_dir: str, key, b: bytes) -> str:
    """The file holding a picture's bytes in the cache folder, named by its locator (key), written once; its path."""
    path = _stored_name(cache_dir, key)
    if not (os.path.isfile(path) and os.path.getsize(path) == len(b)):
        _write_file(path, b)
    return path


class LazyPictures(Mapping):
    """{sample_id: picture} whose pictures stay on disk: a value is decoded when it is read (the same chain as fetch_images'
    eager values: the stored bytes, Image.open, convert("RGB"), bounded), and a fresh copy comes back at every read. Rows that
    share a picture share its file. Membership and length read the files, never the pictures. many(ids) decodes several at once
    on a few threads (a batch's pictures)."""

    def __init__(self, max_side: int = MAX_SIDE, threads: int | None = None):
        self.paths, self.max_side = {}, max_side
        self.threads = threads or min(16, os.cpu_count() or 4)
        self._pool = None

    def __getitem__(self, key):
        return _image_from_file(self.paths[key], self.max_side)

    def __setitem__(self, key, path):
        if not isinstance(path, str):
            raise TypeError(f"a lazy picture is a file path, not {type(path).__name__}")
        self.paths[key] = path

    def __contains__(self, key):
        return key in self.paths

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)

    def update(self, other) -> None:
        """Take another lazy mapping's files, or a {sample_id: path} dict."""
        for k, v in (other.paths if isinstance(other, LazyPictures) else dict(other)).items():
            self[k] = v

    def many(self, keys) -> dict:
        """{key: picture} for the keys held (each decoded once), decoded on a few threads."""
        wanted = list(dict.fromkeys(k for k in keys if k in self.paths))
        if len(wanted) <= 1:
            return {k: self[k] for k in wanted}
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.threads)
        return dict(zip(wanted, self._pool.map(self.__getitem__, wanted)))

    def __getstate__(self):          # the thread pool does not travel (a copy, a worker process)
        state = dict(self.__dict__)
        state["_pool"] = None
        return state


def _fetch_url(urls: list, cache_path: str, max_side: int = MAX_SIDE):
    """The picture behind the first url that answers, or (None, why). The download is cached at cache_path (written whole, through
    a .part file); a cached file that does not decode (a write cut short) is removed and fetched again."""
    import requests
    if os.path.exists(cache_path):
        try:
            return _image_from_file(cache_path, max_side), None
        except Exception:
            try:
                os.remove(cache_path)
            except OSError:
                pass
    why = []
    for url in urls:
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=30, headers={"User-Agent": "qwen-symbolic-thinking/" + __version__ + " (research; huggingface.co/AbstractPhil)"})
            except requests.RequestException as e:
                why.append(f"{type(e).__name__}")
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200 and len(r.content) > 1000:
                try:
                    im = _image_from_bytes(r.content, max_side)
                except Exception as e:
                    why.append(f"undecodable ({type(e).__name__})")
                    break
                _write_file(cache_path, r.content)
                return im, None
            why.append(f"http {r.status_code}")
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            break
    return None, "; ".join(why) or "no url"


def _archive(url: str, cache_dir: str) -> str:
    """The archive at url, downloaded once into cache_dir (named after the url), as a local path."""
    import requests
    name = url.rsplit("/", 1)[-1].split("?")[0] or "archive"
    local = os.path.join(cache_dir, name)
    if os.path.exists(local) and os.path.getsize(local) > 0:
        return local
    tmp = local + ".part"
    t0, done, shown = time.time(), 0, 0
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "qwen-symbolic-thinking/" + __version__}) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
                done += len(chunk)
                if done - shown > (1 << 29):
                    shown = done
                    print(f"  archive {name}: {done >> 20} of {total >> 20} MB, {time.time() - t0:.0f} s", flush=True)
    os.replace(tmp, local)
    print(f"  archive {name}: {done >> 20} MB in {time.time() - t0:.0f} s", flush=True)
    return local


def _extracted(local: str) -> str:
    """A tar archive unpacked once beside itself (<local>_x); the folder's path."""
    import tarfile
    xdir = local + "_x"
    if os.path.isdir(xdir) and os.listdir(xdir):
        return xdir
    t0 = time.time()
    with tarfile.open(local) as tf:
        tf.extractall(xdir + ".part")
    os.replace(xdir + ".part", xdir)
    print(f"  archive {os.path.basename(local)} unpacked in {time.time() - t0:.0f} s", flush=True)
    return xdir


def locator_row(r: dict) -> dict:
    """A manifest row as fetch_images reads it; a training item (id + image_urls, or id + image) is read the same way."""
    if r.get("image") and r.get("sample_id"):
        return r
    r = dict(r)
    r.setdefault("sample_id", r.get("id"))
    if not r.get("image") and r.get("image_urls"):
        r["image"] = {"kind": "url", "urls": list(r["image_urls"])}
    return r


def fetch_images(rows: list, cache_dir: str, workers: int = 16, failures: dict | None = None, max_side: int = MAX_SIDE,
                 lazy: bool = False):
    """{sample_id: image} for the rows whose picture answers (an item's id when it has no sample_id); grouped by locator kind so
    shards, zips and archives download once; pictures bounded to max_side. When a dict is passed as failures, it collects
    {sample_id: why} for the pictures that did not answer.

    lazy: the pictures stay on disk, one file a picture in cache_dir (rows that share a picture share the file; a tar archive's
    members are read where it was unpacked, and a url's download is its own file), and a LazyPictures mapping comes back whose
    values decode when read, by the same chain as the eager values. Every picture is still decoded once here, so the pictures
    that fail, and their reasons, are the same as without lazy. Every locator kind is held this way.

    A picture's file that cannot be written to cache_dir (a full disk) raises PictureStoreError: the fetch stops instead of
    leaving the picture out, since the fault is the machine's, not the picture's."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    os.makedirs(cache_dir, exist_ok=True)
    out = LazyPictures(max_side) if lazy else {}
    failures = failures if failures is not None else {}
    rows = [locator_row(r) for r in rows]
    by_kind = collections.defaultdict(list)
    for r in rows:
        by_kind[(r.get("image") or {}).get("kind", "pending")].append(r)

    def held(b: bytes, key):
        """A picture's value once its bytes decode: the decoded picture, or (lazy) its file in the cache folder."""
        im = _image_from_bytes(b, max_side)
        return _stored(cache_dir, key, b) if lazy else im

    def share(value, j: int):
        """The value for the j-th row written on one picture: each row its own decoded copy, or the one file."""
        return value if (lazy or j == 0) else value.copy()

    # urls, in parallel
    url_rows = by_kind.get("url", [])
    if lazy:            # one download a url list, its file shared by the rows that name it; the decoded picture is not kept
        by_urls = collections.defaultdict(list)
        for r in url_rows:
            by_urls[tuple(r["image"]["urls"])].append(r)

        def one_url(urls):
            path = _stored_name(cache_dir, ["url", list(urls)])
            im, why = _fetch_url(list(urls), path, max_side)
            return (path if im is not None else None), why

        with ThreadPoolExecutor(workers) as pool:
            for (urls, rs), (path, why) in zip(by_urls.items(), pool.map(one_url, list(by_urls))):
                for r in rs:
                    if path is not None:
                        out[r["sample_id"]] = path
                    else:
                        failures[r["sample_id"]] = why
    else:
        with ThreadPoolExecutor(workers) as pool:
            got = list(pool.map(lambda r: _fetch_url(r["image"]["urls"], os.path.join(cache_dir, r["sample_id"] + ".img"), max_side), url_rows))
        for r, (im, why) in zip(url_rows, got):
            if im is not None:
                out[r["sample_id"]] = im
            else:
                failures[r["sample_id"]] = why
    # parquet shards: one download and one read per shard; the shards in parallel (a repo of one-picture shards downloads
    # one file a row, and one at a time it is the slowest part of a read)
    by_shard = collections.defaultdict(list)
    for r in by_kind.get("hf_parquet", []):
        by_shard[(r["image"]["repo"], r["image"].get("repo_type", "dataset"), r["image"]["path"])].append(r)

    def one_shard(item):
        (repo, rtype, path), rs = item
        got, fails = {}, {}
        try:
            import pyarrow.parquet as pq
            local = hf_hub_download(repo, path, repo_type=rtype, token=token())
            pf = pq.ParquetFile(local)
            wanted = collections.defaultdict(list)          # row index -> every row that shows that picture
            for r in rs:
                wanted[r["image"]["row_index"]].append(r)
            col = rs[0]["image"].get("column", "image")
            start = 0
            for g in range(pf.num_row_groups):
                n = pf.metadata.row_group(g).num_rows
                idx = [i for i in wanted if start <= i < start + n]
                if idx:
                    tbl = pf.read_row_group(g, columns=[col])
                    for i in idx:
                        cell = tbl.column(col)[i - start].as_py()
                        b = cell.get("bytes") if isinstance(cell, dict) else cell
                        try:
                            im = held(b, ["hf_parquet", repo, rtype, path, i, col])
                        except PictureStoreError:
                            raise
                        except Exception as e:
                            for r in wanted[i]:
                                fails[r["sample_id"]] = f"undecodable ({type(e).__name__})"
                            continue
                        for j, r in enumerate(wanted[i]):       # a picture several rows were written on loads for each
                            got[r["sample_id"]] = share(im, j)
                start += n
            for i, group in wanted.items():
                if not 0 <= i < start:
                    for r in group:
                        fails[r["sample_id"]] = "row index outside the shard"
        except PictureStoreError:
            raise
        except Exception as e:
            print(f"  shard {path} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            for r in rs:
                fails.setdefault(r["sample_id"], f"shard failed ({type(e).__name__})")
        return got, fails

    with ThreadPoolExecutor(workers) as pool:
        for got, fails in pool.map(one_shard, list(by_shard.items())):
            out.update(got)
            for k, v in fails.items():
                failures.setdefault(k, v)
    # single files on the Hub
    def one_file(r):
        try:
            rtype = r["image"].get("repo_type", "dataset")
            local = hf_hub_download(r["image"]["repo"], r["image"]["path"], repo_type=rtype, token=token())
            return held(open(local, "rb").read(), ["hf_file", r["image"]["repo"], rtype, r["image"]["path"]]), None
        except PictureStoreError:
            raise
        except Exception as e:
            return None, f"{type(e).__name__}"
    file_rows = by_kind.get("hf_file", [])
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(one_file, file_rows))
    for r, (im, why) in zip(file_rows, got):
        if im is not None:
            out[r["sample_id"]] = im
        else:
            failures[r["sample_id"]] = why
    # zip members: one download per zip
    by_zip = collections.defaultdict(list)
    for r in by_kind.get("zip_member", []):
        by_zip[(r["image"]["repo"], r["image"].get("repo_type", "dataset"), r["image"]["path"])].append(r)
    for (repo, rtype, path), rs in by_zip.items():
        try:
            local = hf_hub_download(repo, path, repo_type=rtype, token=token())
            with zipfile.ZipFile(local) as zf:
                for r in rs:
                    try:
                        out[r["sample_id"]] = held(zf.read(r["image"]["member"]), ["zip_member", repo, rtype, path, r["image"]["member"]])
                    except PictureStoreError:
                        raise
                    except Exception as e:
                        failures[r["sample_id"]] = f"zip member ({type(e).__name__})"
        except PictureStoreError:
            raise
        except Exception as e:
            print(f"  zip {path} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            for r in rs:
                failures.setdefault(r["sample_id"], f"zip failed ({type(e).__name__})")
    # members of an archive at a url (a tar or zip fetched once into the cache dir)
    by_archive = collections.defaultdict(list)
    for r in by_kind.get("url_archive", []):
        by_archive[r["image"]["archive_url"]].append(r)
    for url, rs in by_archive.items():
        try:
            local = _archive(url, cache_dir)
            if local.endswith(".zip"):
                with zipfile.ZipFile(local) as zf:
                    for r in rs:
                        try:
                            out[r["sample_id"]] = held(zf.read(r["image"]["member"]), ["url_archive", url, r["image"]["member"]])
                        except PictureStoreError:
                            raise
                        except Exception as e:
                            failures[r["sample_id"]] = f"archive member ({type(e).__name__})"
            elif not lazy:
                xdir = _extracted(local)          # a tar is unpacked once; members are then plain files
                for r in rs:
                    try:
                        with open(os.path.join(xdir, r["image"]["member"]), "rb") as fh:
                            out[r["sample_id"]] = _image_from_bytes(fh.read(), max_side)
                    except Exception as e:
                        failures[r["sample_id"]] = f"archive member ({type(e).__name__})"
            else:                                 # lazy: the unpacked member is the picture's file; each decoded once, in parallel
                xdir = _extracted(local)

                def member_file(r):
                    try:
                        p = os.path.join(xdir, r["image"]["member"])
                        with open(p, "rb") as fh:
                            _image_from_bytes(fh.read(), max_side)
                        return p, None
                    except Exception as e:
                        return None, f"archive member ({type(e).__name__})"

                with ThreadPoolExecutor(workers) as pool:
                    for r, (p, why) in zip(rs, pool.map(member_file, rs)):
                        if p is not None:
                            out[r["sample_id"]] = p
                        else:
                            failures[r["sample_id"]] = why
        except PictureStoreError:
            raise
        except Exception as e:
            print(f"  archive {url} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            for r in rs:
                failures.setdefault(r["sample_id"], f"archive failed ({type(e).__name__})")
    # keyed rows of a Hub dataset split (DOCCI): the split's parquet files scanned once for the keys
    by_split = collections.defaultdict(list)
    for r in by_kind.get("hf_dataset_row", []):
        by_split[(r["image"]["repo"], r["image"].get("split", ""))].append(r)
    for (repo, split), rs in by_split.items():
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import HfApi
            files = sorted(s.rfilename for s in HfApi(token=token()).dataset_info(repo).siblings
                           if s.rfilename.endswith(".parquet") and (not split or f"/{split}-" in s.rfilename or f"/{split}/" in s.rfilename))
            wanted = collections.defaultdict(list)          # key -> every row that shows that picture
            for r in rs:
                wanted[r["image"]["key"]].append(r)
            key_col, img_col = rs[0]["image"]["key_column"], rs[0]["image"]["image_column"]
            for f in files:
                if not wanted:
                    break
                local = hf_hub_download(repo, f, repo_type="dataset", token=token())
                pf = pq.ParquetFile(local)
                for g in range(pf.num_row_groups):
                    keys = pf.read_row_group(g, columns=[key_col]).column(key_col).to_pylist()
                    hits = [(i, k) for i, k in enumerate(keys) if k in wanted]
                    if hits:
                        imgs = pf.read_row_group(g, columns=[img_col]).column(img_col)
                        for i, k in hits:
                            group = wanted.pop(k, None)      # None: a key the split holds twice, already loaded
                            if group is None:
                                continue
                            cell = imgs[i].as_py()
                            b = cell.get("bytes") if isinstance(cell, dict) else cell
                            try:
                                im = held(b, ["hf_dataset_row", repo, split, f, k])
                            except PictureStoreError:
                                raise
                            except Exception as e:
                                for r in group:
                                    failures[r["sample_id"]] = f"undecodable ({type(e).__name__})"
                                continue
                            for j, r in enumerate(group):
                                out[r["sample_id"]] = share(im, j)
            for group in wanted.values():
                for r in group:
                    failures.setdefault(r["sample_id"], "key not in the split's files")
        except PictureStoreError:
            raise
        except Exception as e:
            print(f"  dataset rows {repo}/{split} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            for r in rs:
                failures.setdefault(r["sample_id"], f"dataset rows failed ({type(e).__name__})")
    for r in by_kind.get("pending", []):
        failures[r["sample_id"]] = "no locator"
    missing = [r["sample_id"] for r in rows if r["sample_id"] not in out]
    if missing:
        print(f"  {len(missing)} pictures did not answer (first {missing[:5]}: {[failures.get(m, '?') for m in missing[:5]]})", flush=True)
    return out


def select_rows(rows: list, split: str | None = None, sources: tuple | None = None, exclude: tuple | None = None,
                per_source: int | None = None, n: int | None = None) -> list:
    """The manifest rows a run works on: with a locator, of one split, of some sources or all but some, at most per_source
    a source, at most n in all."""
    rows = [r for r in rows if (r.get("image") or {}).get("kind") not in (None, "pending")]
    if split:
        rows = [r for r in rows if r.get("split") == split]
    if sources:
        rows = [r for r in rows if r["source"] in set(sources)]
    if exclude:
        rows = [r for r in rows if r["source"] not in set(exclude)]
    if per_source:
        seen = collections.Counter()
        kept = []
        for r in rows:
            if seen[r["source"]] < per_source:
                kept.append(r)
                seen[r["source"]] += 1
        rows = kept
    return rows[:n]


def run(manifest: str, out_repo: str = "AbstractPhil/qwen-thinking-images", model_id: str = "Qwen/Qwen3.5-9B",
        adapter: str | None = "AbstractPhil/qwen3.5-9b-think-symbolic-image", adapter_subfolder: str | None = None,
        per_source: int | None = None, sources: tuple | None = None, exclude: tuple | None = None, split: str | None = None,
        n: int | None = None, batch: int = 64, max_new_tokens: int = 400, min_backed: float = 0.2, min_said: float = 0.1,
        chunk: int = 512, max_side: int = MAX_SIDE, out_dir: str = "/content/extract", repo_type: str = "dataset",
        do_ship: bool = True, tag: str = "pilot", system: str | None = None, trust_remote_code: bool = False,
        revision: str | None = None, image_settings: dict | None = None, helpers: tuple | None = None,
        adapter_scale: float = 1.0, wordings: str | None = None, ask_suffix: str | None = None,
        depth_field: str = "depth_plan", sort_by_depth: bool = False) -> dict:
    """Extract whole rows for the manifest's pictures (those of one split, of some sources or all but some); the next chunk's
    pictures are fetched while the current chunk generates (bounded to max_side); a batch that runs out of memory is retried
    in halves; ship extractions/<stamp>_<tag>/ (rows.jsonl, missing.jsonl, summary.json) to the dataset repo.
    trust_remote_code / revision: for a family whose repository code runs (see family), pinned to a revision. helpers: kinds of
    HELPERS ('caption', 'tags') whose lines follow the ask for each picture that has them (helper_lines); each row records the
    lines it was given. A row's grounding read is against the same captions, so a helped extraction's said / backed are not
    comparable to an unhelped one's. adapter_scale: the strength the adapter is merged at (screen.load_model: 1 = as trained,
    0 = the base); recorded in the summary. wordings: the convention a whole row's wordings are read by (chain.wordings_whole:
    None = version 1's count; "v1.1" for a model taught the version 1.1 rows, whose medium rows carry a caption, a prompt and
    tags); recorded in the summary. ask_suffix: text added after the trained ask for every picture, as written (ask_for: before
    any helper lines); recorded in the summary and on each row. A run with one reads the model off its trained ask.
    depth_field: manifest key holding the depth plan ('depth_plan' by default; 'depth_plan_v1' restores the original long-look
    rows with critiques). sort_by_depth: when True, group each chunk's rows by depth (simple -> medium -> deep) before batching
    so short rows do not pad alongside long rows."""
    if wordings is not None and wordings not in chain.CONVENTIONS:
        raise ValueError(f"unknown wordings convention {wordings!r}: one of {sorted(chain.CONVENTIONS)}")
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from . import hub
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    out_dir = os.path.join(out_dir, stamp)
    os.makedirs(out_dir, exist_ok=True)
    env = preflight()
    rows = select_rows(load_manifest(manifest), split, sources, exclude, per_source, n)
    system_text = prompts.system(system)
    helpers = tuple(helpers) if helpers else None
    if helpers:
        for kind in helpers:
            if kind not in HELPERS:
                raise ValueError(f"unknown helper {kind!r}: one of {sorted(HELPERS)}")
    print(f"extract {stamp}: {len(rows)} pictures from {len({r['source'] for r in rows})} sources; {model_id}"
          + (f" + {adapter}/{adapter_subfolder or ''}" if adapter else "") + (f"; system prompt {system!r}" if system_text else "")
          + (f"; helper lines {list(helpers)}" if helpers else "") + (f"; ask suffix {ask_suffix!r}" if ask_suffix else "")
          + (f"; depth_field={depth_field}" if depth_field != "depth_plan" else "")
          + ("; sort_by_depth=True" if sort_by_depth else ""),
          flush=True)
    processor, model = load_model(model_id, False, adapter, adapter_subfolder, trust_remote_code, revision, image_settings,
                                  adapter_scale)
    mark = family.marker(model)
    results_path = os.path.join(out_dir, "rows.jsonl")
    counts, reasons, t0, n_done, n_tok, n_missing = collections.Counter(), collections.Counter(), time.time(), 0, 0, 0
    said, backed = collections.defaultdict(list), collections.defaultdict(list)
    missing_by_source, oom = collections.Counter(), collections.Counter()
    img_dir = os.path.join(os.path.dirname(out_dir), "images")
    chunks = [rows[c0:c0 + chunk] for c0 in range(0, len(rows), chunk)]
    prefetch = ThreadPoolExecutor(1)
    depth_rank = {"simple": 0, "medium": 1, "deep": 2}

    def fetch(group):
        fails = {}
        ims = fetch_images(group, img_dir, failures=fails, max_side=max_side)
        return ims, fails

    def ask_of(r):
        return ask_for(r, helpers, ask_suffix, depth_field)

    def gen(part, pictures):
        head = [{"role": "system", "content": system_text}] if system_text else []
        convs = [head + [{"role": "user", "content": family.content(ask_of(r), pictures[r["sample_id"]], mark)}] for r in part]
        try:
            return generate(processor, model, convs, [pictures[r["sample_id"]] for r in part], max_new_tokens, False, None)
        except Exception as e:
            is_oom = type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()
            gc.collect()
            torch.cuda.empty_cache()
            if is_oom and len(part) > 1:
                oom["splits"] += 1
                h = len(part) // 2
                a, b = gen(part[:h], pictures), gen(part[h:], pictures)
                return a[0] + b[0], a[1] + b[1]
            oom["rows_failed" if is_oom else "errors"] += len(part)
            return [f"<error {type(e).__name__}: {str(e)[:200]}>"] * len(part), [0] * len(part)

    pending = prefetch.submit(fetch, chunks[0]) if chunks else None
    for ci, group in enumerate(chunks):
        t_fetch = time.time()
        pictures, fails = pending.result()
        pending = prefetch.submit(fetch, chunks[ci + 1]) if ci + 1 < len(chunks) else None
        waited = time.time() - t_fetch
        if waited > 5:
            print(f"  waited {waited:.0f} s for chunk {ci + 1}'s pictures", flush=True)
        if fails:
            with open(os.path.join(out_dir, "missing.jsonl"), "a", encoding="utf-8") as fh:
                for r in group:
                    if r["sample_id"] in fails:
                        fh.write(json.dumps({"sample_id": r["sample_id"], "source": r["source"], "why": fails[r["sample_id"]], "image": r["image"]}) + "\n")
                        missing_by_source[r["source"]] += 1
        n_missing += sum(1 for r in group if r["sample_id"] not in pictures)
        group = [r for r in group if r["sample_id"] in pictures]
        if sort_by_depth:
            group.sort(key=lambda r: depth_rank.get(row_depth(r, depth_field), 1))
        for b0 in range(0, len(group), batch):
            part = group[b0:b0 + batch]
            texts, lengths = gen(part, pictures)
            n_tok += sum(lengths)
            with open(results_path, "a", encoding="utf-8") as fh:
                for r, text in zip(part, texts):
                    depth = row_depth(r, depth_field)
                    hint = hint_of(r)
                    parsed = chain.parse(text)
                    scores = chain.score(parsed, {"depth": depth, "spec": {}, "thoughts": [], "hint": hint}, wordings)
                    why = audit(scores, min_backed if hint else 0.0, min_said if hint else 0.0)
                    if why is None and not scores.get("full_ok"):
                        why = "row shape"
                    counts["kept" if why is None else "rejected"] += 1
                    if why:
                        reasons[why] += 1
                    if hint and scores.get("hint_said") is not None:
                        said[r["source"]].append(scores["hint_said"])
                        backed[r["source"]].append(scores["hint_backed"] or 0)
                    out = {"sample_id": r["sample_id"], "source": r["source"], "group": r["group"], "depth": depth,
                           "text": text, "thoughts": parsed["thoughts"], "wordings": parsed["wordings"],
                           "questions": parsed["questions"], "scores": scores, "rejected": why,
                           "hinted": bool(hint), "image": r["image"]}
                    if helpers:
                        out["helpers"] = helper_lines(r, helpers)
                    if ask_suffix:
                        out["ask_suffix"] = ask_suffix
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            n_done += len(part)
            spent = time.time() - t0
            print(f"  {n_done}/{len(rows)} rows, kept {counts['kept']} ({counts['kept'] / max(n_done, 1):.0%}), {spent:.0f} s spent, "
                  f"{spent / n_done * (len(rows) - n_done):.0f} s left, {n_tok / max(spent, 1e-9):.0f} tok/s", flush=True)
            if n_done == len(part):
                print("  linear attention:", fast_path_note(), flush=True)
    prefetch.shutdown(wait=False)
    by_source = {}
    for src in sorted({r["source"] for r in rows}):
        by_source[src] = {"rows": sum(1 for r in rows if r["source"] == src),
                          "said": (sum(said[src]) / len(said[src])) if said[src] else None,
                          "backed": (sum(backed[src]) / len(backed[src])) if backed[src] else None}
    summary = {"package": __version__, "model": model_id, "adapter": adapter, "adapter_subfolder": adapter_subfolder,
               "adapter_scale": adapter_scale, "system": system,
               "trust_remote_code": trust_remote_code, "revision": revision, "image_settings": image_settings,
               "manifest": manifest, "split": split, "sources": list(sources) if sources else None, "exclude": list(exclude) if exclude else None,
               "batch": batch, "chunk": chunk, "max_side": max_side, "max_new_tokens": max_new_tokens, "floors": {"min_backed": min_backed, "min_said": min_said},
               "helpers": list(helpers) if helpers else None, "wordings": wordings or "v1", "ask_suffix": ask_suffix,
               "depth_field": depth_field, "sort_by_depth": sort_by_depth,
               "rows": len(rows), "pictures_missing": n_missing, "pictures_missing_by_source": dict(missing_by_source), "oom": dict(oom),
               "kept": counts["kept"], "rejected": dict(reasons),
               "s_per_row": round((time.time() - t0) / max(n_done, 1), 3), "tok_per_s": round(n_tok / max(time.time() - t0, 1e-9), 1),
               "by_source": by_source, "env": env, "library_notes": LIBRARY_NOTES[-20:]}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nextract done: {counts['kept']} of {n_done} kept; rejected {dict(reasons)}; {n_missing} pictures missing {dict(missing_by_source)}; "
          f"out of memory {dict(oom)}; {summary['s_per_row']} s a row", flush=True)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    if do_ship:
        commit_url = hub.ship(
            out_dir,
            f"extractions/{stamp}",
            f"extraction {stamp}: {counts['kept']} rows kept of {n_done}",
            repo=out_repo,
            repo_type=repo_type,
        )
        if commit_url is None:
            raise RuntimeError(f"failed to ship extraction {stamp} to {out_repo}; local rows remain in {out_dir}")
        print("  shipped:", f"{out_repo}/extractions/{stamp}", flush=True)
    summary["path_in_repo"] = f"extractions/{stamp}"
    return summary


def training_items(rows_path: str, out_path: str | None = None, manifest: str | None = None, min_backed: float = 0.3,
                   min_said: float = 0.15, grounding: str = "both", captioned_only: bool = True, exclude_sources: tuple = (),
                   per_source_max: int | None = None, forms: tuple = ("full",), max_items: int | None = None,
                   seed: int = 20261030) -> dict:
    """The kept rows of an extraction as training items (the whole row under the forms given), gated harder than the audit:
    only rows whose source had captions when captioned_only, none of exclude_sources, said and backed at or above the floors
    (grounding "both": said AND backed; "either": one floor suffices, the rule for sources whose caption pools differ in size),
    at most per_source_max a source, at most max_items in all (shuffled). With the manifest, each item carries its row's
    captions as the hint (for the screen's grounding read) and its specification. Returns the file's dict; writes it to
    out_path when given."""
    rows = [json.loads(l) for l in open(rows_path, encoding="utf-8") if l.strip()]
    by_id = {}
    if manifest:
        for m in load_manifest(manifest):
            by_id[m["sample_id"]] = m
    items, why = [], collections.Counter()
    for r in rows:
        if r.get("rejected"):
            why["rejected by the audit"] += 1
            continue
        s = r["scores"]
        if r["source"] in set(exclude_sources):
            why["source left out"] += 1
            continue
        if captioned_only and not r.get("hinted"):
            why["no captions"] += 1
            continue
        if r.get("hinted"):
            said_ok, backed_ok = (s.get("hint_said") or 0) >= min_said, (s.get("hint_backed") or 0) >= min_backed
            if not ((said_ok or backed_ok) if grounding == "either" else (said_ok and backed_ok)):
                why["under the grounding floors"] += 1
                continue
        m = by_id.get(r["sample_id"], {})
        image = r["image"]
        items.append({"kind": "image", "id": r["sample_id"], "depth": r["depth"], "domain": r.get("group"), "genre": (m.get("labels") or {}).get("genre"),
                      "spec": m.get("spec") or {}, "thoughts": r["thoughts"], "wordings": r["wordings"], "questions": r["questions"],
                      "hint": hint_of(m) if m else "", "seed_id": None, "image": image,
                      "image_urls": list(image["urls"]) if image.get("kind") == "url" else [], "license": m.get("license"),
                      "forms": list(forms), "source": r["source"], "extracted": os.path.basename(os.path.dirname(os.path.abspath(rows_path)))})
    import random
    random.Random(seed).shuffle(items)
    if per_source_max:
        seen, capped = collections.Counter(), []
        for it in items:
            if seen[it["source"]] < per_source_max:
                capped.append(it)
                seen[it["source"]] += 1
            else:
                why["over the source's cap"] += 1
        items = capped
    if max_items:
        why["over the total cap"] += max(0, len(items) - max_items)
        items = items[:max_items]
    data = {"version": 3, "rows": rows_path, "gates": {"min_backed": min_backed, "min_said": min_said, "grounding": grounding, "captioned_only": captioned_only,
                                                        "exclude_sources": list(exclude_sources), "per_source_max": per_source_max, "max_items": max_items},
            "left_out": dict(why), "by_source": dict(collections.Counter(it["source"] for it in items)),
            "by_depth": dict(collections.Counter(it["depth"] for it in items)), "items": items}
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
    return data
