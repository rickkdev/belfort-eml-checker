"""Background model catalog. No weights, remote code, or Belfort calls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import islice, zip_longest
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
from time import monotonic
from urllib.parse import parse_qs, quote, urljoin, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from belfort_eml_checker.catalog_references import REFERENCE_MODELS
from belfort_eml_checker.catalog_worker import TORCHAUDIO_ARCHITECTURES, TORCHVISION_ARCHITECTURES

WEB = Path(__file__).with_name("catalog_web")
DB = Path(os.environ.get("CATALOG_DB", ".work/catalog.sqlite3"))
LOCK = threading.Lock()
SCHEMA_LOCK = threading.Lock()
SCOPE = "Weights-free static architecture screening; not encrypted validation."
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
HUB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$")
DISCOVERY_PAGES = 2
PAGE_SIZE = 8
HF_PAGE_SIZE = 100
MAX_HF = 3000
HUB_ANALYSIS_SECONDS = 180
HUB_ANALYSIS_WORKERS = 4
ANALYSIS_DEADLINE = ContextVar("analysis_deadline", default=None)
ONNX_MANIFEST = "https://raw.githubusercontent.com/onnx/models/main/ONNX_HUB_MANIFEST.json"
SOURCES = ("hf", "onnx", "timm", "local")
STATUS_LOCK = threading.Lock()
STATUS = {}
LOGGER = logging.getLogger(__name__)
# Hub task names from https://huggingface.co/api/tasks, plus time-series forecasting.
# A legacy website `filter=task` means pipeline_tag, not an arbitrary model-card tag.
PIPELINE_TASKS = frozenset({
    "any-to-any", "audio-classification", "audio-to-audio", "audio-text-to-text",
    "automatic-speech-recognition", "depth-estimation", "document-question-answering",
    "visual-document-retrieval", "feature-extraction", "fill-mask", "image-classification",
    "image-feature-extraction", "image-segmentation", "image-to-image", "image-text-to-text",
    "image-text-to-image", "image-text-to-video", "image-to-text", "image-to-video",
    "keypoint-detection", "mask-generation", "object-detection", "video-classification",
    "question-answering", "reinforcement-learning", "sentence-similarity", "summarization",
    "table-question-answering", "tabular-classification", "tabular-regression",
    "text-classification", "text-generation", "text-ranking", "text-to-image", "text-to-speech",
    "text-to-video", "token-classification", "translation", "unconditional-image-generation",
    "video-text-to-text", "video-to-video", "visual-question-answering", "zero-shot-classification",
    "zero-shot-image-classification", "zero-shot-object-detection", "text-to-3d", "image-to-3d",
    "time-series-forecasting",
})
AUDIO_TASKS = frozenset({"audio-classification", "audio-to-audio", "audio-text-to-text",
                         "automatic-speech-recognition", "text-to-speech"})
TEXT_TASKS = frozenset({"feature-extraction", "fill-mask", "question-answering", "sentence-similarity",
                        "summarization", "text-classification", "text-generation", "text-ranking",
                        "token-classification", "translation", "zero-shot-classification"})
GENERATIVE_TASKS = frozenset({
    "any-to-any", "audio-text-to-text", "image-text-to-image", "image-text-to-text",
    "image-text-to-video", "image-to-3d", "image-to-image", "image-to-video", "summarization",
    "text-generation", "text-to-3d", "text-to-audio", "text-to-image", "text-to-video", "translation",
    "unconditional-image-generation", "video-text-to-text", "video-to-video",
})
NON_EML_FORMAT = re.compile(
    r"(?<![a-z0-9])(?:ggufs?|ggml|gptq|awq|exl2|nvfp4|(?:mlx[-_.])?[2-8][-_]?bit|q[2-8]_[0-9km])"
    r"(?![a-z0-9])", re.I,
)
NON_EML_METADATA = GENERATIVE_TASKS | {
    "basalt", "causal-lm", "causallm", "comfyui", "diffusers", "diffusion-single-file",
    "gpt-neox", "litert-lm", "llama.cpp", "llm", "minimax-h3", "text2text-generation",
}
MAX_CATALOG_PARAMETERS = 50_000_000
PARAMETER_HINT = re.compile(r"(?:^|[-_.])(?:[ae]|(\d+)x)?(\d+(?:\.\d+)?)([mb])(?=$|[-_.@])", re.I)
GENERATIVE_ARCHITECTURE = re.compile(
    r"(?:ForCausalLM|ForImageTextToText|(?:GPT2?|OpenAIGPT|TransfoXL)LMHeadModel)$", re.I,
)
ONNX_GPT2_PREFIXES = ("onnx/text/machine_comprehension/gpt-2/", "onnx/validated/text/machine_comprehension/gpt-2/")


def catalog_candidate(record, *, tags=()):
    model_name = record["id"].rsplit("/", 1)[-1]
    if record.get("source") == "ONNX Model Zoo" and record["id"].startswith(ONNX_GPT2_PREFIXES):
        return False
    if (NON_EML_FORMAT.search(model_name) or GENERATIVE_ARCHITECTURE.search(model_name)
            or GENERATIVE_ARCHITECTURE.search(record.get("architecture") or "")):
        return False
    for label in (record.get("task"), record.get("library_name"), *tags):
        if isinstance(label, str):
            label = label.casefold()
            if label in NON_EML_METADATA or NON_EML_FORMAT.search(label):
                return False
    count = record.get("parameters")
    if type(count) is int and count > 0:
        return count <= MAX_CATALOG_PARAMETERS
    return not any(
        int(experts or 1) * float(size) * (1_000_000_000 if unit.lower() == "b" else 1_000_000)
        > MAX_CATALOG_PARAMETERS for experts, size, unit in PARAMETER_HINT.findall(model_name)
    )


def hf_parameter_count(info):
    safetensors = info.get("safetensors")
    for count in (safetensors.get("total") if isinstance(safetensors, dict) else None,
                  info.get("parameters")):
        if type(count) is int and count > 0:
            return count
    return None


def hf_catalog_candidate(record, info):
    tags = info.get("tags")
    return not info.get("gguf") and catalog_candidate(record, tags=tags if isinstance(tags, list) else ())


class OutsideCatalog(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def input_type(task):
    if task in {"image-classification", "zero-shot-image-classification", "object-detection",
                "zero-shot-object-detection", "image-segmentation", "depth-estimation",
                "image-feature-extraction", "image-to-image", "image-text-to-text",
                "mask-generation", "keypoint-detection"}:
        return "image"
    if task in {"tabular", "tabular-classification", "tabular-regression"}:
        return "tabular"
    if task in AUDIO_TASKS:
        return "audio"
    if task in TEXT_TASKS:
        return "text"
    if task in {"time-series", "time-series-forecasting"}:
        return "time-series"
    return "other"


ONNX_VISION_PREFIXES = ("onnx/vision/", "onnx/validated/vision/")


def model_input_type(record):
    if record.get("source") == "ONNX Model Zoo" and record["id"].startswith(ONNX_VISION_PREFIXES):
        return "image"
    modality = input_type(record.get("task"))
    if modality == "other":
        inferred = (record.get("report") or {}).get("input_type")
        if inferred in {"audio", "text"}:
            return inferred
    return modality


FIELDS = {"model_id": "TEXT", "source": "TEXT", "input_type": "TEXT", "verdict": "TEXT",
          "parameters": "INTEGER", "downloads": "INTEGER", "checked_at": "TEXT", "search_text": "TEXT"}


def indexed_values(record):
    return (record["id"], record.get("source"), model_input_type(record), record.get("verdict"),
            record.get("parameters"), record.get("downloads"), record.get("checked_at"),
            " ".join(str(record.get(key) or "") for key in ("id", "name", "architecture", "task")).casefold())


@contextmanager
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    try:
        with SCHEMA_LOCK, conn:
            if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
            if conn.execute("PRAGMA user_version").fetchone()[0] < 3:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='models_model_id'").fetchone():
                    migrate(conn)
                if conn.execute("PRAGMA user_version").fetchone()[0] < 3:
                    rows = conn.execute("SELECT id, data FROM models").fetchall()
                    conn.executemany("UPDATE models SET input_type=? WHERE id=?",
                                     [(model_input_type(json.loads(data)), key) for key, data in rows])
                    conn.execute("PRAGMA user_version=3")
        with conn:
            yield conn
    finally:
        conn.close()


def migrate(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    for name, kind in FIELDS.items():
        conn.execute(f"ALTER TABLE models ADD COLUMN {name} {kind}")
    rows = conn.execute("SELECT id, data FROM models").fetchall()
    conn.executemany(f"UPDATE models SET {', '.join(key + '=?' for key in FIELDS)} WHERE id=?",
                     [(*indexed_values(json.loads(data)), key) for key, data in rows])
    for field in ("model_id", "source", "input_type", "verdict", "parameters", "downloads", "checked_at"):
        conn.execute(f"CREATE INDEX models_{field} ON models ({field})")


def public_record(record, *, full=False):
    model = {**record}
    model["input_type"] = model_input_type(model)
    model.pop("_analysis_key", None)
    if model.get("note"):
        model["note"] = model["note"].replace("compatibility is unverified", "compatibility could not be verified").replace(
            "this model remains unverified", "this model could not be verified")
    if not full and model.get("report"):
        model["report"] = {key: value for key, value in model["report"].items() if key != "operations"}
    return model


def record_key(record):
    # Hub repositories and installed architectures can have the same public ID.
    return "installed:" + record["id"] if record.get("source") in {"timm", "torchaudio"} else record["id"]


def save(record):
    with connect() as conn:
        conn.execute(f"INSERT OR REPLACE INTO models (id, data, {', '.join(FIELDS)}) VALUES (?,?,{','.join('?' for _ in FIELDS)})",
                     (record_key(record), json.dumps(record), *indexed_values(record)))


def save_discovered(record):
    if catalog_candidate(record):
        save(record)
    else:
        delete_record(record)


def delete_record(record):
    with connect() as conn:
        conn.execute("DELETE FROM models WHERE id=?", (record_key(record),))


def prune_catalog():
    with connect() as conn:
        keys = [(key,) for key, data in conn.execute("SELECT id, data FROM models")
                if not catalog_candidate(json.loads(data))]
        conn.executemany("DELETE FROM models WHERE id=?", keys)


def find_record(model_id, source=None):
    with connect() as conn:
        where, params = ("model_id=?", (model_id,)) if source is None else (
            "model_id=? AND source=?", (model_id, source))
        row = conn.execute(f"SELECT data FROM models WHERE {where} ORDER BY id LIMIT 1", params).fetchone()
    return json.loads(row[0]) if row else None


def select_models(q, source, input_kind, verdict, size, sort, *, page=None, page_size=48):
    clauses, params = [], []
    if q.strip():
        clauses.append("instr(search_text, ?) > 0")
        params.append(q.strip().casefold())
    for column, value in (("source", source), ("input_type", input_kind)):
        if value != "all":
            clauses.append(f"{column}=?")
            params.append(value)
    if verdict == "candidates":
        clauses.append("verdict IN ('supported', 'needs-approximation')")
    elif verdict in {"not-verifiable", "unverified"}:
        clauses.append("verdict IN ('not-analyzed', 'unknown')")
    elif verdict != "all":
        clauses.append("verdict=?")
        params.append(verdict)
    if size != "all":
        if not re.fullmatch(r"[1-9][0-9]{0,5}", size):
            raise HTTPException(422, "Size must be 'all' or a positive parameter limit in millions.")
        clauses.append("parameters <= ?")
        params.append(int(size) * 1_000_000)
    order = {"name": "display_name(data, model_id)", "parameters": "parameters ASC NULLS LAST",
             "downloads": "downloads DESC NULLS LAST", "likes": "json_extract(data, '$.likes') DESC NULLS LAST",
             "last_modified": "julianday(json_extract(data, '$.last_modified')) DESC NULLS LAST"}.get(sort)
    if order is None:
        raise HTTPException(422, "Use downloads, likes, last_modified, parameters, or name for sorting.")
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect() as conn:
        if sort == "name":
            conn.create_function("display_name", 2, display_name, deterministic=True)
        conn.execute("BEGIN")
        query = f"SELECT data FROM models{where} ORDER BY {order}, model_id, id"
        if page is None:
            return [public_record(json.loads(row[0]), full=True) for row in conn.execute(query, params)]
        total = conn.execute(f"SELECT COUNT(*) FROM models{where}", params).fetchone()[0]
        total_pages = (total + page_size - 1) // page_size
        page = min(page, max(1, total_pages))
        models = [public_record(json.loads(row[0])) for row in conn.execute(query + " LIMIT ? OFFSET ?",
                                                                           (*params, page_size, (page - 1) * page_size))]
        counts = conn.execute("""
            SELECT COUNT(*), COUNT(CASE WHEN verdict IN ('supported', 'needs-approximation') THEN 1 END),
                   COUNT(CASE WHEN verdict='unsupported' THEN 1 END),
                   COUNT(CASE WHEN verdict IN ('not-analyzed', 'unknown') THEN 1 END), MAX(checked_at)
            FROM models
        """).fetchone()
        sources = [row[0] for row in conn.execute("SELECT DISTINCT source FROM models WHERE source IS NOT NULL ORDER BY source")]
    stats = dict(zip(("total", "candidates", "blocked", "not_verifiable"), counts))
    stats["unverified"] = stats["not_verifiable"]
    return {"models": models, "total": total, "page": page, "page_size": page_size,
            "total_pages": total_pages, "stats": stats,
            "sources": sources, "latest_checked_at": counts[-1], "scrape": scrape_status(), "scope": SCOPE}


def display_name(data, model_id):
    return (json.loads(data).get("name") or model_id.rsplit("/", 1)[-1]).casefold()


def remaining_time(limit):
    deadline = ANALYSIS_DEADLINE.get()
    if deadline is None:
        return limit
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("The Hub graph analysis budget was reached.")
    return min(limit, remaining)


def public_json(url, *, host, params=None, redirects=0):
    config_only = host == "huggingface.co" and urlparse(url).path.endswith("/config.json")
    with httpx.Client(timeout=20, follow_redirects=False) as client:
        for attempt in range(redirects + 1):
            destination = urlparse(url)
            if destination.scheme != "https" or destination.netloc != host:
                raise ValueError("Refused a request or redirect outside the trusted host.")
            if config_only and not re.fullmatch(r"/[^/]+(?:/[^/]+)?/raw/[a-f0-9]{40}/config\.json", destination.path):
                raise ValueError("Refused a redirect outside a revision-pinned configuration URL.")
            with client.stream("GET", url, params=params, timeout=remaining_time(20),
                               headers={"User-Agent": "belfort-eml-checker-catalog/0.1"}) as response:
                if response.is_redirect:
                    url = urljoin(str(response.url), response.headers.get("location", ""))
                    if attempt == redirects:
                        break
                    params = None
                    continue
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    remaining_time(20)
                    data.extend(chunk)
                    if len(data) > 2_000_000:
                        raise ValueError("Public metadata response exceeded the 2MB limit.")
                return json.loads(data), response.links.get("next", {}).get("url")
    raise ValueError("Too many metadata redirects.")


def hf_page(path: str, params=None):
    return public_json("https://huggingface.co/" + path, host="huggingface.co", params=params, redirects=3)


def hf_json(path: str, params=None):
    return hf_page(path, params)[0]


def listing_pages(params, *, pages, page_size):
    """Follow only bounded, same-host model-listing cursors, never arbitrary URLs."""
    path, seen = "api/models", set()
    for _ in range(pages):
        data, next_url = hf_page(path, params)
        if not isinstance(data, list):
            raise ValueError("Expected a public model listing.")
        if not next_url or next_url in seen:
            yield data[:page_size]
            break
        parsed = urlparse(next_url)
        if (parsed.scheme != "https" or parsed.netloc != "huggingface.co"
                or parsed.path != "/api/models" or parsed.fragment):
            raise ValueError("Refused a pagination link outside the Hugging Face model listing.")
        seen.add(next_url)
        yield data[:page_size]
        path, params = "api/models?" + parsed.query, None


def model_listing(params, *, pages=DISCOVERY_PAGES):
    ids = [m["id"] for data in listing_pages(params, pages=pages, page_size=PAGE_SIZE)
           for m in data if isinstance(m, dict) and SLUG.fullmatch(m.get("id") or "")]
    return list(dict.fromkeys(ids))


def parse_link(link: str):
    link = link.strip()
    if SLUG.fullmatch(link):
        return "model", link
    parsed = urlparse(link)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co" or parsed.fragment:
        raise ValueError("Paste an https://huggingface.co model, collection, or /models link.")
    path = parsed.path.strip("/")
    if path == "models":
        query = parse_qs(parsed.query)
        if (set(query) - {"search", "author", "sort", "filter", "library", "pipeline_tag"}
                or any(len(values) != 1 or len(values[0]) > 100 for values in query.values())):
            raise ValueError("Remove unsupported or repeated listing filters.")
        fields = {key: values[0] for key, values in query.items()}
        if fields.get("filter") in PIPELINE_TASKS:
            task = fields.pop("filter")
            if "pipeline_tag" in fields and fields["pipeline_tag"] != task:
                raise ValueError("Use one task filter.")
            fields["pipeline_tag"] = task
        if "library" in fields:
            library = fields.pop("library")
            fields["filter"] = list(dict.fromkeys([fields["filter"], library])) if "filter" in fields else library
        if "sort" in fields:
            fields["sort"] = {"created": "createdAt", "modified": "lastModified", "trending": "trendingScore"}.get(fields["sort"], fields["sort"])
        if fields.get("sort", "downloads") not in {"downloads", "likes", "trending", "trendingScore", "lastModified", "createdAt"}:
            raise ValueError("Use a downloads, likes, trending, or date sort filter.")
        return "listing", fields
    if path.startswith("collections/"):
        slug = path.removeprefix("collections/")
        if SLUG.fullmatch(slug):
            return "collection", slug
    if SLUG.fullmatch(path) and not parsed.query:
        return "model", path
    raise ValueError("Use the model root link, a collection link, or a /models?search=… listing.")


def resolve_link(link):
    kind, value = parse_link(link)
    if kind == "model":
        return [value]
    if kind == "listing":
        return model_listing({"sort": "downloads", "direction": -1, "limit": PAGE_SIZE, **value})
    data = hf_json("api/collections/" + value)
    return [m["id"] for m in data.get("items", []) if m.get("type") == "model" and SLUG.fullmatch(m.get("id", ""))][:12]


def run_worker(*args, serialized=""):
    process = subprocess.run(
        [sys.executable, "-m", "belfort_eml_checker.catalog_worker", *args],
        input=serialized, text=True, capture_output=True, timeout=remaining_time(75),
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2"},
    )
    if process.returncode != 0:
        return {"error": "The isolated analyzer could not finish this architecture."}
    return json.loads(process.stdout)


def analyze_config(serialized: str):
    implementation = implementation_key(json.loads(serialized).get("source", "timm"))
    return analyze_structure(serialized, tuple(implementation))


@lru_cache(maxsize=256)
def analyze_structure(serialized, implementation):
    result = run_worker(serialized=serialized)
    if "error" in result and not result.get("skipped"):
        raise ValueError(result["error"])
    return result


def implementation_key(source):
    packages = ("torch", source) if source in {"timm", "torchvision", "torchaudio", "transformers"} else ("torch",)
    versions = []
    for package in packages:
        try:
            versions.append(version(package))
        except PackageNotFoundError:
            versions.append("not installed")
    code = hashlib.sha256()
    for name in ("catalog.py", "catalog_worker.py", "catalog_references.py", "catalog_transformers.py",
                 "checker.py", "rules.py"):
        code.update(Path(__file__).with_name(name).read_bytes())
    return [*versions, code.hexdigest()]


def hf_adapter(library, task):
    if library == "timm":
        return "timm"
    if task in AUDIO_TASKS | TEXT_TASKS or (library == "transformers" and task == "unlisted"):
        return "transformers"
    return None


def hf_record(model_id, info):
    tags = info.get("tags")
    if not isinstance(tags, list):
        tags = []
    license_tag = next((tag.removeprefix("license:") for tag in tags
                        if isinstance(tag, str) and tag.startswith("license:")), "not listed")
    task = info.get("pipeline_tag") or "unlisted"
    parameters = hf_parameter_count(info)
    return {"id": model_id, "url": "https://huggingface.co/" + model_id,
            **({"parameters": parameters} if parameters is not None else {}),
            "source": "Hugging Face", "library_name": info.get("library_name"), "downloads": info.get("downloads"),
            "likes": info.get("likes"), "author": info.get("author"), "last_modified": info.get("lastModified"),
            "task": task, "input_type": input_type(task),
            "license": (info.get("cardData") or {}).get("license", license_tag),
            "revision": info.get("sha"), "checked_at": now(), "verdict": "not-analyzed",
            "note": ("Metadata only. This Hub revision has not been screened locally."
                     if hf_adapter(info.get("library_name"), task) else
                     "Metadata only. This Hub library has no local architecture adapter.")}


def hf_analysis(record, implementation, *, pause_on_rate_limit=False):
    revision, model_id = record["revision"], record["id"]
    adapter = hf_adapter(record.get("library_name"), record["task"])
    key = [revision, implementation]
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        record["note"] = "No immutable model revision was available."
        record["_analysis_key"] = key
        return False, False
    try:
        config = hf_json(model_id + "/raw/" + revision + "/config.json")
        if adapter == "transformers":
            uses_custom_code = isinstance(config, dict) and config.get("auto_map")
            if (not isinstance(config, dict) or not isinstance(config.get("model_type"), str)
                    or uses_custom_code or len(json.dumps(config)) > 16_000):
                record["note"] = ("This configuration declares custom Python code. Repository code is not executed."
                                  if uses_custom_code else
                                  "This configuration lacks a native model type or exceeds the analyzer's bounds.")
                record["_analysis_key"] = key
                return False, False
            architectures = config.get("architectures")
            if isinstance(architectures, list):
                for name in architectures:
                    if isinstance(name, str) and GENERATIVE_ARCHITECTURE.search(name):
                        record["architecture"] = name
                        return False, False
            checked, failed = apply_analysis(record, {"source": adapter, "config": config,
                                                      "modality": model_input_type(record)}, key)
            if checked:
                record["note"] = ("Native Transformers forward graph from config only, without KV caching. "
                                  "Repository-specific wrappers and preprocessing are not checked. "
                                  "No MLIR compilation or encrypted inference was run.")
            return checked, failed
        record["architecture"] = config.get("architecture", "unlisted")
        if config.get("model_args"):
            record["note"] = "Custom model_args change the default graph. This configuration is not analyzed."
            record["_analysis_key"] = key
            return False, False
        pretrained = config.get("pretrained_cfg", config)
        structural = {"architecture": config.get("architecture"),
                      "num_classes": config.get("num_classes", pretrained.get("num_classes", 1000)),
                      "pretrained_cfg": {"input_size": pretrained.get("input_size", [3, 224, 224])}}
        return apply_analysis(record, structural, key)
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        if pause_on_rate_limit and isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
            raise
        record["note"] = f"A valid public {adapter} configuration could not be retrieved."
        if adapter == "transformers" and isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {401, 403, 404}:
            record["_analysis_key"] = key
            return False, False
        return False, True


def apply_analysis(record, config, key):
    record["checked_at"] = now()
    try:
        result = analyze_config(json.dumps(config, sort_keys=True))
    except (subprocess.TimeoutExpired, TimeoutError):
        record["note"] = "Analysis reached a time limit; this model could not be verified."
        return False, True
    except ValueError as exc:
        record["note"] = f"Local analysis unavailable: {exc}"
        return False, True
    if "error" in result:
        record["note"] = result["error"]
        if "parameters" in result:
            record["parameters"] = result["parameters"]
        if result.get("skipped"):
            record["_analysis_key"] = key
        return False, not result.get("skipped")
    record.update(result, verdict=result["report"]["verdict"], _analysis_key=key)
    return True, False


def preserve_analysis(record, previous):
    if (previous and (record["source"] != "Hugging Face" or previous.get("revision") == record["revision"])
            and previous.get("library_name") == record.get("library_name")):
        if "parameters" in previous:
            record.setdefault("parameters", previous["parameters"])
        for field in ("architecture", "input_shape", "implementation",
                      "report", "verdict", "note", "_analysis_key", "checked_at", "revision"):
            if field in previous:
                record[field] = previous[field]
    return record


def clear_analysis(record):
    for field in ("input_shape", "implementation", "report", "_analysis_key"):
        record.pop(field, None)
    record["verdict"] = "not-analyzed"


def inspect_model(model_id):
    if not SLUG.fullmatch(model_id):
        raise ValueError("Invalid Hugging Face model id.")
    info = hf_json("api/models/" + model_id)
    if SLUG.fullmatch(info.get("id") or ""):
        model_id = info["id"]
    record = hf_record(model_id, info)
    if not hf_catalog_candidate(record, info):
        delete_record(record)
        raise OutsideCatalog("This model is outside the catalog scope.")
    adapter = hf_adapter(record["library_name"], record["task"])
    if adapter:
        implementation = implementation_key(adapter)
        preserve_analysis(record, find_record(model_id, "Hugging Face"))
        if record.get("_analysis_key") != [record["revision"], implementation]:
            clear_analysis(record)
            if hf_analysis(record, implementation)[0] and adapter == "timm":
                record.pop("note", None)
    if not catalog_candidate(record):
        delete_record(record)
        raise OutsideCatalog("This model is outside the catalog scope.")
    save(record)
    return public_record(record, full=True)


def ingest(ids):
    imported, errors = [], []
    for model_id in dict.fromkeys(ids):
        try:
            imported.append(inspect_model(model_id))
        except OutsideCatalog as exc:
            errors.append({"id": model_id, "error": str(exc)})
        except (httpx.HTTPError, ValueError, TypeError):
            errors.append({"id": model_id, "error": "Could not retrieve public model metadata. Check the link or try again later."})
    return {"imported": imported, "errors": errors, "checked_at": now()}


def installed_record(source, name):
    reference = source == "reference"
    links = {"reference": "https://github.com/rickkdev/belfort-eml-checker",
             "torchvision": "https://pytorch.org/vision/stable/models/generated/torchvision.models." + name + ".html",
             "torchaudio": "https://docs.pytorch.org/audio/stable/generated/torchaudio.models." +
                            TORCHAUDIO_ARCHITECTURES.get(name, "") + ".html",
             "timm": "https://timm.fast.ai/"}
    return {"id": source + "/" + name, "architecture": name,
            "source": "Local reference" if reference else source,
            "task": (REFERENCE_MODELS[name][2] if reference else "audio-to-audio" if name == "conv_tasnet_base" else
                     "automatic-speech-recognition" if source == "torchaudio" else "image-classification"),
            "url": links[source], "license": {"reference": "MIT", "torchvision": "BSD-3-Clause",
                                             "torchaudio": "BSD-2-Clause", "timm": "Apache-2.0"}[source],
            "checked_at": now(), "revision": None, "verdict": "not-analyzed", "downloads": None,
            "note": ("Untrained local compatibility fixture, not a pretrained task model. Static graph only; no accuracy, MLIR compilation, or encrypted execution validated."
                     if reference else "Installed architecture. Static graph analysis is pending.")}


def timm_names():
    result = run_worker("--list-timm")
    if not isinstance(result, list):
        raise ValueError("Could not list installed timm architectures.")
    return result


def onnx_records():
    manifest, _ = public_json(ONNX_MANIFEST, host="raw.githubusercontent.com")
    if not isinstance(manifest, list):
        raise ValueError("Expected an ONNX Model Zoo manifest.")
    seen = set()
    for item in manifest:
        path = item.get("model_path") if isinstance(item, dict) else None
        if (not isinstance(path, str) or not re.fullmatch(r"[A-Za-z0-9_./-]+\.onnx", path)
                or any(part in {"", ".", ".."} for part in path.split("/"))):
            continue
        metadata = item.get("metadata") or {}
        opset = item.get("opset_version")
        name = item.get("model") or Path(path).stem
        # A name (and sometimes even a file) may be shared by multiple opsets.
        identity = (path, opset)
        if identity in seen:
            continue
        seen.add(identity)
        tags = [tag.replace(" ", "-") for tag in (metadata.get("tags") or []) if isinstance(tag, str)]
        task = metadata.get("task") or next((tag for tag in tags if tag in PIPELINE_TASKS),
                                           tags[1] if len(tags) > 1 else "unlisted")
        record = {"id": f"onnx/{path.removesuffix('.onnx')}@{opset}", "name": name,
               "source": "ONNX Model Zoo", "task": task, "opset": opset,
               "license": metadata.get("license") or item.get("license") or "Not listed per model (zoo: Apache-2.0)",
               "url": "https://github.com/onnx/models/blob/main/" + quote(path),
               "revision": metadata.get("model_sha"), "checked_at": now(), "verdict": "not-analyzed",
               "note": "Metadata only. ONNX graph analysis is not available locally; no model file was downloaded."}
        parameters = metadata.get("parameters")
        if type(parameters) is int and parameters > 0:
            record["parameters"] = parameters
        if catalog_candidate(record, tags=tags):
            yield record


def hf_records(limit, on_error, *, targeted_only=False, on_excluded=None):
    seen = set()
    excluded = set()
    focused = min(24, max(1, limit // 12)) if limit else 0
    listings = [
        ({"filter": "timm"}, min(500, limit // 3)),
        ({"filter": "transformers", "pipeline_tag": "fill-mask", "search": "tiny"}, focused),
        ({"filter": "transformers", "pipeline_tag": "automatic-speech-recognition", "search": "tiny-random"}, focused),
        ({"filter": "transformers", "pipeline_tag": "text-classification", "search": "tiny-random"}, focused),
        ({"filter": "transformers", "pipeline_tag": "audio-classification", "search": "tiny-random"}, focused),
        ({"pipeline_tag": "automatic-speech-recognition"}, focused),
        ({"pipeline_tag": "audio-classification"}, focused),
        ({"pipeline_tag": "text-classification"}, focused),
        ({"pipeline_tag": "tabular-classification"}, focused),
        ({"pipeline_tag": "tabular-regression"}, focused),
        ({}, limit),
    ]
    for filters, quota in listings:
        if len(seen) >= limit:
            break
        if not quota or (targeted_only and filters.get("pipeline_tag") not in AUDIO_TASKS | TEXT_TASKS):
            continue
        params = {"sort": "downloads", "direction": -1, "limit": min(HF_PAGE_SIZE, quota),
                  "expand[]": ["sha", "library_name", "pipeline_tag", "downloads", "likes", "tags", "author",
                               "lastModified", "safetensors", "gguf"], **filters}
        try:
            remaining = quota
            for page in listing_pages(params, pages=(quota + HF_PAGE_SIZE - 1) // HF_PAGE_SIZE + 3,
                                      page_size=HF_PAGE_SIZE):
                for item in page:
                    model_id = item.get("id") if isinstance(item, dict) else None
                    if (not isinstance(model_id, str) or not HUB_ID.fullmatch(model_id)
                            or model_id in seen or model_id in excluded):
                        continue
                    record = hf_record(model_id, item)
                    if not hf_catalog_candidate(record, item):
                        excluded.add(model_id)
                        if on_excluded is not None:
                            on_excluded(record)
                        continue
                    seen.add(model_id)
                    yield record
                    remaining -= 1
                    if not remaining or len(seen) >= limit:
                        break
                if not remaining or len(seen) >= limit:
                    break
        except (httpx.HTTPError, ValueError) as exc:
            label = filters.get("pipeline_tag") or filters.get("filter")
            on_error("Hugging Face" + (f" / {label}" if label else ""), "Discovery stopped; saved entries remain available.")
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
                break


def discover(source, report_error, max_hf, max_timm, *, on_excluded=None):
    if source in {"hf", "hf-text-audio"}:
        for record in hf_records(max_hf, report_error, targeted_only=source == "hf-text-audio",
                                 on_excluded=on_excluded):
            yield record, hf_adapter(record["library_name"], record["task"])
    elif source == "onnx":
        for record in onnx_records():
            yield record, None
    elif source == "timm":
        if max_timm != 0:
            for name in timm_names()[:max_timm]:
                yield installed_record("timm", name), "timm"
    else:
        for name in TORCHVISION_ARCHITECTURES:
            yield installed_record("torchvision", name), "torchvision"
        for name in TORCHAUDIO_ARCHITECTURES:
            yield installed_record("torchaudio", name), "torchaudio"
        for name in REFERENCE_MODELS:
            yield installed_record("reference", name), "reference"


def scrape_status():
    with STATUS_LOCK:
        return {"state": "idle", "phase": "idle", "discovered": 0, "processed": 0, "analyzed": 0,
                "errors": 0, "started_at": None, "finished_at": None, **STATUS}


def update_status(**changes):
    with STATUS_LOCK:
        STATUS.update(changes)


def advance(**counts):
    with STATUS_LOCK:
        for key, count in counts.items():
            STATUS[key] += count


def transformer_jobs(records):
    modalities = {name: [] for name in ("audio", "text", "other")}
    for record in records:
        modalities[model_input_type(record)].append(record)
    for rows in modalities.values():
        rows.sort(key=lambda row: (
            bool(row.get("report")),
            not bool(re.search(r"(?:^|[/_-])tiny(?:[/_-]|$)", row["id"], re.I)),
            not bool(re.search(r"(?:^|[/_-])(?:tiny|mini|small)(?:[/_-]|$)", row["id"], re.I)),
            row.get("library_name") != "transformers",
            -(row.get("downloads") or 0),
        ))
    return (row for group in zip_longest(*modalities.values()) for row in group if row is not None)


def analyze_hub_batch(records, implementation, *, force, on_error):
    deadline = monotonic() + HUB_ANALYSIS_SECONDS

    def check(record):
        token = ANALYSIS_DEADLINE.set(deadline)
        try:
            remaining_time(20)
            candidate = record.copy()
            clear_analysis(candidate)
            checked, failed = hf_analysis(candidate, implementation, pause_on_rate_limit=True)
            remaining_time(20)
            return candidate, checked, failed
        finally:
            ANALYSIS_DEADLINE.reset(token)

    pending = []
    for record in records:
        if not force and record.get("_analysis_key") == [record["revision"], implementation]:
            yield False
        else:
            pending.append(record)
    jobs = transformer_jobs(pending)
    with ThreadPoolExecutor(max_workers=HUB_ANALYSIS_WORKERS) as pool:
        while monotonic() < deadline:
            futures = [pool.submit(check, record) for record in islice(jobs, HUB_ANALYSIS_WORKERS)]
            if not futures:
                return
            limited = False
            for future in futures:
                try:
                    record, checked, failed = future.result()
                except TimeoutError:
                    continue
                except httpx.HTTPStatusError:
                    limited = True
                    continue
                save_discovered(record)
                if failed:
                    on_error(record["id"], record["note"])
                yield checked
            if limited:
                on_error("Hugging Face", "Rate limited; remaining Hub analysis will be retried on the next refresh.")
                return
    on_error("Hugging Face", f"The {HUB_ANALYSIS_SECONDS}-second text/audio analysis budget was reached; "
            "remaining models can be checked on the next refresh.")


def refresh(*, sources=SOURCES, max_hf=MAX_HF, max_timm=None, force=False, track=False):
    errors, pending, keys = [], [], {}

    def progress(**counts):
        if track:
            advance(**counts)

    def error(model_id, message):
        errors.append({"id": model_id, "error": message})
        progress(errors=1)

    if force:
        analyze_structure.cache_clear()
    prune_catalog()
    discovered = processed = analyzed = 0
    transformers_pending = []
    for source in sources:
        if track:
            update_status(phase=f"Discovering {source}")
        try:
            for record, adapter in discover(source, error, max_hf, max_timm, on_excluded=delete_record):
                if adapter:
                    preserve_analysis(record, find_record(record["id"], record["source"]))
                if not catalog_candidate(record):
                    continue
                save(record)
                discovered += 1
                progress(discovered=1)
                if adapter == "transformers":
                    transformers_pending.append(record)
                elif adapter:
                    pending.append((record, adapter))
                else:
                    processed += 1
                    progress(processed=1)
        except (httpx.HTTPError, ValueError, subprocess.TimeoutExpired):
            error(source, "Discovery did not finish; saved entries remain available.")

    if "hf-text-audio" in sources:
        with connect() as conn:
            transformers_pending = [record for (data,) in conn.execute(
                "SELECT data FROM models WHERE source='Hugging Face' AND input_type IN ('audio', 'text', 'other')"
            ) if catalog_candidate(record := json.loads(data))
                and hf_adapter(record.get("library_name"), record["task"]) == "transformers"]
    if transformers_pending:
        if track:
            update_status(phase="Analyzing Hugging Face text and audio")
        for checked in analyze_hub_batch(transformers_pending, implementation_key("transformers"),
                                         force=force, on_error=error):
            processed += 1
            analyzed += checked
            progress(processed=1, analyzed=int(checked))

    for record, source in sorted(pending, key=lambda job: (job[0]["source"] == "Hugging Face", job[1] == "timm")):
        hub = record["source"] == "Hugging Face"
        if source not in keys:
            keys[source] = implementation_key(source)
        key = [record["revision"] if hub else None, keys[source]]
        if track:
            update_status(phase=f"Analyzing {record['source']}")
        if force or record.get("_analysis_key") != key:
            clear_analysis(record)
            if hub:
                try:
                    checked, failed = hf_analysis(record, keys[source], pause_on_rate_limit=True)
                except httpx.HTTPStatusError:
                    error("Hugging Face", "Rate limited; remaining Hub analysis will be retried on the next refresh.")
                    break
            else:
                config = {"source": source, "architecture": record["architecture"]}
                if source == "timm":
                    config["use_default_input"] = True
                checked, failed = apply_analysis(record, config, key)
            if checked:
                analyzed += 1
                if not hub:
                    record["revision"] = record["implementation"]
                if source != "reference":
                    record.pop("note", None)
            if failed:
                error(record["id"], record["note"])
            save_discovered(record)
            progress(analyzed=int(checked))
        processed += 1
        progress(processed=1)
    return {"imported": discovered, "processed": processed, "analyzed": analyzed, "errors": errors}


app = FastAPI(title="EML model atlas", docs_url=None, redoc_url=None)


@app.get("/api/models")
def list_models(q: str = "", source: str = "all", input_type: str = "all", filter: str = "all",
                size: str = "all", sort: str = "downloads", page: int = Query(1, ge=1),
                page_size: int = Query(48, ge=1, le=100)):
    return select_models(q, source, input_type, filter, size, sort, page=page, page_size=page_size)


@app.get("/api/models/export")
def export_models(q: str = "", source: str = "all", input_type: str = "all", filter: str = "all",
                  size: str = "all", sort: str = "downloads"):
    return select_models(q, source, input_type, filter, size, sort)


@app.get("/api/models/{model_id:path}")
def model_detail(model_id: str, source: str | None = None):
    record = find_record(model_id, source)
    if record is None:
        raise HTTPException(404, "Model not found.")
    return public_record(record, full=True)


class ImportRequest(BaseModel):
    link: str = Field(min_length=3, max_length=1000)


@app.post("/api/import")
def import_models(request: ImportRequest):
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another import is running. Please try again shortly.")
    try:
        try:
            ids = resolve_link(request.link)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Hugging Face is unavailable or this link is private/missing.") from exc
        return ingest(ids)
    finally:
        LOCK.release()


def run_scrape(force):
    try:
        result = refresh(force=force, track=True)
    except Exception:
        advance(errors=1)
        update_status(state="failed", phase="Scrape stopped", finished_at=now())
        LOGGER.exception("Catalog scrape stopped unexpectedly")
    else:
        update_status(state="completed", phase="Completed with errors" if result["errors"] else "Completed",
                      finished_at=now())
    finally:
        LOCK.release()


@app.get("/api/scrape/status")
def get_scrape_status():
    return scrape_status()


@app.post("/api/refresh", status_code=202)
def refresh_models(force: bool = False):
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another catalog refresh or import is running.")
    update_status(state="running", phase="Starting", discovered=0, processed=0, analyzed=0,
                  errors=0, started_at=now(), finished_at=None)
    initial = scrape_status()
    try:
        threading.Thread(target=run_scrape, args=(force,), daemon=True).start()
    except RuntimeError:
        update_status(state="failed", phase="Could not start scrape", finished_at=now(), errors=1)
        LOCK.release()
        raise
    return initial


def catalog_html():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):
        version = hashlib.sha256((WEB / name).read_bytes()).hexdigest()[:12]
        html = html.replace(f'/static/{name}"', f'/static/{name}?v={version}"')
    return html


@app.get("/")
def index():
    return HTMLResponse(catalog_html(), headers={"Cache-Control": "no-cache"})


def export_static(output: Path):
    models = [record for record in select_models("", "all", "all", "all", "all", "downloads")
              if catalog_candidate(record)]
    if not models:
        raise ValueError("The catalog is empty. Run --refresh before exporting.")
    html = catalog_html().replace("<body>", "<body data-static-catalog>", 1)
    static = output / "static"
    static.mkdir(parents=True, exist_ok=True)
    for asset in WEB.iterdir():
        if asset.is_file() and asset.name != "index.html":
            shutil.copyfile(asset, static / asset.name)
    (static / "catalog.json").write_text(
        json.dumps(models, ensure_ascii=False, separators=(",", ":")), encoding="utf-8",
    )
    (output / "index.html").write_text(html, encoding="utf-8")
    return len(models)


app.mount("/static", StaticFiles(directory=WEB), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh", action="store_true", help="Scrape and check the catalog, then exit")
    mode.add_argument("--export-static", type=Path, metavar="DIRECTORY",
                      help="Export the saved catalog as a read-only static site, then exit")
    parser.add_argument("--sources", choices=(*SOURCES, "hf-text-audio"), nargs="+", default=SOURCES,
                        help="Refresh only these sources (default: all)")
    parser.add_argument("--max-hf", type=int, default=MAX_HF, help="Maximum Hugging Face entries")
    parser.add_argument("--max-timm", type=int, help="Maximum installed timm architectures (default: all)")
    parser.add_argument("--force", action="store_true", help="Reanalyze unchanged architectures")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 only behind an authenticated proxy")
    args = parser.parse_args()
    if args.refresh:
        if args.max_hf < 0 or (args.max_timm is not None and args.max_timm < 0):
            parser.error("Model limits must be non-negative")
        result = refresh(sources=tuple(dict.fromkeys(args.sources)), max_hf=args.max_hf,
                         max_timm=args.max_timm, force=args.force)
        print(json.dumps(result))
    elif args.export_static is not None:
        try:
            count = export_static(args.export_static)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Exported {count} catalog entries to {args.export_static}")
    else:
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
