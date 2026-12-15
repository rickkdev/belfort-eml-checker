"""Small Hugging Face catalog. No weights, remote code, or Belfort calls."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from belfort_eml_checker.catalog_worker import TORCHVISION_ARCHITECTURES

WEB = Path(__file__).with_name("catalog_web")
DB = Path(os.environ.get("CATALOG_DB", ".work/catalog.sqlite3"))
LOCK = threading.Lock()
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
SEED_SEARCHES = ("repvgg_a0", "repvgg_a1", "resnet18", "resnet10t", "mobilenetv3", "mobilenetv2",
                 "efficientnet_b0", "efficientnet_b1", "regnetx", "regnety", "ghostnet", "mnasnet",
                 "mobilevit_xxs", "rexnet")
DISCOVERY_PAGES = 2
PAGE_SIZE = 8
DISCOVERY_LIMIT = 160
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


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def input_type(task):
    if task in {"image-classification", "zero-shot-image-classification", "object-detection",
                "zero-shot-object-detection", "image-segmentation", "depth-estimation",
                "image-feature-extraction", "image-to-image", "mask-generation", "keypoint-detection"}:
        return "image"
    if task in {"tabular", "tabular-classification", "tabular-regression"}:
        return "tabular"
    if task in {"time-series", "time-series-forecasting"}:
        return "time-series"
    return "other"


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    return conn


def records():
    with connect() as conn:
        models = [json.loads(row[0]) for row in conn.execute("SELECT data FROM models ORDER BY id")]
    return [{**model, "input_type": input_type(model.get("task"))} for model in models]


def save(record):
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO models VALUES (?, ?)", (record["id"], json.dumps(record)))


def hf_page(path: str, params=None):
    # Renames may redirect, but no request may leave the fixed HTTPS host.
    url = "https://huggingface.co/" + path
    with httpx.Client(timeout=20, follow_redirects=False) as client:
        for _ in range(4):
            with client.stream("GET", url, params=params,
                               headers={"User-Agent": "belfort-eml-checker-catalog/0.1"}) as response:
                if response.is_redirect:
                    url = urljoin(str(response.url), response.headers.get("location", ""))
                    destination = urlparse(url)
                    if destination.scheme != "https" or destination.netloc != "huggingface.co":
                        raise ValueError("Refused a Hugging Face redirect outside the trusted host.")
                    params = None
                    continue
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data) > 2_000_000:
                        raise ValueError("Hugging Face response exceeded the 2MB limit.")
                return json.loads(data), response.links.get("next", {}).get("url")
    raise ValueError("Too many Hugging Face redirects.")


def hf_json(path: str, params=None):
    return hf_page(path, params)[0]


def model_listing(params, *, pages=DISCOVERY_PAGES):
    """Follow only bounded, same-host model-listing cursors, never arbitrary URLs."""
    path, ids, seen = "api/models", [], set()
    for _ in range(pages):
        data, next_url = hf_page(path, params)
        if not isinstance(data, list):
            raise ValueError("Expected a public model listing.")
        ids.extend(m["id"] for m in data[:PAGE_SIZE] if isinstance(m, dict) and SLUG.fullmatch(m.get("id", "")))
        if not next_url or next_url in seen:
            break
        parsed = urlparse(next_url)
        if (parsed.scheme != "https" or parsed.netloc != "huggingface.co"
                or parsed.path != "/api/models" or parsed.fragment):
            raise ValueError("Refused a pagination link outside the Hugging Face model listing.")
        seen.add(next_url)
        path, params = "api/models?" + parsed.query, None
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


@lru_cache(maxsize=256)
def analyze_config(serialized: str):
    process = subprocess.run(
        [sys.executable, "-m", "belfort_eml_checker.catalog_worker"],
        input=serialized, text=True, capture_output=True, timeout=75,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"},
    )
    if process.returncode != 0:
        return {"error": "The isolated analyzer could not finish this architecture."}
    return json.loads(process.stdout)


def inspect_model(model_id):
    if not SLUG.fullmatch(model_id):
        raise ValueError("Invalid Hugging Face model id.")
    info = hf_json("api/models/" + model_id)
    if SLUG.fullmatch(info.get("id", "")):
        model_id = info["id"]
    record = {"id": model_id, "url": "https://huggingface.co/" + model_id,
              "source": "Hugging Face", "library_name": info.get("library_name"), "downloads": info.get("downloads", 0),
              "likes": info.get("likes", 0), "task": info.get("pipeline_tag", "unlisted"),
              "license": (info.get("cardData") or {}).get("license", "not listed"),
              "revision": info.get("sha"), "checked_at": now(), "verdict": "not-analyzed"}
    record["input_type"] = input_type(record["task"])
    if info.get("library_name") != "timm":
        record["note"] = "Metadata only. This Hub library has no local architecture adapter; compatibility is unverified."
    elif not re.fullmatch(r"[a-f0-9]{40}", info.get("sha", "")):
        record["note"] = "No immutable model revision was available."
    else:
        try:
            config = hf_json(model_id + "/raw/" + info["sha"] + "/config.json")
            record["architecture"] = config.get("architecture", "unlisted")
            if config.get("model_args"):
                record["note"] = "Custom model_args change the default graph. This configuration is not analyzed."
                save(record)
                return record
            # Only use the structural fields; never pass model kwargs from the Hub.
            pretrained = config.get("pretrained_cfg", config)
            structural = {"architecture": config.get("architecture"),
                          "num_classes": config.get("num_classes", pretrained.get("num_classes", 1000)),
                          "pretrained_cfg": {"input_size": pretrained.get("input_size", [3, 224, 224])}}
            result = analyze_config(json.dumps(structural, sort_keys=True))
            if "error" in result:
                record["note"] = result["error"]
            else:
                record.update(result)
                record["verdict"] = result["report"]["verdict"]
        except subprocess.TimeoutExpired:
            record["note"] = "Analysis reached the 75-second limit; this model remains unverified."
        except (httpx.HTTPError, ValueError, TypeError, AttributeError):
            record["note"] = "A valid public timm configuration could not be analyzed."
    save(record)
    return record


def ingest(ids):
    imported, errors = [], []
    for model_id in dict.fromkeys(ids):
        try:
            imported.append(inspect_model(model_id))
        except (httpx.HTTPError, ValueError, TypeError):
            errors.append({"id": model_id, "error": "Could not retrieve public model metadata. Check the link or try again later."})
    return {"imported": imported, "errors": errors, "checked_at": now()}


def local_records():
    """Installed torchvision architectures plus two explicitly untrained fixtures."""
    configs = [("torchvision", name) for name in TORCHVISION_ARCHITECTURES]
    configs += [("reference", name) for name in ("tabular_mlp", "sensor_cnn1d")]
    imported, errors = [], []
    for source, name in configs:
        reference = source == "reference"
        record = {"id": source + "/" + name, "architecture": name,
                  "source": "Local reference" if reference else "torchvision",
                  "task": {"tabular_mlp": "tabular", "sensor_cnn1d": "time-series"}.get(name, "image-classification"),
                  "url": "https://github.com/rickkdev/belfort-eml-checker" if reference else
                         "https://pytorch.org/vision/stable/models/generated/torchvision.models." + name + ".html",
                  "license": "MIT" if reference else "BSD-3-Clause", "checked_at": now(),
                  "verdict": "not-analyzed", "downloads": None}
        if reference:
            record["note"] = "Untrained local compatibility fixture, not a pretrained task model. Static graph only; no accuracy, MLIR compilation, or encrypted execution validated."
        try:
            result = analyze_config(json.dumps({"source": source, "architecture": name}, sort_keys=True))
            if "error" in result:
                record["note"] = result["error"]
            else:
                record.update(result)
                record["revision"] = result["implementation"]
                record["verdict"] = result["report"]["verdict"]
        except (subprocess.TimeoutExpired, ValueError):
            record["note"] = "Local analysis did not finish; this architecture remains unverified."
        save(record)
        imported.append(record)
    return {"imported": imported, "errors": errors, "checked_at": now()}


def refresh():
    result = local_records()
    ids = []
    for search in SEED_SEARCHES:
        try:
            ids.extend(model_listing({"filter": "timm", "search": search, "sort": "downloads",
                                      "direction": -1, "limit": PAGE_SIZE}))
        except (httpx.HTTPError, ValueError):
            result["errors"].append({"id": "Hugging Face / " + search,
                                     "error": "Discovery failed; saved entries and local sources remain available."})
    remote = ingest(list(dict.fromkeys(ids))[:DISCOVERY_LIMIT])
    result["imported"].extend(remote["imported"])
    result["errors"].extend(remote["errors"])
    result["checked_at"] = now()
    return result


app = FastAPI(title="EML model atlas", docs_url=None, redoc_url=None)


@app.get("/api/models")
def list_models():
    return {"models": records(), "scope": "Weights-free static architecture screening; not encrypted validation."}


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


@app.post("/api/refresh")
def refresh_models():
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another import is running. Please try again shortly.")
    try:
        return refresh()
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Could not refresh Hugging Face. The saved catalog is still available.") from exc
    finally:
        LOCK.release()


@app.get("/")
def index():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):
        version = hashlib.sha256((WEB / name).read_bytes()).hexdigest()[:12]
        html = html.replace(f'/static/{name}"', f'/static/{name}?v={version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=WEB), name="static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Scrape and check the starting catalog, then exit")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 only behind an authenticated proxy")
    args = parser.parse_args()
    if args.refresh:
        result = refresh()
        print(json.dumps({"imported": len(result["imported"]), "errors": result["errors"]}))
    else:
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
