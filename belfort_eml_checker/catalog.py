"""Small Hugging Face catalog. No weights, remote code, or Belfort calls."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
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
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

WEB = Path(__file__).with_name("catalog_web")
DB = Path(os.environ.get("CATALOG_DB", ".work/catalog.sqlite3"))
LOCK = threading.Lock()
SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
SEED_SEARCHES = ("repvgg_a0", "repvgg_a1", "resnet18", "resnet10t", "mobilenetv3_small", "efficientnet_b0", "regnetx_002", "ghostnet_050", "mobilevit_xxs", "mnasnet_050")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
    return conn


def records():
    with connect() as conn:
        return [json.loads(row[0]) for row in conn.execute("SELECT data FROM models ORDER BY id")]


def save(record):
    with connect() as conn:
        conn.execute("INSERT OR REPLACE INTO models VALUES (?, ?)", (record["id"], json.dumps(record)))


def hf_json(path: str, params=None):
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
                return json.loads(data)
    raise ValueError("Too many Hugging Face redirects.")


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
                or any(len(values) != 1 for values in query.values())
                or query.get("filter", ["timm"])[0] != "timm"
                or query.get("library", ["timm"])[0] != "timm"
                or query.get("pipeline_tag", ["image-classification"])[0] != "image-classification"):
            raise ValueError("This first adapter supports timm image listings; remove unsupported filters.")
        fields = {key: values[0][:100] for key, values in query.items() if key in {"search", "author", "sort", "pipeline_tag"}}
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
        # Listings are intentionally scoped to timm: a safe, reproducible first adapter.
        data = hf_json("api/models", {"filter": "timm", "sort": "downloads", "direction": -1, "limit": 12, **value})
        return [m["id"] for m in data if SLUG.fullmatch(m.get("id", ""))][:12]
    data = hf_json("api/collections/" + value)
    return [m["id"] for m in data.get("items", []) if m.get("type") == "model" and SLUG.fullmatch(m.get("id", ""))][:12]


@lru_cache(maxsize=100)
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
              "source": "Hugging Face", "downloads": info.get("downloads", 0),
              "likes": info.get("likes", 0), "task": info.get("pipeline_tag", "unlisted"),
              "license": (info.get("cardData") or {}).get("license", "not listed"),
              "revision": info.get("sha"), "checked_at": now(), "verdict": "not-analyzed"}
    if info.get("library_name") != "timm":
        record["note"] = "Metadata imported. Only timm image architectures can be analyzed in this first version."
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


def refresh():
    ids = []
    for search in SEED_SEARCHES:
        data = hf_json("api/models", {"filter": "timm", "author": "timm", "search": search, "sort": "downloads", "direction": -1, "limit": 2})
        ids.extend(m["id"] for m in data)
    return ingest(ids)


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
    return FileResponse(WEB / "index.html")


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
