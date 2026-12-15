"""Catalog boundary tests use public-metadata fixtures, never a network call."""

import hashlib
from html.parser import HTMLParser
import json
import shutil
import sqlite3
import subprocess
import sys
import threading

import pytest

pytest.importorskip("fastapi", reason="Catalog tests require the web extra")
pytest.importorskip("httpx", reason="Catalog tests require the web extra")
pytest.importorskip("timm", reason="Catalog tests require the web extra")

import httpx
from fastapi.testclient import TestClient

from belfort_eml_checker import catalog


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "DB", tmp_path / "catalog.sqlite3")
    monkeypatch.setattr(catalog, "STATUS", {})
    return TestClient(catalog.app)


def test_catalog_html_revalidates_and_versions_changed_assets(client, tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "WEB", tmp_path)
    (tmp_path / "index.html").write_text(
        '<link href="/static/style.css"><script src="/static/app.js" defer></script>'
    )
    (tmp_path / "app.js").write_text("first script")
    (tmp_path / "style.css").write_text("first style")

    first = client.get("/")
    assert first.headers["cache-control"] == "no-cache"
    script_url = "/static/app.js?v=" + hashlib.sha256(b"first script").hexdigest()[:12]
    style_url = "/static/style.css?v=" + hashlib.sha256(b"first style").hexdigest()[:12]
    assert script_url in first.text
    assert style_url in first.text

    (tmp_path / "app.js").write_text("updated script")
    second = client.get("/")
    assert second.headers["cache-control"] == "no-cache"
    assert script_url not in second.text
    assert style_url in second.text
    assert "/static/app.js?v=" + hashlib.sha256(b"updated script").hexdigest()[:12] in second.text


def test_catalog_html_is_utf8_even_with_a_legacy_system_encoding(client, monkeypatch):
    read_text = catalog.Path.read_text

    def legacy_read_text(path, encoding=None, **kwargs):
        return read_text(path, encoding=encoding or "cp932", **kwargs)

    monkeypatch.setattr(catalog.Path, "read_text", legacy_read_text)
    response = client.get("/")
    assert response.status_code == 200
    assert "↻ Refresh catalog" in response.text


def test_method_explains_all_catalog_verdicts(client):
    html = client.get("/").text
    legend = html.split('<dl class="verdict-legend">')[1].split("</dl>")[0]
    for label in ("No static blockers", "Needs approximation", "Known blockers", "Unknown operations", "Not verifiable"):
        assert f"<dt>{label}</dt><dd>" in legend
    assert "Test accuracy on real inputs." in legend
    assert "custom Python code" in legend and "do not execute repository code or download weights" in legend
    assert ">Passes static check</button>" in html
    assert "<strong>Passes static check</strong> includes graphs with no unsupported or unknown operations." in html
    assert "Encrypted execution was not tested." in html


def test_catalog_header_identifies_belfort_eml_and_uses_local_logo(client):
    header = client.get("/").text.split("<header>")[1].split("</header>")[0]
    assert '<span class="byline">for Belfort Labs eML</span>' in header
    logo_path = "/static/belfort-logo.svg"
    assert header.index(f'<img src="{logo_path}"') < header.index("<span>Model atlas")
    logo = client.get(logo_path)
    assert logo.status_code == 200
    assert logo.headers["content-type"] == "image/svg+xml"
    assert logo.text.startswith("<svg ")


def test_compatibility_tabs_start_with_all_models(client):
    html = client.get("/").text
    tabs = html.split('aria-label="Compatibility filter">')[1].split("</div>")[0]
    assert tabs.split("</button>")[:-1] == [
        '<button data-filter="all" aria-pressed="false">All models',
        '<button data-filter="candidates" aria-pressed="true">Passes static check',
        '<button data-filter="unsupported" aria-pressed="false">Known blockers',
        '<button data-filter="unverified" aria-pressed="false">Not verifiable',
    ]


def test_static_export_includes_frontend_and_public_reports(client, tmp_path, monkeypatch, capsys):
    model = {"id": "org/vision", "name": "Vision ✓", "task": "image-classification",
             "source": "Hugging Face", "verdict": "supported", "parameters": 100,
             "_analysis_key": ["internal"], "report": {"operations": [{"op": "add"}]}}
    catalog.save(model)
    output = tmp_path / "site"
    monkeypatch.setattr(sys, "argv", ["belfort-model-catalog", "--export-static", str(output)])
    catalog.main()
    assert f"Exported 1 catalog entries to {output}" in capsys.readouterr().out
    html = (output / "index.html").read_text(encoding="utf-8")
    assert "<body data-static-catalog>" in html
    assert '<h2 id="catalog-heading">Quick static preview before you compile.</h2>' in html
    assert client.get("/").text.replace("<body>", "<body data-static-catalog>", 1) == html
    static = output / "static"
    for asset in catalog.WEB.iterdir():
        if asset.is_file() and asset.name != "index.html":
            assert (static / asset.name).read_bytes() == asset.read_bytes()
    models = json.loads((static / "catalog.json").read_text(encoding="utf-8"))
    assert models == client.get("/api/models/export").json()
    assert models[0]["report"]["operations"] == [{"op": "add"}]
    assert "_analysis_key" not in models[0]


def test_static_export_rejects_empty_catalog(client, tmp_path):
    output = tmp_path / "site"
    with pytest.raises(ValueError, match="Run --refresh"):
        catalog.export_static(output)
    assert not output.exists()


def test_static_frontend_renders_without_an_api(client, tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("The static frontend regression requires Node")
    for source, verdict in [("timm", "supported"), ("Hugging Face", "not-analyzed")]:
        catalog.save({"id": "timm/resnet", "source": source, "verdict": verdict, "parameters": 100,
                      "name": source + " model", "task": "image-classification"})
    catalog.save({"id": "hub/liked", "source": "Hugging Face", "name": "Liked model", "task": "image-classification",
                  "verdict": "not-analyzed", "likes": 31, "downloads": 10, "author": "Publisher",
                  "license": ["mit", "<custom>"], "last_modified": "2025-01-02T00:00:00Z"})
    catalog.save({"id": "hub/current", "source": "Hugging Face", "name": "Current model",
                  "task": "image-classification", "verdict": "not-analyzed", "likes": 0, "downloads": 50,
                  "last_modified": "2025-02-01T00:00:00Z"})
    catalog.export_static(tmp_path)
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const root = process.argv[1];
const elements = new Map();
const document = {
  querySelector(id) {
    if (!elements.has(id)) elements.set(id, {value: '', addEventListener() {}, setAttribute() {}, textContent: '',
      replaceChildren(value) {this.textContent=value;}, toggleAttribute() {}, showModal() {this.open=true;}});
    return elements.get(id);
  },
  querySelectorAll: () => []
};
for (const [id, value] of Object.entries({size: '15', sort: 'downloads', source: 'all', task: 'all'})) {
  document.querySelector('#'+id).value=value;
}
let requests=0;
const fetch = async url => {
  requests++;
  assert.equal(url, '/static/catalog.json');
  return {ok: true, json: async () => JSON.parse(fs.readFileSync(root+url, 'utf8'))};
};
const context = vm.createContext({document, fetch, URLSearchParams});
vm.runInContext(fs.readFileSync(root+'/static/app.js', 'utf8'), context);
setImmediate(async () => {
  const get = document.querySelector;
  assert.equal(get('#load-error').hidden, true, get('#load-error').textContent);
  assert.match(get('#catalog').innerHTML, /timm model/);
  assert.doesNotMatch(get('#catalog').innerHTML, /Hugging Face model/);
  assert.equal(get('#stat-total').textContent, '4');
  assert.doesNotMatch(get('#catalog').innerHTML, /HF likes|downloads \/ month|model-details-meta/);
  assert.equal(get('#refresh').hidden, true);
  assert.equal(get('#static-catalog-notice').hidden, false);
  await vm.runInContext("details('timm/resnet','timm')", context);
  assert.equal(get('#details').open, true);
  assert.match(get('#detail-content').innerHTML, /No static blockers/);
  await vm.runInContext("filter='all'; load()", context);
  assert.match(get('#catalog').innerHTML, /Hugging Face model/);
  assert.doesNotMatch(get('#catalog').innerHTML, /Current model/);
  get('#size').value='all';
  get('#source').value='Hugging Face';
  get('#task').value='image';
  for (const [sort, names] of [
    ['downloads', ['Current model', 'Liked model', 'Hugging Face model']],
    ['likes', ['Liked model', 'Current model', 'Hugging Face model']],
    ['last_modified', ['Current model', 'Liked model', 'Hugging Face model']]
  ]) {
    get('#sort').value=sort;
    await vm.runInContext("load()", context);
    assert.deepEqual([...get('#catalog').innerHTML.matchAll(/<h3>(.*?)<\/h3>/g)].map(match=>match[1]), names);
  }
  assert.match(get('#catalog').innerHTML, /★<\/span> 0<\/strong>HF likes/);
  assert.match(get('#catalog').innerHTML, /Publisher \/ architecture not identified/);
  assert.match(get('#catalog').innerHTML, /Not verifiable/);
  assert.match(get('#catalog').innerHTML, /IMAGE CLASSIFICATION/);
  assert.match(get('#catalog').innerHTML, /mit, &lt;custom&gt;/);
  assert.match(get('#catalog').innerHTML, /<time datetime="2025-02-01T00:00:00Z">Feb 1, 2025<\/time>/);
  for (const value of ['unverified', 'not-verifiable']) {
    await vm.runInContext(`filter='${value}'; load()`, context);
    assert.match(get('#catalog').innerHTML, /Current model/);
    assert.equal(get('#stat-unverified').textContent, '3');
  }
  await vm.runInContext("filter='all'", context);
  get('#source').value='timm';
  get('#task').value='all';
  await vm.runInContext("load()", context);
  assert.doesNotMatch(get('#catalog').innerHTML, /Hugging Face model/);
  assert.equal(requests, 1);
  await vm.runInContext(`catalogSnapshot().then(models => {
    models.push({id:'timm/gelu', source:'timm', verdict:'needs-approximation', parameters:100});
    return load();
  })`, context);
  assert.match(get('#catalog').innerHTML, /<details class="verdict-help"><summary[^>]*>Needs approximation/);
  assert.match(get('#catalog').innerHTML, /Test accuracy on real inputs/);
  await vm.runInContext("details('timm/gelu','timm')", context);
  assert.match(get('#detail-content').innerHTML, /<p class="detail-approximation">Encrypted math/);

  const links = [
    ['Hugging Face', 'https://huggingface.co/org/model?one=1&two=2'],
    ['timm', 'https://timm.fast.ai/'],
    ['torchvision', 'https://pytorch.org/vision/stable/models/resnet.html'],
    ['torchaudio', 'https://docs.pytorch.org/audio/stable/models/wav2vec2.html'],
    ['ONNX Model Zoo', 'https://github.com/onnx/models/blob/main/model.onnx'],
    ['Local reference', 'https://github.com/rickkdev/belfort-eml-checker']
  ];
  get('#source').value='all';
  const fixtures = links.map(([source, url], i) => ({id: 'logo/'+i, source, url}));
  fixtures.push({id: 'logo/offline', source: 'Local reference'},
                {id: 'logo/invalid', source: 'Local reference', url: 'javascript:void(0)'});
  await vm.runInContext(`catalogSnapshot().then(models => {
    models.splice(0, models.length, ...${JSON.stringify(fixtures)});
    return load();
  })`, context);
  const cards = [...get('#catalog').innerHTML.matchAll(/<article class="model-card">(.*?)<\/article>/gs)];
  assert.equal(cards.length, fixtures.length);
  const marks = new Set();
  for (const [i, [source, url]] of links.entries()) {
    const card = cards[i][1];
    assert.ok(card.startsWith('<div class="card-top"><span class="card-source"><a class="provider-icon" ' +
      `href="${url.replaceAll('&', '&amp;')}" target="_blank" rel="noopener" aria-label="View on ${source}" title="View on ${source}">`), source);
    marks.add(card.match(/<svg[^>]+aria-hidden="true"[^>]*>[\s\S]*?<\/svg>/)[0]);
  }
  assert.equal(marks.size, links.length);
  for (const [, card] of cards.slice(links.length)) {
    assert.match(card, /<span class="provider-icon"><svg/);
    assert.doesNotMatch(card, /<a class="provider-icon"/);
  }
});
"""
    subprocess.run([node, "-e", script, str(tmp_path)], check=True, capture_output=True, text=True)


def test_refresh_feedback_is_not_hidden_by_a_closed_disclosure(client):
    class FeedbackVisibility(HTMLParser):
        def __init__(self):
            super().__init__()
            self.disclosures = []
            self.feedback_visible = False

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "details":
                self.disclosures.append("open" in attrs)
            if attrs.get("id") == "import-feedback":
                self.feedback_visible = all(self.disclosures)

        def handle_endtag(self, tag):
            if tag == "details":
                self.disclosures.pop()

    page = FeedbackVisibility()
    page.feed(client.get("/").text)
    assert page.feedback_visible, "Refresh progress and failures must be visible without opening Import"


@pytest.mark.parametrize("link,expected", [
    ("timm/resnet18.a1_in1k", ("model", "timm/resnet18.a1_in1k")),
    ("https://huggingface.co/timm/resnet18.a1_in1k/", ("model", "timm/resnet18.a1_in1k")),
    ("https://huggingface.co/models?search=repvgg&sort=downloads", ("listing", {"search": "repvgg", "sort": "downloads"})),
    ("https://huggingface.co/collections/timm/small-models-123", ("collection", "timm/small-models-123")),
])
def test_supported_links(link, expected):
    assert catalog.parse_link(link) == expected


@pytest.mark.parametrize("link", [
    "http://huggingface.co/timm/resnet18", "https://huggingface.co.evil.com/a/b",
    "https://huggingface.co@localhost/a/b", "https://127.0.0.1/a/b",
    "https://huggingface.co/a/b/resolve/main/model.pt", "https://huggingface.co/../secret",
    "https://huggingface.co/a/b#fragment", "https://huggingface.co/a/b?download=true",
])
def test_rejects_untrusted_or_non_root_links(link):
    with pytest.raises(ValueError):
        catalog.parse_link(link)


@pytest.mark.parametrize("library_name", ["transformers", "tabpfn", "chronos-forecasting"])
def test_import_non_timm_is_never_marked_compatible(client, monkeypatch, library_name):
    monkeypatch.setattr(catalog, "hf_json", lambda *args: {
        "library_name": library_name, "sha": "a" * 40, "downloads": 19, "likes": 0, "author": "org",
        "lastModified": "2025-01-01T12:00:00Z", "cardData": {"license": "mit"},
    })
    monkeypatch.setattr(catalog, "analyze_config", lambda *_: pytest.fail("Must not construct remote models"))
    response = client.post("/api/import", json={"link": "https://huggingface.co/org/tiny"})
    model = response.json()["imported"][0]
    assert model["library_name"] == library_name
    assert model["verdict"] == "not-analyzed"
    assert "report" not in model
    assert (model["downloads"], model["likes"], model["author"], model["last_modified"], model["license"]) == (
        19, 0, "org", "2025-01-01T12:00:00Z", "mit")
    assert client.get("/api/models").json()["models"] == [model]


def test_revision_pinned_config_only_passes_structural_fields(client, monkeypatch):
    paths = []

    def metadata(path):
        paths.append(path)
        if path.startswith("api/models/"):
            return {"library_name": "timm", "sha": "b" * 40}
        return {"architecture": "resnet18", "num_classes": 1000,
                "pretrained_cfg": {"input_size": [3, 224, 224], "url": "https://evil.test"},
                "trust_remote_code": True}

    def analyze(serialized):
        assert json.loads(serialized) == {"architecture": "resnet18", "num_classes": 1000,
                                          "pretrained_cfg": {"input_size": [3, 224, 224]}}
        return {"report": {"verdict": "unsupported", "counts": {"unsupported": 1}, "operations": []},
                "parameters": 11689512, "input_shape": [1, 3, 224, 224]}

    monkeypatch.setattr(catalog, "hf_json", metadata)
    monkeypatch.setattr(catalog, "analyze_config", analyze)
    model = client.post("/api/import", json={"link": "timm/resnet18"}).json()["imported"][0]
    assert model["verdict"] == "unsupported"
    assert paths[-1] == "timm/resnet18/raw/" + "b" * 40 + "/config.json"


def test_hub_custom_python_is_reported_without_executing_it(client, monkeypatch):
    def hub_json(path):
        if path == "api/models/org/custom":
            return {"library_name": "transformers", "pipeline_tag": "text-classification", "sha": "a" * 40}
        assert path == "org/custom/raw/" + "a" * 40 + "/config.json"
        return {"model_type": "bert", "auto_map": {"AutoModel": "custom.CustomModel"}}

    monkeypatch.setattr(catalog, "hf_json", hub_json)
    monkeypatch.setattr(catalog, "analyze_config", lambda *_: pytest.fail("Must not analyze custom repository code"))
    model = client.post("/api/import", json={"link": "https://huggingface.co/org/custom"}).json()["imported"][0]
    assert model["verdict"] == "not-analyzed"
    assert model["note"] == "This configuration declares custom Python code. Repository code is not executed."
    assert "report" not in model


def test_config_redirect_cannot_request_weights(monkeypatch):
    requests = []

    def redirect(request):
        requests.append(request.url.path)
        return httpx.Response(302, headers={"location": "/org/model/resolve/main/model.safetensors"})

    client = httpx.Client(transport=httpx.MockTransport(redirect))
    monkeypatch.setattr(catalog.httpx, "Client", lambda **kwargs: client)
    path = "org/model/raw/" + "a" * 40 + "/config.json"
    with pytest.raises(ValueError, match="revision-pinned configuration"):
        catalog.hf_json(path)
    assert requests == ["/" + path]


def test_custom_architecture_args_are_not_default_graph_verdicts(client, monkeypatch):
    def metadata(path):
        if path.startswith("api/models/"):
            return {"library_name": "timm", "sha": "b" * 40}
        return {"architecture": "repvgg_a0", "model_args": {"global_pool": "max"}}
    monkeypatch.setattr(catalog, "hf_json", metadata)
    monkeypatch.setattr(catalog, "analyze_config", lambda *_: pytest.fail("Custom graph must not use default architecture"))
    model = client.post("/api/import", json={"link": "org/custom"}).json()["imported"][0]
    assert model["verdict"] == "not-analyzed"
    assert "custom" in model["note"].lower()


def test_listing_and_collection_are_bounded(monkeypatch):
    calls = []

    def metadata(path, params=None):
        calls.append((path, params))
        items = [{"id": f"org/model{i}", "type": "model"} for i in range(20)]
        return {"items": items + [{"id": "../bad", "type": "model"}]}

    monkeypatch.setattr(catalog, "hf_json", metadata)
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: ([{"id": f"org/model{i}"} for i in range(20)], None))
    assert len(catalog.resolve_link("https://huggingface.co/models?search=tiny")) == catalog.PAGE_SIZE
    assert len(catalog.resolve_link("https://huggingface.co/collections/org/tiny-123")) == 12


def test_listing_preserves_author_filter(monkeypatch):
    calls = []
    def metadata(path, params=None):
        calls.append(params)
        return [], None
    monkeypatch.setattr(catalog, "hf_page", metadata)
    catalog.resolve_link("https://huggingface.co/models?author=alice&search=resnet18&sort=likes")
    assert calls[0]["author"] == "alice"
    assert calls[0]["sort"] == "likes"


def test_listing_preserves_image_classification_task(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: (calls.append(params) or [], None))
    catalog.resolve_link("https://huggingface.co/models?pipeline_tag=image-classification&search=tiny")
    assert calls[0]["pipeline_tag"] == "image-classification"


@pytest.mark.parametrize("sort,api_sort", [("created", "createdAt"), ("modified", "lastModified")])
def test_listing_maps_website_date_sorts(sort, api_sort):
    assert catalog.parse_link(f"https://huggingface.co/models?sort={sort}") == ("listing", {"sort": api_sort})


def test_non_image_listing_is_preserved_without_timm_filter(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: (calls.append(params) or [], None))
    catalog.resolve_link("https://huggingface.co/models?pipeline_tag=text-generation&library=transformers")
    assert calls[0]["pipeline_tag"] == "text-generation"
    assert calls[0]["filter"] == "transformers"


def test_library_and_tag_listing_filters_are_combined(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: (calls.append(params) or [], None))
    catalog.resolve_link("https://huggingface.co/models?library=timm&filter=license:mit")
    assert calls[0]["filter"] == ["license:mit", "timm"]


@pytest.mark.parametrize("task", ["object-detection", "text-generation", "tabular-regression", "time-series-forecasting"])
def test_legacy_task_filter_is_a_pipeline_constraint(monkeypatch, task):
    calls = []
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: (calls.append(params) or [], None))
    catalog.resolve_link(f"https://huggingface.co/models?library=timm&filter={task}")
    assert calls[0]["pipeline_tag"] == task
    assert calls[0]["filter"] == "timm"


def test_conflicting_task_filters_are_rejected():
    with pytest.raises(ValueError, match="task"):
        catalog.parse_link("https://huggingface.co/models?filter=object-detection&pipeline_tag=image-classification")


@pytest.mark.parametrize("task,kind", [
    ("image-classification", "image"), ("object-detection", "image"),
    ("image-text-to-text", "image"),
    ("tabular-classification", "tabular"), ("tabular-regression", "tabular"),
    ("time-series-forecasting", "time-series"), ("time-series", "time-series"),
    ("tabular", "tabular"), ("text-generation", "text"),
    ("sentence-similarity", "text"), ("automatic-speech-recognition", "audio"),
    ("audio-classification", "audio"), ("unlisted", "other"),
])
def test_hub_tasks_map_to_input_filters(client, task, kind):
    catalog.save({"id": "org/model", "task": task})
    model = client.get("/api/models").json()["models"][0]
    assert model["input_type"] == kind


@pytest.mark.parametrize("previous_schema", [None, 1, 2])
def test_multimodal_image_tasks_are_included_in_filtered_results_and_exports(client, previous_schema):
    record = {"id": "microsoft/Florence-2-base", "source": "Hugging Face",
              "task": "image-text-to-text", "verdict": "not-analyzed"}
    catalog.save(record)
    catalog.save({"id": "org/text-only", "source": "Hugging Face", "task": "text-generation"})
    if previous_schema is not None:
        with catalog.connect() as conn:
            conn.execute("UPDATE models SET input_type='other' WHERE model_id=?", (record["id"],))
            conn.execute(f"PRAGMA user_version={previous_schema}")
    params = {"source": "Hugging Face", "input_type": "image"}
    for endpoint in ("/api/models", "/api/models/export"):
        result = client.get(endpoint, params=params).json()
        models = result["models"] if isinstance(result, dict) else result
        assert [m["id"] for m in models] == [record["id"]]
        assert models[0]["input_type"] == "image"
        assert models[0]["verdict"] == "not-analyzed"


def test_invalid_link_and_busy_import(client):
    assert client.post("/api/import", json={"link": "https://localhost/a/b"}).status_code == 400
    with catalog.LOCK:
        assert client.post("/api/import", json={"link": "org/tiny"}).status_code == 409
        assert client.post("/api/refresh").status_code == 409


def test_upstream_failure_preserves_saved_catalog(client, monkeypatch):
    catalog.save({"id": "org/saved", "verdict": "not-analyzed"})
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("Unavailable")
    monkeypatch.setattr(catalog, "hf_page", unavailable)
    result = catalog.refresh(sources=("hf",))
    assert {error["id"] for error in result["errors"]} >= {"Hugging Face", "Hugging Face / timm"}
    assert client.get("/api/models").json()["models"][0]["id"] == "org/saved"


def test_background_scrape_lifecycle(client, monkeypatch):
    started, finish = threading.Event(), threading.Event()

    def discover(source, *_, on_excluded=None):
        if source != "hf":
            return
        yield {"id": "org/saved", "source": "Hugging Face", "verdict": "not-analyzed"}, None
        started.set()
        assert finish.wait(5)

    monkeypatch.setattr(catalog, "discover", discover)
    assert client.get("/api/scrape/status").json()["state"] == "idle"
    try:
        response = client.post("/api/refresh")
        assert response.status_code == 202
        assert response.json()["started_at"]
        assert started.wait(3)
        assert client.post("/api/refresh").status_code == 409
        assert client.post("/api/import", json={"link": "org/tiny"}).status_code == 409
        listing = client.get("/api/models").json()
        assert listing["models"][0]["id"] == "org/saved"
        assert listing["scrape"]["state"] == "running"
        assert listing["scrape"]["discovered"] == listing["scrape"]["processed"] == 1
    finally:
        finish.set()
        assert catalog.LOCK.acquire(timeout=3)
        catalog.LOCK.release()
    status = client.get("/api/scrape/status").json()
    assert (status["state"], status["analyzed"], status["errors"]) == ("completed", 0, 0)
    assert status["finished_at"]


def test_hub_renames_follow_only_same_host_redirects(monkeypatch):
    import httpx
    requested = []
    def handler(request):
        requested.append(str(request.url))
        if request.url.path.endswith("/old"):
            return httpx.Response(307, headers={"location": "/api/models/org/new"})
        return httpx.Response(200, json={"id": "org/new"})
    original = httpx.Client
    monkeypatch.setattr(catalog.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    assert catalog.hf_json("api/models/org/old")["id"] == "org/new"
    assert requested == ["https://huggingface.co/api/models/org/old", "https://huggingface.co/api/models/org/new"]


def test_hub_redirect_cannot_leave_fixed_host(monkeypatch):
    import httpx
    requested = []
    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(307, headers={"location": "https://127.0.0.1/secret"})
    original = httpx.Client
    monkeypatch.setattr(catalog.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    with pytest.raises(ValueError, match="redirect"):
        catalog.hf_json("api/models/org/old")
    assert len(requested) == 1


def test_real_bounded_graph_uses_checker():
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"architecture": "repvgg_a0", "num_classes": 10,
                      "pretrained_cfg": {"input_size": [3, 32, 32]}})
    assert result["parameters"] < 15_000_000
    assert result["report"]["verdict"] == "needs-approximation"
    assert sum(result["report"]["counts"].values()) > 20
    assert any(op["source"] and op["occurrences"] for op in result["report"]["operations"])
    assert result["report"]["local_compile"]["status"] == "not-requested"


def test_regnet_falls_back_when_constructor_needs_tensor_values():
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"architecture": "regnetx_002", "pretrained_cfg": {"input_size": [3, 32, 32]}})
    assert result["parameters"] < 15_000_000
    assert result["report"]["operations"]


def test_large_regnet_is_rejected_without_allocating_real_parameters(monkeypatch):
    import torch
    from belfort_eml_checker.catalog_worker import OutsideBounds, analyze

    parameter = torch.nn.Parameter.__new__

    def require_meta(cls, data=None, requires_grad=True):
        assert data is None or data.is_meta, "Oversized models must not allocate real weights"
        return parameter(cls, data, requires_grad)

    monkeypatch.setattr(torch.nn.Parameter, "__new__", require_meta)
    with pytest.raises(OutsideBounds, match="15M parameter"):
        analyze({"architecture": "regnety_320"})


def test_refresh_prunes_large_timm_model_with_high_resolution_input(client, monkeypatch):
    name = "vit_base_patch16_384"
    catalog.save(catalog.installed_record("timm", name))
    monkeypatch.setattr(catalog, "timm_names", lambda: [name])
    assert catalog.refresh(sources=("timm",))["errors"] == []
    assert catalog.find_record("timm/" + name) is None


@pytest.mark.parametrize("config", [
    {"architecture": "remote_custom_code"},
    {"architecture": "resnet18", "num_classes": 10000000},
    {"architecture": "resnet18", "pretrained_cfg": {"input_size": [3, 99999, 99999]}},
    {"source": "torchvision", "architecture": "resnet152"},
    {"source": "remote", "architecture": "resnet18"},
])
def test_analyzer_rejects_unbounded_configuration(config):
    from belfort_eml_checker.catalog_worker import analyze
    with pytest.raises(ValueError):
        analyze(config)


def test_pagination_follows_cursor_deduplicates_and_stops(monkeypatch):
    calls = []
    def page(path, params):
        calls.append((path, params))
        return [{"id": "org/shared"}, {"id": f"org/page{len(calls)}"}, {"id": "../bad"}], "https://huggingface.co/api/models?cursor=next"
    monkeypatch.setattr(catalog, "hf_page", page)
    assert catalog.model_listing({"filter": "timm"}) == ["org/shared", "org/page1", "org/page2"]
    assert calls == [("api/models", {"filter": "timm"}), ("api/models?cursor=next", None)]


@pytest.mark.parametrize("url", ["https://127.0.0.1/api/models", "https://huggingface.co/evil", "http://huggingface.co/api/models"])
def test_pagination_cannot_leave_listing(monkeypatch, url):
    calls = []
    monkeypatch.setattr(catalog, "hf_page", lambda *args: (calls.append(args) or [], url))
    with pytest.raises(ValueError, match="pagination"):
        catalog.model_listing({})
    assert len(calls) == 1


def test_refresh_grows_discovery_and_keeps_partial_results(client, monkeypatch):
    calls = []
    def listing(path, params):
        calls.append((path, params))
        if params and params.get("filter") == "timm":
            assert {"likes", "downloads", "author", "lastModified"} <= set(params["expand[]"])
            return [{"id": "timm/variant", "library_name": "timm", "sha": "a" * 40, "likes": 5,
                     "author": "timm", "lastModified": "2025-01-01T12:00:00Z"}], None
        if params and params.get("pipeline_tag"):
            return [], None
        page = int(path.split("=")[-1]) if "cursor" in path else 1
        if page == 5:
            raise httpx.HTTPStatusError("Rate limited", request=httpx.Request("GET", "https://huggingface.co/api/models"),
                                        response=httpx.Response(429))
        models = [{"id": f"org/model-{page}-{i}", "library_name": "transformers", "tags": ["license:mit"]}
                  for i in range(100)]
        models.append({"id": "org/shared"})
        return models, f"https://huggingface.co/api/models?cursor={page+1}"

    monkeypatch.setattr(catalog, "hf_page", listing)
    monkeypatch.setattr(catalog, "hf_json", lambda path: {"architecture": "resnet18"})
    monkeypatch.setattr(catalog, "analyze_config", lambda _: {"error": "Over the limit", "skipped": True})
    result = catalog.refresh(sources=("hf",), max_hf=700)
    ids = [m["id"] for m in client.get("/api/models/export").json()]
    assert len(ids) == result["imported"] == 401
    assert len(set(ids)) == len(ids)
    assert "org/model-4-99" in ids and "timm/variant" in ids
    assert calls[-1][0] == "api/models?cursor=5"
    assert len(result["errors"]) == 1
    assert all("author" not in params for _, params in calls if params)
    assert client.get("/api/models/org/model-1-0").json()["license"] == "mit"
    variant = client.get("/api/models/timm/variant").json()
    assert (variant["likes"], variant["author"], variant["last_modified"]) == (5, "timm", "2025-01-01T12:00:00Z")
    assert variant["downloads"] is None


def test_installed_timm_uses_bounded_worker_and_reuses_analysis(client, monkeypatch):
    worker_calls, analyzed = [], []
    monkeypatch.setattr(catalog, "run_worker", lambda *args: worker_calls.append(args) or ["resnet34", "vit_huge"])
    def analyze(serialized):
        analyzed.append(json.loads(serialized))
        if analyzed[-1]["architecture"] == "vit_huge":
            return {"error": "This model exceeds the 15M parameter analysis limit.", "skipped": True}
        return {"implementation": "timm test", "report": {"verdict": "supported"}}

    monkeypatch.setattr(catalog, "analyze_config", analyze)
    first = catalog.refresh(sources=("timm",))
    assert first == {"imported": 2, "processed": 2, "analyzed": 1, "errors": []}
    assert worker_calls == [("--list-timm",)]
    assert analyzed[0] == {"source": "timm", "architecture": "resnet34", "use_default_input": True}
    assert client.get("/api/models/timm/vit_huge").json()["verdict"] == "not-analyzed"
    second = catalog.refresh(sources=("timm",))
    assert second["analyzed"] == 0 and len(analyzed) == 2
    assert catalog.refresh(sources=("timm",), max_timm=1, force=True)["analyzed"] == 1
    assert len(analyzed) == 3
    catalog.save({"id": "timm/resnet34", "source": "Hugging Face", "verdict": "unknown"})
    assert client.get("/api/models/timm/resnet34?source=timm").json()["verdict"] == "supported"
    assert client.get("/api/models/timm/resnet34?source=Hugging+Face").json()["verdict"] == "unknown"


def test_hub_analysis_is_reused_only_for_the_same_revision_and_implementation(client, monkeypatch):
    info = {"id": "org/model", "library_name": "timm", "sha": "a" * 40}
    calls, implementation = [], ["version 1"]
    monkeypatch.setattr(catalog, "implementation_key", lambda _: implementation.copy())
    monkeypatch.setattr(catalog, "hf_page", lambda path, params: ([info], None))
    monkeypatch.setattr(catalog, "hf_json", lambda path: calls.append(path) or {"architecture": "resnet18"})
    monkeypatch.setattr(catalog, "analyze_config", lambda _: {"report": {"verdict": "supported"}})
    assert catalog.refresh(sources=("hf",))["analyzed"] == 1
    assert catalog.refresh(sources=("hf",))["analyzed"] == 0
    info["sha"] = "b" * 40
    assert catalog.refresh(sources=("hf",))["analyzed"] == 1
    implementation[0] = "version 2"
    assert catalog.refresh(sources=("hf",))["analyzed"] == 1
    assert len(calls) == 3 and calls[0] != calls[1] == calls[2]


def test_hub_config_rate_limit_defers_remaining_analysis(client, monkeypatch):
    monkeypatch.setattr(catalog, "hf_page", lambda *_: ([
        {"id": f"org/model-{i}", "library_name": "timm", "sha": "a" * 40} for i in range(3)
    ], None))
    calls = []
    def unavailable(path):
        calls.append(path)
        raise httpx.HTTPStatusError("Rate limited", request=httpx.Request("GET", "https://huggingface.co/" + path),
                                    response=httpx.Response(429))
    monkeypatch.setattr(catalog, "hf_json", unavailable)
    result = catalog.refresh(sources=("hf",))
    assert len(calls) == len(result["errors"]) == 1
    assert result["imported"] == 3 and result["analyzed"] == result["processed"] == 0
    assert client.get("/api/models?filter=unverified").json()["total"] == 3
    assert client.get("/api/models?filter=not-verifiable").json()["total"] == 3


@pytest.mark.parametrize("status", [200, 307, 429])
def test_onnx_discovery_only_requests_manifest(client, monkeypatch, status):
    requested = []
    def handler(request):
        requested.append(str(request.url))
        if status == 307:
            return httpx.Response(status, headers={"location": "https://example.com/model.onnx"})
        if status == 429:
            return httpx.Response(status)
        return httpx.Response(200, json=[
            {"model": "An ONNX model", "model_path": "vision/model.onnx", "opset_version": 13,
             "metadata": {"tags": ["vision", "image classification"], "license": "MIT"}},
            {"model": "Bad path", "model_path": "../model.onnx"},
        ])

    original = httpx.Client
    monkeypatch.setattr(catalog.httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    result = catalog.refresh(sources=("onnx",))
    assert requested == [catalog.ONNX_MANIFEST]
    assert result["analyzed"] == 0
    if status != 200:
        assert len(result["errors"]) == 1
        assert client.get("/api/models").json()["total"] == 0
        return
    model = client.get("/api/models/onnx/vision/model@13").json()
    assert (model["source"], model["task"], model["opset"], model["license"], model["verdict"]) == (
        "ONNX Model Zoo", "image-classification", 13, "MIT", "not-analyzed")
    assert model["url"] == "https://github.com/onnx/models/blob/main/vision/model.onnx"
    assert "not available" in model["note"]
    assert result["imported"] == 1


def test_onnx_vision_input_filter_includes_manifest_categories_and_existing_rows(client, monkeypatch):
    monkeypatch.setattr(catalog, "public_json", lambda *args, **kwargs: ([
        {"model_path": "validated/vision/classification/new.onnx", "opset_version": 13,
         "metadata": {"tags": ["vision", "classification"]}},
        {"model_path": "validated/text/qa.onnx", "opset_version": 13,
         "metadata": {"tags": ["text", "machine comprehension"]}},
    ], None))
    catalog.save({"id": "onnx/vision/old@13", "source": "ONNX Model Zoo", "task": "classification"})
    with catalog.connect() as conn:
        conn.execute("UPDATE models SET input_type='other' WHERE model_id='onnx/vision/old@13'")
        conn.execute("PRAGMA user_version=0")
    catalog.refresh(sources=("onnx",))
    models = client.get("/api/models?source=ONNX+Model+Zoo&input_type=image").json()["models"]
    assert {m["id"] for m in models} == {"onnx/vision/old@13", "onnx/validated/vision/classification/new@13"}
    assert all(m["input_type"] == "image" for m in models)


def test_onnx_refresh_excludes_gpt2_but_keeps_other_machine_comprehension_models(client, monkeypatch):
    root = "validated/text/machine_comprehension"
    paths = ["gpt-2/model/gpt2-10", "gpt-2/model/gpt2-lm-head-10", "bidaf/model/bidaf-10"]
    monkeypatch.setattr(catalog, "public_json", lambda *args, **kwargs: ([
        {"model_path": f"{root}/{path}.onnx", "opset_version": 10,
         "metadata": {"tags": ["text", "machine comprehension"]}} for path in paths
    ], None))
    catalog.save({"id": f"onnx/{root}/{paths[0]}@10", "source": "ONNX Model Zoo",
                  "task": "machine-comprehension"})
    assert catalog.refresh(sources=("onnx",))["imported"] == 1
    assert [model["id"] for model in client.get("/api/models/export").json()] == [f"onnx/{root}/{paths[2]}@10"]


@pytest.mark.parametrize("name,shape", [
    ("tabular_mlp", [1, 12]), ("sensor_cnn1d", [1, 3, 32]),
    ("tabular_residual_mlp", [1, 32]), ("audio_waveform_cnn", [1, 1, 1024]),
    ("text_embedding_pool", [1, 16, 32]),
])
def test_real_non_image_reference_graphs(name, shape):
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"source": "reference", "architecture": name})
    assert result["input_shape"] == shape
    assert result["report"]["verdict"] == "supported"
    assert result["report"]["local_compile"]["status"] == "not-requested"
    assert "sha256:" in result["implementation"]
    assert sum(result["report"]["counts"].values()) >= (2 if name == "text_embedding_pool" else 3)


def test_real_torchvision_graph_without_weights():
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"source": "torchvision", "architecture": "squeezenet1_1",
                      "pretrained_cfg": {"input_size": [3, 32, 32]}})
    assert result["parameters"] < 15_000_000
    assert result["implementation"].startswith("torchvision ")
    assert result["report"]["counts"]["unsupported"] > 0  # Stock max pooling is not silently fixed.
    assert result["report"]["local_compile"]["status"] == "not-requested"


def test_local_sources_keep_provenance_and_fixture_labels(client, monkeypatch):
    monkeypatch.setattr(catalog, "analyze_config", lambda _: {
        "implementation": "installed-test-version", "report": {"verdict": "supported"},
    })
    catalog.refresh(sources=("local",))
    entries = client.get("/api/models/export").json()
    assert len(entries) == 33
    resnet = next(m for m in entries if m["id"] == "torchvision/resnet18")
    assert resnet["url"] == "https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html"
    assert resnet["implementation"] == "installed-test-version"
    assert resnet["revision"] == "installed-test-version"
    references = [m for m in entries if m["source"] == "Local reference"]
    assert {m["task"] for m in references} == {"tabular", "time-series", "sentence-similarity", "audio-classification"}
    assert all("Untrained" in m["note"] and m["downloads"] is None for m in references)


@pytest.mark.parametrize("limit", [0, 1, 11])
def test_targeted_hub_discovery_with_small_limit(monkeypatch, limit):
    queries = []

    def pages(params, **kwargs):
        queries.append(params)
        yield [{"id": "org/tiny", "pipeline_tag": params["pipeline_tag"]}]

    monkeypatch.setattr(catalog, "listing_pages", pages)
    records = list(catalog.hf_records(limit, pytest.fail, targeted_only=True))
    assert [record["id"] for record in records] == (["org/tiny"] if limit else [])
    assert bool(queries) == bool(limit)


@pytest.mark.parametrize("item", [
    *({"pipeline_tag": task} for task in (
        "text-generation", "image-text-to-text", "text-to-image", "text-to-video",
        "image-to-video", "image-to-image", "video-to-video", "audio-text-to-text",
        "summarization", "translation",
    )),
    {"library_name": "diffusers"}, {"library_name": "GGUF"}, {"library_name": "basalt"},
    {"tags": ["license:mit", "format:gguf"]}, {"tags": ["text-generation"]},
    {"gguf": {"architecture": "llama"}},
    {"id": "org/example-GGUF"}, {"id": "org/example_GGUFs"},
    {"id": "org/example-AWQ"}, {"id": "org/example-MLX-4bit"},
    {"id": "org/tiny-LlamaForCausalLM"},
    {"parameters": 50_000_001}, {"safetensors": {"total": 70_000_000}},
    *({"id": f"org/model-{size}"} for size in ("7B", "14B", "27B", "35B", "1.5B", "0.5B", "70M", "8x7B", "8x10M")),
    {"id": "org/model-70M", "safetensors": {"total": "unknown"}},
])
def test_hub_discovery_rejects_non_catalog_models_before_counting_quota(monkeypatch, item):
    def pages(params, **kwargs):
        assert {"gguf", "safetensors"} <= set(params["expand[]"])
        yield [{"id": "org/excluded", **item}, None, {"id": "org/eligible"}]

    monkeypatch.setattr(catalog, "listing_pages", pages)
    assert [record["id"] for record in catalog.hf_records(1, pytest.fail)] == ["org/eligible"]


def test_hub_discovery_keeps_small_models_and_unknown_sizes(monkeypatch):
    items = [
        {"id": "org/mobilenet", "pipeline_tag": "image-classification", "safetensors": {"total": 5_000_000}},
        {"id": "org/audio-q8", "pipeline_tag": "audio-classification"},
        {"id": "org/regression", "pipeline_tag": "tabular-regression", "safetensors": {}},
        {"id": "org/encoder-50M", "pipeline_tag": "feature-extraction"},
        {"id": "org/model-0.05B", "pipeline_tag": "text-classification"},
        {"id": "org/classifier-70M", "parameters": 50_000_000, "pipeline_tag": "text-classification"},
        {"id": "timm/vit_small_patch14_dinov2.lvd142m", "pipeline_tag": "image-classification"},
    ]
    monkeypatch.setattr(catalog, "listing_pages", lambda *_args, **_kwargs: iter([items]))
    records = list(catalog.hf_records(60, pytest.fail))
    assert [record["id"] for record in records] == [item["id"] for item in items]
    assert records[0]["parameters"] == 5_000_000
    assert records[-2]["parameters"] == 50_000_000


def test_hub_discovery_can_return_no_eligible_models(monkeypatch):
    monkeypatch.setattr(catalog, "listing_pages", lambda *_args, **_kwargs:
                        iter([[{"id": "org/model-27B", "tags": 123}]]))
    assert list(catalog.hf_records(1, pytest.fail)) == []


@pytest.mark.parametrize("metadata", [{"safetensors": {"total": 80_000_000}}, {"gguf": {"architecture": "llama"}}])
def test_hub_refresh_deletes_cached_models_excluded_by_listing_metadata(client, monkeypatch, metadata):
    model_id = "org/old"
    catalog.save(catalog.hf_record(model_id, {"pipeline_tag": "image-classification"}))
    catalog.save({"id": "org/kept", "source": "Hugging Face", "task": "image-classification"})
    monkeypatch.setattr(catalog, "hf_page", lambda *_: ([{"id": model_id, **metadata}], None))
    assert list(catalog.hf_records(1, pytest.fail)) == []
    assert catalog.find_record(model_id) is not None
    assert catalog.refresh(sources=("hf-text-audio",), max_hf=1)["imported"] == 0
    assert [model["id"] for model in client.get("/api/models/export").json()] == ["org/kept"]


def test_refresh_prunes_oversized_cached_and_analyzed_models(client, monkeypatch):
    catalog.save({"id": "org/old", "source": "Hugging Face", "parameters": 51_000_000})
    monkeypatch.setattr(catalog, "timm_names", lambda: ["too_large", "small_enough"])
    monkeypatch.setattr(catalog, "analyze_config", lambda config: {
        "error": "This model exceeds the 15M parameter analysis limit.", "skipped": True,
        "parameters": 60_000_000 if json.loads(config)["architecture"] == "too_large" else 25_000_000,
    })
    assert catalog.refresh(sources=("timm",))["errors"] == []
    entries = client.get("/api/models/export").json()
    assert [(entry["id"], entry["parameters"]) for entry in entries] == [("timm/small_enough", 25_000_000)]


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "GPT2LMHeadModel"])
def test_refresh_rejects_untagged_causal_language_model_before_analysis(client, monkeypatch, architecture):
    monkeypatch.setattr(catalog, "hf_page", lambda *_: ([
        {"id": "org/untagged", "library_name": "transformers", "sha": "a" * 40},
    ], None))
    monkeypatch.setattr(catalog, "hf_json", lambda _: {"model_type": "decoder", "architectures": [architecture]})
    monkeypatch.setattr(catalog, "analyze_config", lambda _: pytest.fail("Must not analyze this LLM"))
    assert catalog.refresh(sources=("hf",))["errors"] == []
    assert client.get("/api/models/export").json() == []


def test_refresh_keeps_masked_bert_lm_head_but_rejects_gpt2_lm_head(client, monkeypatch):
    configs = {
        "org/masked-bert": {"model_type": "bert", "architectures": ["BertLMHeadModel"], "is_decoder": False},
        "org/causal-gpt": {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]},
    }
    monkeypatch.setattr(catalog, "hf_page", lambda *_: ([
        {"id": model_id, "library_name": "transformers", "sha": "a" * 40,
         "pipeline_tag": "fill-mask" if model_id == "org/masked-bert" else "unlisted"}
        for model_id in configs
    ], None))
    monkeypatch.setattr(catalog, "hf_json", lambda path: configs[path.split("/raw/")[0]])

    def analyze(serialized):
        assert json.loads(serialized)["config"] == configs["org/masked-bert"]
        return {"architecture": "BertLMHeadModel", "parameters": 4_837_888,
                "report": {"verdict": "unsupported"}}

    monkeypatch.setattr(catalog, "analyze_config", analyze)
    result = catalog.refresh(sources=("hf",))
    assert result["analyzed"] == 1 and result["errors"] == []
    entries = client.get("/api/models/export").json()
    assert [(entry["id"], entry["architecture"]) for entry in entries] == [
        ("org/masked-bert", "BertLMHeadModel"),
    ]


def test_import_cannot_add_filtered_models_back(client, monkeypatch):
    monkeypatch.setattr(catalog, "hf_json", lambda _: {"pipeline_tag": "text-generation"})
    result = client.post("/api/import", json={"link": "org/excluded"}).json()
    assert result["imported"] == []
    assert result["errors"] == [{"id": "org/excluded", "error": "This model is outside the catalog scope."}]
    assert client.get("/api/models/org/excluded").status_code == 404


@pytest.mark.parametrize("targeted_only", [False, True])
def test_hub_discovery_stops_at_global_limit(monkeypatch, targeted_only):
    queries = []

    def pages(params, **kwargs):
        queries.append(params)
        yield [{"id": f"org/model-{len(queries)}"}]

    monkeypatch.setattr(catalog, "listing_pages", pages)
    records = list(catalog.hf_records(1, pytest.fail, targeted_only=targeted_only))
    assert [record["id"] for record in records] == ["org/model-1"]
    assert len(queries) == 1


def test_non_image_discovery_keeps_hub_tabular_metadata_and_checks_transformers(client, monkeypatch):
    items = {
        "tabular-regression": {"id": "org/tabular", "library_name": "tabpfn"},
        "automatic-speech-recognition": {"id": "org/speech", "library_name": "transformers"},
        "fill-mask": {"id": "org/text", "library_name": "sentence-transformers"},
    }
    config_paths = []

    def page(_, params):
        task = params.get("pipeline_tag")
        return ([{**items[task], "pipeline_tag": task, "sha": "a" * 40}] if task in items else []), None

    def config(path):
        config_paths.append(path)
        return {"model_type": "wav2vec2" if path.startswith("org/speech") else "bert"}

    monkeypatch.setattr(catalog, "hf_page", page)
    monkeypatch.setattr(catalog, "hf_json", config)
    monkeypatch.setattr(catalog, "analyze_config", lambda serialized: {
        "report": {"verdict": "unsupported"}, "implementation": "transformers test",
    } if json.loads(serialized)["source"] == "transformers" else pytest.fail("Unexpected adapter"))
    assert catalog.refresh(sources=("hf",), max_hf=36)["analyzed"] == 2
    assert set(config_paths) == {f"org/{name}/raw/" + "a" * 40 + "/config.json" for name in ("text", "speech")}
    for kind, name, verdict in (("audio", "speech", "unsupported"), ("text", "text", "unsupported"),
                                ("tabular", "tabular", "not-analyzed")):
        models = client.get("/api/models", params={"input_type": kind}).json()["models"]
        assert [(m["id"], m["verdict"]) for m in models] == [(f"org/{name}", verdict)]


@pytest.mark.parametrize("previous_schema", [1, 2])
def test_cached_hub_rows_reindexed_for_new_input_types(client, previous_schema):
    catalog.save({"id": "org/text", "task": "fill-mask"})
    catalog.save({"id": "org/speech", "task": "automatic-speech-recognition"})
    with catalog.connect() as conn:
        conn.execute("UPDATE models SET input_type='other'")
        conn.execute(f"PRAGMA user_version={previous_schema}")
    assert [m["id"] for m in client.get("/api/models?input_type=text").json()["models"]] == ["org/text"]
    assert [m["id"] for m in client.get("/api/models?input_type=audio").json()["models"]] == ["org/speech"]


@pytest.mark.parametrize("config,op,shape", [
    ({"model_type": "bert", "architectures": ["BertForMaskedLM"], "hidden_size": 32, "intermediate_size": 64,
      "num_hidden_layers": 1, "num_attention_heads": 4, "vocab_size": 100}, "aten.embedding", [1, 16]),
    ({"model_type": "wav2vec2", "architectures": ["Wav2Vec2ForCTC"], "hidden_size": 32, "intermediate_size": 64,
      "num_hidden_layers": 1, "num_attention_heads": 4, "conv_dim": [8, 8], "conv_stride": [5, 2],
      "conv_kernel": [40, 3], "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4,
      "feat_extract_dropout": 0.0, "hidden_dropout_prob": 0.1, "gradient_checkpointing": False},
     "aten.softmax", [1, 4096]),
    ({"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "n_embd": 32, "n_layer": 1,
      "n_head": 4, "n_positions": 32, "n_ctx": 32, "vocab_size": 100}, "aten.embedding", [1, 16]),
    ({"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"], "d_model": 16,
      "encoder_layers": 1, "decoder_layers": 1, "encoder_attention_heads": 4, "decoder_attention_heads": 4,
      "encoder_ffn_dim": 32, "decoder_ffn_dim": 32, "max_source_positions": 32, "max_target_positions": 16,
      "vocab_size": 100, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
      "decoder_start_token_id": 1, "input_channels": 1, "begin_suppress_tokens": [0, 2],
      "forced_decoder_ids": [[1, 2]]}, "aten.softmax", [1, 80, 64]),
    ({"model_type": "audio-spectrogram-transformer", "architectures": ["ASTForAudioClassification"],
      "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
      "max_length": 32, "num_mel_bins": 16, "patch_size": 4, "time_stride": 4, "frequency_stride": 4},
     "aten.softmax", [1, 32, 16]),
])
def test_transformers_local_graph_has_blocker_evidence(monkeypatch, config, op, shape):
    transformers = pytest.importorskip("transformers")
    from belfort_eml_checker.catalog_worker import analyze

    def forbidden(*args, **kwargs):
        pytest.fail("Must not load pretrained weights or remote config")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", forbidden)
    monkeypatch.setattr(transformers.PreTrainedModel, "from_pretrained", forbidden)
    monkeypatch.setattr(transformers.AutoModelForMaskedLM, "from_pretrained", forbidden)
    monkeypatch.setattr(transformers.AutoModelForCTC, "from_pretrained", forbidden)
    result = analyze({"source": "transformers", "config": config,
                      "modality": "audio" if shape[1] != 16 else "text"})
    assert result["input_shape"] == shape
    assert result["architecture"] == config["architectures"][0]
    assert result["report"]["verdict"] == "unsupported"
    assert any(item["op"].startswith(op) and item["status"] == "unsupported"
               for item in result["report"]["operations"])
    assert result["report"]["local_compile"]["status"] == "not-requested"


@pytest.mark.parametrize("extra", [
    {"auto_map": {"AutoModel": "repo--module.CustomModel"}},
    {"architectures": ["CustomModel"]}, {"architectures": ["GPT2Model"]}, {"num_hidden_layers": 9999},
    {"hidden_size": 512, "vocab_size": 90_000, "num_hidden_layers": 1, "num_attention_heads": 8},
])
def test_transformers_worker_skips_remote_custom_or_unbounded_graphs(extra):
    result = catalog.run_worker(serialized=json.dumps({
        "source": "transformers", "config": {"model_type": "bert", **extra},
    }))
    assert result["skipped"] is True and "report" not in result


@pytest.mark.parametrize("architecture,blocker", [
    ("conv_tasnet_base", "conv_transpose"), ("deepspeech_small", "log_softmax"),
])
def test_torchaudio_audio_graph(architecture, blocker):
    pytest.importorskip("torchaudio", exc_type=ImportError)
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"source": "torchaudio", "architecture": architecture})
    assert result["implementation"].startswith("torchaudio ")
    assert result["report"]["local_compile"]["status"] == "not-requested"
    assert any(blocker in item["op"] and item["status"] == "unsupported"
               for item in result["report"]["operations"])


@pytest.mark.parametrize("existing_limit", [-1, 1024**3])
def test_transformers_memory_limit_respects_existing_limit(monkeypatch, existing_limit):
    resource = pytest.importorskip("resource")
    from belfort_eml_checker import catalog_worker

    if not hasattr(resource, "RLIMIT_AS"):
        pytest.skip("This platform has no address-space resource limit")
    if existing_limit == -1:
        existing_limit = resource.RLIM_INFINITY
    monkeypatch.setattr(resource, "getrlimit", lambda _: (existing_limit, resource.RLIM_INFINITY))
    applied = []
    monkeypatch.setattr(resource, "setrlimit", lambda kind, limits: applied.append((kind, limits)))

    catalog_worker.limit_transformers_memory()
    expected = 2 * 1024**3 if existing_limit == resource.RLIM_INFINITY else existing_limit
    assert applied == [(resource.RLIMIT_AS, (expected, expected))]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux permits setting the address-space limit")
def test_transformers_worker_analyzes_under_memory_limit():
    pytest.importorskip("transformers")
    result = catalog.run_worker(serialized=json.dumps({
        "source": "transformers",
        "config": {"model_type": "bert", "hidden_size": 32, "num_attention_heads": 4,
                   "num_hidden_layers": 1, "intermediate_size": 64, "vocab_size": 100},
    }))
    assert result["architecture"] == "BertModel", result
    assert result["report"]["verdict"] == "unsupported"


def test_hub_batch_resumes_from_saved_rows_and_honors_deadline(client, monkeypatch):
    monkeypatch.setattr(catalog, "hf_records", lambda *args, **kwargs: ())
    monkeypatch.setattr(catalog, "HUB_ANALYSIS_WORKERS", 1)
    monkeypatch.setattr(catalog, "HUB_ANALYSIS_SECONDS", 3)
    clock = [0.0]
    monkeypatch.setattr(catalog, "monotonic", lambda: clock[0])
    visited = []
    for name, task in (("speech", "automatic-speech-recognition"), ("words", "fill-mask")):
        catalog.save(catalog.hf_record(f"org/{name}", {"pipeline_tag": task, "sha": "a" * 40}))

    def analysis(record, implementation, **_):
        visited.append((record["id"], catalog.remaining_time(75)))
        if record["id"] == "org/words":
            clock[0] += 3
        record["verdict"] = "unsupported"
        record["_analysis_key"] = [record["revision"], implementation]
        return True, False

    monkeypatch.setattr(catalog, "hf_analysis", analysis)
    outcome = catalog.refresh(sources=("hf-text-audio",))
    assert outcome["analyzed"] == 1
    assert "budget" in outcome["errors"][0]["error"]
    assert visited == [("org/speech", 3), ("org/words", 3)]
    assert catalog.find_record("org/words")["verdict"] == "not-analyzed"
    catalog.refresh(sources=("hf-text-audio",))
    assert visited[2:] == [("org/words", 3)]


def test_targeted_refresh_resumes_untagged_transformers(client, monkeypatch):
    def records(*args, targeted_only=False, on_excluded=None):
        if not targeted_only:
            yield catalog.hf_record("org/untagged", {"library_name": "transformers", "sha": "a" * 40})
            yield catalog.hf_record("org/other", {"library_name": "unknown", "sha": "b" * 40})

    clock = [0]
    monkeypatch.setattr(catalog, "hf_records", records)
    monkeypatch.setattr(catalog, "HUB_ANALYSIS_SECONDS", 0)
    monkeypatch.setattr(catalog, "monotonic", lambda: clock[0])
    visited = []
    monkeypatch.setattr(catalog, "hf_analysis", lambda record, *args, **kwargs:
                        (visited.append(record["id"]) or False, False))
    catalog.refresh(sources=("hf",))
    assert not visited
    assert catalog.model_input_type(catalog.find_record("org/untagged")) == "other"

    monkeypatch.setattr(catalog, "HUB_ANALYSIS_SECONDS", 1)
    catalog.refresh(sources=("hf-text-audio",))
    assert visited == ["org/untagged"]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux permits setting the address-space limit")
def test_targeted_refresh_analyzes_untagged_waveform(client, monkeypatch):
    pytest.importorskip("transformers")
    model_id, revision = "org/untagged-waveform", "a" * 40
    catalog.save(catalog.hf_record(model_id, {"library_name": "transformers", "sha": revision}))
    monkeypatch.setattr(catalog, "hf_records", lambda *args, **kwargs: ())

    def config(path):
        assert path == f"{model_id}/raw/{revision}/config.json"
        return {"model_type": "wav2vec2", "architectures": ["Wav2Vec2ForCTC"], "hidden_size": 32,
                "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
                "conv_dim": [8, 8], "conv_stride": [5, 2], "conv_kernel": [40, 3],
                "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4}

    monkeypatch.setattr(catalog, "hf_json", config)
    result = catalog.refresh(sources=("hf-text-audio",))
    assert result["analyzed"] == 1, result
    record = catalog.find_record(model_id)
    assert record["input_shape"] == [1, 4096]
    assert record["verdict"] == "unsupported"
    assert record["task"] == "unlisted"
    assert record["report"]["input_type"] == "audio"
    audio = client.get("/api/models?input_type=audio").json()["models"]
    assert [(model["id"], model["input_type"]) for model in audio] == [(model_id, "audio")]
    assert client.get("/api/models?input_type=other").json()["models"] == []


def test_legacy_sqlite_data_is_migrated(client):
    record = {"id": "org/legacy", "source": "Hugging Face", "task": "image-classification",
              "verdict": "supported", "parameters": 100}
    with sqlite3.connect(catalog.DB) as conn:
        conn.execute("CREATE TABLE models (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        conn.execute("INSERT INTO models VALUES (?,?)", (record["id"], json.dumps(record)))
    params = {"source": "Hugging Face", "input_type": "image", "filter": "candidates", "q": "Legacy", "size": "5"}
    assert client.get("/api/models", params=params).json()["models"] == [{**record, "input_type": "image"}]
    with catalog.connect() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert "models_source" in {row[1] for row in conn.execute("PRAGMA index_list(models)")}


def test_model_queries_and_full_detail_at_scale(client):
    empty = client.get("/api/models").json()
    assert (empty["models"], empty["total"], empty["total_pages"], empty["latest_checked_at"]) == ([], 0, 0, None)
    operations = [{"op": "aten.add.Tensor", "status": "supported"}]
    for i in range(2600):
        group = i % 4
        catalog.save({"id": f"org/model-{i:04}", "architecture": "Needle" if group == 0 else "Other",
                      "source": "timm" if group < 2 else "Hugging Face",
                      "task": "image-classification" if group < 2 else "text-generation",
                      "verdict": ("supported", "needs-approximation", "unsupported", "not-analyzed")[group],
                      "parameters": i * 10_000 if group != 3 else None,
                      "downloads": i, "checked_at": "2026-12-15T11:00:00+00:00",
                      **({"report": {"counts": {"supported": 1}, "verdict": "supported",
                                     "operations": operations}} if group == 0 else {})})
    listing = client.get("/api/models", params={"page": 2}).json()
    assert listing["models"][0]["id"] == "org/model-2551"
    assert (listing["total"], listing["page"], listing["page_size"], listing["total_pages"]) == (2600, 2, 48, 55)
    assert listing["stats"] == {"total": 2600, "candidates": 1300, "blocked": 650,
                                "unverified": 650, "not_verifiable": 650}
    assert listing["sources"] == ["Hugging Face", "timm"]
    assert listing["latest_checked_at"] == "2026-12-15T11:00:00+00:00"
    params = {"q": "nEeDlE", "source": "timm", "input_type": "image", "filter": "candidates",
              "size": "5", "sort": "parameters"}
    shortlist = client.get("/api/models", params={**params, "page": 2, "page_size": 25}).json()
    assert (shortlist["total"], shortlist["total_pages"], shortlist["models"][0]["id"]) == (126, 6, "org/model-0100")
    assert "operations" not in shortlist["models"][0]["report"]
    assert client.get("/api/models/org/model-0100").json()["report"]["operations"] == operations
    export = client.get("/api/models/export", params=params).json()
    assert len(export) == 126 and export[-1]["id"] == "org/model-0500"
    assert export[0]["report"]["operations"] == operations
    assert client.get("/api/models", params={"page": 9999}).json()["page"] == 55
    assert client.get("/api/models", params={"q": "%"}).json()["total"] == 0
    assert client.get("/api/models", params={"filter": "unverified", "input_type": "text"}).json()["total"] == 650
    query = {"filter": "not-verifiable", "input_type": "text"}
    assert (client.get("/api/models/export", params=query).json()
            == client.get("/api/models/export", params={**query, "filter": "unverified"}).json())
    assert client.get("/api/models/missing/model").status_code == 404
    for field, value in (("page", 0), ("page_size", 1000), ("sort", "invalid"), ("size", "-1")):
        assert client.get("/api/models", params={field: value}).status_code == 422


def test_name_sort_uses_displayed_name_before_model_path(client):
    records = (
        ("onnx/vision/body/lresnet@13", "LResNet"),
        ("onnx/vision/classification/alexnet@13", "alexnet"),
        ("onnx/vision/classification/alexnet@11", "AlexNet"),
    )
    for model_id, name in records:
        catalog.save({"id": model_id, "name": name, "source": "ONNX Model Zoo"})
    catalog.save({"id": "zz/bert", "source": "Hugging Face"})
    params = {"sort": "name", "page_size": 3}
    models = client.get("/api/models", params=params).json()["models"]
    assert [m["id"] for m in models] == [records[2][0], records[1][0], "zz/bert"]
    models = client.get("/api/models", params={**params, "page": 2}).json()["models"]
    assert [m["id"] for m in models] == [records[0][0]]


@pytest.mark.parametrize("extra_ids", ["", "source task", "source task stat-unverified pagination previous-page next-page page-info"],
                         ids=["PR2", "PR3", "pre-HF-metadata"])
def test_prior_html_new_script_loads_catalog(extra_ids):
    node = shutil.which("node")
    if not node:
        pytest.skip("The cached-page regression requires Node")
    # PR #2 and #3 share these elements; only PR #3 has source and task filters.
    ids = ("stat-total stat-candidates stat-blocked result-count catalog updated search size sort "
           "load-error import-form import-button import-feedback refresh close-details details export")
    ids += " " + extra_ids if extra_ids else ""
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = Object.fromEntries(process.argv[2].split(' ').map(id => [
  '#' + id, {value: '', addEventListener() {}, setAttribute() {}, textContent: '', replaceChildren() {}, toggleAttribute() {}}
]));
const document = {querySelector: id => elements[id] ?? null, querySelectorAll: () => []};
const fetch = async url => {
  assert.match(url, /^\/api\/models\?/);
  return {ok: true, json: async () => ({
    models: [], total: 0, page: 1, total_pages: 0, page_size: 48,
    stats: {total: 2000, candidates: 0, blocked: 0, unverified: 2000}
  })};
};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), {document, fetch, URLSearchParams});
setImmediate(() => {
  assert.equal(elements['#load-error'].hidden, true, elements['#load-error'].textContent);
  assert.match(elements['#catalog'].innerHTML, /No models match/);
});
"""
    subprocess.run([node, "-e", script, str(catalog.WEB / "app.js"), ids], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("sort,first", [("likes", "org/liked"), ("last_modified", "org/current")])
def test_hub_metadata_sort_applies_filters_before_pagination_and_export(client, sort, first):
    hub = {"source": "Hugging Face", "task": "image-classification", "verdict": "not-analyzed"}
    for model_id, likes, modified in (
        ("org/liked", 31, "2025-01-02T00:00:00Z"),
        ("org/current", 0, "2025-02-01T00:00:00Z"),
        ("org/unknown", None, None),
    ):
        catalog.save({**hub, "id": model_id, "likes": likes, "last_modified": modified})
    catalog.save({**hub, "id": "org/excluded", "task": "text-classification", "likes": 900,
                  "last_modified": "2026-01-01T00:00:00Z"})
    catalog.save({"id": "timm/no-metadata", "source": "timm", "task": "image-classification"})
    params = {"sort": sort, "input_type": "image", "source": "Hugging Face"}
    page = client.get("/api/models", params={**params, "page_size": 1}).json()
    assert page["total"] == 3
    assert page["models"][0]["id"] == first
    last = client.get("/api/models", params={**params, "page_size": 1, "page": 3}).json()
    assert last["models"][0]["id"] == "org/unknown"
    exported = client.get("/api/models/export", params=params).json()
    assert [m["id"] for m in exported] == [
        first, "org/current" if first == "org/liked" else "org/liked", "org/unknown"]
