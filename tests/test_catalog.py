"""Catalog boundary tests use public-metadata fixtures, never a network call."""

import hashlib
from html.parser import HTMLParser
import json

import pytest

pytest.importorskip("fastapi", reason="Catalog tests require the web extra")
pytest.importorskip("httpx", reason="Catalog tests require the web extra")
pytest.importorskip("timm", reason="Catalog tests require the web extra")

from fastapi.testclient import TestClient

from belfort_eml_checker import catalog


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "DB", tmp_path / "catalog.sqlite3")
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
        "library_name": library_name, "sha": "a" * 40, "downloads": 19,
    })
    monkeypatch.setattr(catalog, "analyze_config", lambda *_: pytest.fail("Must not construct remote models"))
    response = client.post("/api/import", json={"link": "https://huggingface.co/org/tiny"})
    model = response.json()["imported"][0]
    assert model["library_name"] == library_name
    assert model["verdict"] == "not-analyzed"
    assert "report" not in model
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
    ("tabular-classification", "tabular"), ("tabular-regression", "tabular"),
    ("time-series-forecasting", "time-series"), ("time-series", "time-series"),
    ("tabular", "tabular"), ("text-generation", "other"),
])
def test_hub_tasks_map_to_input_filters(client, task, kind):
    catalog.save({"id": "org/model", "task": task})
    model = client.get("/api/models").json()["models"][0]
    assert model["input_type"] == kind


def test_invalid_link_and_busy_import(client):
    assert client.post("/api/import", json={"link": "https://localhost/a/b"}).status_code == 400
    with catalog.LOCK:
        assert client.post("/api/import", json={"link": "org/tiny"}).status_code == 409
        assert client.post("/api/refresh").status_code == 409


def test_upstream_failure_preserves_saved_catalog(client, monkeypatch):
    import httpx
    catalog.save({"id": "org/saved", "verdict": "not-analyzed"})
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("Unavailable")
    monkeypatch.setattr(catalog, "hf_page", unavailable)
    monkeypatch.setattr(catalog, "local_records", lambda: {"imported": [], "errors": []})
    response = client.post("/api/refresh")
    assert response.status_code == 200
    assert len(response.json()["errors"]) == len(catalog.SEED_SEARCHES)
    assert client.get("/api/models").json()["models"][0]["id"] == "org/saved"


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


def test_refresh_grows_discovery_and_keeps_partial_results(monkeypatch):
    calls = []
    def listing(params):
        calls.append(params)
        if params["search"] == catalog.SEED_SEARCHES[0]:
            raise ValueError("One unavailable source")
        return [f"org/{params['search']}-{i}" for i in range(16)] + ["org/shared"]
    monkeypatch.setattr(catalog, "model_listing", listing)
    monkeypatch.setattr(catalog, "local_records", lambda: {"imported": [{"id": "reference/tabular_mlp"}], "errors": []})
    monkeypatch.setattr(catalog, "ingest", lambda ids: {"imported": [{"id": i} for i in ids], "errors": []})
    result = catalog.refresh()
    ids = [m["id"] for m in result["imported"]]
    assert len(ids) == catalog.DISCOVERY_LIMIT + 1
    assert len(set(ids)) == len(ids)
    assert ids[0] == "reference/tabular_mlp"
    assert len(result["errors"]) == 1
    assert all("author" not in params for params in calls)


@pytest.mark.parametrize("name,shape", [("tabular_mlp", [1, 12]), ("sensor_cnn1d", [1, 3, 32])])
def test_real_non_image_reference_graphs(name, shape):
    from belfort_eml_checker.catalog_worker import analyze
    result = analyze({"source": "reference", "architecture": name})
    assert result["input_shape"] == shape
    assert result["report"]["verdict"] == "supported"
    assert result["report"]["local_compile"]["status"] == "not-requested"
    assert "sha256:" in result["implementation"]
    assert sum(result["report"]["counts"].values()) >= 3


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
    entries = catalog.local_records()["imported"]
    assert len(entries) == 26
    resnet = next(m for m in entries if m["id"] == "torchvision/resnet18")
    assert resnet["url"] == "https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html"
    assert resnet["revision"] == "installed-test-version"
    references = [m for m in entries if m["source"] == "Local reference"]
    assert {m["task"] for m in references} == {"tabular", "time-series"}
    assert all("Untrained" in m["note"] and m["downloads"] is None for m in references)
