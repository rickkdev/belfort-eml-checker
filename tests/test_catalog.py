"""Catalog boundary tests use public-metadata fixtures, never a network call."""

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


def test_import_non_timm_is_never_marked_compatible(client, monkeypatch):
    monkeypatch.setattr(catalog, "hf_json", lambda *args: {
        "library_name": "transformers", "sha": "a" * 40, "downloads": 19,
    })
    monkeypatch.setattr(catalog, "analyze_config", lambda *_: pytest.fail("Must not construct remote models"))
    response = client.post("/api/import", json={"link": "https://huggingface.co/org/tiny"})
    model = response.json()["imported"][0]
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
        return {"items": items + [{"id": "../bad", "type": "model"}]} if "collections" in path else items

    monkeypatch.setattr(catalog, "hf_json", metadata)
    assert len(catalog.resolve_link("https://huggingface.co/models?search=tiny")) == 12
    assert calls[-1][1]["filter"] == "timm"
    assert len(catalog.resolve_link("https://huggingface.co/collections/org/tiny-123")) == 12


def test_listing_preserves_author_filter(monkeypatch):
    calls = []
    def metadata(path, params=None):
        calls.append(params)
        return []
    monkeypatch.setattr(catalog, "hf_json", metadata)
    catalog.resolve_link("https://huggingface.co/models?author=alice&search=resnet18&sort=likes")
    assert calls[0]["author"] == "alice"
    assert calls[0]["sort"] == "likes"


def test_listing_preserves_image_classification_task(monkeypatch):
    calls = []
    monkeypatch.setattr(catalog, "hf_json", lambda path, params: calls.append(params) or [])
    catalog.resolve_link("https://huggingface.co/models?pipeline_tag=image-classification&search=tiny")
    assert calls[0]["pipeline_tag"] == "image-classification"


@pytest.mark.parametrize("sort,api_sort", [("created", "createdAt"), ("modified", "lastModified")])
def test_listing_maps_website_date_sorts(sort, api_sort):
    assert catalog.parse_link(f"https://huggingface.co/models?sort={sort}") == ("listing", {"sort": api_sort})


def test_unsupported_listing_filter_does_not_import_different_list():
    with pytest.raises(ValueError, match="filter"):
        catalog.parse_link("https://huggingface.co/models?pipeline_tag=text-generation")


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
    monkeypatch.setattr(catalog, "hf_json", unavailable)
    assert client.post("/api/refresh").status_code == 502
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
])
def test_analyzer_rejects_unbounded_configuration(config):
    from belfort_eml_checker.catalog_worker import analyze
    with pytest.raises(ValueError):
        analyze(config)
