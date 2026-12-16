"""HTTP-level tests for `src/presentation/web/server.py` (stdlib only, fake service)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from src.presentation.web.server import ClientError, make_handler


class FakeService:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.payloads: list[dict] = []

    def health(self):
        return {"ok": True, "engine": "python"}

    def list_samples(self):
        return [{"id": "fish_a"}]

    def channel_png(self, sample_id, index):
        if sample_id != "fish_a":
            raise FileNotFoundError(sample_id)
        return b"\x89PNG fake"

    def analyze_angiogenesis(self, payload):
        if payload.get("channels", {}).get("vasculature") is None:
            raise ClientError("Vessel channel is required.")
        self.payloads.append(payload)
        return {"metrics": {"vessel_density": 0.25}}

    def analyze_specimen(self, payload):
        self.payloads.append(payload)
        return {"modules_run": ["angiogenesis", "dissemination"], "mode": payload.get("mode")}

    def run_file(self, run_id, rel_path):
        return self.run_dir / rel_path


@pytest.fixture()
def server(tmp_path: Path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!DOCTYPE html><title>ok</title>", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("gizli", encoding="utf-8")
    service = FakeService(tmp_path / "runs")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service, static))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", service
    httpd.shutdown()
    httpd.server_close()


def _get(url: str):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _post(url: str, body: bytes):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_static_page_and_json_endpoints(server):
    base, _ = server
    assert _get(base + "/")[0] == 200
    status, body = _get(base + "/api/health")
    assert status == 200 and json.loads(body)["engine"] == "python"
    assert json.loads(_get(base + "/api/samples")[1])["samples"][0]["id"] == "fish_a"
    assert _get(base + "/api/samples/fish_a/channels/0.png") == (200, b"\x89PNG fake")
    assert _get(base + "/api/samples/nope/channels/0.png")[0] == 404


def test_static_files_cannot_escape_the_static_folder(server):
    base, _ = server
    assert _get(base + "/../secret.txt")[0] == 404
    assert _get(base + "/%2e%2e/secret.txt")[0] == 404


def test_analyze_passes_payload_and_maps_client_errors_to_400(server):
    base, service = server
    ok = json.dumps({"sample_id": "fish_a", "channels": {"vasculature": 1}}).encode()
    assert _post(base + "/api/angiogenesis/analyze", ok) == (200, {"metrics": {"vessel_density": 0.25}})
    assert service.payloads[0]["sample_id"] == "fish_a"

    status, body = _post(base + "/api/angiogenesis/analyze", json.dumps({"channels": {}}).encode())
    assert status == 400 and "Vessel" in body["error"]

    status, body = _post(base + "/api/angiogenesis/analyze", b"{not json")
    assert status == 400


def test_combined_analyze_route(server):
    base, service = server
    body = json.dumps({"sample_id": "fish_a", "mode": "both"}).encode()
    status, data = _post(base + "/api/analyze", body)
    assert status == 200 and data["modules_run"] == ["angiogenesis", "dissemination"]
    assert service.payloads[-1]["mode"] == "both"
