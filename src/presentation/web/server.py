"""Tiny local HTTP server for the ZebraLab Vision web UI.

Why this file exists:
    The UI is a single static page. It needs a few JSON endpoints to list the
    sample stacks and to run the real Python angiogenesis pipeline. This file
    only speaks HTTP: it parses requests, calls the `WebService` it was given,
    and writes JSON or file bytes back. It uses the Python standard library
    only, so it adds no new dependency.

Endpoints:
    GET  /                                   static UI (index.html and assets)
    GET  /api/health                         engine status
    GET  /api/samples                        sample list (shared/data/xephir)
    GET  /api/samples/<id>/channels/<i>.png  one channel as an 8-bit PNG
    POST /api/analyze                        run angiogenesis and/or dissemination (one Model 1 pass)
    POST /api/angiogenesis/analyze           angiogenesis only (original endpoint)
    GET  /api/runs/<run_id>/<path>           files saved by a run (layers, CSV, QA PNG)
"""

from __future__ import annotations

import json
import mimetypes
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlparse

MAX_BODY_BYTES = 64 * 1024 * 1024


class WebService(Protocol):
    """What the server needs from the application side (wired in `app.py`)."""

    def health(self) -> dict[str, Any]: ...
    def list_samples(self) -> list[dict[str, Any]]: ...
    def channel_png(self, sample_id: str, index: int) -> bytes: ...
    def analyze_angiogenesis(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def analyze_specimen(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def run_file(self, run_id: str, rel_path: str) -> Path: ...


class ClientError(ValueError):
    """Bad input from the browser (returned as HTTP 400 with a readable message)."""


def _safe_child(root: Path, rel: str) -> Path:
    """Resolve `rel` inside `root`, refusing anything that escapes it."""
    target = (root / rel).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise FileNotFoundError(rel)
    return target


def make_handler(service: WebService, static_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to `service` and `static_dir`."""
    analysis_lock = threading.Lock()  # one pipeline run at a time (Model 1 is shared)

    class Handler(BaseHTTPRequestHandler):
        server_version = "ZebraLabVision/0.1"

        # --- helpers --------------------------------------------------------
        def log_message(self, fmt: str, *args: Any) -> None:  # quieter console
            if "/api/" in (self.path or ""):
                super().log_message(fmt, *args)

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: Any, status: int = 200) -> None:
            self._send_bytes(
                json.dumps(data, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def _send_error_json(self, status: int, message: str) -> None:
            self._send_json({"error": message}, status)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, "Dosya bulunamadı.")
                return
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send_bytes(path.read_bytes(), ctype)

        # --- routes ---------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            route = unquote(urlparse(self.path).path)
            try:
                if route == "/api/health":
                    self._send_json(service.health())
                elif route == "/api/samples":
                    self._send_json({"samples": service.list_samples()})
                elif route.startswith("/api/samples/") and "/channels/" in route:
                    sample_id, _, tail = route[len("/api/samples/"):].partition("/channels/")
                    index = int(tail.removesuffix(".png"))
                    self._send_bytes(service.channel_png(sample_id, index), "image/png")
                elif route.startswith("/api/runs/"):
                    run_id, _, rel = route[len("/api/runs/"):].partition("/")
                    self._send_file(service.run_file(run_id, rel))
                elif route.startswith("/api/"):
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Bilinmeyen adres.")
                else:
                    rel = "index.html" if route in ("", "/") else route.lstrip("/")
                    self._send_file(_safe_child(static_dir, rel))
            except (KeyError, FileNotFoundError, IndexError):
                self._send_error_json(HTTPStatus.NOT_FOUND, "Bulunamadı.")
            except (ValueError, ClientError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception:  # pragma: no cover - logged for the developer
                traceback.print_exc()
                self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Sunucu hatası.")

        def do_POST(self) -> None:  # noqa: N802
            route = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > MAX_BODY_BYTES:
                    raise ClientError("İstek gövdesi boş ya da çok büyük.")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ClientError("JSON nesnesi bekleniyordu.")
                if route == "/api/angiogenesis/analyze":
                    with analysis_lock:
                        self._send_json(service.analyze_angiogenesis(payload))
                elif route == "/api/analyze":
                    with analysis_lock:
                        self._send_json(service.analyze_specimen(payload))
                else:
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Bilinmeyen adres.")
            except (ClientError, ValueError, json.JSONDecodeError) as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except FileNotFoundError as exc:
                self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
            except Exception as exc:  # pragma: no cover
                traceback.print_exc()
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, f"Analiz başarısız: {exc}"
                )

    return Handler


def serve(service: WebService, static_dir: Path, host: str, port: int) -> None:
    """Start the server and block until Ctrl+C."""
    httpd = ThreadingHTTPServer((host, port), make_handler(service, static_dir))
    print(f"ZebraLab Vision -> http://{host}:{port}  (durdurmak için Ctrl+C)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu durduruldu.")
    finally:
        httpd.server_close()
