"""Local UI Workbench server for the Shortest-Path & NetworkX PR Sandbox."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import platform
import subprocess
import sys
import threading
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import networkx as nx
from dotenv import load_dotenv

from benchmark import run_benchmarks
import routes.map_service as map_service
import routes.planner as planner

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")
STATIC_DIR = ROOT_DIR / "static"
RESULTS_PATH = ROOT_DIR / "benchmark_results.json"
TALK_LAST_PATH = ROOT_DIR / "routes" / "results" / "talk_last.json"
VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"
VENV_JAC = ROOT_DIR / ".venv" / "bin" / "jac"
_ASK_LOCK = threading.Lock()

ALLOWED_SOURCE_FILES = {
    "nx_extensions/kssp_ll_heap.py",
    "nx_extensions/sma_star.py",
    "nx_extensions/bmssp.py",
    "advisor.jac",
    "benchmark.py",
    "tests/test_algorithms.py",
}


class WorkbenchHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the static workbench UI and local JSON APIs."""

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/map":
            map_file = STATIC_DIR / "map.html"
            if not map_file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            html = map_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path.startswith("/static/"):
            raw_path = parsed.path
            if ".." in raw_path or "%2e" in raw_path.lower() or "%2f" in raw_path.lower():
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            rel = unquote(raw_path[len("/static/"):])
            if ".." in rel or rel.startswith("/") or rel.startswith("\\"):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            static_root = os.path.realpath(STATIC_DIR)
            full = os.path.realpath(os.path.join(static_root, rel))
            if not full.startswith(static_root + os.sep):
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return
            target = Path(full)
            if not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return

            mime_types = {
                ".html": "text/html; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".svg": "image/svg+xml",
                ".ico": "image/x-icon",
            }
            # Fixed header values only: nothing from the request reaches a response header.
            content_type = mime_types.get(target.suffix.lower(), "application/octet-stream")
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/status":
            latest = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None
            self._send_json(
                {
                    "python": platform.python_version(),
                    "networkx": nx.__version__,
                    "jac": "0.16.7",
                    "latest_benchmark": latest,
                }
            )
            return

        if parsed.path == "/api/source":
            qs = parse_qs(parsed.query)
            rel = qs.get("file", [""])[0]
            allowed = {name: name for name in ALLOWED_SOURCE_FILES}
            if rel not in allowed:
                self._send_json({"error": "File not in allowlist."}, status=HTTPStatus.BAD_REQUEST)
                return
            rel = allowed[rel]  # the constant from the allow-list, not the request string
            content = (ROOT_DIR / rel).read_text(encoding="utf-8")
            self._send_json({"file": rel, "content": content})
            return

        if parsed.path == "/api/download-pr":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for rel in [
                    "nx_extensions/__init__.py",
                    "nx_extensions/kssp_ll_heap.py",
                    "nx_extensions/sma_star.py",
                    "nx_extensions/bmssp.py",
                    "tests/test_algorithms.py",
                    "benchmark.py",
                    "README.md",
                ]:
                    fp = ROOT_DIR / rel
                    if fp.exists():
                        zf.write(fp, arcname=rel)
            data = buf.getvalue()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="networkx_shortest_path_pr.zip"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/map/cities":
            try:
                cities = map_service.list_cities()
                self._send_json(cities)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/map/search":
            qs = parse_qs(parsed.query)
            city = qs.get("city", [""])[0]
            q = qs.get("q", [""])[0]
            if not city:
                self._send_json({"error": "Missing 'city' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                results = map_service.search(city, q)
                self._send_json(results)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/map/didyoumean":
            qs = parse_qs(parsed.query)
            city = qs.get("city", [""])[0]
            q = qs.get("q", [""])[0]
            try:
                self._send_json({"suggestions": planner.did_you_mean(city, q) if city and q else []})
            except Exception as exc:
                self._send_json({"error": str(exc), "suggestions": []}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/map/nearest":
            qs = parse_qs(parsed.query)
            city = qs.get("city", [""])[0]
            lat_str = qs.get("lat", [""])[0]
            lon_str = qs.get("lon", [""])[0]
            if not city or not lat_str or not lon_str:
                self._send_json({"error": "Missing 'city', 'lat', or 'lon' query parameter."}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                lat = float(lat_str)
                lon = float(lon_str)
                node, dist_m = map_service.nearest(city, lat, lon)
                n_lat, n_lon = map_service.get_city(city).coords[node]
                self._send_json({"node": node, "distance_m": dist_m, "lat": n_lat, "lon": n_lon})
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/api/map/route":
            try:
                body = self._read_json_body()
                city = body.get("city")
                if not city:
                    self._send_json({"error": "Missing 'city' in request body."}, status=HTTPStatus.BAD_REQUEST)
                    return

                from_info = body.get("from")
                to_info = body.get("to")
                if not from_info or not to_info:
                    self._send_json({"error": "Both 'from' and 'to' must be specified."}, status=HTTPStatus.BAD_REQUEST)
                    return

                origin_snap: float | None = None
                if "node" in from_info and from_info["node"] is not None:
                    origin_node = int(from_info["node"])
                elif "lat" in from_info and "lon" in from_info:
                    origin_node, origin_snap = map_service.nearest(city, float(from_info["lat"]), float(from_info["lon"]))
                else:
                    self._send_json({"error": "'from' must provide 'node' or 'lat' and 'lon'."}, status=HTTPStatus.BAD_REQUEST)
                    return

                dest_snap: float | None = None
                if "node" in to_info and to_info["node"] is not None:
                    dest_node = int(to_info["node"])
                elif "lat" in to_info and "lon" in to_info:
                    dest_node, dest_snap = map_service.nearest(city, float(to_info["lat"]), float(to_info["lon"]))
                else:
                    self._send_json({"error": "'to' must provide 'node' or 'lat' and 'lon'."}, status=HTTPStatus.BAD_REQUEST)
                    return

                weight = str(body.get("weight", "length"))
                method = str(body.get("method", "auto"))
                alternatives = int(body.get("alternatives", 0))

                facts = map_service.route(
                    city=city,
                    origin_node=origin_node,
                    dest_node=dest_node,
                    weight=weight,
                    method=method,
                    alternatives=alternatives,
                )

                if origin_snap is not None:
                    facts["origin"]["snap_m"] = origin_snap
                    if origin_snap > 150:
                        facts["warnings"].append(
                            f"Origin snapped {origin_snap:.1f} m to nearest road network node (> 150 m)"
                        )

                if dest_snap is not None:
                    facts["destination"]["snap_m"] = dest_snap
                    if dest_snap > 150:
                        facts["warnings"].append(
                            f"Destination snapped {dest_snap:.1f} m to nearest road network node (> 150 m)"
                        )

                self._send_json(facts)
            except (nx.NetworkXNoPath, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/map/trip":
            try:
                body = self._read_json_body()
                city = str(body.get("city", "")).strip()
                if not city:
                    self._send_json({"error": "Missing 'city' in request body.", "suggestions": []}, status=HTTPStatus.BAD_REQUEST)
                    return

                stops = body.get("stops")
                if not isinstance(stops, list):
                    self._send_json({"error": "'stops' must be a list of locations.", "suggestions": []}, status=HTTPStatus.BAD_REQUEST)
                    return

                weight = str(body.get("weight", "travel_time"))
                mode = str(body.get("mode", "open"))
                keep_order = bool(body.get("keep_order", False))

                facts = planner.plan_trip(
                    city_key=city,
                    stops=stops,
                    weight=weight,
                    mode=mode,
                    keep_order=keep_order,
                )
                self._send_json(facts)
            except planner.PlannerError as exc:
                self._send_json({"error": str(exc), "suggestions": exc.suggestions}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc), "suggestions": []}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/map/ask":
            try:
                body = self._read_json_body()
                text = str(body.get("text", "")).strip()
                if not text:
                    self._send_json(
                        {"ok": False, "error": "Missing 'text' in request body.", "problems": ["Empty request."], "suggestions": []},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                city = str(body.get("city", "")).strip()
                raw_model = body.get("model") if "model" in body else "ollama_chat/gemma4:26b"
                model = "" if raw_model is None else str(raw_model).strip()
                api_base = str(body.get("api_base", "")).strip()

                jac_bin = str(VENV_JAC if VENV_JAC.exists() else "jac")
                env = dict(os.environ)
                env["PYTHONPATH"] = str(ROOT_DIR)
                env["PLAN_REQUEST"] = text
                env["PLAN_CITY"] = city
                env["THINK"] = "off"
                env.setdefault("LLM_KEEP_ALIVE", "2m")
                # Local model servers (Ollama :11434, LM Studio :1234) must never go through an
                # HTTP proxy inherited from the shell; a proxy refuses those ports.
                _local = ["localhost", "127.0.0.1", "::1"]
                for _k in ("NO_PROXY", "no_proxy"):
                    _have = [x.strip() for x in env.get(_k, "").split(",") if x.strip()]
                    env[_k] = ",".join(_have + [h for h in _local if h not in _have])

                if not model:
                    env["PLAN_MODE"] = "rules"
                    env.pop("PARSE_MODEL", None)
                    env.pop("EXPLAIN_MODEL", None)
                    env.pop("PARSE_API_BASE", None)
                    env.pop("EXPLAIN_API_BASE", None)
                else:
                    env["PLAN_MODE"] = "auto"
                    env["PARSE_MODEL"] = model
                    env["EXPLAIN_MODEL"] = model
                    if api_base:
                        env["PARSE_API_BASE"] = api_base
                        env["EXPLAIN_API_BASE"] = api_base
                    else:
                        env.pop("PARSE_API_BASE", None)
                        env.pop("EXPLAIN_API_BASE", None)

                run_timeout = 180
                with _ASK_LOCK:
                    try:
                        proc = subprocess.run(
                            [jac_bin, "run", "routes/planner_talk.jac"],
                            cwd=str(ROOT_DIR),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=run_timeout,
                        )
                    except subprocess.TimeoutExpired:
                        self._send_json(
                            {
                                "ok": False,
                                "error": f"Timed out after {run_timeout}s waiting for the model.",
                                "problems": [f"Timed out after {run_timeout}s waiting for the model."],
                                "suggestions": [],
                            },
                            status=HTTPStatus.GATEWAY_TIMEOUT,
                        )
                        return

                    if proc.returncode != 0 or not TALK_LAST_PATH.exists():
                        detail = (proc.stderr or proc.stdout or f"jac exited with {proc.returncode}").strip()
                        self._send_json(
                            {
                                "ok": False,
                                "error": detail,
                                "problems": [detail],
                                "suggestions": [],
                            },
                            status=HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                        return

                    record = json.loads(TALK_LAST_PATH.read_text(encoding="utf-8"))

                record.setdefault("suggestions", [])
                record.setdefault("problems", [])

                if record.get("ok"):
                    parsed_req = record.get("parsed") or {}
                    req_city = str(parsed_req.get("city") or city)
                    opt = str(parsed_req.get("optimise", "fastest")).lower()
                    weight = "length" if opt.startswith(("short", "dist", "length")) else "travel_time"
                    req_stops = parsed_req.get("stops") or []
                    if req_stops:
                        stops = [parsed_req["origin"], *req_stops] + (
                            [parsed_req["destination"]] if parsed_req.get("destination") else []
                        )
                        mode = (
                            "return"
                            if parsed_req.get("return_to_start")
                            else ("fixed_end" if parsed_req.get("destination") else "open")
                        )
                        facts = planner.plan_trip(
                            req_city,
                            stops,
                            weight=weight,
                            mode=mode,
                            keep_order=bool(parsed_req.get("keep_order", False)),
                        )
                    else:
                        facts = planner.plan(
                            req_city,
                            parsed_req["origin"],
                            parsed_req["destination"],
                            weight=weight,
                            alternatives=int(parsed_req.get("alternatives", 0) or 0),
                        )
                    record["geometry"] = facts["geometry"]
                    record["facts"] = facts

                self._send_json(record)
            except planner.PlannerError as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "problems": [str(exc)], "suggestions": exc.suggestions},
                    status=HTTPStatus.BAD_REQUEST,
                )
            except Exception as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "problems": [str(exc)], "suggestions": []},
                    status=HTTPStatus.BAD_REQUEST,
                )
            return

        if parsed.path == "/api/benchmark":
            try:
                body = self._read_json_body()
                raw_sizes = str(body.get("sizes", "100, 300, 600"))
                sizes = [max(16, int(s.strip())) for s in raw_sizes.split(",") if s.strip()]
                if not sizes:
                    sizes = [100, 300, 600]
                repeats = min(30, max(1, int(body.get("repeats", 7))))
                payload = run_benchmarks(sizes=sizes, output_path=RESULTS_PATH, repeats=repeats)
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/tests":
            py_bin = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
            env = {**os.environ, "PYTHONPATH": str(ROOT_DIR)}
            proc = subprocess.run(
                [py_bin, "-m", "pytest", "-v"],
                cwd=str(ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self._send_json(
                {
                    "returncode": proc.returncode,
                    "output": (proc.stdout + "\n" + proc.stderr).strip(),
                }
            )
            return

        if parsed.path == "/api/advisor":
            body = self._read_json_body()
            backend = str(body.get("backend", "local"))
            model = str(body.get("model", "")).strip()
            api_base = str(body.get("api_base", "")).strip()
            api_key = str(body.get("api_key", "")).strip()

            # Normalize provider prefix and strip accidental effort suffixes (e.g. "medium").
            if model and backend == "gemini":
                model = model.split()[0]
                if "/" not in model:
                    model = f"gemini/{model}"
            elif model and backend == "ollama" and "/" not in model:
                model = f"ollama_chat/{model}"
            elif model and backend == "lmstudio" and not model.startswith(("openai/", "lm_studio/")):
                model = f"openai/{model}"

            # LM Studio models (e.g. qwen3.8-27b) reason for a long time, so they get more room.
            run_timeout = 300 if backend == "lmstudio" else 180
            jac_bin = str(VENV_JAC if VENV_JAC.exists() else "jac")
            env = dict(os.environ)
            if backend == "local":
                env["ADVISOR_MODE"] = "local"
            else:
                env["ADVISOR_MODE"] = "auto"
                if model:
                    env["BYLLM_MODEL"] = model
                env.setdefault("LLM_KEEP_ALIVE", "2m")
                if backend == "lmstudio":
                    env["BYLLM_TIMEOUT"] = str(run_timeout - 20)
                    base_url = api_base or "http://localhost:1234/v1"
                    key_val = api_key or "lm-studio"
                    env["BYLLM_API_BASE"] = base_url
                    env["BYLLM_API_KEY"] = key_val
                    env["OPENAI_API_BASE"] = base_url
                    env["OPENAI_API_KEY"] = key_val
                elif backend == "gemini" and api_key:
                    env["GEMINI_API_KEY"] = api_key

            try:
                proc = subprocess.run(
                    [jac_bin, "run", "advisor.jac"],
                    cwd=str(ROOT_DIR),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=run_timeout,
                )
                self._send_json(
                    {
                        "returncode": proc.returncode,
                        "output": (proc.stdout + "\n" + proc.stderr).strip(),
                    }
                )
            except subprocess.TimeoutExpired as exc:
                partial = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
                self._send_json(
                    {
                        "returncode": 124,
                        "output": f"{partial}\n\n(Timed out after {run_timeout}s waiting for LLM provider.)".strip(),
                    }
                )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("WORKBENCH_PORT", "8766"))
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    print(f"Shortest-Path Workbench running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down workbench.")
        server.server_close()


if __name__ == "__main__":
    main()
