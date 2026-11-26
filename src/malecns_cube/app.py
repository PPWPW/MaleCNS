"""Local, checkpoint-backed cube application with one cancellable search worker."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit
import uuid
import webbrowser

from .cube import MOVES, SOLVED, apply_moves, is_solved, parse_moves
from .bidirectional_search import solve as bidirectional_solve
from .project import validate_project_checkpoint
from .search import SearchResult, solve
from .train import load_checkpoint, predict


DEFAULT_BUDGET = {"max_seconds": 15.0, "max_expansions": 20_000, "heuristic_weight": 1.5}
_MAX_BODY = 64 * 1024
_RESPONSE_SENT = object()
_JOB_ROUTE = re.compile(r"/api/jobs/([0-9a-f]{32})(/cancel)?")


@dataclass
class _Job:
    id: str
    scramble: list[str]
    budget: dict
    status: str = "queued"
    progress: dict = field(default_factory=lambda: {"expanded": 0, "generated": 0, "seconds": 0.0})
    cancel: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: str | None = None

    def public(self) -> dict:
        data = {"id": self.id, "status": self.status, "progress": deepcopy(self.progress)}
        if self.result is not None:
            data["result"] = deepcopy(self.result)
        if self.error is not None:
            data["error"] = self.error
        return data


def _solve_request(payload, default_budget=None) -> tuple[list[str], dict]:
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")
    unknown = set(payload) - {"scramble", *DEFAULT_BUDGET}
    if unknown:
        raise ValueError("Unknown fields: " + ", ".join(sorted(unknown)))
    scramble = payload.get("scramble", "")
    if isinstance(scramble, str):
        scramble = parse_moves(scramble)
    elif isinstance(scramble, list):
        if any(not isinstance(move, str) or move not in MOVES for move in scramble):
            raise ValueError("scramble must contain only legal cube moves")
    else:
        raise ValueError("scramble must be a move string or list of move strings")
    if len(scramble) > 10_000:
        raise ValueError("scramble cannot exceed 10000 moves")
    budget = {**(default_budget or DEFAULT_BUDGET),
              **{key: payload[key] for key in DEFAULT_BUDGET if key in payload}}
    for key, upper, allow_zero in (("max_seconds", 60, False), ("heuristic_weight", 25, True)):
        value = budget[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or value > upper or (value < 0 if allow_zero else value <= 0)
                or not math.isfinite(value)):
            raise ValueError(f"{key} must be finite and {'nonnegative' if allow_zero else 'positive'}, at most {upper}")
    expansions = budget["max_expansions"]
    if isinstance(expansions, bool) or not isinstance(expansions, int) or not 1 <= expansions <= 300_000:
        raise ValueError("max_expansions must be an integer between 1 and 300000")
    return list(scramble), budget


class CubeServer(ThreadingHTTPServer):
    """Bound only to loopback; model inference is serialized by a single worker."""
    daemon_threads = True

    def __init__(self, checkpoint: str | Path, device: str, port: int):
        model, inference_device, saved = load_checkpoint(checkpoint, device)
        validate_project_checkpoint(saved)
        graph = saved.get("graph")
        metadata = graph.get("metadata", {}) if isinstance(graph, dict) else {}
        self.model = model
        self.inference_device = inference_device
        graph_nodes = len(graph["node_ids"])
        self.search_batch_size = 128 if graph_nodes >= 4096 else 32 if graph_nodes >= 1024 else 1
        self.search_strategy = "bidirectional" if graph_nodes >= 4096 else "forward"
        self.default_budget = {**DEFAULT_BUDGET,
                               "max_seconds": 60.0 if graph_nodes >= 4096 else 15.0,
                               "max_expansions": 200_000 if graph_nodes >= 4096 else 100_000 if self.search_batch_size > 1 else 20_000,
                               "heuristic_weight": 15.0 if graph_nodes >= 4096 else 5.0 if self.search_batch_size > 1 else 1.5}
        self.model_info = {
            "source": str(metadata.get("source", "MaleCNS")),
            "nodes": len(graph["node_ids"]), "edges": len(graph["sources"]),
            "checkpoint": str(Path(checkpoint).expanduser().resolve()), "device": str(inference_device),
            "learning": saved.get("learning", "supervised exact shallow distances"),
            "validation_mae": saved.get("val_mae"),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "internal_steps": int(model.internal_steps),
            "ports": len(model.input_nodes),
            "search_batch_size": self.search_batch_size,
            "search_strategy": self.search_strategy,
        }
        self.jobs: OrderedDict[str, _Job] = OrderedDict()
        self.lock = threading.Lock()
        self.active_id: str | None = None
        self.latest_id: str | None = None
        self.closed = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="malecns-search")
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/"

    def start_job(self, scramble: list[str], budget: dict) -> str:
        with self.lock:
            if self.closed:
                raise RuntimeError("Application is closing")
            if self.active_id is not None:
                raise RuntimeError("A search is already active; cancel it or wait for completion")
            job = _Job(uuid.uuid4().hex, scramble, budget)
            self.jobs[job.id] = job
            self.active_id = self.latest_id = job.id
            while len(self.jobs) > 16:
                self.jobs.popitem(last=False)
            self.worker.submit(self._run_job, job)
            return job.id

    def _run_job(self, job: _Job) -> None:
        def progress(record):
            with self.lock:
                job.progress = {key: record[key] for key in ("expanded", "generated", "seconds")}

        try:
            with self.lock:
                job.status = "running"
            state = apply_moves(SOLVED, job.scramble)
            if job.cancel.is_set():
                result = SearchResult(False, [], 0, 0, 0.0, "cancelled", self.model_info["source"])
            else:
                solver = bidirectional_solve if self.search_strategy == "bidirectional" else solve
                result = solver(state, heuristic=lambda batch: predict(self.model, batch, self.inference_device),
                               heuristic_name=self.model_info["source"], **job.budget,
                               progress=progress, cancelled=job.cancel.is_set,
                               expansion_batch_size=self.search_batch_size)
            replay = parse_moves(" ".join(result.moves)) if result.solved else []
            if result.solved and not is_solved(apply_moves(state, replay)):
                raise ValueError("Search returned an invalid solution")
            with self.lock:
                if job.cancel.is_set() and result.reason != "cancelled":
                    result = SearchResult(False, [], result.expanded, result.generated, result.seconds,
                                          "cancelled", result.heuristic)
                    replay = []
                result_data = result.to_dict()
                result_data["search_strategy"] = self.search_strategy
                result_data["moves"] = replay
                job.result = {**result_data, "episode": {
                    "scramble": job.scramble, "moves": replay,
                    "metadata": {"source": self.model_info["source"], "label": "模型求解",
                                 "solved": result.solved, "search": result_data},
                }}
                job.progress = {key: result_data[key] for key in ("expanded", "generated", "seconds")}
                job.status = "cancelled" if result.reason == "cancelled" else "completed"
                if self.active_id == job.id:
                    self.active_id = None
        except Exception as error:
            with self.lock:
                job.status = "cancelled" if job.cancel.is_set() else "failed"
                job.error = str(error) or type(error).__name__
                if self.active_id == job.id:
                    self.active_id = None
        finally:
            with self.lock:
                if self.active_id == job.id:
                    self.active_id = None

    def server_close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for job in self.jobs.values():
                if job.status in ("queued", "running"):
                    job.cancel.set()
        self.worker.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            for job in self.jobs.values():
                if job.status in ("queued", "running"):
                    job.status = "cancelled"
            self.active_id = None
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    server: CubeServer

    def log_message(self, format, *args):
        # Polling the progress endpoint should not flood the application terminal.
        pass

    def _respond(self, status: int, payload, content_type="application/json; charset=utf-8"):
        body = (payload.encode("utf-8") if isinstance(payload, str)
                else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_error(self, code, message=None, explain=None):
        self._respond(code, {"error": message or self.responses.get(code, ("HTTP error",))[0]})

    def _check_host(self) -> bool:
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"):
            self._respond(403, {"error": "Only the local application host is allowed"})
            return False
        return True

    def _check_write_origin(self) -> bool:
        if not self._check_host():
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            try:
                parsed = urlsplit(origin)
            except ValueError:
                self._respond(403, {"error": "Cross-origin writes are not allowed"})
                return False
            if (parsed.scheme != "http" or parsed.netloc != self.headers.get("Host")
                    or parsed.path or parsed.query or parsed.fragment):
                self._respond(403, {"error": "Cross-origin writes are not allowed"})
                return False
        return True

    def _body(self, *, optional=False):
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("Transfer-Encoding is not supported")
        length = self.headers.get("Content-Length")
        if length is None and optional:
            return {}
        if length is None or not length.isdigit():
            raise ValueError("A valid Content-Length is required")
        length = int(length)
        if length > _MAX_BODY:
            self._respond(413, {"error": "JSON body cannot exceed 64 KiB"})
            return _RESPONSE_SENT
        if not length and optional:
            return {}
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type must be application/json")
        self.connection.settimeout(5)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Incomplete JSON body")

        def invalid_constant(value):
            raise ValueError(f"Non-finite JSON number: {value}")

        return json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)

    def do_GET(self):
        if not self._check_host():
            return
        try:
            if self.path == "/":
                from .visualize import render_visualization
                self._respond(200, render_visualization(service=True), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                with self.server.lock:
                    job = self.server.jobs.get(self.server.latest_id)
                    payload = {"ready": not self.server.closed, "model": self.server.model_info,
                               "default_budget": self.server.default_budget, "job": job.public() if job else None}
                self._respond(200, payload)
            else:
                match = _JOB_ROUTE.fullmatch(self.path)
                if match is None or match[2] is not None:
                    self._respond(404, {"error": "Route not found"})
                    return
                with self.server.lock:
                    job = self.server.jobs.get(match[1])
                    payload = job.public() if job else None
                self._respond(200 if payload else 404, payload or {"error": "Job not found"})
        except Exception:
            self._respond(500, {"error": "Application could not complete this request"})

    def do_POST(self):
        try:
            if not self._check_write_origin():
                return
            match = _JOB_ROUTE.fullmatch(self.path)
            if self.path != "/api/solve" and (match is None or match[2] != "/cancel"):
                self._respond(404, {"error": "Route not found"})
                return
            payload = self._body(optional=self.path != "/api/solve")
            if payload is _RESPONSE_SENT:
                return
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            if self.path == "/api/solve":
                scramble, budget = _solve_request(payload, self.server.default_budget)
                try:
                    identifier = self.server.start_job(scramble, budget)
                except RuntimeError as error:
                    self._respond(409, {"error": str(error)})
                    return
                self._respond(202, {"job_id": identifier})
            else:
                with self.server.lock:
                    job = self.server.jobs.get(match[1])
                    if job and job.status in ("queued", "running"):
                        job.cancel.set()
                self._respond(200 if job else 404,
                              {"cancel_requested": True} if job else {"error": "Job not found"})
        except (ValueError, UnicodeError, OSError) as error:
            self._respond(400, {"error": str(error)})
        except Exception:
            self._respond(500, {"error": "Application could not complete this request"})


def make_server(checkpoint: str | Path, device: str = "auto", port: int = 8765) -> CubeServer:
    """Load a real MaleCNS checkpoint once and create an unstarted local server."""
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer between 0 and 65535")
    return CubeServer(checkpoint, device, port)


def serve_app(checkpoint: str | Path, device: str = "auto", port: int = 8765,
              open_browser: bool = True) -> None:
    server = make_server(checkpoint, device, port)
    print(json.dumps({"event": "application_ready", "url": server.url,
                      "model": server.model_info}, ensure_ascii=False), flush=True)
    print("Press Ctrl+C to stop the local application.", flush=True)
    if open_browser:
        try:
            if not webbrowser.open(server.url):
                print(f"Open {server.url} in your browser.", flush=True)
        except (webbrowser.Error, OSError):
            print(f"Open {server.url} in your browser.", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
