"""
Interactive Web Landing Page Server for the Dynamic CSP Microservice Scheduler.

Serves `web/index.html` and exposes a live JSON API powered by `engine.solver.DynamicCSPSolver`
using only Python's standard library (`http.server`).

Usage:
    python web_app.py              # Starts on http://127.0.0.1:8000 and opens browser
    python web_app.py --port 8080 --no-browser
"""
import argparse
import json
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from engine.solver import DynamicCSPSolver

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
WEB_DIR = PROJECT_ROOT / "web"


class ClusterSimulationAPI:
    """Stateless backend wrapper around DynamicCSPSolver for the web UI."""

    def __init__(self, config_path: Path = CONFIG_PATH) -> None:
        with config_path.open("r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        self.hosts: List[str] = list(self.config["hosts"])
        self.services: List[str] = list(self.config["services"])
        self.constraints: List[List[str]] = list(self.config["constraints"])
        self.service_metadata: Dict[str, Dict[str, str]] = self.config.get(
            "service_metadata", {}
        )
        self.constraint_metadata: List[Dict[str, str]] = self.config.get(
            "constraint_metadata", []
        )

        initial_domains = {s: list(self.hosts) for s in self.services}
        self.solver = DynamicCSPSolver(self.services, initial_domains, self.constraints)
        baseline_result = self.solver.solve_mpp_with_trace(
            baseline={}, current_domains=initial_domains, record_trace=True
        )
        if baseline_result["solution"] is None:
            raise RuntimeError("Initial baseline configuration is infeasible.")

        self.initial_baseline: Dict[str, str] = baseline_result["solution"]
        self.baseline_steps: int = baseline_result["expansions"]
        self.baseline_trace: List[Dict[str, Any]] = baseline_result["trace"]
        self.max_clique: List[str] = self.solver.find_maximum_clique()

    def get_initial_payload(self) -> Dict[str, Any]:
        return {
            "engine": "Live Python Backend (AC-3 + MRV + Branch-and-Bound)",
            "hosts": self.hosts,
            "services": self.services,
            "service_metadata": self.service_metadata,
            "constraints": self.constraints,
            "constraint_metadata": self.constraint_metadata,
            "baseline": self.initial_baseline,
            "baseline_steps": self.baseline_steps,
            "baseline_trace": self.baseline_trace,
            "max_clique": self.max_clique,
        }

    def simulate(
        self,
        failed_hosts: Optional[Sequence[str]] = None,
        failed_services: Optional[Sequence[str]] = None,
        baseline: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        active_baseline = dict(baseline) if baseline else dict(self.initial_baseline)
        failed_host_set = set(failed_hosts or [])
        failed_service_set = set(failed_services or [])

        unknown_hosts = failed_host_set - set(self.hosts)
        if unknown_hosts:
            raise ValueError(f"Unknown host(s): {sorted(unknown_hosts)}")
        unknown_services = failed_service_set - set(self.services)
        if unknown_services:
            raise ValueError(f"Unknown service(s): {sorted(unknown_services)}")

        surviving_domains: Dict[str, List[str]] = {}
        for svc in self.services:
            allowed = [h for h in self.hosts if h not in failed_host_set]
            if svc in failed_service_set:
                current_host = active_baseline.get(svc)
                allowed = [h for h in allowed if h != current_host]
            surviving_domains[svc] = allowed

        # 1. Run Minimal Perturbation Solver with full trace
        t0 = time.perf_counter()
        mpp_result = self.solver.solve_mpp_with_trace(
            baseline=active_baseline,
            current_domains=surviving_domains,
            record_trace=True,
        )
        mpp_latency_ms = (time.perf_counter() - t0) * 1000.0

        if mpp_result["solution"] is None:
            audit = self.solver.diagnose_infeasibility(surviving_domains)
            return {
                "feasible": False,
                "baseline": active_baseline,
                "failed_hosts": sorted(failed_host_set),
                "failed_services": sorted(failed_service_set),
                "surviving_domains": surviving_domains,
                "mpp_solution": None,
                "mpp_churn": -1,
                "mpp_steps": mpp_result["expansions"],
                "mpp_pruned": mpp_result["pruned_branches"],
                "mpp_latency_ms": round(mpp_latency_ms, 4),
                "mpp_trace": [],
                "naive_solution": None,
                "naive_churn": -1,
                "naive_steps": 0,
                "naive_latency_ms": 0.0,
                "churn_reduction_pct": 0.0,
                "migrated_services": [],
                "audit": audit,
            }

        mpp_solution = mpp_result["solution"]
        assert self.solver.csp.is_complete_and_valid(mpp_solution, surviving_domains)

        # 2. Run Naive Unconstrained CSP Rescheduler for comparison
        naive_solver = DynamicCSPSolver(self.services, surviving_domains, self.constraints)
        t1 = time.perf_counter()
        naive_result = naive_solver.solve_mpp_with_trace(
            baseline={},
            current_domains=surviving_domains,
            record_trace=False,
        )
        naive_latency_ms = (time.perf_counter() - t1) * 1000.0
        naive_solution = naive_result["solution"]
        assert naive_solution is not None

        mpp_churn = mpp_result["cost"]
        naive_churn = sum(
            1 for svc in self.services if naive_solution[svc] != active_baseline[svc]
        )
        churn_reduction_pct = (
            ((naive_churn - mpp_churn) / naive_churn) * 100.0 if naive_churn > 0 else 0.0
        )
        migrated_services = sorted(
            svc for svc in self.services if mpp_solution[svc] != active_baseline[svc]
        )

        return {
            "feasible": True,
            "baseline": active_baseline,
            "failed_hosts": sorted(failed_host_set),
            "failed_services": sorted(failed_service_set),
            "surviving_domains": surviving_domains,
            "mpp_solution": mpp_solution,
            "mpp_churn": mpp_churn,
            "mpp_steps": mpp_result["expansions"],
            "mpp_pruned": mpp_result["pruned_branches"],
            "mpp_latency_ms": round(mpp_latency_ms, 4),
            "mpp_trace": mpp_result["trace"],
            "naive_solution": naive_solution,
            "naive_churn": naive_churn,
            "naive_steps": naive_result["expansions"],
            "naive_latency_ms": round(naive_latency_ms, 4),
            "churn_reduction_pct": round(churn_reduction_pct, 1),
            "migrated_services": migrated_services,
            "conflict_count": 0,
            "audit": None,
        }


def make_handler(api: ClusterSimulationAPI):
    class SchedulerHTTPHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path, content_type: str) -> None:
            if not file_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            body = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            elif path == "/api/config":
                self._send_json(api.get_initial_payload())
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/simulate":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                result = api.simulate(
                    failed_hosts=payload.get("failed_hosts", []),
                    failed_services=payload.get("failed_services", []),
                    baseline=payload.get("baseline"),
                )
                self._send_json(result)
            except (ValueError, json.JSONDecodeError) as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server stdout concise and clean
            return

    return SchedulerHTTPHandler


def create_server(
    host: str = "127.0.0.1", port: int = 8000, config_path: Path = CONFIG_PATH
) -> ThreadingHTTPServer:
    api = ClusterSimulationAPI(config_path=config_path)
    handler_cls = make_handler(api)
    return ThreadingHTTPServer((host, port), handler_cls)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Launch the Dynamic CSP Microservice Scheduler interactive landing page."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open the web browser."
    )
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print("================================================================")
    print("DYNAMIC CSP MICROSERVICE SCHEDULER — INTERACTIVE WEB SIMULATOR")
    print("================================================================")
    print(f"  Server URL : {url}")
    print("  Press Ctrl+C to stop.")
    print("================================================================")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
