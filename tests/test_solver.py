"""Unit and regression tests for the Dynamic CSP Microservice Scheduler."""
import json
from pathlib import Path

import pytest

from engine import CSP, DynamicCSPSolver
from engine.visualize import generate_comparison_plots
import run_simulation as sim
import web_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"


@pytest.fixture(scope="module")
def cluster_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def cluster_solver(cluster_config):
    services = cluster_config["services"]
    hosts = cluster_config["hosts"]
    constraints = cluster_config["constraints"]
    domains = {s: list(hosts) for s in services}
    return DynamicCSPSolver(services, domains, constraints)


# ---------------------------------------------------------------------------
# 1. CSP Model Tests
# ---------------------------------------------------------------------------
class TestCSPModel:
    def test_symmetric_neighbors_and_deduplication(self):
        csp = CSP(
            variables=["A", "B", "C"],
            domains={"A": [1, 2], "B": [1, 2], "C": [1, 2]},
            constraints=[("A", "B"), ("B", "A"), ("A", "C")],
        )
        assert csp.neighbors["A"] == {"B", "C"}
        assert csp.neighbors["B"] == {"A"}
        assert csp.neighbors["C"] == {"A"}
        assert len(csp.constraints) == 2

    def test_validation_errors(self):
        with pytest.raises(ValueError, match="Missing domain"):
            CSP(["A", "B"], {"A": [1]}, [("A", "B")])

        with pytest.raises(ValueError, match="undeclared variable"):
            CSP(["A"], {"A": [1]}, [("A", "Z")])

        with pytest.raises(ValueError, match="Self-loop"):
            CSP(["A"], {"A": [1]}, [("A", "A")])

    def test_consistency_and_domain_cloning(self):
        csp = CSP(
            variables=["A", "B"],
            domains={"A": ["H1", "H2"], "B": ["H1", "H2"]},
            constraints=[("A", "B")],
        )
        assert csp.is_consistent("B", "H2", {"A": "H1"})
        assert not csp.is_consistent("B", "H1", {"A": "H1"})
        assert csp.is_complete_and_valid({"A": "H1", "B": "H2"})
        assert not csp.is_complete_and_valid({"A": "H1", "B": "H1"})

        cloned = csp.clone_domains()
        cloned["A"].append("H3")
        assert "H3" not in csp.domains["A"]


# ---------------------------------------------------------------------------
# 2. AC-3 Constraint Propagation Tests
# ---------------------------------------------------------------------------
class TestAC3:
    def test_singleton_propagation_prunes_neighbor(self):
        solver = DynamicCSPSolver(
            variables=["A", "B", "C"],
            domains={"A": ["H1"], "B": ["H1", "H2"], "C": ["H2", "H3"]},
            constraints=[("A", "B"), ("B", "C")],
        )
        domains = solver.csp.clone_domains()
        assert solver.ac3(domains) is True
        assert domains["B"] == ["H2"]
        assert domains["C"] == ["H3"]

    def test_ac3_detects_domain_wipeout(self):
        solver = DynamicCSPSolver(
            variables=["A", "B"],
            domains={"A": ["H1"], "B": ["H1"]},
            constraints=[("A", "B")],
        )
        domains = solver.csp.clone_domains()
        assert solver.ac3(domains) is False

    def test_ac3_rejects_empty_isolated_variable_domain(self):
        solver = DynamicCSPSolver(
            variables=["Isolated", "A", "B"],
            domains={"Isolated": [], "A": ["H1", "H2"], "B": ["H1", "H2"]},
            constraints=[("A", "B")],
        )
        domains = solver.csp.clone_domains()
        assert solver.ac3(domains) is False


# ---------------------------------------------------------------------------
# 3. Baseline & Fault-Recovery MPP Tests
# ---------------------------------------------------------------------------
class TestDynamicCSPSolver:
    def test_baseline_placement_valid_and_no_wasted_search(self, cluster_solver, cluster_config):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        initial_domains = {s: list(hosts) for s in services}

        baseline, cost, steps = cluster_solver.solve_mpp(
            baseline={}, current_domains=initial_domains
        )
        assert baseline is not None
        assert cost == 0
        # 10 assignments + 1 goal node = 11 expansions with zero backtracks
        assert steps == len(services) + 1
        assert cluster_solver.csp.is_complete_and_valid(baseline, initial_domains)

    def test_worker_b_recovery_minimizes_churn(self, cluster_solver, cluster_config):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        initial_domains = {s: list(hosts) for s in services}

        baseline, _, _ = cluster_solver.solve_mpp({}, initial_domains)
        assert baseline is not None

        crashed = "Worker-B"
        displaced_count = sum(1 for s in services if baseline[s] == crashed)
        surviving_domains = {s: [h for h in hosts if h != crashed] for s in services}

        mpp_solution, mpp_churn, _ = cluster_solver.solve_mpp(baseline, surviving_domains)
        assert mpp_solution is not None
        assert cluster_solver.csp.is_complete_and_valid(mpp_solution, surviving_domains)
        assert all(host != crashed for host in mpp_solution.values())

        actual_mpp_churn = sum(1 for s in services if mpp_solution[s] != baseline[s])
        assert mpp_churn == actual_mpp_churn
        # Optimal recovery moves only the workloads hosted on the failed Worker-B
        assert mpp_churn == displaced_count

        # Verify MPP beats naive unconstrained re-solving
        naive_solver = DynamicCSPSolver.from_csp(cluster_solver.csp)
        naive_solution, _, _ = naive_solver.solve_mpp({}, surviving_domains)
        assert naive_solution is not None
        naive_churn = sum(1 for s in services if naive_solution[s] != baseline[s])
        assert mpp_churn < naive_churn

    @pytest.mark.parametrize("crashed_host", ["Worker-A", "Worker-B", "Worker-C", "Worker-D", "Worker-E"])
    def test_single_host_failure_resilience_for_every_host(
        self, cluster_solver, cluster_config, crashed_host
    ):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        initial_domains = {s: list(hosts) for s in services}

        baseline, _, _ = cluster_solver.solve_mpp({}, initial_domains)
        assert baseline is not None

        surviving_domains = {s: [h for h in hosts if h != crashed_host] for s in services}
        recovery, churn, _ = cluster_solver.solve_mpp(baseline, surviving_domains)

        assert recovery is not None
        assert cluster_solver.csp.is_complete_and_valid(recovery, surviving_domains)
        assert churn == sum(1 for s in services if recovery[s] != baseline[s])

    def test_branch_and_bound_finds_global_minimum_under_cascade(self):
        """
        Star graph centered at A with surviving hosts [H3, H2] (ordered adversarially):
          - Moving A -> H3 forces BOTH C1 and C2 to relocate (total churn = 3).
          - Moving A -> H2 forces ONLY B to relocate (total churn = 2).
        Branch-and-Bound must find the globally optimal churn of 2.
        """
        variables = ["A", "B", "C1", "C2"]
        constraints = [("A", "B"), ("A", "C1"), ("A", "C2")]
        baseline = {"A": "H1", "B": "H2", "C1": "H3", "C2": "H3"}
        # Intentionally place H3 before H2 so the first greedy branch has higher churn (3)
        surviving_domains = {v: ["H3", "H2"] for v in variables}

        solver = DynamicCSPSolver(variables, surviving_domains, constraints)
        solution, churn, _ = solver.solve_mpp(baseline, surviving_domains)

        assert solution is not None
        assert solver.csp.is_complete_and_valid(solution, surviving_domains)
        assert churn == 2
        assert solution == {"A": "H2", "B": "H3", "C1": "H3", "C2": "H3"}


# ---------------------------------------------------------------------------
# 4. Infeasible States & Ethics Guideline 1 Audit Tests
# ---------------------------------------------------------------------------
class TestInfeasibilityAndAudit:
    def test_two_host_outage_returns_none_without_overflow_error(
        self, cluster_solver, cluster_config
    ):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        # Leaving only 3 hosts violates the 4-clique {Auth-P, Auth-R, Pay-P, Pay-R}
        degraded_domains = {
            s: [h for h in hosts if h not in {"Worker-B", "Worker-E"}]
            for s in services
        }

        solution, cost, expansions = cluster_solver.solve_mpp({}, degraded_domains)
        assert solution is None
        assert cost == -1
        assert expansions > 0

        audit = cluster_solver.diagnose_infeasibility(degraded_domains)
        assert audit["feasible"] is False
        assert audit["blocking_clique"] == ["Auth-P", "Auth-R", "Pay-P", "Pay-R"]
        assert "4-clique" in audit["reason"]

    def test_single_surviving_host_caught_by_ac3_preprocessing(
        self, cluster_solver, cluster_config
    ):
        services = cluster_config["services"]
        single_host_domains = {s: ["Worker-A"] for s in services}

        solution, cost, expansions = cluster_solver.solve_mpp({}, single_host_domains)
        assert solution is None
        assert cost == -1
        assert expansions == 0  # Caught before search by initial AC-3

    def test_empty_domains_reported_in_audit(self, cluster_solver, cluster_config):
        services = cluster_config["services"]
        empty_domains = {s: [] for s in services}

        audit = cluster_solver.diagnose_infeasibility(empty_domains)
        assert audit["feasible"] is False
        assert audit["empty_domain_services"] == services


# ---------------------------------------------------------------------------
# 5. Visualization Smoke Tests
# ---------------------------------------------------------------------------
def test_visualization_generates_png(tmp_path):
    output_file = tmp_path / "comparison.png"
    saved = generate_comparison_plots(config_path=CONFIG_PATH, output_path=output_file)
    assert saved == output_file
    assert output_file.exists()
    assert output_file.stat().st_size > 10_000


def test_visualization_generates_png_for_service_fault(tmp_path):
    output_file = tmp_path / "service_fault.png"
    saved = generate_comparison_plots(
        config_path=CONFIG_PATH,
        output_path=output_file,
        failed_services=["Pay-P", "DB-P"],
    )
    assert saved == output_file
    assert output_file.exists()
    assert output_file.stat().st_size > 10_000


# ---------------------------------------------------------------------------
# 6. Interactive / CLI Service & Host Fault Selection Tests
# ---------------------------------------------------------------------------
class TestFaultSelectionSimulation:
    def test_resolve_service_inputs_by_number_and_name(self, cluster_config):
        services = cluster_config["services"]
        # Sorted order: 1=Auth-P, 2=Auth-R, 3=Batch, 4=DB-P, ...
        assert sim.resolve_service_inputs(["1", "pay-p", "Auth-P"], services) == [
            "Auth-P",
            "Pay-P",
        ]

        with pytest.raises(ValueError, match="out of range"):
            sim.resolve_service_inputs(["99"], services)

        with pytest.raises(ValueError, match="Unknown service"):
            sim.resolve_service_inputs(["NonExistent"], services)

    def test_resolve_host_inputs_by_host_letter_and_service(
        self, cluster_solver, cluster_config
    ):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        baseline, _, _ = cluster_solver.solve_mpp({}, {s: list(hosts) for s in services})
        assert baseline is not None

        resolved = sim.resolve_host_inputs(
            ["b", "Worker-E", "Auth-P"], hosts, services, baseline
        )
        assert resolved == ["Worker-B", "Worker-E", baseline["Auth-P"]]

    @pytest.mark.parametrize(
        "target_service",
        ["Auth-P", "Auth-R", "Batch", "DB-P", "DB-R", "Inven", "Order", "Pay-P", "Pay-R", "Telem"],
    )
    def test_single_service_fault_minimizes_reassignment(
        self, cluster_solver, cluster_config, target_service
    ):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        initial_domains = {s: list(hosts) for s in services}

        baseline, _, _ = cluster_solver.solve_mpp({}, initial_domains)
        assert baseline is not None

        fault_domains = sim.build_service_fault_domains(baseline, hosts, [target_service])
        assert baseline[target_service] not in fault_domains[target_service]
        for other in services:
            if other != target_service:
                assert fault_domains[other] == hosts

        recovery, churn, _ = cluster_solver.solve_mpp(baseline, fault_domains)
        assert recovery is not None
        assert cluster_solver.csp.is_complete_and_valid(recovery, fault_domains)
        assert recovery[target_service] != baseline[target_service]
        # Only the failed service needs to relocate; all 9 other services stay stable
        assert churn == 1
        for other in services:
            if other != target_service:
                assert recovery[other] == baseline[other]

    def test_multi_service_fault_minimizes_reassignment(
        self, cluster_solver, cluster_config
    ):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        baseline, _, _ = cluster_solver.solve_mpp({}, {s: list(hosts) for s in services})
        assert baseline is not None

        chosen = ["Auth-P", "Pay-P", "DB-P"]
        fault_domains = sim.build_service_fault_domains(baseline, hosts, chosen)
        recovery, churn, _ = cluster_solver.solve_mpp(baseline, fault_domains)

        assert recovery is not None
        assert cluster_solver.csp.is_complete_and_valid(recovery, fault_domains)
        for svc in chosen:
            assert recovery[svc] != baseline[svc]
        assert churn == len(chosen)

    def test_cli_service_and_host_modes(self, capsys):
        sim.run(["--service", "Pay-P,DB-P"])
        out = capsys.readouterr().out
        assert "Minimal Perturbation Disrupted   : 2 / 10 workloads" in out

        sim.run(["--fail-host-of", "Auth-P"])
        out2 = capsys.readouterr().out
        assert "Resolved service 'Auth-P' ---> host 'Worker-C'" in out2
        assert "Minimal Perturbation Disrupted   : 3 / 10 workloads" in out2


# ---------------------------------------------------------------------------
# 7. Step-by-Step Trace & Interactive Web API Tests
# ---------------------------------------------------------------------------
class TestTraceAndWebAPI:
    def test_solve_mpp_with_trace_records_all_steps(self, cluster_solver, cluster_config):
        services = cluster_config["services"]
        hosts = cluster_config["hosts"]
        initial_domains = {s: list(hosts) for s in services}

        baseline, _, _ = cluster_solver.solve_mpp({}, initial_domains)
        assert baseline is not None

        surviving = {s: [h for h in hosts if h != "Worker-B"] for s in services}
        traced = cluster_solver.solve_mpp_with_trace(baseline, surviving, record_trace=True)

        assert traced["solution"] is not None
        assert traced["cost"] == 3
        assert len(traced["trace"]) == len(services)
        assert traced["trace"][-1]["cumulative_cost"] == 3
        assert traced["trace"][-1]["partial_assignment"] == traced["solution"]
        assert traced["pruned_branches"] > 0

    def test_web_api_service_worker_and_infeasible_scenarios(self):
        api = web_app.ClusterSimulationAPI(CONFIG_PATH)
        initial = api.get_initial_payload()
        assert len(initial["hosts"]) == 5
        assert len(initial["services"]) == 10
        assert len(initial["constraint_metadata"]) == 21
        assert initial["max_clique"] == ["Auth-P", "Auth-R", "Pay-P", "Pay-R"]

        # Worker-B outage
        res_host = api.simulate(failed_hosts=["Worker-B"])
        assert res_host["feasible"] is True
        assert res_host["mpp_churn"] == 3
        assert res_host["naive_churn"] == 7
        assert len(res_host["mpp_trace"]) == 10

        # Service-only fault (Pay-P)
        res_svc = api.simulate(failed_services=["Pay-P"])
        assert res_svc["feasible"] is True
        assert res_svc["mpp_churn"] == 1
        assert res_svc["migrated_services"] == ["Pay-P"]

        # 2-host outage -> Ethics Guideline 1 audit
        res_infeasible = api.simulate(failed_hosts=["Worker-B", "Worker-E"])
        assert res_infeasible["feasible"] is False
        assert res_infeasible["audit"]["blocking_clique"] == [
            "Auth-P",
            "Auth-R",
            "Pay-P",
            "Pay-R",
        ]

    def test_web_http_server_endpoints(self):
        import threading
        import urllib.request

        server = web_app.create_server(host="127.0.0.1", port=0, config_path=CONFIG_PATH)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "Dynamic CSP Microservice Scheduler" in html

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/config") as resp:
                cfg = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 200
                assert len(cfg["services"]) == 10

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/simulate",
                data=json.dumps({"failed_hosts": ["Worker-B"]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                sim_res = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 200
                assert sim_res["feasible"] is True
                assert sim_res["mpp_churn"] == 3
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
