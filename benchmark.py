"""
Benchmarking & Pruning Efficiency Profiler
Compares execution latency, search-tree expansions, and actual workload churn
between a Naive CSP Rescheduler and the Branch-and-Bound MPP Solver.
"""
import json
import time
from pathlib import Path

from engine.solver import DynamicCSPSolver

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
ITERATIONS = 100


def run_benchmarks(iterations: int = ITERATIONS) -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = json.load(f)

    hosts = config["hosts"]
    services = config["services"]
    constraints = config["constraints"]
    total_services = len(services)

    print("================================================================")
    print(f"RUNNING BENCHMARK PROFILE (AVERAGED OVER {iterations} EXECUTIONS)")
    print("================================================================")

    initial_domains = {s: list(hosts) for s in services}
    solver = DynamicCSPSolver(services, initial_domains, constraints)
    baseline, _, _ = solver.solve_mpp({}, initial_domains)
    assert baseline is not None, "Failed to compute baseline allocation!"

    crashed_host = "Worker-B"
    surviving_domains = {s: [h for h in hosts if h != crashed_host] for s in services}

    # Benchmark MPP Solver
    mpp_solution = None
    mpp_churn = -1
    mpp_steps = 0
    start_time = time.perf_counter()
    for _ in range(iterations):
        mpp_solution, mpp_churn, mpp_steps = solver.solve_mpp(baseline, surviving_domains)
    mpp_latency = (time.perf_counter() - start_time) / iterations * 1000.0
    assert mpp_solution is not None and solver.csp.is_complete_and_valid(
        mpp_solution, surviving_domains
    ), "MPP recovery failed to find a valid schedule!"

    # Benchmark Naive Rescheduler
    naive_solver = DynamicCSPSolver(services, surviving_domains, constraints)
    naive_solution = None
    naive_steps = 0
    start_time = time.perf_counter()
    for _ in range(iterations):
        naive_solution, _, naive_steps = naive_solver.solve_mpp({}, surviving_domains)
    naive_latency = (time.perf_counter() - start_time) / iterations * 1000.0
    assert naive_solution is not None and naive_solver.csp.is_complete_and_valid(
        naive_solution, surviving_domains
    ), "Naive rescheduler failed to find a valid schedule!"

    naive_churn = sum(1 for s in services if naive_solution[s] != baseline[s])
    reduction_pct = (
        ((naive_churn - mpp_churn) / naive_churn) * 100.0 if naive_churn > 0 else 0.0
    )

    print(f"{'Metric':<30} | {'Naive Rescheduler':<18} | {'MPP Solver':<15}")
    print("-" * 70)
    print(f"{'Average Latency (ms)':<30} | {naive_latency:<18.4f} | {mpp_latency:<15.4f}")
    print(f"{'Search State Expansions':<30} | {naive_steps:<18} | {mpp_steps:<15}")
    print(
        f"{'Disrupted Containers':<30} | "
        f"{f'{naive_churn} / {total_services}':<18} | "
        f"{f'{mpp_churn} / {total_services}':<15}"
    )
    print(f"{'Churn Reduction vs. Naive':<30} | {'-':<18} | {reduction_pct:.1f}%")
    print("================================================================")


if __name__ == "__main__":
    run_benchmarks()
