"""
Interactive & CLI Fault Injection and Minimal Perturbation Recovery Pipeline

Allows choosing:
  1. Service-level faults: fail the current worker for chosen service(s) only.
  2. Worker host outages : crash an entire worker (by host name or by service running on it).
  3. Multi-host outages  : crash 2+ workers simultaneously (Ethics Guideline 1 audit demo).

Examples:
  python run_simulation.py                           # Interactive menu
  python run_simulation.py --service Pay-P           # Service fault on Pay-P's worker
  python run_simulation.py --service Pay-P DB-P      # Service faults on multiple services
  python run_simulation.py --fail-host-of Auth-P     # Crash the host running Auth-P
  python run_simulation.py --host Worker-B --plot    # Crash Worker-B and save PNG plot
  python run_simulation.py --host B E                # Crash 2 hosts (infeasibility audit)
  python run_simulation.py --demo                    # Non-interactive full demo
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from engine.solver import DynamicCSPSolver

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _save_plot(
    services: Sequence[str],
    hosts: Sequence[str],
    constraints: Sequence[Sequence[str]],
    baseline: Dict[str, str],
    recovered: Dict[str, str],
    failed_hosts: Sequence[str],
    fault_summary: str,
    constraint_metadata: Optional[Sequence[Dict[str, str]]] = None,
) -> None:
    """Lazy-imports Matplotlib visualization only when plot generation is requested."""
    from engine.visualize import OUTPUT_PATH, render_comparison_figure

    if constraint_metadata is None:
        constraint_metadata = load_config().get("constraint_metadata", [])

    render_comparison_figure(
        services=services,
        hosts=hosts,
        constraints=constraints,
        baseline=baseline,
        recovered=recovered,
        output_path=OUTPUT_PATH,
        failed_hosts=failed_hosts,
        fault_summary=fault_summary,
        constraint_metadata=constraint_metadata,
    )


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_churn(
    baseline: Dict[str, str], updated: Dict[str, str], services: Sequence[str]
) -> int:
    return sum(1 for s in services if updated[s] != baseline[s])


def split_tokens(raw: str) -> List[str]:
    """Splits user input by commas and/or whitespace."""
    return [tok for tok in re.split(r"[\s,]+", raw.strip()) if tok]


def resolve_service_inputs(tokens: Sequence[str], services: Sequence[str]) -> List[str]:
    """
    Resolves 1-based menu indices (e.g. '1') or case-insensitive service names
    (e.g. 'pay-p') into canonical service names from `sorted(services)`.
    """
    if not tokens:
        raise ValueError("Please enter at least one service name or number.")

    ordered_services = sorted(services)
    lookup = {s.lower(): s for s in ordered_services}
    resolved: List[str] = []

    for token in tokens:
        if token.isdigit():
            idx = int(token)
            if 1 <= idx <= len(ordered_services):
                service = ordered_services[idx - 1]
            else:
                raise ValueError(
                    f"Service number '{token}' out of range (1..{len(ordered_services)})."
                )
        else:
            service = lookup.get(token.lower())
            if service is None:
                raise ValueError(
                    f"Unknown service '{token}'. Valid services: {', '.join(ordered_services)}"
                )

        if service not in resolved:
            resolved.append(service)

    return resolved


def resolve_host_inputs(
    tokens: Sequence[str],
    hosts: Sequence[str],
    services: Sequence[str],
    baseline: Dict[str, str],
) -> List[str]:
    """
    Resolves host names ('Worker-B'), short host suffixes ('B'), or service names/numbers
    (resolved to the worker currently hosting that service) into canonical host names.
    """
    if not tokens:
        raise ValueError("Please enter at least one worker host or service.")

    host_lookup = {h.lower(): h for h in hosts}
    short_lookup = {h.split("-")[-1].lower(): h for h in hosts}
    resolved: List[str] = []

    for token in tokens:
        low = token.lower()
        if low in host_lookup:
            host = host_lookup[low]
        elif low in short_lookup:
            host = short_lookup[low]
        else:
            # Fall back to interpreting the token as a service name/number -> its host
            matched_services = resolve_service_inputs([token], services)
            svc = matched_services[0]
            host = baseline[svc]
            print(f"  [INFO] Resolved service '{svc}' ---> host '{host}'")

        if host not in resolved:
            resolved.append(host)

    return resolved


def build_service_fault_domains(
    baseline: Dict[str, str],
    hosts: Sequence[str],
    failed_services: Sequence[str],
    base_domains: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    """
    Evicts `baseline[s]` ONLY from the domain of each service `s` in `failed_services`.
    Other services retain all hosts from `base_domains` (or all cluster `hosts`).
    """
    domains = (
        {s: list(base_domains[s]) for s in baseline}
        if base_domains is not None
        else {s: list(hosts) for s in baseline}
    )

    for svc in failed_services:
        if svc not in baseline:
            raise ValueError(f"Unknown service '{svc}'.")
        failed_worker = baseline[svc]
        domains[svc] = [h for h in domains[svc] if h != failed_worker]

    return domains


def build_host_outage_domains(
    services: Sequence[str],
    hosts: Sequence[str],
    failed_hosts: Sequence[str],
    base_domains: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    """Evicts every host in `failed_hosts` from ALL services' domains."""
    valid_hosts = set(hosts)
    for host in failed_hosts:
        if host not in valid_hosts:
            raise ValueError(f"Unknown host '{host}'. Valid hosts: {', '.join(hosts)}")

    failed_set = set(failed_hosts)
    source = (
        {s: list(base_domains[s]) for s in services}
        if base_domains is not None
        else {s: list(hosts) for s in services}
    )
    return {s: [h for h in source[s] if h not in failed_set] for s in services}


def print_placement(
    title: str,
    placement: Dict[str, str],
    services: Sequence[str],
    hosts: Sequence[str],
    steps: Optional[int] = None,
) -> None:
    print("================================================================")
    print(title)
    print("================================================================")
    ordered = sorted(services)
    print(f"  {'#':>2}  {'Service':<12} {'Assigned Worker'}")
    print(f"  {'--':>2}  {'-' * 12} {'-' * 15}")
    for idx, svc in enumerate(ordered, start=1):
        print(f"  {idx:>2}  {svc:<12} {placement[svc]}")

    print("\n  Cluster Host Distribution:")
    for host in hosts:
        hosted = [s for s in ordered if placement[s] == host]
        summary = ", ".join(hosted) if hosted else "(idle / standby)"
        print(f"    {host:<10} : {summary}")

    if steps is not None:
        print(f"\nComputed in {steps} search expansions.\n")
    else:
        print()


def simulate_recovery(
    solver: DynamicCSPSolver,
    baseline: Dict[str, str],
    surviving_domains: Dict[str, List[str]],
    services: Sequence[str],
    hosts: Sequence[str],
    constraints: Sequence[Sequence[str]],
    fault_description: str,
) -> Dict[str, Any]:
    """Runs MPP vs Naive recovery for a given post-fault domain map and prints results."""
    total_services = len(services)

    print("================================================================")
    print(f"FAULT RECOVERY: {fault_description}")
    print("================================================================")

    # 1. Minimal Perturbation Recovery (MPP)
    mpp_solution, mpp_churn, mpp_steps = solver.solve_mpp(
        baseline=baseline,
        current_domains=surviving_domains,
    )

    if mpp_solution is None:
        audit = solver.diagnose_infeasibility(surviving_domains)
        print(
            f"[AUDIT] Infeasible state detected safely after {mpp_steps} expansions "
            f"(cost={mpp_churn})."
        )
        print(f"[AUDIT] Reason            : {audit['reason']}")
        print(f"[AUDIT] Conflict Subgraph : {audit['conflict_subgraph']}\n")
        return {
            "feasible": False,
            "mpp_solution": None,
            "mpp_churn": -1,
            "mpp_steps": mpp_steps,
            "naive_solution": None,
            "naive_churn": -1,
            "naive_steps": 0,
            "audit": audit,
        }

    assert solver.csp.is_complete_and_valid(mpp_solution, surviving_domains)

    # 2. Naive Rescheduler (unconstrained baseline={})
    naive_solver = DynamicCSPSolver(services, surviving_domains, constraints)
    naive_solution, _, naive_steps = naive_solver.solve_mpp(
        baseline={},
        current_domains=surviving_domains,
    )
    assert naive_solution is not None and naive_solver.csp.is_complete_and_valid(
        naive_solution, surviving_domains
    )

    naive_churn = compute_churn(baseline, naive_solution, services)
    improvement_pct = (
        ((naive_churn - mpp_churn) / naive_churn) * 100.0 if naive_churn > 0 else 0.0
    )

    print(
        f"Naive Rescheduler Disrupted      : {naive_churn} / {total_services} workloads "
        f"(Search Steps: {naive_steps})"
    )
    print(
        f"Minimal Perturbation Disrupted   : {mpp_churn} / {total_services} workloads "
        f"(Search Steps: {mpp_steps})"
    )
    print(f"Churn Reduction vs. Naive        : {improvement_pct:.1f}% less churn!\n")

    print("----------------------------------------------------------------")
    print("REASSIGNMENT AUDIT LOG (MINIMAL CHANGES)")
    print("----------------------------------------------------------------")
    for svc in sorted(services):
        old_h = baseline[svc]
        new_h = mpp_solution[svc]
        status = (
            f"STABLE   [{old_h}]"
            if old_h == new_h
            else f"MIGRATED [{old_h} ===> {new_h}]"
        )
        print(f"  {svc:<12} : {status}")

    print("\n  Updated Host Distribution:")
    for host in hosts:
        hosted = [s for s in sorted(services) if mpp_solution[s] == host]
        summary = ", ".join(hosted) if hosted else "(idle / standby)"
        print(f"    {host:<10} : {summary}")
    print()

    return {
        "feasible": True,
        "mpp_solution": mpp_solution,
        "mpp_churn": mpp_churn,
        "mpp_steps": mpp_steps,
        "naive_solution": naive_solution,
        "naive_churn": naive_churn,
        "naive_steps": naive_steps,
        "audit": None,
    }


def run_demo(
    solver: DynamicCSPSolver,
    baseline: Dict[str, str],
    services: Sequence[str],
    hosts: Sequence[str],
    constraints: Sequence[Sequence[str]],
    save_plot: bool = False,
) -> None:
    """Runs the original non-interactive Worker-B crash + 2-host ethics audit demo."""
    crashed_host = "Worker-B"
    surviving = build_host_outage_domains(services, hosts, [crashed_host])
    result = simulate_recovery(
        solver,
        baseline,
        surviving,
        services,
        hosts,
        constraints,
        fault_description=f"{crashed_host} Catastrophic Outage",
    )
    if save_plot and result["feasible"]:
        _save_plot(
            services=services,
            hosts=hosts,
            constraints=constraints,
            baseline=baseline,
            recovered=result["mpp_solution"],
            failed_hosts=[crashed_host],
            fault_summary=f"{crashed_host} Offline",
        )

    double_failed = ["Worker-B", "Worker-E"]
    degraded = build_host_outage_domains(services, hosts, double_failed)
    simulate_recovery(
        solver,
        baseline,
        degraded,
        services,
        hosts,
        constraints,
        fault_description=f"Ethics Audit Demo: Simultaneous {', '.join(double_failed)} Outage",
    )


def run_interactive(
    solver: DynamicCSPSolver,
    initial_baseline: Dict[str, str],
    services: Sequence[str],
    hosts: Sequence[str],
    constraints: Sequence[Sequence[str]],
) -> None:
    """Interactive loop allowing the user to pick any service or worker fault."""
    current_baseline = dict(initial_baseline)

    while True:
        print("----------------------------------------------------------------")
        print("SELECT FAULT SCENARIO (or 'r' to reset baseline, 'q' to quit):")
        print("  [1] Service fault       - Fail current worker for chosen service(s) only")
        print("  [2] Worker host outage  - Crash an entire worker (by host or by service)")
        print("  [3] Multi-host outage   - Crash 2+ workers simultaneously (audit demo)")
        print("----------------------------------------------------------------")

        try:
            choice = input("Choose option [1/2/3/r/q]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting simulation.")
            return

        if choice in ("q", "quit", "exit"):
            print("Exiting simulation.")
            return

        if choice in ("r", "reset"):
            current_baseline = dict(initial_baseline)
            print_placement("RESET TO INITIAL BASELINE", current_baseline, services, hosts)
            continue

        try:
            failed_hosts: List[str] = []
            if choice == "1":
                raw = input(
                    "Enter service name(s) or number(s) (e.g. 8 or Pay-P, DB-P): "
                )
                chosen_services = resolve_service_inputs(split_tokens(raw), services)
                details = ", ".join(f"{s}@{current_baseline[s]}" for s in chosen_services)
                print(f"\n[ALERT] Evicting failed worker assignment(s): {details}\n")
                surviving_domains = build_service_fault_domains(
                    current_baseline, hosts, chosen_services
                )
                fault_desc = f"Service Fault ({details})"
                plot_summary = f"Service Fault: {', '.join(chosen_services)}"

            elif choice == "2":
                raw = input(
                    "Enter worker (Worker-A..E / A..E) OR service name/number to fail its host: "
                )
                chosen_hosts = resolve_host_inputs(
                    split_tokens(raw), hosts, services, current_baseline
                )
                failed_hosts = chosen_hosts
                affected = [
                    s for s in sorted(services) if current_baseline[s] in set(chosen_hosts)
                ]
                print(
                    f"\n[ALERT] Host(s) {', '.join(chosen_hosts)} failed. "
                    f"Directly displaced services: {affected or 'none'}\n"
                )
                surviving_domains = build_host_outage_domains(services, hosts, chosen_hosts)
                fault_desc = f"Worker Outage ({', '.join(chosen_hosts)} Offline)"
                plot_summary = f"{', '.join(chosen_hosts)} Offline"

            elif choice == "3":
                raw = input(
                    "Enter 2+ workers to fail simultaneously (e.g. Worker-B Worker-E or B E): "
                )
                chosen_hosts = resolve_host_inputs(
                    split_tokens(raw), hosts, services, current_baseline
                )
                failed_hosts = chosen_hosts
                print(f"\n[ALERT] Simultaneous outage on hosts: {', '.join(chosen_hosts)}\n")
                surviving_domains = build_host_outage_domains(services, hosts, chosen_hosts)
                fault_desc = f"Multi-Host Outage ({', '.join(chosen_hosts)} Offline)"
                plot_summary = f"{', '.join(chosen_hosts)} Offline"

            else:
                print("[WARN] Invalid choice. Please enter 1, 2, 3, r, or q.\n")
                continue

        except ValueError as err:
            print(f"[ERROR] {err}\n")
            continue
        except (EOFError, KeyboardInterrupt):
            print("\nExiting simulation.")
            return

        result = simulate_recovery(
            solver=solver,
            baseline=current_baseline,
            surviving_domains=surviving_domains,
            services=services,
            hosts=hosts,
            constraints=constraints,
            fault_description=fault_desc,
        )

        if result["feasible"]:
            try:
                save_ans = input(
                    "Save comparison plot to cluster_recovery_comparison.png? [y/N]: "
                ).strip().lower()
                if save_ans in ("y", "yes"):
                    _save_plot(
                        services=services,
                        hosts=hosts,
                        constraints=constraints,
                        baseline=current_baseline,
                        recovered=result["mpp_solution"],
                        failed_hosts=failed_hosts,
                        fault_summary=plot_summary,
                    )

                keep_ans = input(
                    "Adopt this new placement as current baseline for the next fault? [y/N]: "
                ).strip().lower()
                if keep_ans in ("y", "yes"):
                    current_baseline = dict(result["mpp_solution"])
                    print_placement(
                        "UPDATED ACTIVE BASELINE", current_baseline, services, hosts
                    )
            except (EOFError, KeyboardInterrupt):
                print("\nExiting simulation.")
                return


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic CSP Microservice Fault-Injection & Minimal Perturbation Simulator"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--service",
        nargs="+",
        metavar="SERVICE",
        help="Fail the current worker ONLY for the specified service(s) (name or 1-based number).",
    )
    mode.add_argument(
        "--host",
        nargs="+",
        metavar="HOST",
        help="Crash entire worker host(s) cluster-wide (e.g. Worker-B or B).",
    )
    mode.add_argument(
        "--fail-host-of",
        nargs="+",
        metavar="SERVICE",
        help="Crash the entire worker host currently running the specified service(s).",
    )
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run the default non-interactive Worker-B outage + 2-host audit demo.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also save the before/after comparison graph to cluster_recovery_comparison.png.",
    )
    return parser.parse_args(argv)


def run(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = load_config()
    services: List[str] = config["services"]
    hosts: List[str] = config["hosts"]
    constraints = config["constraints"]

    initial_domains = {s: list(hosts) for s in services}
    solver = DynamicCSPSolver(services, initial_domains, constraints)
    baseline, _, steps = solver.solve_mpp(baseline={}, current_domains=initial_domains)
    assert baseline is not None and solver.csp.is_complete_and_valid(
        baseline, initial_domains
    ), "Failed to compute a valid baseline allocation!"

    print_placement(
        "INITIAL STEADY-STATE PLACEMENT (BASELINE)",
        baseline,
        services,
        hosts,
        steps=steps,
    )

    if args.demo:
        run_demo(solver, baseline, services, hosts, constraints, save_plot=args.plot)
        return

    if args.service:
        tokens = [tok for arg in args.service for tok in split_tokens(arg)]
        chosen_services = resolve_service_inputs(tokens, services)
        details = ", ".join(f"{s}@{baseline[s]}" for s in chosen_services)
        surviving = build_service_fault_domains(baseline, hosts, chosen_services)
        result = simulate_recovery(
            solver,
            baseline,
            surviving,
            services,
            hosts,
            constraints,
            fault_description=f"Service Fault ({details})",
        )
        if args.plot and result["feasible"]:
            _save_plot(
                services=services,
                hosts=hosts,
                constraints=constraints,
                baseline=baseline,
                recovered=result["mpp_solution"],
                failed_hosts=[],
                fault_summary=f"Service Fault: {', '.join(chosen_services)}",
            )
        return

    if args.host or args.fail_host_of:
        raw_args = args.host if args.host else args.fail_host_of
        raw_tokens = [tok for arg in raw_args for tok in split_tokens(arg)]
        chosen_hosts = resolve_host_inputs(raw_tokens, hosts, services, baseline)
        surviving = build_host_outage_domains(services, hosts, chosen_hosts)
        result = simulate_recovery(
            solver,
            baseline,
            surviving,
            services,
            hosts,
            constraints,
            fault_description=f"Worker Outage ({', '.join(chosen_hosts)} Offline)",
        )
        if args.plot and result["feasible"]:
            _save_plot(
                services=services,
                hosts=hosts,
                constraints=constraints,
                baseline=baseline,
                recovered=result["mpp_solution"],
                failed_hosts=chosen_hosts,
                fault_summary=f"{', '.join(chosen_hosts)} Offline",
            )
        return

    # Default: Interactive mode
    run_interactive(solver, baseline, services, hosts, constraints)


if __name__ == "__main__":
    run()
