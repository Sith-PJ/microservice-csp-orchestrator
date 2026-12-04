"""
Dynamic CSP Solver Engine
Implements AC-3 constraint propagation (MAC), MRV + Degree variable ordering,
Branch-and-Bound Minimal Perturbation Problem (MPP) optimization, and
infeasible-state conflict diagnostics.
"""
from collections import deque
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .csp import CSP


class DynamicCSPSolver:
    """Solves static and dynamic Minimal Perturbation CSP scheduling instances."""

    def __init__(
        self,
        variables: Sequence[str],
        domains: Dict[str, Iterable[Any]],
        constraints: Sequence[Sequence[str]],
    ) -> None:
        self.csp = CSP(variables, domains, constraints)
        self.variables = self.csp.variables
        self.domains = self.csp.domains
        self.neighbors = self.csp.neighbors

        self.best_solution: Optional[Dict[str, Any]] = None
        self.best_trace: List[Dict[str, Any]] = []
        self.min_perturbation: float = float("inf")
        self.node_expansions: int = 0
        self.pruned_branches: int = 0

    @classmethod
    def from_csp(cls, csp: CSP) -> "DynamicCSPSolver":
        """Constructs a solver directly from an existing CSP instance."""
        return cls(csp.variables, csp.domains, csp.constraints)

    def ac3(
        self,
        domains: Dict[str, List[Any]],
        queue: Optional[Deque[Tuple[str, str]]] = None,
    ) -> bool:
        """
        Enforces Arc Consistency (AC-3) for binary mutual-exclusion constraints.
        Returns False immediately if any variable domain becomes empty.
        """
        if any(len(domains[v]) == 0 for v in self.variables):
            return False

        if queue is None:
            queue = deque((xi, xj) for xi in self.variables for xj in self.neighbors[xi])

        while queue:
            xi, xj = queue.popleft()
            revised = False
            for x in list(domains[xi]):
                # Mutual exclusion requires at least one supporting y != x in D(xj)
                if not any(y != x for y in domains[xj]):
                    domains[xi].remove(x)
                    revised = True
            if revised:
                if len(domains[xi]) == 0:
                    return False  # Domain wipeout
                for xk in self.neighbors[xi]:
                    if xk != xj:
                        queue.append((xk, xi))
        return True

    def solve_mpp(
        self,
        baseline: Optional[Dict[str, Any]] = None,
        current_domains: Optional[Dict[str, Iterable[Any]]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], int, int]:
        """
        Finds a valid CSP assignment while minimizing migrations relative to `baseline`.
        When `baseline` is empty or None, stops upon finding the first valid assignment.

        Returns:
            (solution_or_None, perturbation_cost_or_-1, node_expansions)
        """
        result = self.solve_mpp_with_trace(
            baseline=baseline, current_domains=current_domains, record_trace=False
        )
        return result["solution"], result["cost"], result["expansions"]

    def solve_mpp_with_trace(
        self,
        baseline: Optional[Dict[str, Any]] = None,
        current_domains: Optional[Dict[str, Iterable[Any]]] = None,
        record_trace: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs the AC-3 + MRV + Branch-and-Bound MPP solver and returns detailed metrics
        plus an optional step-by-step trace of the optimal solution path.
        """
        self.best_solution = None
        self.best_trace = []
        self.min_perturbation = float("inf")
        self.node_expansions = 0
        self.pruned_branches = 0

        baseline_map: Dict[str, Any] = dict(baseline) if baseline else {}
        has_baseline = bool(baseline_map)

        working_domains = self.csp.clone_domains(current_domains)
        if not self.ac3(working_domains):
            return {
                "solution": None,
                "cost": -1,
                "expansions": self.node_expansions,
                "pruned_branches": self.pruned_branches,
                "initial_domains": working_domains,
                "trace": [],
            }

        initial_snapshot = (
            {v: list(working_domains[v]) for v in self.variables} if record_trace else {}
        )
        self._branch_and_bound(
            assignment={},
            domains=working_domains,
            baseline=baseline_map,
            current_cost=0,
            has_baseline=has_baseline,
            trace=[] if record_trace else None,
        )

        if self.best_solution is None:
            return {
                "solution": None,
                "cost": -1,
                "expansions": self.node_expansions,
                "pruned_branches": self.pruned_branches,
                "initial_domains": initial_snapshot,
                "trace": [],
            }

        return {
            "solution": self.best_solution,
            "cost": int(self.min_perturbation),
            "expansions": self.node_expansions,
            "pruned_branches": self.pruned_branches,
            "initial_domains": initial_snapshot,
            "trace": self.best_trace,
        }

    def _branch_and_bound(
        self,
        assignment: Dict[str, Any],
        domains: Dict[str, List[Any]],
        baseline: Dict[str, Any],
        current_cost: int,
        has_baseline: bool,
        trace: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.node_expansions += 1

        unassigned = [v for v in self.variables if v not in assignment]

        # Admissible lower bound: every unassigned variable whose baseline host
        # is no longer available in its domain must incur at least +1 migration.
        lower_bound = (
            sum(1 for v in unassigned if v in baseline and baseline[v] not in domains[v])
            if has_baseline
            else 0
        )

        # Prune branch if guaranteed total cost cannot strictly beat current best
        if current_cost + lower_bound >= self.min_perturbation:
            self.pruned_branches += 1
            return

        # Complete valid assignment found
        if not unassigned:
            self.best_solution = dict(assignment)
            self.min_perturbation = current_cost
            if trace is not None:
                self.best_trace = list(trace)
            return

        # Variable Selection: Minimum Remaining Values (MRV) + Degree tie-breaker
        var = min(unassigned, key=lambda v: (len(domains[v]), -len(self.neighbors[v])))

        # Value Ordering: Stability-First Heuristic (try baseline host first)
        prior_val = baseline.get(var)
        ordered_values = sorted(
            domains[var],
            key=lambda val: 0 if (has_baseline and val == prior_val) else 1,
        )

        for val in ordered_values:
            if not self.csp.is_consistent(var, val, assignment):
                continue

            delta = 0 if (not has_baseline or prior_val is None or val == prior_val) else 1
            new_cost = current_cost + delta
            if new_cost >= self.min_perturbation:
                self.pruned_branches += 1
                continue

            # Forward pruning via Maintaining Arc Consistency (MAC / local AC-3)
            new_domains = {v: list(domains[v]) for v in self.variables}
            new_domains[var] = [val]

            arc_queue = deque(
                (nbr, var) for nbr in self.neighbors[var] if nbr not in assignment
            )
            if self.ac3(new_domains, arc_queue):
                assignment[var] = val
                if trace is not None:
                    pruned_map = {
                        nbr: [h for h in domains[nbr] if h not in new_domains[nbr]]
                        for nbr in sorted(self.neighbors[var])
                        if nbr not in assignment
                        and len(new_domains[nbr]) < len(domains[nbr])
                    }
                    trace.append(
                        {
                            "step": len(assignment),
                            "variable": var,
                            "domain_before": list(domains[var]),
                            "degree": len(self.neighbors[var]),
                            "baseline_host": prior_val,
                            "assigned_host": val,
                            "delta": delta,
                            "cumulative_cost": new_cost,
                            "ac3_pruned": pruned_map,
                            "partial_assignment": dict(assignment),
                        }
                    )
                self._branch_and_bound(
                    assignment, new_domains, baseline, new_cost, has_baseline, trace
                )
                if trace is not None:
                    trace.pop()
                del assignment[var]

                # Without a baseline objective, the first valid assignment is optimal
                if not has_baseline and self.best_solution is not None:
                    return
            else:
                self.pruned_branches += 1

    def find_maximum_clique(self) -> List[str]:
        """
        Finds a maximum clique in the constraint graph via Bron-Kerbosch with pivoting.
        The size of a maximum clique provides a strict lower bound on required hosts.
        """
        best_clique: List[str] = []

        def bron_kerbosch(r: Set[str], p: Set[str], x: Set[str]) -> None:
            nonlocal best_clique
            if not p and not x:
                if len(r) > len(best_clique):
                    best_clique = sorted(r)
                return
            if len(r) + len(p) <= len(best_clique):
                return
            pivot = max(p | x, key=lambda v: len(self.neighbors[v] & p))
            for v in list(p - self.neighbors[pivot]):
                bron_kerbosch(r | {v}, p & self.neighbors[v], x & self.neighbors[v])
                p.remove(v)
                x.add(v)

        bron_kerbosch(set(), set(self.variables), set())
        return best_clique

    def diagnose_infeasibility(
        self, current_domains: Optional[Dict[str, Iterable[Any]]] = None
    ) -> Dict[str, Any]:
        """
        Produces a structured audit record explaining why a cluster state cannot be scheduled
        (aligned with Ethics Guideline 1: Algorithmic Transparency & Infeasible State Auditing).
        """
        working = self.csp.clone_domains(current_domains)
        empty_services = [v for v in self.variables if len(working[v]) == 0]
        available_hosts = sorted({h for d in working.values() for h in d})
        max_clique = self.find_maximum_clique()

        if empty_services:
            reason = (
                f"Direct domain wipeout: services {empty_services} have zero available hosts."
            )
            conflict_subgraph = empty_services
        elif len(max_clique) > len(available_hosts):
            reason = (
                f"Capacity below graph clique bound: {len(max_clique)}-clique "
                f"{max_clique} requires at least {len(max_clique)} distinct hosts, "
                f"but only {len(available_hosts)} host(s) remain ({available_hosts})."
            )
            conflict_subgraph = max_clique
        else:
            reason = (
                f"Global constraint conflict: chromatic number exceeds the "
                f"{len(available_hosts)} available host(s) ({available_hosts})."
            )
            conflict_subgraph = max_clique

        return {
            "feasible": False,
            "available_hosts": available_hosts,
            "empty_domain_services": empty_services,
            "blocking_clique": max_clique,
            "conflict_subgraph": conflict_subgraph,
            "reason": reason,
        }
