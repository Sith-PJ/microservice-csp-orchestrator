"""
CSP Problem Representation
Models discrete variables, finite domains, and symmetric mutual-exclusion constraints.
"""
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


class CSP:
    """Constraint Satisfaction Problem with binary mutual-exclusion edges."""

    def __init__(
        self,
        variables: Sequence[str],
        domains: Dict[str, Iterable[Any]],
        constraints: Sequence[Sequence[str]],
    ) -> None:
        self.variables: List[str] = list(variables)
        variable_set = set(self.variables)

        for var in self.variables:
            if var not in domains:
                raise ValueError(f"Missing domain specification for variable '{var}'.")

        self.domains: Dict[str, List[Any]] = {v: list(domains[v]) for v in self.variables}
        self.constraints: List[Tuple[str, str]] = []
        self.neighbors: Dict[str, Set[str]] = {v: set() for v in self.variables}

        for edge in constraints:
            if len(edge) != 2:
                raise ValueError(f"Constraint {edge!r} must contain exactly 2 variables.")
            u, v = edge[0], edge[1]
            if u not in variable_set or v not in variable_set:
                raise ValueError(f"Constraint ({u!r}, {v!r}) references an undeclared variable.")
            if u == v:
                raise ValueError(f"Self-loop constraint ({u!r}, {v!r}) is not allowed.")
            if v not in self.neighbors[u]:
                self.constraints.append((u, v))
                self.neighbors[u].add(v)
                self.neighbors[v].add(u)

    def is_consistent(self, var: str, value: Any, assignment: Dict[str, Any]) -> bool:
        """Verifies if assigning `value` to `var` satisfies all binary mutual-exclusion edges."""
        for neighbor in self.neighbors[var]:
            if neighbor in assignment and assignment[neighbor] == value:
                return False
        return True

    def is_complete_and_valid(
        self,
        assignment: Optional[Dict[str, Any]],
        allowed_domains: Optional[Dict[str, Iterable[Any]]] = None,
    ) -> bool:
        """Checks that every variable is assigned an allowed host with zero constraint conflicts."""
        if assignment is None or len(assignment) != len(self.variables):
            return False

        domains_to_check = allowed_domains if allowed_domains is not None else self.domains
        for var in self.variables:
            if var not in assignment:
                return False
            if assignment[var] not in domains_to_check[var]:
                return False

        for u, v in self.constraints:
            if assignment[u] == assignment[v]:
                return False

        return True

    def clone_domains(
        self, override_domains: Optional[Dict[str, Iterable[Any]]] = None
    ) -> Dict[str, List[Any]]:
        """Deep copies domain lists for safe state-space exploration."""
        source = override_domains if override_domains is not None else self.domains
        return {v: list(source[v]) for v in self.variables}
