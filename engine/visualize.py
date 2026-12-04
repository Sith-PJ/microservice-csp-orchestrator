"""
Cluster Topology Visualization Utility
Generates presentation-ready comparative CSP graphs with:
  - Fixed low-crossing architectural layout (matching the interactive web UI)
  - Consistent Worker colors + explicit Worker labels inside every Service node
  - Categorized anti-affinity constraint styles (HA, Security K4, Contention, Boundary)
  - Clear CSP key (Variables = Nodes, Domains = Colors, Constraints = Edges)
"""
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.solver import DynamicCSPSolver

CONFIG_PATH = PROJECT_ROOT / "config.json"
OUTPUT_PATH = PROJECT_ROOT / "cluster_recovery_comparison.png"

COLOR_PALETTE = {
    "Worker-A": "#10B981",  # Emerald Green
    "Worker-B": "#EF4444",  # Coral Red
    "Worker-C": "#3B82F6",  # Ocean Blue
    "Worker-D": "#F59E0B",  # Amber Orange
    "Worker-E": "#8B5CF6",  # Violet Purple
}

CATEGORY_STYLES = {
    "ha": {"color": "#E11D48", "style": "solid", "width": 2.4, "label": "HA Isolation (3)"},
    "security": {"color": "#9333EA", "style": "solid", "width": 2.1, "label": "Security Zone K4 (4)"},
    "contention": {"color": "#0891B2", "style": "dashed", "width": 1.8, "label": "I/O & CPU Contention (9)"},
    "boundary": {"color": "#64748B", "style": "dotted", "width": 1.8, "label": "Data & Thread Boundary (5)"},
}

# Clean geometric coordinates (only 5 edge crossings across 21 edges; y flipped for Matplotlib)
FIXED_LAYOUT = {
    "Inven": (0.85, 4.10),
    "Order": (0.85, 1.05),
    "Batch": (2.35, 3.05),
    "DB-P": (4.45, 4.40),
    "DB-R": (4.32, 2.55),
    "Telem": (2.92, 0.65),
    "Pay-P": (6.55, 3.60),
    "Pay-R": (6.55, 1.95),
    "Auth-P": (8.32, 4.40),
    "Auth-R": (8.32, 0.65),
}


def _short_host(host: str) -> str:
    return host.replace("Worker-", "W-")


def _draw_panel(
    ax,
    graph: nx.Graph,
    pos: Dict[str, tuple],
    placement: Dict[str, str],
    baseline: Optional[Dict[str, str]],
    edge_categories: Dict[tuple, str],
    title: str,
) -> None:
    # Subtle K4 Security Clique shaded backdrop
    k4_poly = Polygon(
        [(6.05, 4.02), (8.85, 4.86), (8.85, 0.22), (6.05, 1.48)],
        closed=True,
        facecolor="#F3E8FF",
        edgecolor="#A855F7",
        linestyle="--",
        linewidth=1.3,
        alpha=0.55,
        zorder=0,
    )
    ax.add_patch(k4_poly)
    ax.text(
        7.45,
        -0.02,
        "K4 Security Clique (needs >= 4 Workers)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#7E22CE",
        zorder=1,
    )

    # Architectural tier headings (well above migration badges)
    ax.text(0.85, 5.20, "COMMERCE & BATCH", ha="center", fontsize=8.5, fontweight="bold", color="#64748B")
    ax.text(4.15, 5.20, "DATA & TELEMETRY", ha="center", fontsize=8.5, fontweight="bold", color="#64748B")
    ax.text(7.45, 5.20, "SECURITY CORE", ha="center", fontsize=8.5, fontweight="bold", color="#64748B")

    # Draw edges grouped by constraint category
    for cat_key, style in CATEGORY_STYLES.items():
        cat_edges = [
            (u, v)
            for u, v in graph.edges()
            if edge_categories.get(tuple(sorted((u, v))), "boundary") == cat_key
        ]
        if cat_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=cat_edges,
                edge_color=style["color"],
                style=style["style"],
                width=style["width"],
                alpha=0.82,
                ax=ax,
            )

    nodes = list(graph.nodes())
    node_colors = [COLOR_PALETTE.get(placement[n], "#94A3B8") for n in nodes]
    edge_colors = [
        "#111827" if (baseline is not None and placement[n] != baseline[n]) else "#FFFFFF"
        for n in nodes
    ]
    line_widths = [
        3.6 if (baseline is not None and placement[n] != baseline[n]) else 1.8
        for n in nodes
    ]

    # Gold halo around migrated services on the post-recovery panel
    if baseline is not None:
        migrated_nodes = [n for n in nodes if placement[n] != baseline[n]]
        if migrated_nodes:
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=migrated_nodes,
                node_color="none",
                edgecolors="#F59E0B",
                linewidths=4.5,
                node_size=3300,
                ax=ax,
            )

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=2450,
        edgecolors=edge_colors,
        linewidths=line_widths,
        ax=ax,
    )

    labels = {n: f"{n}\n[{_short_host(placement[n])}]" for n in nodes}
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=8.2,
        font_weight="bold",
        font_color="#FFFFFF",
        ax=ax,
    )

    # Annotate migration arrows above relocated services
    if baseline is not None:
        for n in nodes:
            if placement[n] != baseline[n]:
                x, y = pos[n]
                ax.text(
                    x,
                    y + 0.43,
                    f"{_short_host(baseline[n])} -> {_short_host(placement[n])}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#111827",
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor="#FDE68A",
                        edgecolor="#D97706",
                        linewidth=1.0,
                    ),
                    zorder=5,
                )

    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlim(0.1, 9.15)
    ax.set_ylim(-0.18, 5.48)
    ax.axis("off")


def render_comparison_figure(
    services: Sequence[str],
    hosts: Sequence[str],
    constraints: Sequence[Sequence[str]],
    baseline: Dict[str, str],
    recovered: Dict[str, str],
    output_path: Path = OUTPUT_PATH,
    failed_hosts: Optional[Iterable[str]] = None,
    fault_summary: Optional[str] = None,
    constraint_metadata: Optional[Sequence[Dict[str, str]]] = None,
) -> Path:
    """Renders a crystal-clear side-by-side CSP topology comparison figure."""
    failed_host_set = set(failed_hosts) if failed_hosts else set()
    migrated_count = sum(1 for s in services if recovered[s] != baseline[s])

    graph = nx.Graph()
    graph.add_nodes_from(services)
    graph.add_edges_from(constraints)

    # Use fixed architectural layout if all nodes match; otherwise fall back to spring layout
    if all(s in FIXED_LAYOUT for s in services):
        pos = {s: FIXED_LAYOUT[s] for s in services}
    else:
        pos = nx.spring_layout(graph, seed=42)

    edge_categories: Dict[tuple, str] = {}
    if constraint_metadata:
        for item in constraint_metadata:
            edge_categories[tuple(sorted((item["u"], item["v"])))] = item.get(
                "category", "boundary"
            )

    fig, axes = plt.subplots(1, 2, figsize=(19, 9.6), facecolor="#FFFFFF")

    # Top CSP concept banner
    fig.suptitle(
        "Dynamic CSP Microservice Scheduler  |  Nodes = Services (Variables)  •  "
        "Colors & Tags = Workers (Domains)  •  Edges = Anti-Affinity Rules (Host(u) != Host(v))",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )

    _draw_panel(
        ax=axes[0],
        graph=graph,
        pos=pos,
        placement=baseline,
        baseline=None,
        edge_categories=edge_categories,
        title=(
            f"1. Initial Steady-State Placement (Baseline)\n"
            f"{len(services)} Services, {len(constraints)} Anti-Affinity Constraints, {len(hosts)} Workers"
        ),
    )

    detail = fault_summary
    if detail is None:
        detail = (
            f"{', '.join(sorted(failed_host_set))} Offline"
            if failed_host_set
            else "Custom Fault Recovery"
        )

    _draw_panel(
        ax=axes[1],
        graph=graph,
        pos=pos,
        placement=recovered,
        baseline=baseline,
        edge_categories=edge_categories,
        title=(
            f"2. Post-Fault Recovery via Minimal Perturbation ({detail})\n"
            f"Only {migrated_count} / {len(services)} workloads relocated (0 conflicts; gold halo = migrated)"
        ),
    )

    # Row 1 Legend: Worker Domains (Colors)
    worker_handles = [
        Patch(
            facecolor=COLOR_PALETTE.get(host, "#94A3B8"),
            edgecolor="#1E293B",
            label=f"{host} (FAILED)" if host in failed_host_set else host,
        )
        for host in hosts
    ]
    worker_handles.append(
        Patch(
            facecolor="#FEF3C7",
            edgecolor="#D97706",
            linewidth=2.2,
            label="Migrated Service (Gold Halo)",
        )
    )
    leg1 = fig.legend(
        handles=worker_handles,
        title="Worker Domains (Node Color & [W-X] Tag)",
        title_fontsize=9.5,
        loc="lower center",
        ncol=len(worker_handles),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.068),
    )
    fig.add_artist(leg1)

    # Row 2 Legend: Constraint Edge Categories
    edge_handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            linestyle=style["style"],
            linewidth=style["width"] + 0.4,
            label=style["label"],
        )
        for style in CATEGORY_STYLES.values()
    ]
    fig.legend(
        handles=edge_handles,
        title="Anti-Affinity Constraint Types (Edges: Connected Services Must Have Different Colors)",
        title_fontsize=9.5,
        loc="lower center",
        ncol=len(edge_handles),
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.008),
    )

    plt.tight_layout(rect=(0.01, 0.14, 0.99, 0.94))
    fig.savefig(output_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[SUCCESS] Visualization saved as '{output_path}'.")
    return output_path


def generate_comparison_plots(
    config_path: Path = CONFIG_PATH,
    output_path: Path = OUTPUT_PATH,
    crashed_host: str = "Worker-B",
    failed_services: Optional[Sequence[str]] = None,
) -> Path:
    """Loads config, computes baseline + MPP recovery, and saves comparison plot."""
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    services: List[str] = config["services"]
    hosts: List[str] = config["hosts"]
    constraints = config["constraints"]
    constraint_metadata = config.get("constraint_metadata", [])

    initial_domains = {s: list(hosts) for s in services}
    solver = DynamicCSPSolver(services, initial_domains, constraints)
    baseline, _, _ = solver.solve_mpp({}, initial_domains)
    if baseline is None:
        raise RuntimeError("Baseline allocation is infeasible; cannot generate plots.")

    if failed_services:
        failed_set = set(failed_services)
        surviving_domains = {
            s: ([h for h in hosts if h != baseline[s]] if s in failed_set else list(hosts))
            for s in services
        }
        failed_hosts: List[str] = []
        fault_summary = f"Service Fault: {', '.join(failed_services)}"
    else:
        surviving_domains = {s: [h for h in hosts if h != crashed_host] for s in services}
        failed_hosts = [crashed_host]
        fault_summary = f"{crashed_host} Offline"

    mpp_solution, _, _ = solver.solve_mpp(baseline, surviving_domains)
    if mpp_solution is None:
        audit = solver.diagnose_infeasibility(surviving_domains)
        raise RuntimeError(f"Post-crash recovery is infeasible: {audit['reason']}")

    return render_comparison_figure(
        services=services,
        hosts=hosts,
        constraints=constraints,
        baseline=baseline,
        recovered=mpp_solution,
        output_path=output_path,
        failed_hosts=failed_hosts,
        fault_summary=fault_summary,
        constraint_metadata=constraint_metadata,
    )


if __name__ == "__main__":
    generate_comparison_plots()
