# Dynamic CSP Microservice Scheduler

A fault-tolerant cluster scheduling engine built on **Constraint Satisfaction Problem (CSP)** algorithms with **Arc Consistency (AC-3 / MAC)**, **Minimum Remaining Values (MRV) + Degree** variable ordering, **Branch-and-Bound Minimal Perturbation Problem (MPP)** optimization, and **infeasible-state conflict auditing**.

---

## 1. Problem Formulation

- **Variables ($|V| = 10$):** Containerized microservices (`Auth-P`, `Auth-R`, `Pay-P`, `Pay-R`, `Order`, `Inven`, `Telem`, `Batch`, `DB-P`, `DB-R`).
- **Binary Constraints ($|E| = 21$):** Mutual-exclusion anti-affinity rules ($\text{Host}(S_i) \neq \text{Host}(S_j)$) enforcing High Availability (Primary/Replica separation), Security Zones, and I/O or CPU contention isolation.
- **Domains ($|D| = 5$):** Physical worker hosts (`Worker-A` through `Worker-E`).
  - **Why 5 hosts ($N+1$ Redundancy)?** The four security-isolated services `{Auth-P, Auth-R, Pay-P, Pay-R}` form a **4-clique ($K_4$)**, giving the constraint graph a chromatic number of $\chi(G) = 4$. Provisioning **5 hosts** guarantees single-host fault tolerance (4 surviving hosts $\ge \chi(G)$), while simultaneous multi-host failures ($\le 3$ surviving hosts) are cleanly detected and audited.
- **Minimal Perturbation Objective (MPP):** Upon a host outage, find a valid schedule $A_{\text{new}}$ minimizing migrations from the pre-outage baseline $A_{\text{old}}$:
  $$\min \Delta(A_{\text{old}}, A_{\text{new}}) = \sum_{i=1}^{10} \mathbb{I}\bigl(A_{\text{new}}(S_i) \neq A_{\text{old}}(S_i)\bigr)$$

---

## 2. Project Structure

```text
microservice-csp-orchestrator/
├── config.json              # Declarative 10-service, 21-constraint, 5-host spec + metadata
├── engine/
│   ├── __init__.py          # Package exports (CSP, DynamicCSPSolver)
│   ├── csp.py               # CSP representation & assignment validator
│   ├── solver.py            # AC-3 (MAC), MRV+Degree, Branch-and-Bound MPP, trace & clique audit
│   └── visualize.py         # Presentation-ready side-by-side CSP topology renderer
├── web/
│   └── index.html           # Interactive landing page & SVG/Swimlane CSP simulator
├── web_app.py               # Stdlib HTTP server exposing the live Python solver API
├── tests/
│   └── test_solver.py       # Automated pytest unit, API & regression test suite
├── benchmark.py             # 100-run latency, search-expansion, and churn profiler
├── run_simulation.py        # Interactive & CLI fault injection + ethics audit demo
└── README.md                # Documentation and AI ethics guidelines
```

---

## 3. Setup & Usage

### Activate the Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

If setting up from scratch:
```bash
python -m venv venv
pip install networkx matplotlib pytest
```

### Run the Pipeline

```bash
# 1. Interactive Web Landing Page (click any Worker or Service button to fail & auto-reassign)
python web_app.py
#    Opens http://127.0.0.1:8000 (or double-click web/index.html for standalone browser mode)

# 2. Interactive Terminal Simulator (pick any service fault, worker outage, or multi-host outage)
python run_simulation.py

#    Or run directly via CLI flags:
python run_simulation.py --service Pay-P           # Fail current worker for Pay-P only
python run_simulation.py --service Pay-P DB-P      # Fail current workers for multiple services
python run_simulation.py --fail-host-of Auth-P     # Crash the entire host running Auth-P
python run_simulation.py --host Worker-B --plot    # Crash Worker-B and save PNG comparison
python run_simulation.py --host B E                # Crash 2 hosts (infeasibility audit demo)
python run_simulation.py --demo                    # Non-interactive Worker-B + 2-host demo

# 3. Run 100-iteration performance & churn benchmark
python benchmark.py

# 4. Generate before/after CSP topology diagram (cluster_recovery_comparison.png)
python -m engine.visualize

# 5. Run unit & API tests
pytest -v
```

---

## 4. Solver Highlights

- **Maintaining Arc Consistency (MAC / AC-3):** Prunes unsupported host assignments before and during search, immediately detecting domain wipeouts.
- **MRV + Degree Heuristic:** Selects the most constrained unassigned service first, breaking ties by highest constraint degree.
- **Stability-First Value Ordering:** Attempts each service's baseline host first (cost delta = 0) so Branch-and-Bound finds low-churn upper bounds early.
- **Admissible Lower Bound Pruning:** Bounds every partial assignment using `current_cost + displaced_unassigned_count`, pruning branches that cannot strictly improve the best known perturbation cost.
- **Safe Infeasibility Auditing:** Returns `(None, -1, expansions)` without crashing when no valid schedule exists, and identifies blocking cliques via `DynamicCSPSolver.diagnose_infeasibility()`.

---

## 5. AI Ethics Guidelines

1. **Algorithmic Transparency & Infeasible State Auditing:**
   When simultaneous host failures push available capacity below the graph's chromatic number (e.g., 3 surviving hosts against the 4-clique `{Auth-P, Auth-R, Pay-P, Pay-R}`), the scheduler must never silently drop workloads or crash. `DynamicCSPSolver.diagnose_infeasibility()` emits a structured conflict audit naming the exact blocking clique or empty-domain services for human-in-the-loop intervention.
2. **Prevention of Thermal & Hardware Degradation (Environmental Responsibility):**
   Pure churn-minimization heuristics can concentrate displaced workloads onto a single surviving server, causing sustained thermal stress and premature hardware wear. Production deployments should combine MPP migration costs with per-host load/thermal headroom constraints.
3. **Workload Equity & Non-Starvation in Multi-Tenant Environments:**
   During degraded operation, autonomous schedulers should not starve essential observability, safety telemetry (`Telem`), or auditing pipelines in favor of commercial revenue traffic; baseline fault-domain capacity must be reserved for critical monitoring workloads.
