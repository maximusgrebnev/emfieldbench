"""AntFieldBench — open-source wire-antenna MoM modeling & analysis bench.

M0 scaffold: project schema v0 (``antfieldbench/project@0.1``), CLI and GUI
skeletons, benchmark-card format, numerical-conventions specification.
The solver arrives at M1 (dense CPU FP64 reference — see PLAN.md §7).

Headless core rule: only ``numpy``/``scipy`` (and later ``matplotlib``) in
everything except :mod:`antfieldbench.ui` (AGENTS.md §1).
"""

__version__ = "0.1.0"
