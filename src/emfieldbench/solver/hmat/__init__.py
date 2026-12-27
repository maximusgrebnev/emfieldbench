"""M6 hierarchical low-rank prototype (PLAN.md §4 E/F: H-matrix + ACA).

What this IS: a single-level H-style partition of the segment index set
(spatial blocks via median-split octree on midpoints); near block pairs
evaluated EXACTLY (dense blocks built through the byte-exact pairwise
entry evaluator ``efie.z_pair``); far block pairs approximated by
WEAK ADAPTIVE CROSS APPROXIMATION (ACA), rank determined per block to a
relative-entry tolerance. The approximate operator drives the same M5
GMRES + band-LU machinery, so the ONLY difference a solve sees is the
far-block approximation — measured end to end against the dense
reference (docs/HIERARCHICAL.md).

What this is NOT (deliberately, at this stage): an MLFMA. The addition-
theorem far field (grouped aggregration/translation/disaggregation) is
the asymptotically clean construction, but PLAN §4 E requires exactly
the evidence this prototype supplies first: measured far-block RANK as
a function of block size and separation (the truncation convergence
gate), accuracy vs dense overlap, build/memory costs, and failure cases.
The measured single-level scaling (docs/HIERARCHICAL.md §4) is reported
honestly: one level of blocks buys a CONSTANT factor, not O(N log N);
multilevel nesting (true H/MLFMA) is the follow-on this data informs.
"""
from .aca import aca_lowrank
from .backend import HmatBackend
from .operator import HierarchicalImpedanceOperator
from .partition import admissible, spatial_blocks
from .pws_operator import PwsHierarchicalOperator, spatial_dof_blocks
from .rwg_operator import RwgHierarchicalOperator, spatial_rwg_edge_blocks

__all__ = [
    "HierarchicalImpedanceOperator",
    "HmatBackend",
    "PwsHierarchicalOperator",
    "RwgHierarchicalOperator",
    "aca_lowrank",
    "admissible",
    "spatial_blocks",
    "spatial_dof_blocks",
    "spatial_rwg_edge_blocks",
]
