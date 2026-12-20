"""GPU impedance assembly — full and tiled, with transfer accounting.

The block algebra is the frozen M1 composition, reached through
:func:`antfieldbench.formulation.efie._free_z_block` /
:func:`antfieldbench.formulation.efie._image_z_block` with ``xp=cupy`` —
NEVER a second copy of the kernel (single source of truth; the CPU/GPU
parity gate is only meaningful because both paths execute the same
expressions).

Tiled mode assembles row blocks into a preallocated device matrix: the
per-element operation order is identical to the full path, so with
``xp=numpy`` tiled output is BIT-IDENTICAL to full output (pinned by
``tests/test_m3_gpu_dense.py``) — the tiling is a memory-strategy
difference, not a numerical one.

Sommerfeld mode is refused upstream in the backend (the remainder Q is
scipy quadrature, CPU-only at M3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...discretization.segment import DiscretizedModel
from ...formulation.efie import _free_z_block, _image_z_block

#: geometry arrays transferred host->device once (float64)
_GEOM_ARRAYS = ("los", "his", "mids", "tangents", "radii", "lengths")


@dataclass
class TransferAccounting:
    """Explicit host<->device byte counters (PLAN.md §4 B: never implicit)."""

    h2d_bytes: int = 0
    d2h_bytes: int = 0
    notes: list[str] = field(default_factory=list)


def assemble_impedance_device(
    model: DiscretizedModel,
    xp,
    *,
    block_rows: int | None = None,
    accounting: TransferAccounting | None = None,
):
    """Assemble Z [ohm] as an ``xp`` array (device array when xp=cupy).

    ``block_rows=None`` -> single full block; otherwise row tiles of at
    most ``block_rows`` (bounded workspace ~ 4 * block_rows * N complex).
    """
    acc = accounting if accounting is not None else TransferAccounting()
    if model.ground_mode == "real" and model.ground_impedance_mode == "sommerfeld":
        raise NotImplementedError(
            "gpu_dense assembly: ground_impedance_mode 'sommerfeld' stays CPU-only "
            "at M3 (the Sommerfeld remainder Q is scipy quadrature) — "
            "docs/GPU_BASELINE.md §4"
        )

    dev_arrays = {}
    for name in _GEOM_ARRAYS:
        arr = getattr(model, name)
        acc.h2d_bytes += arr.nbytes
        dev_arrays[name] = xp.asarray(arr)
    los, his, mids = dev_arrays["los"], dev_arrays["his"], dev_arrays["mids"]
    tans, radii, lengths = dev_arrays["tangents"], dev_arrays["radii"], dev_arrays["lengths"]
    k, omega, n = model.k, model.omega, model.n_segments

    pec_image_ground = model.ground_mode == "perfect" or (
        model.ground_mode == "real" and model.ground_impedance_mode == "pec"
    )

    z = xp.empty((n, n), dtype=xp.complex128)
    step = n if block_rows is None or block_rows <= 0 else int(block_rows)
    for start in range(0, n, step):
        rows = slice(start, min(start + step, n))
        zv, zs = _free_z_block(xp, los, his, mids, tans, lengths, radii, k, omega, rows)
        block = zv + zs
        if pec_image_ground:
            zv_i, zs_i = _image_z_block(
                xp, los, his, mids, tans, lengths, radii, k, omega, rows
            )
            block = block + zv_i + zs_i
        z[rows, :] = block

    if not bool(xp.isfinite(z.view(xp.float64)).all()):
        raise xp.linalg.LinAlgError(
            "impedance matrix contains non-finite entries — model or kernel failure"
        )
    n_blocks = math.ceil(n / step)
    acc.notes.append(f"assembly blocks: {n_blocks}")
    return z
