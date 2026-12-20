"""PEC ground image segments for field integration (M2).

The frozen Z-assembly image rules (docs/NUMERICAL_CONVENTIONS.md §4,
formulation/efie.py) are restated here in the *unified segment* form used by
both field integrators:

- positions: direct mirror ``(x, y, z) -> (x, y, -z)`` of the segment
  endpoints, keeping the parametrisation order (lo_img = mirror(lo),
  hi_img = mirror(hi));
- the mirrored segment's geometric tangent (lo_img -> hi_img) is
  ``(tx, ty, -tz)``; its **charge/current amplitude in that parametrisation
  is -I** (the frozen scalar rule);
- the effective vector current is therefore ``(-I) * (tx, ty, -tz) =
  I * (-tx, -ty, tz)`` — identical to the frozen vector rule "use the image
  tangent (-tx,-ty,tz) directly with amplitude +I". The two sign flips
  cancel (efie.py comment, M1).

Consequences (validated in M1: power balance <= 3.3e-5 ohm on the PEC
monopole, Z symmetric to ~2e-16):

- a vertical arm images to a same-direction vertical current (monopole +
  image == full dipole, half Zin, +3 dB gain);
- a horizontal arm images to a reversed current;
- image endpoint charges are the mirror negations of the arm charges, so
  the combined arm+image charge distribution is exactly the free-space
  full-wire distribution (feed-point charge cancels at z = 0).

``fields`` carries image segments as plain arrays — no solver state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..discretization.segment import DiscretizedModel

#: position mirror (x, y, z) -> (x, y, -z) — frozen §4
_POSITION_FLIP = np.array([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class ImageSegments:
    """Mirrored segment set with per-segment amplitude ``-I`` (see module doc)."""

    los: np.ndarray  # (N, 3) mirror(lo)
    his: np.ndarray  # (N, 3) mirror(hi)
    tangents: np.ndarray  # (N, 3) geometric lo_img -> hi_img = (tx, ty, -tz)
    lengths: np.ndarray  # (N,)
    amplitudes: np.ndarray  # (N,) complex = -I (charge/current amplitude)

    @property
    def n_segments(self) -> int:
        return int(self.los.shape[0])


def pec_image_segments(model: DiscretizedModel, currents: np.ndarray) -> ImageSegments:
    """Build the PEC image of every segment for the given solve currents.

    Parameters
    ----------
    model : DiscretizedModel — SI-metre discretization. Images exist for
        ``"perfect"`` ground and for M2d-A ``"real"`` ground (the real
        half-space reuses the PEC image as its unweighted base: the Fresnel
        dyad of :mod:`antfieldbench.formulation.ground` is applied on top,
        and the ε̃ → ∞ limit reduces to exactly this build).
    currents : (N,) complex128 — solved segment currents [A], solve order.

    Returns
    -------
    ImageSegments with ``amplitudes == -currents`` (the mirrored
    parametrisation amplitude, frozen §4).
    """
    if model.ground_mode not in ("perfect", "real"):
        raise ValueError(
            f"PEC image segments exist only for ground_mode 'perfect' or 'real', "
            f"got {model.ground_mode!r}"
        )
    currents = np.asarray(currents, dtype=np.complex128)
    if currents.shape != (model.n_segments,):
        raise ValueError(
            f"currents shape {currents.shape} != segments ({model.n_segments},)"
        )
    los = model.los * _POSITION_FLIP
    his = model.his * _POSITION_FLIP
    d = his - los
    lengths = np.linalg.norm(d, axis=1)
    if not (lengths > 0.0).all():
        raise ValueError("degenerate image segment (zero length)")
    return ImageSegments(
        los=los,
        his=his,
        tangents=d / lengths[:, None],
        lengths=lengths,
        amplitudes=-currents,
    )


def combined_arrays(model: DiscretizedModel, currents: np.ndarray):
    """Physical + image arrays in one unified representation (PEC ground).

    Returns ``(los, his, tangents, lengths, amplitudes, radii)`` where for
    real segments ``amplitudes == +I`` with tangent ``(tx, ty, tz)`` and for
    image segments ``amplitudes == -I`` with tangent ``(tx, ty, -tz)``.
    For ``ground_mode != "perfect"`` only the real segments are returned
    (image set empty). This is the single segment representation consumed
    by both field integrators — vector current per segment is
    ``amplitude * tangent``.

    ``"real"`` ground (M2d-A) refuses this stacked form: its image set
    carries per-pair Fresnel weights, not the PEC amplitudes, so the field
    engines consume the SPLIT representation (``pec_image_segments`` +
    the model's own arrays) instead — a silently unweighted stack would be
    a free-space answer dressed as real ground.
    """
    currents = np.asarray(currents, dtype=np.complex128)
    if model.ground_mode == "real":
        raise ValueError(
            "real ground (M2d-A) needs the split direct/image representation — "
            "the image set carries Fresnel weights, not PEC amplitudes; call "
            "pec_image_segments() directly (the field engines do)"
        )
    if model.ground_mode != "perfect":
        return (
            model.los,
            model.his,
            model.tangents,
            model.lengths,
            currents,
            model.radii,
        )
    img = pec_image_segments(model, currents)
    return (
        np.vstack([model.los, img.los]),
        np.vstack([model.his, img.his]),
        np.vstack([model.tangents, img.tangents]),
        np.concatenate([model.lengths, img.lengths]),
        np.concatenate([currents, img.amplitudes]),
        np.concatenate([model.radii, model.radii]),
    )


__all__ = ["ImageSegments", "combined_arrays", "pec_image_segments"]
