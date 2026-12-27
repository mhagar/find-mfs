"""
Ion-type vocabulary for the mass-difference network (MDN).

This module is the single source of truth for what ion species the adduct-
determination step considers, and the knob you tune: comment an entry out of
`ION_VOCAB` to stop the MDN from ever proposing it.

## The mass model

Each observed signal is an ion. We deconvolute charge up front into a
charge-independent **deconvoluted mass**::

    D = z * mz + z * m_e

`D` is the neutral-equivalent mass of the *ion* (the `z * m_e` term adds the
electrons back that ionization stripped, which matters at the sub-ppm accuracy
modern instruments reach). Each ion type carries a multiplicity `n` (1 = monomer,
2 = dimer, ...) and an `offset` = the neutral mass of the atoms added to (or lost
from) the analyte. The analyte's neutral mass is then::

    M = (D - offset) / n

with charge captured in `D`, adduct composition in `offset`, and multimer in `n`
-- three independent axes. E.g. for [M+2H]2+, `D` already folds in the charge, so
its offset is just `2 * m_H` and `n = 1`; for [2M+H]+, offset is `m_H` and `n = 2`.

Monomer ions are searched by `annotate()` as-is, against the observed m/z.
Multimers are searched from the resolved M as [M+H]+ instead (see `annotate.py`).
"""
from __future__ import annotations

from ..core._formula import ELECTRON_MASS
from ..core.ion import Ion


def deconv_mass(mz: float, charge: int) -> float:
    """
    Charge-independent deconvoluted mass of an ion: D = z*mz + z*m_e.

    Works elementwise on numpy arrays too.
    """
    return charge * mz + charge * ELECTRON_MASS


# Ion -> prior plausibility weight in [0, 1] (higher = more expected), which
# drives the parsimony scoring in the network. THIS IS THE TUNING KNOB: comment a
# line out to disallow that ion. Priors: protonation/metals high, ammonium /
# water-loss moderate, radical and multimers low. First-cut values, tune vs
# benchmark. Positive mode only for now.
ION_VOCAB: dict[Ion, float] = {
    Ion("[M+H]+"):      1.00,
    Ion("[M+Na]+"):     0.90,
    Ion("[M+K]+"):      0.70,
    Ion("[M+NH4]+"):    0.50,
    Ion("[M+H-H2O]+"):  0.50,
    Ion("[M+H-NH3]+"):  0.45,
    Ion("[M]+"):        0.20,
    Ion("[M+2H]2+"):    0.40,
    Ion("[M+3H]3+"):    0.30,
    # --- multimers (n=2) ------------------------------------------------------
    Ion("[2M+H]+"):     0.40,
    Ion("[2M+Na]+"):    0.35,
    Ion("[2M+2H]2+"):   0.20,
}
