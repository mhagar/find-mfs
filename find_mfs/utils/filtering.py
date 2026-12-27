"""
Chemical validity rules: ring and double bond equivalents (RDBE), octet rule.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..core._formula import Formula
    from ..core.ion import Ion

# Bonding electrons (valence) per element, for RDBE
BOND_ELECTRONS: dict[str, int] = {
    'H': 1,
    'Li': 1,
    'Na': 1,
    'K': 1,
    'C': 4,
    'N': 3,
    'O': 2,
    'F': 1,
    'Cl': 1,
    'Br': 1,
    'I': 1,
    'S': 2,
    'P': 5,
    'Si': 4,
    'B': 3,
}


def get_rdbe(formula: Formula) -> Optional[float]:
    """
    Ring and Double Bond Equivalents of a formula, or None if it contains an
    element without a known valence (see `BOND_ELECTRONS`).

        RDBE = 0.5 * sum(n_i * (b_i - 2)) + 1

    with n_i atoms of valence b_i (C: +1, H: -0.5, N: +0.5, O/S: 0 per atom).
    Assumes typical valences: no sulfoxides/sulfones, hypervalent P, radicals.

    See: Badertscher, M. et al. (2001), doi: 10.1021/ci000135o
    """
    total = 0
    for symbol, count in formula.counts.items():
        b = BOND_ELECTRONS.get(symbol)
        if b is None:
            return None
        total += count * (b - 2)
    return 0.5 * total + 1


def passes_octet_rule(formula: Formula) -> bool:
    """
    True if the formula is an even-electron species: integer RDBE for even
    charge (incl. neutral), half-integer RDBE for odd charge.
    """
    rdbe = get_rdbe(formula)
    if rdbe is None:
        return False
    return _is_half_integer(rdbe) == (abs(formula.charge) % 2 == 1)


def core_rdbe_is_integer(ion: Ion) -> bool:
    """
    Whether the neutral core M of an even-electron ion has integer RDBE.

    The ion's RDBE is M's plus the half-units its added/removed atoms contribute
    (H, Na, Cl: 0.5 each); an even-electron ion has integer RDBE iff its charge
    is even. So [M+H]+ and [M-H]- need integer-RDBE M, while [M]+ (the m/z is
    itself an even-electron cation) needs half-integer M.
    """
    # Atoms of unknown valence in an adduct are almost always metal cations: treat as monovalent
    delta = sum(c * (BOND_ELECTRONS.get(s, 1) - 2) for s, c in ion.delta.items())
    delta_is_half = abs(delta) % 2 == 1  # delta is in half-units
    return (abs(ion.charge) % 2 == 0) != delta_is_half


def _is_half_integer(x: float) -> bool:
    return (2 * x) % 2 == 1
