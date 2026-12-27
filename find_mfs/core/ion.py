"""
`Ion`: an ion species written in the usual bracket notation.

    Ion("[M+H]+"), Ion("[M-H]-"), Ion("[M+Na]+"), Ion("[M+2H]2+"),
    Ion("[M-H2O+H]+"), Ion("[2M+Na]+"), Ion("[M]+"), Ion("[M]")  (neutral)

An ion is `n` copies of the analyte M, plus/minus some atoms (`delta`), carrying
`charge`. Two labels describing the same species compare equal:
`Ion("[M+NH4]+") == Ion("[M+H3N+H]+")`.

## The mass model

`offset` is the neutral mass of the atoms added (+) or lost (-). For an observed
m/z, the analyte's neutral mass is::

    M = (|z| * mz + z * m_e - offset) / n

The `z * m_e` term puts back the electrons ionization removed (or takes away the
ones it added, in negative mode).
"""
from __future__ import annotations

import re

from ._formula import ELECTRON_MASS, element_mass, parse_formula

_ION = re.compile(r'\[(\d*)M((?:[+-][^+\-\]]+)*)\](\d*)([+-]?)')
_TERM = re.compile(r'([+-])(\d*)([^+-]+)')


class Ion:
    """
    An ion species, parsed from bracket notation (see module docstring).

    Attributes:
        label: The string it was written as.
        n: Multiplicity (1 = monomer, 2 = dimer, ...).
        delta: Signed atom counts added to the n*M core, e.g. {'H': 1} for
            [M+H]+, {'O': -1, 'H': -1} for [M-H2O+H]+.
        charge: Signed charge (0 for "[M]").
        offset: Neutral mass of `delta`.
    """
    __slots__ = ('label', 'n', 'delta', 'charge', 'offset')

    def __init__(self, label: str):
        m = _ION.fullmatch(label.replace(' ', ''))
        if not m:
            raise ValueError(
                f"Cannot parse ion {label!r}; expected bracket notation such "
                f"as '[M+H]+', '[M-H]-', '[2M+Na]+' or '[M]'"
            )
        n_str, terms, z_str, sign = m.groups()
        if z_str and not sign:
            raise ValueError(f"Ion {label!r} has a charge number but no sign")

        delta: dict[str, int] = {}
        for term_sign, mult, formula in _TERM.findall(terms):
            counts, formula_charge = parse_formula(formula)
            if formula_charge:
                raise ValueError(f"Charge inside ion term {formula!r} of {label!r}")
            k = (int(mult) if mult else 1) * (1 if term_sign == '+' else -1)
            for s, c in counts.items():
                delta[s] = delta.get(s, 0) + k * c

        self.label = label
        self.n = int(n_str) if n_str else 1
        self.delta = {s: c for s, c in delta.items() if c}
        self.charge = (int(z_str) if z_str else 1) * (1 if sign == '+' else -1) if sign else 0
        self.offset = sum(element_mass(s) * c for s, c in self.delta.items())

    def neutral_mass(self, mz: float) -> float:
        """Analyte neutral mass M implied by observing this ion at `mz`."""
        ion_mass = abs(self.charge) * mz if self.charge else mz
        return (ion_mass + self.charge * ELECTRON_MASS - self.offset) / self.n

    def mz(self, neutral_mass: float) -> float:
        """m/z of this ion for an analyte of neutral mass `neutral_mass`."""
        ion_mass = self.n * neutral_mass + self.offset - self.charge * ELECTRON_MASS
        return ion_mass / abs(self.charge) if self.charge else ion_mass

    def _key(self):
        return self.n, frozenset(self.delta.items()), self.charge

    def __eq__(self, other):
        if not isinstance(other, Ion):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __str__(self):
        return self.label

    def __repr__(self):
        return f"Ion('{self.label}')"


def as_ion(ion: Ion | str) -> Ion:
    """Accept an `Ion` or its label."""
    return ion if isinstance(ion, Ion) else Ion(ion)


def as_ions(ions) -> list[Ion]:
    """Accept one ion or many (each an `Ion` or its label), deduplicated, in order."""
    if isinstance(ions, (Ion, str)):
        ions = [ions]
    out = list(dict.fromkeys(as_ion(i) for i in ions))
    if not out:
        raise ValueError("No ions given -- nothing to search")
    return out
