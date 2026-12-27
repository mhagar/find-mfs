# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
"""
`Formula`: the molecular formula type used throughout find-mfs.

Stores element counts, charge and monoisotopic mass directly. Candidates coming
out of the decomposition kernel are built with `Formula.from_counts`, which
skips parsing and mass calculation entirely (both are already known).

Element data (isotope masses, electron mass) comes from molmass.
"""
import re

from molmass.elements import ELEMENTS, ELECTRON

ELECTRON_MASS = ELECTRON.mass

_TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')
_BODY = re.compile(r'(?:[A-Z][a-z]?\d*)*')
_BRACKETED = re.compile(r'\[(.*)\](\d*)([+-])')
_TRAILING_SIGNS = re.compile(r'(.*?)(\++|-+)')

_MONO_MASS: dict = {}


def element_mass(str symbol) -> float:
    """
    Mass of an element's most abundant isotope (the convention used for
    monoisotopic masses in MS, and by molmass).
    """
    mass = _MONO_MASS.get(symbol)
    if mass is None:
        isotopes = ELEMENTS[symbol].isotopes.values()
        mass = max(isotopes, key=lambda iso: iso.abundance).mass
        _MONO_MASS[symbol] = mass
    return mass


def parse_formula(str text):
    """
    Parse a formula string into ({symbol: count}, charge).

    Accepts plain formulae ("C6H12O6", "CH3COOH"), bracketed charges
    ("[C6H13O6]+", "[C6H14O6]2+") and trailing signs ("C6H13O6+", "C6H14O6++").
    Repeated elements are summed.

    Raises:
        ValueError: On anything else (parentheses, isotope labels, unknown
            element symbols).
    """
    body = text.strip()
    charge = 0
    m = _BRACKETED.fullmatch(body)
    if m:
        body = m.group(1)
        charge = (int(m.group(2)) if m.group(2) else 1) * (1 if m.group(3) == '+' else -1)
    else:
        m = _TRAILING_SIGNS.fullmatch(body)
        if m and len(set(m.group(2))) == 1:
            body = m.group(1)
            charge = len(m.group(2)) * (1 if m.group(2)[0] == '+' else -1)

    # shortcut: no parentheses/hydrate dots/isotope labels; add them if real inputs need it
    if not _BODY.fullmatch(body):
        raise ValueError(f"Cannot parse formula {text!r}")

    counts = {}
    for symbol, n in _TOKEN.findall(body):
        if symbol not in ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r} in formula {text!r}")
        counts[symbol] = counts.get(symbol, 0) + (int(n) if n else 1)
    return {s: c for s, c in counts.items() if c}, charge


def _hill_key(symbol):
    return (0,) if symbol == 'C' else (1,) if symbol == 'H' else (2, symbol)


cdef class Formula:
    """
    A molecular formula: element counts, charge, monoisotopic mass.

    Example:
        >>> Formula("C6H12O6").monoisotopic_mass
        180.0633881...
        >>> Formula("[C6H13O6]+").counts
        {'C': 6, 'H': 13, 'O': 6}
        >>> Formula("C6H12O6") == Formula({"C": 6, "H": 12, "O": 6})
        True
    """

    cdef object _symbols               # sequence of str
    cdef object _counts                # sequence of int, aligned to _symbols (may hold zeros)
    cdef readonly int charge
    cdef readonly double monoisotopic_mass
    cdef object _formula_str           # cached Hill string
    cdef object _counts_dict           # cached {symbol: count}, nonzero only

    def __init__(self, formula='', charge=None):
        """
        Args:
            formula: A formula string (see `parse_formula`) or a
                {symbol: count} dict.
            charge: Charge of the species. Required to agree with any charge
                written in the string.
        """
        if isinstance(formula, str):
            counts, parsed_charge = parse_formula(formula)
        else:
            counts = {s: int(c) for s, c in formula.items() if c}
            for s, c in counts.items():
                if s not in ELEMENTS:
                    raise ValueError(f"Unknown element {s!r}")
                if c < 0:
                    raise ValueError(f"Negative count for {s!r}: {c}")
            parsed_charge = 0

        if charge is None:
            charge = parsed_charge
        elif parsed_charge and parsed_charge != charge:
            raise ValueError(
                f"charge={charge} disagrees with the charge written in {formula!r}"
            )

        self._symbols = tuple(counts)
        self._counts = tuple(counts.values())
        self._counts_dict = counts
        self.charge = charge
        self.monoisotopic_mass = _mass_of(self._symbols, self._counts, charge)
        self._formula_str = None

    @staticmethod
    def from_counts(symbols, counts, int charge=0, monoisotopic_mass=None):
        """
        Construct from parallel symbols/counts with minimal overhead.

        For trusted hot paths (the decomposition kernel's output): inputs are
        not validated. `counts` may contain zeros. If `monoisotopic_mass` is
        omitted it is computed.
        """
        cdef Formula obj = Formula.__new__(Formula)
        obj._symbols = symbols
        obj._counts = counts
        obj._counts_dict = None
        obj.charge = charge
        obj.monoisotopic_mass = (
            _mass_of(symbols, counts, charge)
            if monoisotopic_mass is None else monoisotopic_mass
        )
        obj._formula_str = None
        return obj

    @property
    def counts(self):
        """{symbol: count} for every element present. Do not mutate."""
        if self._counts_dict is None:
            self._counts_dict = {
                s: c for s, c in zip(self._symbols, self._counts) if c
            }
        return self._counts_dict

    @property
    def formula(self):
        """Hill-notation string, charge in brackets: 'C6H12O6', '[C6H13O6]+'."""
        if self._formula_str is None:
            counts = self.counts
            base = ''.join(
                s if counts[s] == 1 else f'{s}{counts[s]}'
                for s in sorted(counts, key=_hill_key)
            )
            if self.charge == 0:
                self._formula_str = base
            else:
                sign = '+' if self.charge > 0 else '-'
                z = abs(self.charge)
                self._formula_str = f'[{base}]{sign}' if z == 1 else f'[{base}]{z}{sign}'
        return self._formula_str

    def __add__(self, other):
        if not isinstance(other, Formula):
            return NotImplemented
        merged = dict(self.counts)
        for s, c in (<Formula>other).counts.items():
            merged[s] = merged.get(s, 0) + c
        return Formula.from_counts(
            tuple(merged), tuple(merged.values()),
            self.charge + (<Formula>other).charge,
            self.monoisotopic_mass + (<Formula>other).monoisotopic_mass,
        )

    def __eq__(self, other):
        if not isinstance(other, Formula):
            return NotImplemented
        return self.charge == (<Formula>other).charge and self.counts == (<Formula>other).counts

    def __hash__(self):
        return hash((frozenset(self.counts.items()), self.charge))

    def __str__(self):
        return self.formula

    def __repr__(self):
        return f"Formula('{self.formula}')"

    def __reduce__(self):
        return (Formula, (dict(self.counts), self.charge))


def _mass_of(symbols, counts, int charge):
    cdef double mass = 0.0
    for s, c in zip(symbols, counts):
        if c:
            mass += element_mass(s) * c
    return mass - charge * ELECTRON_MASS
