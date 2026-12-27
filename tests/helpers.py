"""Shared test helpers."""
import numpy as np

from find_mfs import Formula, FormulaSearchResults, Ion
from find_mfs.utils.filtering import get_rdbe


def make_results(formulas, error_ppm=None, ion='[M]', query_mz=None) -> FormulaSearchResults:
    """FormulaSearchResults over the given neutral formula strings, all as `ion`."""
    ion = Ion(ion) if isinstance(ion, str) else ion
    fs = [Formula(f) for f in formulas]
    symbols = list(dict.fromkeys(s for f in fs for s in f.counts))
    ion_mass = np.array([ion.mz(f.monoisotopic_mass) * (abs(ion.charge) or 1) for f in fs])
    ppm = np.zeros(len(fs)) if error_ppm is None else np.asarray(error_ppm, dtype=float)
    rdbe = [get_rdbe(f) for f in fs]
    return FormulaSearchResults(
        counts=np.array([[f.counts.get(s, 0) for s in symbols] for f in fs], dtype=np.int32).reshape(len(fs), len(symbols)),
        symbols=symbols,
        ion_mass=ion_mass,
        error_ppm=ppm,
        error_da=ppm * ion_mass / 1e6,
        rdbe=np.array([np.nan if r is None else r for r in rdbe], dtype=float),
        ions=[ion],
        query_mz=float(query_mz if query_mz is not None else (ion_mass[0] if len(fs) else 0.0)),
    )
