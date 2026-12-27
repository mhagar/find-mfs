# `find-mfs`: Mass spectra ➜ Molecular Formulae

[![CI](https://github.com/mhagar/find-mfs/actions/workflows/ci.yml/badge.svg)](https://github.com/mhagar/find-mfs/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/find-mfs)](https://pypi.org/project/find-mfs/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

`find-mfs` finds and ranks molecular formulae for compounds in mass spectra. Give
it an MS1 scan (and optionally an MS2 spectrum) and it:

1. groups the MS1 peaks into charge-resolved isotope envelopes,
2. works out the precursor's ion (`[M+H]+`, `[M+Na]+`, `[M+H-H2O]+`, ...) from the
   other envelopes in the scan, and flags Cl/Br from the isotope pattern,
3. enumerates every formula within the mass tolerance (Böcker & Lipták's algorithm,
   as in SIRIUS),
4. ranks them by a log-posterior: chemical plausibility + mass error + isotope
   pattern + MS2 evidence.

## Installation

```commandline
pip install find-mfs
```

## From spectra

```python
import find_mfs as fm

spec = fm.spectra.read_mgf("tests/data/thiamphenicol.mgf")[0]   # example file in this repo

ann = fm.annotate(
    spec.spec_arr,                 # MS1 scan; an MS2 spectrum can go second
    precursor_mz=356.0126,         # omit to take the tallest envelope
    ppm=8,
    halogen_cap="Cl4Br3",          # allow up to 4 Cl / 3 Br if the envelope looks halogenated
    noise=fm.NoiseThreshold(min_rel=0.005),
)
ann.ion, ann.M, ann.halogen_detected, ann.elements
# (Ion('[M+H]+'), 355.0053, True, 'CHNOPSClBr')
print(ann.candidates.to_table(max_rows=3))
```
```
Formula                   Ion                Error (ppm)      Error (Da)       RDBE   Chem.Prior     Iso.LL    Mass.LL     Log.Post
-----------------------------------------------------------------------------------------------------------------------------------
C12H15Cl2NO5S             [M+H]+                   -1.47       -0.000524        5.0        -0.25      -0.00      -0.04        -0.29
C13H11Cl2N5OS             [M+H]+                    2.28        0.000813       10.0        -0.38      -0.00      -0.10        -0.49
C15H13Cl2N2O2S            [M+H]+                    6.06        0.002156        9.5        -0.13      -0.02      -0.73        -0.89
... and 1017 more
```

The true formula (thiamphenicol, `C12H15Cl2NO5S`) ranks first.

- **Every parameter is an argument of `annotate()`** (element bounds, tolerances,
  grouping, scoring weights; see its docstring). Nothing is configured globally, and
  `ann.ctx` records exactly which parameters produced the result. `ann.elements` and
  `ann.halogen_detected` say what was actually searched after halogen widening.
- **Without MS1**, pass `precursor_mz` (and `ion` if you know it; otherwise every
  ion in `ions` is searched).
- **With MS2**, pass the spectrum and a scorer that has an MS2 model:
  ```python
  from find_mfs.ms2 import MistNetNumpy
  scorer = fm.FormulaScorer(ms2_model=MistNetNumpy.default())
  ann = fm.annotate(ms1, ms2, scorer=scorer)
  ```
  The bundled MS2 model is a numpy port of MIST-CF's network (positive mode,
  7 ion types).

## From a mass

```python
import find_mfs as fm

fm.find_formulae(
    613.2391, '[M+H]+',            # novobiocin [M+H]+; candidates are the neutral M
    ppm=5,                         # or da=; the wider window wins
    check_octet=True,              # the ion must be even-electron
    filter_rdbe=(0, 20),
    max_counts='C*H*N*O*P0S2',     # element bounds; also the element set (no P, <= 2 S)
)
```
```
FormulaSearchResults(query_mz=613.2391, ions=[[M+H]+], n_results=39)

Formula                   Ion                Error (ppm)      Error (Da)       RDBE
-----------------------------------------------------------------------------------
C6H24N30O4S               [M+H]+                   -0.12       -0.000073       10.0
C31H36N2O11               [M+H]+                    0.14        0.000086       15.0
C14H28N24OS2              [M+H]+                    0.18        0.000110       13.0
C16H40N10O11S2            [M+H]+                    0.20        0.000121        2.0
C29H32N12S2               [M+H]+                   -0.64       -0.000392       20.0
... and 34 more
```

`FormulaSearchResults` is a column store (`.counts`, `.error_ppm`, `.rdbe`,
`.scores`, ...): index it for a `FormulaCandidate`, slice or filter it for another
`FormulaSearchResults`, or call `.to_dataframe()`.

## How candidates are ranked

```
log_posterior = chem_logprior     # P(formula): chemical plausibility
              + mass_loglik       # P(measured mass | formula)
              + iso_loglik        # P(isotope envelope | formula)
              + ms2_loglik        # P(formula | MS2), normalized over the candidate set
```

- **`chem_logprior`**: a Gaussian mixture model over composition features (H/C,
  O/C, heteroatom counts, RDBE, ...), fit separately to halogenated and
  halogen-free formulae. It acts as a gate: it only penalizes implausible formulae
  instead of rewarding typical ones. The bundled model is trained on the
  [COCONUT](https://coconut.naturalproducts.net/) natural-products database; fit
  your own with `fm.FormulaScorer.from_corpus(formulas_or_path)`.
- **`mass_loglik`**: a Gaussian penalty on the ppm error.
- **`iso_loglik`**: a SIRIUS-style isotope match (per-peak mass and intensity tail
  probabilities, combined with Fisher's method), simulated with IsoSpecPy.
- **`ms2_loglik`**: the MS2 model's logits, softmax-normalized over the current
  candidates at ranking time.

The maths, and every knob, are in [docs/scoring.md](docs/scoring.md).

**Bring your own MS2 model.** Any object with this method can be passed as
`FormulaScorer(ms2_model=...)`:

```python
def logits(self, counts, symbols, ion, ms2_peaks, *, precursor_mz, instrument,
           frag_ppm, batch_size) -> np.ndarray: ...
```

`counts` is an (N, E) array of candidate element counts (columns `symbols`), all
sharing one `Ion`. Return one logit per row, or NaN where the model can't score.

## Lower-level pieces

| | |
|---|---|
| `fm.Formula("C6H12O6")` | Formula: `.counts`, `.charge`, `.monoisotopic_mass`, `.formula` |
| `fm.Ion("[M+H]+")` | Ion species: `.mz(M)`, `.neutral_mass(mz)`; `[M+NH4]+ == [M+H3N+H]+` |
| `fm.FormulaFinder("CHNOPS")` / `fm.get_finder(...)` | Mass decomposition for one element set (`get_finder` caches) |
| `fm.FormulaScorer` | Holds the chemical prior and MS2 model; `.score(results, ...)` fills `results.scores` |
| `fm.spectra` | MGF reading, envelope grouping (`group_signals`), the mass-difference network (`solve_for_base`), halogen detection |
| `fm.isotopes` | Isotope envelope simulation |

## Citing

If you use `find-mfs`, please cite the work it builds on:

- [Böcker & Lipták, 2007](https://link.springer.com/article/10.1007/s00453-007-0162-8): the mass decomposition algorithm,
  as implemented in SIRIUS: [Böcker et al., 2009](https://academic.oup.com/bioinformatics/article/25/2/218/218950)
  (also the basis of the isotope likelihood)
- [Łącki, Valkenborg & Startek, 2020](https://pubs.acs.org/doi/10.1021/acs.analchem.0c00959): IsoSpecPy, used to simulate isotope envelopes
- [Gohlke, 2025](https://zenodo.org/records/17059777): `molmass`, the source of element and isotope data
- Sorokina et al., 2021, *J. Cheminform.*: "COCONUT online: Collection of Open Natural Products database", the bundled prior's training data
- Goldman et al., *J. Chem. Inf. Model.*: "MIST-CF: Chemical formula inference from tandem mass spectra", the bundled MS2 model

## License

GPL-3.0-or-later.
