# `find-mfs`: Accurate mass ➜ Molecular Formulae

[![CI](https://github.com/mhagar/find-mfs/actions/workflows/ci.yml/badge.svg)](https://github.com/mhagar/find-mfs/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/find-mfs)](https://pypi.org/project/find-mfs/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

`find-mfs` is a Python package for determining molecular formulae in mass spectra.
It implements Böcker & Lipták's algorithm for efficient formula finding, as used in 
SIRIUS, heuristic rules, isotope envelope modelling, and an ML-based MS2 re-ranker 

## Installation
```commandline
pip install find-mfs
```

## Example Usage:

**Spectrum queries**

`annotate()` takes the spectra and does the rest: it groups MS1 into isotope
envelopes, finds the precursor's envelope, works out its ion from the other
envelopes (adducts, in-source losses), flags Cl/Br, then searches, scores and ranks.
```python
import find_mfs as fm

spec = fm.spectra.read_mgf("tests/data/thiamphenicol.mgf")[0]
ann = fm.annotate(
    spec.spec_arr,                 # MS1 scan (optionally an MS2 as the 2nd argument)
    precursor_mz=356.0126,         # omit to use the tallest envelope
    ppm=8,
    halogen_cap="Cl4Br3",          # allow up to 4 Cl / 3 Br if the envelope looks halogenated
    noise=fm.NoiseThreshold(min_rel=0.005),
)
ann.ion, ann.M, ann.halogen_detected, ann.elements
# (Ion('[M+H]+'), 355.0053, True, 'CHNOPSClBr')
print(ann.candidates.to_table(max_rows=3))
```
Output:
```
Formula                   Ion                Error (ppm)      Error (Da)       RDBE   Chem.Prior     Iso.LL    Mass.LL     Log.Post
-----------------------------------------------------------------------------------------------------------------------------------
C12H15Cl2NO5S             [M+H]+                   -1.47       -0.000524        5.0        -1.38      -0.00      -0.04        -1.42
C13H11Cl2N5OS             [M+H]+                    2.28        0.000813       10.0        -1.31      -0.00      -0.10        -1.42
C15H13Cl2N2O2S            [M+H]+                    6.06        0.002156        9.5        -0.96      -0.02      -0.73        -1.71
... and 1017 more
```
Every parameter is passed per call; `ann.ctx` records exactly which ones produced
the result. Without MS1, pass `precursor_mz` (and `ion` if known).

**Simple queries**
```python
# For simple queries, one can use this convenience function
from find_mfs import find_chnops

find_chnops(
    613.2391, '[M+H]+',    # Novobiocin [M+H]+ ion. Candidates are the neutral M.
    ppm=5.0,               # Can also specify da= instead (the wider window wins)
                           # --- FORMULA FILTERS ----
    check_octet=True,      # The ion must be even-electron
    filter_rdbe=(0, 20),   # M must have 0 to 20 ring/double-bond equivalents
    max_counts='C*H*N*O*P0S2'      # Element constraints: unlimited C/H/N/O,
                                   # No phosphorous atoms, up to two sulfurs.
)
```
Output:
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
**Batch Queries**
```python
# If processing many masses, it's better to instantiate a FormulaFinder object
from find_mfs import FormulaFinder

finder = FormulaFinder('CHNOPS')
finder.find_formulae(613.2391, '[M+H]+', ppm=5.0)  # ... etc
```
**Ranking Candidates by Plausibility**

`find-mfs` ranks candidates with a *stacked log-posterior* that
adds up independent terms:

```
log_posterior = chem_logprior     # P(formula): chemical plausibility (a prior)
              + iso_loglik        # P(envelope | formula): isotope match
              + mass_loglik       # P(measured mass | formula): Gaussian mass error
              + ms2_loglik        # Represents MS2 explainability
```

- `chem_logprior` is a Bayesian prior derived from a Gaussian Mixture Model.
  By default, `find-mfs` bundles a GMM trained on the [COCONUT](https://coconut.naturalproducts.net/)
  natural products database.
- `iso_loglik` is a SIRIUS-style isotope-pattern likelihood ([Böcker et al.,
  2013](https://academic.oup.com/bioinformatics/article/25/2/218/218950)):
  each predicted isotopologue is matched against the observed MS1 peaks, scored
  by per-peak mass-deviation and intensity-ratio likelihoods.
- `mass_loglik` is a Gaussian penalty on the mass error.

After finding candidates using `finder`, you use `scorer` to then score them against
the observed data, like so:

```python
import numpy as np
from find_mfs import FormulaFinder, FormulaScorer
from find_mfs.spectra import spec_from_pairs

# The observed MS1 isotope envelope (or a full-scan peak list)
observed = spec_from_pairs(np.array(
    [  #  m/z    , intensity
        [613.2397,    1.00],
        [614.2429,    0.35],
        [615.2456,    0.10],
    ]
))

finder = FormulaFinder()
results = finder.find_formulae(
    613.2391, '[M+H]+',    # Novobiocin [M+H]+ ion
    ppm=3.0,
    check_octet=True,
    filter_rdbe=(0, 20),
    max_counts={'P': 0, 'S': 2},
)

scorer = FormulaScorer()        # bundled COCONUT prior; no fitting needed
scorer.score(
    results,
    ms1_peaks=observed,     # observed isotope envelope / peak list
    precursor_mz=613.2391,
    mass_sigma_ppm=2.0,     # Expected mass error of the instrument
)

print(results.sort_by_posterior().to_table(max_rows=5))
```

Output:
```
Formula                   Ion                Error (ppm)      Error (Da)       RDBE   Chem.Prior     Iso.LL    Mass.LL     Log.Post
-----------------------------------------------------------------------------------------------------------------------------------
C31H36N2O11               [M+H]+                    0.14        0.000086       15.0        -0.31      -0.06      -0.00        -0.37
C32H32N6O7                [M+H]+                    2.32        0.001424       20.0        -0.36      -0.32      -0.67        -1.36
C24H36N8O9S               [M+H]+                    1.26        0.000772       11.0        -0.98      -1.98      -0.20        -3.16
C23H40N4O13S              [M+H]+                   -0.92       -0.000565        6.0        -0.55      -3.56      -0.11        -4.22
C28H36N8O4S2              [M+H]+                   -2.82       -0.001730       15.0        -0.67      -4.25      -0.99        -5.92
... and 16 more
```
The true formula (novobiocin, `C31H36N2O11`) ranks first.

> Want a prior tuned to your own chemistry? Train one on any corpus of formula
> strings with `FormulaScorer().from_corpus(corpus_formulae=my_formulae)`. Use
> `sort_by('chem_logprior')` to rank by the chemical prior alone.

### Jupyter Notebook:
See [this Jupyter notebook](docs/basic_usage.ipynb) for more thorough examples/demonstrations

---
**If you use this package, make sure to cite:**
- [Böcker & Lipták, 2007](https://link.springer.com/article/10.1007/s00453-007-0162-8) - this package uses their algorithm for formula finding...
    - ...as implemented in SIRIUS: [Böcker et. al., 2008](https://academic.oup.com/bioinformatics/article/25/2/218/218950)
- [Łącki, Valkenborg & Startek 2020](https://pubs.acs.org/doi/10.1021/acs.analchem.0c00959) - this package uses IsoSpecPy to quickly simulate isotope envelopes
- [Gohlke, 2025](https://zenodo.org/records/17059777) - this package uses `molmass`, which provides very convenient methods for handling chemical formulae


## Contributing

Contributions are welcome. Here's a list of features I feel should be implemented eventually.
The bold items are what I'm currently working on.
- ~~Statistics-based isotope envelope fitting~~
- ~~Fragmentation constraints~~
- ~~Bayesian formula candidate ranking~~
- Spectrum parsing (in progress)
- Element ratio constraints
- GUI app

## License

This project is distributed under the GPL-3 license.
