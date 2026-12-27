# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**find-mfs** is a Python package for finding molecular formula candidates from accurate mass values in mass spectrometry. It implements Böcker & Lipták's algorithm for mass decomposition using Extended Residue Tables (ERT), with chemical validation (octet rule, RDBE filtering) and isotope envelope matching via IsoSpecPy.

## Build & Development Commands

```bash
# Install in development mode (builds Cython extensions); rerun after editing .pyx files
uv pip install -e ".[dev]"

uv run pytest                                   # all tests (incl. tests/test_readme.py, which runs the README examples)
uv run pytest tests/test_core.py                # one file
uv run python benchmarks/bench_find_formulae.py # decomposition timings

# Cython annotation report (Python interaction overhead)
cython -a find_mfs/core/_algorithms.pyx
```

No linter or formatter is configured.

## Architecture

### Core types (`find_mfs/core/`)

- **`Formula`** (`_formula.pyx`, Cython cdef class) — element counts (`.counts` dict), `.charge`, `.monoisotopic_mass`, `.formula` (Hill string). Parses strings itself; `Formula.from_counts(symbols, counts, charge, mass)` is the no-parse fast path used for kernel output. molmass is used only for element/isotope data, not for formulae.
- **`Ion`** (`ion.py`) — parsed from bracket notation (`Ion("[M+H]+")`): `n`, signed `delta` atom counts, signed `charge`, `offset` mass. Equality is on composition, so `[M+NH4]+ == [M+H3N+H]+`. `ion.mz(M)` / `ion.neutral_mass(mz)`.
- **`FormulaFinder`** (`finder.py`) — builds/loads the Extended Residue Table (pre-calculated for CHNOPS and CHNOPS+halogens in `data/`) and runs `find_formulae(mz, ion, ppm=..., ...)`. Candidates are always the neutral analyte M; the ion is `M + ion.delta`. `get_finder()` caches one finder per element set.
- **`FormulaSearchResults`** (`results.py`) — columnar: `counts`, `symbols`, `ion_mass`, `error_ppm`, `error_da`, `rdbe`, `ions` + `ion_idx`, and `scores` (dict of NaN-for-unscored arrays). Sorting/filtering are array ops (`take`); `FormulaCandidate` snapshots are built on row access.

### Pipeline

```
FormulaFinder.find_formulae(mz, ion)
    ├─ core mass = |z|*mz - ion.offset + z*m_e; window set on the ion's mass
    ├─ Cython decompose_and_score() → counts, exact (ion) masses, errors, RDBE, sorted by |ppm|
    │    └─ _decompose_core(): nogil backtracking with in-kernel RDBE/octet/isotope prefilters
    └─ FormulaSearchResults(columns)

FormulaScorer.score(results, ms1_peaks=, ms2_peaks=)  → fills results.scores
annotate(ms1, ms2, ...)  → resolve ion (MDN) → search → score → rank; params bundled in AnnotateCtx
find_formulae(mz, ion, ...)  → mass-only entry point; element set comes from max_counts
```

Octet parity for the core comes from `utils.filtering.core_rdbe_is_integer(ion)`: the ion must be even-electron.

### Other packages

- **`scoring/`** — `FormulaScorer(prior=, ms2_model=)` holds the models; scoring knobs are `score()` arguments. GMM chemical prior in `chem_prior.py` (bundled COCONUT params in `_coconut_gmm.py`, regenerate with `scripts/generate_default_gmm.py`; RDBE feature = `utils.get_rdbe`, P pentavalent). Isotope and mass likelihoods in `likelihoods.py`. An MS2 model is any object with `logits(counts, symbols, ion, ms2_peaks, *, precursor_mz, instrument, frag_ppm, batch_size)` returning one logit per row (NaN = unscorable). The maths: `docs/scoring.md`.
- **`spectra/`** — MS1 grouping into charge-resolved envelopes, halogen detection, the mass-difference network (`network.py`, ion priors in `ions.ION_VOCAB`).
- **`ms2/`** — MistNet (MIST-CF) numpy port (`MistNetNumpy.logits` implements the MS2 contract) + subformula assignment. To be replaced by an in-house model.
- **`isotopes/`** — IsoSpecPy envelope simulation; `_isospec.pyx` is a dlopen bridge to IsoSpec's C++ that is currently unused (decision pending).
- **`utils/`** — RDBE/octet rules, constraint-string parsing (`'C*H*N*O*P0S2'`), table rendering.

### Dependencies

Core: `molmass`, `numpy`, `IsoSpecPy`, `scipy`, `scikit-learn`, `Cython>=3.1` (build). Dev: `pytest`, `pandas`.
