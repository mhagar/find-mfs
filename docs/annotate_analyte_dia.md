# `annotate_analyte_dia()` — integration spec

Status: MVP. Positive mode only. Charge inference z∈{1,2}. This is the DIA
analyte-annotation entry point; it supersedes the removed `spectra.pipeline`
(`query_spectrum` etc.), which no longer exists.

Audience: whoever is wiring the GUI. This documents the call, the inputs it needs,
and — importantly — the exact shape of everything it returns so you can render it.

---

## 1. What it does

Given **one analyte's** MS1 scan (+ optionally one MS2 spectrum), it runs the whole
front half of annotation and hands back ranked formulae plus the intermediate
structure for visualization:

```
MS1 scan
  → group_signals()        detect isotope envelopes + singletons, infer charge (z∈{1,2}),
                           flag Cl/Br envelopes
  → pick base envelope     the tallest envelope (DIA default), or the one matching
                           precursor_mz if one is given
  → solve_for_base()       mass-difference network: resolve the base envelope's
                           adduct/charge and the analyte neutral mass M
  → widen elements         + Cl/Br if the base envelope is halogenated
  → annotate_precursor()   decompose over the resolved adduct(s), score
                           (chemical prior + mass + isotope + optional MS2), rank
```

**No precursor is required.** In DIA the MS2 spectrum is dominated by fragments of
the most intense MS1 species, so by default the base envelope is the tallest signal
in the scan — this approximates DDA, which is what MistNet was trained on. Pass
`precursor_mz` only to override that (e.g. a known DDA isolation target), and the
base envelope becomes the one matching it. Either way, the precursor m/z actually
used is reported back in the result.

It is **per-analyte**. Detecting many precursors across a full scan and calling
this per precursor is the caller's job (that's the intended DIA loop). DDA
multi-precursor and a cross-scan consistency scorer are future work.

---

## 2. Import & signature

```python
from find_mfs import annotate_analyte_dia, AnalyteAnnotation
```

```python
def annotate_analyte_dia(
    ms1_peaks: SpectrumArray,
    precursor_mz: float | None = None,
    ms2_peaks: SpectrumArray | None = None,
    *,
    scorer: FormulaScorer | None = None,
    elements: str = "CHNOPS",
    error_ppm: float = 5.0,
    max_charge: int = 2,
    isotope_tol: float = 0.02,
    noise: NoiseThreshold | None = None,
    detect_halogens: bool = True,
    precursor_tol: float = 0.02,
    vocab: list[IonType] = ION_VOCAB,
    instrument: str = "unknown",
    ms2_weight: float = 1.0,
    ms2_temperature: float = 1.0,
    sort: bool = True,
    finder_kwargs: dict | None = None,
    **score_kwargs,
) -> AnalyteAnnotation
```

### Parameters

| Param | Type | Default | Meaning |
|---|---|---|---|
| `ms1_peaks` | `SpectrumArray` | required | MS1 peak list. Base-peak normalized internally, so raw intensities are fine. |
| `precursor_mz` | `float \| None` | `None` | m/z of the fragmented precursor. `None` (DIA default) → base envelope is the tallest signal. Pass a value to force the base envelope to the one matching it. |
| `ms2_peaks` | `SpectrumArray \| None` | `None` | MS2 peaks for the reranker. Requires `scorer` with MS2 attached, else ignored. |
| `scorer` | `FormulaScorer \| None` | `None` | Scoring model. `None` → `FormulaScorer()` (chemical + mass + isotope, **no MS2**). |
| `elements` | `str` | `"CHNOPS"` | Element set. Auto-widened with `Cl`/`Br` if the base envelope is halogenated. |
| `error_ppm` | `float` | `5.0` | Precursor mass tolerance **and** the MDN's mass tolerance. |
| `max_charge` | `int` | `2` | Highest charge state inferred during grouping. |
| `isotope_tol` | `float` | `0.02` | m/z tolerance (Da) for isotope-spacing matches. |
| `noise` | `NoiseThreshold \| None` | 5% floor | Which peaks survive to be grouped (see §4). Defaults to `NoiseThreshold(min_rel=0.05)` — drops peaks below 5% of the base peak. Pass `NoiseThreshold()` or `None` to keep all. |
| `detect_halogens` | `bool` | `True` | Flag Cl/Br envelopes and widen the element set. |
| `precursor_tol` | `float` | `0.02` | m/z tolerance for matching `precursor_mz` to an envelope. |
| `vocab` | `list[IonType]` | `ION_VOCAB` | Ion-type vocabulary the MDN may propose (see §7). |
| `intensity_weight` | `float` | `1.0` | Exponent on each group's base-peak-relative intensity when scoring adduct networks. `1.0` = linear (favors high-abundance networks); `0.5` = gentler; `0.0` = intensity-blind. |
| `include_near_ties` | `bool` | `False` | If True, also decompose the base under the MDN's runner-up adducts. They imply a different analyte mass, so without a strong MS2 term a fragment/loss formula can outrank the true one — off by default (winner adduct only). Near-ties are always in `near_tie_adducts`. |
| `instrument` | `str` | `"unknown"` | Instrument name for the MS2 reranker's one-hot. |
| `ms2_weight` | `float` | `1.0` | Weight on the MS2 term. `0` disables it. |
| `ms2_temperature` | `float` | `1.0` | Softmax temperature for the MS2 term. Only `ms2_weight/ms2_temperature` affects ordering. |
| `sort` | `bool` | `True` | Return candidates ranked best-first. |
| `finder_kwargs` | `dict \| None` | `None` | Extra args for `find_formulae`, e.g. `{"min_counts": {"C": 1}}`, `{"filter_rdbe": (0, 40)}`. |
| `**score_kwargs` | | | Forwarded to the scorer, e.g. `ms2_top_n`, `mass_sigma_ppm`, `iso_weight`. |

---

## 3. Return value: `AnalyteAnnotation`

```python
@dataclass(slots=True)
class AnalyteAnnotation:
    grouped: GroupedSpectrum          # the whole scan, partitioned (for viz)
    base_group_id: int                # index of the base envelope in `grouped`
    precursor_mz: float               # precursor m/z actually used (passed, or auto-selected)
    adduct: str | None                # resolved adduct, FormulaFinder form ("H","Na","-OH", None)
    charge: int                       # resolved charge of the base envelope
    is_halogen: bool                  # base envelope shows the Cl/Br M+2 zig-zag
    M: float                          # resolved analyte neutral mass
    candidates: FormulaSearchResults  # ranked formulae (see §6)
    near_tie_adducts: list[tuple[str | None, int]]  # runner-up base adducts (winner first)
```

- `candidates` are decomposed under the **winning adduct only** by default (one
  analyte mass). `near_tie_adducts` reports the MDN's runner-up base-adduct
  interpretations (winner first) as metadata — they imply a *different* analyte
  mass and are not merged into `candidates` unless you pass `include_near_ties=True`
  (see §2). This is deliberate: when the base peak is an in-source fragment (e.g. a
  water-loss `[M+H-H2O]+`), merging the `[M+H]+` reading would offer the fragment
  formula as a competing analyte and, without a decisive MS2 term, it can outrank
  the true one.

- `precursor_mz` is the m/z the analysis actually used: the value you passed, or —
  when you passed none — the auto-selected base envelope's monoisotopic m/z. Note
  that in a DIA scan the tallest signal can be an in-source fragment (e.g. a
  water-loss `[M+H-H2O]+`); the MDN still resolves the correct neutral `M`, and
  `adduct` will name the fragment ion (`"-OH"`) rather than `"H"`.

- `adduct` is the FormulaFinder-form neutral adduct: `"H"` for [M+H]+, `"Na"`,
  `"-OH"` for a water loss, `None` for a radical [M]+. To show the ion string, see
  the `label` mapping in §7.
- `M` is the neutral monoisotopic mass the MDN settled on (≈ precursor − proton for
  a simple [M+H]+).

---

## 4. Inputs — building a `SpectrumArray`

`SpectrumArray` is a NumPy structured array with two float64 fields, `mz` and
`intsy`. Build one of these ways:

```python
from find_mfs.spectra import build_spectrum, spec_from_pairs, read_mgf

spec = build_spectrum([100.0, 101.0], [1.0, 0.3])       # parallel arrays (sorts + normalizes)
spec = spec_from_pairs([[100.0, 1.0], [101.0, 0.3]])    # (N,2) array
spec = read_mgf("scan.mgf")[0].spec_arr                  # from an MGF file
```

`build_spectrum` sorts by m/z, drops non-positive peaks, and base-peak-normalizes
to 1.0 (the convention the isotope and MS2 terms expect). `annotate_analyte_dia`
normalizes again internally, so passing raw or already-normalized peaks both work.

**Noise thresholding** happens at grouping time via `NoiseThreshold` (combinable,
AND-ed; `min_rel` is a fraction of the base peak):

```python
from find_mfs.spectra import NoiseThreshold
noise = NoiseThreshold(min_abs=None, min_rel=0.01, top_n=250)
```

---

## 5. `GroupedSpectrum` — the structure to visualize

This is the intermediate the GUI should render (peaks colored by group, envelopes
labeled with charge/adduct). **Struct-of-arrays**: peaks stay in one array; a
peak-aligned label array keys each peak to a group; small group-aligned arrays hold
per-group attributes.

```python
@dataclass(slots=True)
class GroupedSpectrum:
    spec_arr: SpectrumArray               # (n_peaks,) the peaks (mz, intsy) — normalized
    group_labels: NDArray[intp]           # (n_peaks,)  group id per peak, -1 = noise/unassigned
    charge: NDArray[intp]                 # (n_groups,) inferred charge per group
    mono_idx: NDArray[intp]               # (n_groups,) index INTO spec_arr of the monoisotopic peak
    deconv_mass: NDArray[float64]         # (n_groups,) D = z*mz + z*m_e of the mono peak
    is_halogen: NDArray[bool]             # (n_groups,)
    apex_intensity: NDArray[float64]      # (n_groups,) max peak intensity of the group (for viz / heights)
    adduct_label: NDArray[object]         # (n_groups,) ion label str, or None  (see note)
    M: NDArray[float64]                   # (n_groups,) resolved neutral mass, or NaN  (see note)
    component_id: NDArray[intp]           # (n_groups,) -1, or the base group id it was tied to
```

Methods:

| Method | Returns | Use |
|---|---|---|
| `.n_groups` | `int` | number of groups |
| `.peaks_of(gid)` | `SpectrumArray` | the peaks of group `gid` (== `spec_arr[group_labels == gid]`) |
| `.mono_mz(gid)` | `float` | m/z of the monoisotopic (lowest-m/z) peak of group `gid` |
| `.group_containing(mz, tol=0.01)` | `int \| None` | group of the assigned peak nearest `mz` within `tol` |

**Important for the GUI:** the MDN in this MVP resolves **only the base envelope's
component**. So `adduct_label`, `M`, and `component_id` are filled **only** for the
groups tied to the base analyte (the base group and its adduct/loss/charge/dimer
partners). Every other group has `adduct_label = None`, `M = NaN`,
`component_id = -1`. `charge`, `mono_idx`, `deconv_mass`, and `is_halogen` are
filled for **all** groups.

Rendering recipe:

```python
res = annotate_analyte_dia(spec, precursor_mz=356.0126)
g = res.grouped
for gid in range(g.n_groups):
    peaks = g.peaks_of(gid)                 # draw these together / one color
    z     = int(g.charge[gid])
    label = g.adduct_label[gid]             # e.g. "[M+H]+", or None if not in the resolved component
    hal   = bool(g.is_halogen[gid])
    # annotate the envelope at g.mono_mz(gid) with label / z / halogen badge
```

---

## 6. `candidates` — `FormulaSearchResults` / `FormulaCandidate`

`candidates` is list-like and (with `sort=True`) already ranked best-first.

```python
len(res.candidates)                 # count
res.candidates[0]                   # top FormulaCandidate
for c in res.candidates: ...        # iterate
res.candidates[:20]                 # slice -> a new FormulaSearchResults
df = res.candidates.to_dataframe()  # pandas table (needs pandas) — easiest for a grid
```

Each `FormulaCandidate`:

| Field | Type | Meaning |
|---|---|---|
| `formula` | `LightFormula` | **core neutral** formula. `.formula` → Hill string (`"C12H15Cl2NO5S"`), `.empirical`, `.monoisotopic_mass`, `.charge`, `.atoms`, `.nominal_mass`, `.composition()`. |
| `error_ppm` | `float` | mass error, ppm |
| `error_da` | `float` | mass error, Da |
| `rdbe` | `float \| None` | ring + double-bond equivalents |
| `adduct` | `str \| None` | adduct for this candidate (candidates may span the near-tie set) |
| `ion_formula` | `LightFormula \| None` | core + adduct (the observed ion); `None` if the adduct removes atoms the core lacks |
| `chem_logprior` | `float \| None` | chemical-plausibility log-prior |
| `iso_loglik` | `float \| None` | isotope-pattern log-likelihood (None if no envelope scored) |
| `mass_loglik` | `float \| None` | precursor-mass log-likelihood |
| `ms2_logit` | `float \| None` | raw MS2 reranker output (None if no MS2) |
| `log_posterior` | `float \| None` | sum of the per-candidate terms (excludes the set-dependent MS2 term) |

Display note: `formula` is the **core molecule**; `adduct` is separate. Show both
(e.g. `C12H15Cl2NO5S` + `[M+H]+`). The `to_dataframe()` columns include `formula`,
`error_ppm`, `error_da`, `rdbe`, and whichever score columns were computed
(`chem_logprior`, `iso_loglik`, `mass_loglik`, `ms2_loglik`, `log_posterior`) — but
**not** `adduct`. When the base resolves to a near-tie set the candidates span more
than one adduct, so read `candidate.adduct` per row (or add it to the frame
yourself) rather than assuming a single adduct for the whole grid.

Ranking detail: results are sorted by the full stacked log-posterior, which folds
in the set-normalized MS2 term. If the GUI re-filters candidates client-side and
wants a corrected re-rank, call `res.candidates.sort_by_posterior(ms2_weight=...,
ms2_temperature=...)` on the server side rather than sorting `log_posterior` alone
(the MS2 term is set-dependent).

---

## 7. Adduct model (what `adduct`/`adduct_label` can be)

The MDN proposes ion types from `find_mfs.spectra.ION_VOCAB`. Current entries
(`label` → `adduct` string passed to the finder):

| `label` | `adduct` | charge | multiplicity |
|---|---|---|---|
| `[M+H]+` | `"H"` | 1 | 1 |
| `[M+Na]+` | `"Na"` | 1 | 1 |
| `[M+K]+` | `"K"` | 1 | 1 |
| `[M+NH4]+` | `"NH4"` | 1 | 1 |
| `[M+H-H2O]+` | `"-OH"` | 1 | 1 |
| `[M+H-NH3]+` | `"-NH2"` | 1 | 1 |
| `[M]+` | `None` | 1 | 1 |
| `[M+2H]2+` | `"H"` | 2 | 1 |
| `[2M+H]+` | `"H"` | 1 | 2 |
| `[2M+Na]+` | `"Na"` | 1 | 2 |
| `[2M+2H]2+` | `"H"` | 2 | 2 |

`res.adduct` is the `adduct` column of the winning `label`; `grouped.adduct_label`
holds the `label` string. The vocabulary is the single tuning knob — priors and the
entry list live in `find_mfs/spectra/ions.py`.

---

## 8. MS2 (optional)

To enable the MS2 reranker, build a scorer with MistNet once and reuse it:

```python
from find_mfs import FormulaScorer
from find_mfs.ms2.net import bundled_npz_path

scorer = FormulaScorer().with_ms2(bundled_npz_path())   # or .with_ms2("path/to.npz")

res = annotate_analyte_dia(
    ms1_peaks=ms1, precursor_mz=356.0126, ms2_peaks=ms2,
    scorer=scorer, instrument="Orbitrap Fusion Lumos", ms2_weight=5.0,
)
```

Without a MS2-equipped scorer, `ms2_peaks` is ignored and only chemical + mass +
isotope terms rank the candidates.

---

## 9. Examples

**Minimal (MS1 only — DIA default, base = tallest signal):**

```python
from find_mfs import annotate_analyte_dia
from find_mfs.spectra import read_mgf

spec = read_mgf("thiamphenicol.mgf")[0].spec_arr
res = annotate_analyte_dia(spec, error_ppm=8.0)
print(res.precursor_mz, res.adduct, res.M)   # 338.0023 -OH 355.005  (tallest peak is the water loss)
print(res.candidates[0].formula.formula)     # C12H15Cl2NO5S  (correct M recovered anyway)
```

**Forcing the precursor (e.g. DDA isolation target):**

```python
res = annotate_analyte_dia(spec, precursor_mz=356.0126, error_ppm=8.0)
print(res.precursor_mz, res.adduct, res.M)   # 356.0126 H 355.005
```

**Full GUI flow (MS2 + constraints + table):**

```python
res = annotate_analyte_dia(
    ms1_peaks=ms1, precursor_mz=mz, ms2_peaks=ms2,
    scorer=scorer, elements="CHNOPS", error_ppm=5.0,
    detect_halogens=True, noise=NoiseThreshold(min_rel=0.005),
    finder_kwargs={"filter_rdbe": (0, 40)},
)
df = res.candidates.to_dataframe()     # grid
# envelope overlay: iterate res.grouped as in §5
```

---

## 10. Errors & edge cases

- **No envelope near a given precursor** → raises `ValueError` (only when you pass
  `precursor_mz`). Widen `precursor_tol` or relax the noise threshold. GUI should
  catch and surface this.
- **Empty scan / everything below noise** → raises `ValueError` (no signal groups
  to pick a base envelope from).
- **CHNOPS-only on a halogenated analyte**: if `detect_halogens=False`, the true
  Cl/Br formula is simply not reachable (no error, just absent). Leave
  `detect_halogens=True` unless you have a reason not to.
- **Empty candidates**: possible if constraints (`finder_kwargs`) exclude
  everything or tolerance is too tight. `len(res.candidates) == 0`.

---

## 11. Limitations to know while wiring the GUI

1. **One resolved component.** Only the base analyte's adduct/M are filled in
   `grouped` (§5). Other envelopes are grouped and charge-typed but not
   adduct-labeled. Don't rely on `adduct_label`/`M` for non-base groups yet.
2. **Multiply-charged / multimer base precursor.** `find_formulae` assumes z=1 m/z
   arithmetic. If the base envelope resolves as `[M+2H]2+` or a dimer, the
   candidates are decomposed from the resolved `M` reconstructed as a z=1
   [M+H]+-equivalent; the isotope term is then approximate for that (uncommon)
   case. `res.charge` still reports the true inferred charge.
3. **Priors are first-cut.** The ion-type `prior` weights that drive adduct
   selection are un-tuned. Expect the adduct call to improve as they're calibrated;
   the API won't change.
4. **Positive mode only.** Negative mode is not implemented yet.
5. **Charge inference is conservative.** A group is only called z>1 when it shows a
   genuine fractional isotope ladder (≥2 peaks at sub-integer offsets, e.g. +0.5
   and +1.5 for a 2+). This deliberately errs toward z=1 so a single stray half-Da
   peak can't produce a spurious `[2M+2H]2+` / charge artifact; the trade-off is
   that a very weak 2+ envelope with only two peaks may be read as z=1. (Tunable
   via `group_signals(min_charge_evidence=...)` if you drive grouping yourself.)

---

## 12. Performance notes

- Element-set finders are cached (`get_finder`), so repeated calls with the same
  `elements` reuse the Extended Residue Table. `CHNOPS` and `CHNOPS`+halogens are
  precalculated and load instantly; other element sets build on first use.
- Build the `FormulaScorer` (especially with MS2) **once** and pass it into every
  call — don't reconstruct per analyte.
- Everything is CPU/NumPy; calls are independent, so a scan's precursors can be
  fanned out across threads/processes (each `annotate_analyte_dia` call is
  self-contained given a shared scorer).
```
