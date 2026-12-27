# Molecular-formula scoring in find-mfs

This note explains how `FormulaScorer` ranks candidate molecular formulae for an
observed MS1 peak (and, when available, its MS2 fragmentation). The scorer combines a
**chemical-composition prior** with three **data likelihoods** (precursor mass,
isotope envelope, and MS2 fragmentation) into a single additive log-posterior.
Everything below is per-candidate; candidates are never dropped, only scored.

---

## 1. The stacked log-posterior

For a candidate formula $F$ (with feature vector $\mathbf{x}$) and observed MS1 data,

$$
\log \mathrm{post}(F) \;=\;
\underbrace{w_\text{chem}\,\mathrm{chem}(\mathbf{x})}_{\text{prior}}
\;+\;
\underbrace{w_\text{mass}\,\mathrm{mass}(F)}_{\text{precursor mass}}
\;+\;
\underbrace{w_\text{iso}\,\mathrm{iso}(F)}_{\text{isotope envelope}}
\;+\;
\underbrace{w_\text{MS2}\,\mathrm{ms2}(F)}_{\text{fragmentation}} .
$$

Reading it as a Bayesian posterior, $\mathrm{chem}$ is $\log P(F)$ (a **prior** over
composition) and the other three are $\log P(\text{data}\mid F)$ (the **likelihood** of
the observed spectrum). The weights $w_\bullet$ default to $1$ and exist for ablation
/ calibration. A data term is **omitted (contributes $0$)** when its evidence is
missing: $\mathrm{iso}$ when no MS1 is given, $\mathrm{ms2}$ when no MS2 spectrum is
given or the scorer has no MS2 model. When MS1 *is* given but cannot speak to a
candidate (its tallest predicted isotope peak is not observed), $\mathrm{iso}$ is the
floor value instead (§4).

Two of the four terms come with caveats worth stating up front, since they break the
clean "sum of independent per-candidate scores" picture:

- The **MS2 term is set-normalized** (§5): unlike the other three, $\mathrm{ms2}(F)$ is
  a softmax *across* the candidate set, so it is a *relative* vote — filtering the
  candidates changes every value. It is therefore applied at **ranking time**, not
  stored on the candidate. The prior/mass/iso terms are per-candidate absolutes.
- The pipeline can run as a **cascade** (§5, `iso_top_n` / `ms2_top_n`): the expensive
  terms are only computed for the candidates the cheap terms already rank well. A
  candidate the cheap terms bury is never given the chance to be rescued by isotope or
  MS2 evidence.

The design intent: **the data terms decide the ranking; the prior only down-ranks
chemically implausible formulae.** Sections 2–3 make that precise.

---

## 2. The chemical prior

### 2.1 Composition features

A formula is reduced to an 11-dimensional feature vector $\mathbf{x}$ built from its
element counts. Formulae without carbon (no ratios) or with an element of unknown
valence (no RDBE) get the floor $\ell_{\min}$ instead:

$$
\mathbf{x} = \Big(
\tfrac{H}{C},\ \tfrac{O}{C},\
N,\ S,\ P,\ \mathrm{Cl},\ \mathrm{Br},\ \mathrm{I},\
\mathrm{RDBE},\ \tfrac{\mathrm{RDBE}}{C},\
n_\text{het}
\Big),
$$

where $n_\text{het}$ is the number of distinct heteroatom **types** present, and the
ring-plus-double-bond equivalent is the same one used for filtering
(`utils.filtering.get_rdbe`):

$$
\mathrm{RDBE} = 1 + \tfrac12 \sum_i n_i\,(b_i - 2),
$$

with $n_i$ atoms of valence $b_i$ (C 4, N 3, O/S 2, P 5, H and halogens 1). For CHNOPS
plus halogens that is

$$
\mathrm{RDBE} = 1 + C - \tfrac{H}{2} + \tfrac{N}{2} + \tfrac{3P}{2}
- \tfrac{F+\mathrm{Cl}+\mathrm{Br}+\mathrm{I}}{2}.
$$

Ratios ($H/C$, $O/C$, $\mathrm{RDBE}/C$) are used for the size-scaling quantities so
the prior is roughly molecular-size invariant; heteroatom counts are kept raw because
they don't scale with size.

### 2.2 Two class-specific models

Halogenated natural products occupy a **different density regime** than the rest, so
the corpus is split by composition class and a separate model is fit to each:

$$
c(F) =
\begin{cases}
\texttt{halogen}  & \text{if } F \text{ contains any of Cl, Br, I},\\[2pt]
\texttt{halofree} & \text{otherwise (fluorine stays here).}
\end{cases}
$$

Each class $c$ has its own Gaussian Mixture Model. The **raw log-density** of a
formula under its class model is

$$
s_c(\mathbf{x}) \;=\; \log \sum_{k=1}^{K} \pi^{(c)}_k \,
\mathcal{N}\!\big(\mathbf{x};\, \boldsymbol{\mu}^{(c)}_k,\, \boldsymbol{\Sigma}^{(c)}_k\big),
\qquad K = 25,
$$

with full covariances (so the model captures correlations between features that
independent 1-D histograms would miss). The bundled models are trained on the COCONUT
natural-products database.

> **Why not one global model?** A single density would place halogenated formulae far
> out in its low-probability tail, so any single plausibility threshold would penalize
> them just for being halogenated. Fitting per class, and thresholding per class,
> removes that bias. Empirically the two class floors differ by ~15 nats.

### 2.3 From density to a one-sided gate

The raw log-density $s_c$ is an **unbounded reward**: a very "typical" formula scores
arbitrarily higher than a merely typical one. Among the candidates that survive
decomposition, the mass/isotope terms are nearly flat (they're all good matches), so a
raw density term would dominate the ranking — sorting essentially by typicality
instead of letting the data speak.

We fix this by turning the prior into a **penalty that only bites below a plausibility
floor.** Two per-class constants, estimated once from the training log-densities
$\{s_c(\mathbf{x}_j)\}$:

$$
\tau_c = \operatorname{percentile}_{0.5}\big(\{s_c(\mathbf{x}_j)\}\big)
\quad\text{(floor)},
\qquad
\sigma_c = \operatorname{std}\big(\{s_c(\mathbf{x}_j)\}\big)
\quad\text{(spread of plausibility among real compounds)}.
$$

The gated prior applies a **softplus ramp** anchored at $\tau_c$. With
$\operatorname{softplus}(z)=\log(1+e^{z})$ and a transition width $w_c = \text{softness}\cdot \sigma_c$,

$$
\boxed{\;
\mathrm{chem}(\mathbf{x}) \;=\;
\max\!\left(
-\,\text{strength}\cdot w_c \cdot
\operatorname{softplus}\!\Big(-\tfrac{\,s_c(\mathbf{x})-\tau_c\,}{w_c}\Big),
\;\; \ell_{\min}
\right)
\;}
$$

with a floor $\ell_{\min} = -50$ to avoid $-\infty$. The behavior:

- **Plausible** ($s_c \gg \tau_c$): $\operatorname{softplus}(\text{large negative})\to 0$, so $\mathrm{chem}\to 0$. The prior stays out of the way.
- **Implausible** ($s_c \ll \tau_c$): $\operatorname{softplus}(z)\to z$, so $\mathrm{chem}\to \text{strength}\cdot(s_c-\tau_c) < 0$, i.e. a penalty with asymptotic slope $\text{strength}$, clipped at $\ell_{\min}$.
- **Borderline** ($s_c \approx \tau_c$): a smooth, finite penalty rather than the cliff of a hard threshold.

### 2.4 The two live knobs

Both parameters are applied **at scoring time** — tunable live, no GMM refit:

| knob | symbol | meaning | limit |
|------|--------|---------|-------|
| `chem_strength` | $\text{strength}$ | penalty slope deep below the floor (nats per nat of log-density) | — |
| `chem_softness` | $\text{softness}$ | ramp width, in units of the class spread $\sigma_c$ | $\to 0$ recovers the hard hinge $\text{strength}\cdot\min(s_c-\tau_c,\,0)$ |

Measuring softness in $\sigma_c$ (rather than raw nats) makes the knob mean the same
thing in both composition classes.

**The tension worth understanding.** `chem_softness` interpolates between two regimes:

$$
\text{softness}\to 0:\ \text{pure gate (only penalize below }\tau_c),
\qquad
\text{softness}\to \infty:\ \operatorname{chem}\approx \tfrac{\text{strength}}{2}\,(s_c-\tau_c)\ \text{(linear density reward)}.
$$

So down-ranking a *borderline-but-above-floor* formula relative to a typical one
necessarily lets plausibility differences matter a little above the floor too (a small
baseline penalty on typical formulae). You choose the operating point; the default sits
near the gate end ($\text{softness}=1$, i.e. one $\sigma_c$) while still separating
borderline cases.

---

## 3. The precursor-mass likelihood

The candidate's mass error (already computed during decomposition) is scored as a
Gaussian log-likelihood, dropping the constant normalizer so a perfect match is $0$:

$$
\mathrm{mass}(F) = -\tfrac12\left(\frac{\Delta_\text{ppm}}{\sigma_\text{ppm}}\right)^2 ,
$$

where $\Delta_\text{ppm}$ is the ppm error and $\sigma_\text{ppm}$ (`mass_sigma_ppm`)
should be set to the instrument's accuracy. Tighter $\sigma_\text{ppm}$ ⇒ mass errors
are punished harder.

---

## 4. The isotope-envelope likelihood

A SIRIUS-style match (Böcker et al. 2009) between the candidate ion's **simulated**
envelope and the observed MS1 peaks, combined into a single envelope-level p-value.

### 4.1 Simulate and match

1. Simulate the ion's isotope envelope with IsoSpecPy (down to 0.1% relative
   intensity, merging peaks closer than 0.05 Da), then keep predicted peaks at or
   above `iso_min_rel` → $\{(\hat m_i,\, \hat p_i)\}$.
2. For each predicted peak, take the **tallest observed** peak within
   $\pm$`iso_mz_match_da` → $(m_i, o_i)$, or $o_i = 0$ if none.
3. The **reference** peak $r$ is the tallest *predicted* peak. For M0-dominated
   envelopes that is M0; for heavily halogenated ions (e.g. Br4) it is not, and a weak,
   noisy M0 would contaminate every ratio. **If the reference is not observed, the
   envelope is unusable and $\mathrm{iso}$ is the floor ($-25$).**
4. Normalize both envelopes to the reference: $p_i = \hat p_i / \hat p_r$,
   $f_i = o_i / o_r$.
5. **Detection floor.** A predicted peak that is absent *and* weaker than the weakest
   peak actually observed is skipped: it is below the demonstrated detection limit, not
   evidence against the formula. A predicted peak that should have been visible but is
   missing is still penalized.

### 4.2 Per-term tail probabilities

Each comparison is scored not by a Gaussian density but by a **two-sided tail
probability**, the chance of a deviation at least this large under a Gaussian:

$$
\ell(\delta, \sigma) = \log \operatorname{erfc}\!\left(\frac{|\delta|}{\sqrt{2}\,\sigma}\right),
$$

floored at $-25$. Two kinds of term, for every scored peak except the reference:

**Intensity**, in log-ratio space:

$$
\ell\!\left(\log \tfrac{f_i}{p_i},\ \sigma^\text{int}_i\right),
\qquad
\sigma^\text{int}_i = \tfrac13 \log\!\big(1 + \beta(f_i)\big).
$$

A predicted-but-absent peak has $f_i \approx 0$, giving a large negative log-ratio and a
floored penalty (correct: the candidate predicts a peak that isn't there).

**Mass**, for matched peaks only, in reference-anchored difference space (isotope
spacings are measured far more accurately than absolute m/z):

$$
\ell\!\Big(
\underbrace{(m_i - m_r) - (\hat m_i - \hat m_r)}_{\text{spacing error}},\ \sigma^\text{mass}_i \Big),
\qquad
\sigma^\text{mass}_i = \frac{\text{ppm}\cdot 10^{-6}\, \hat m_i}{3}\,\alpha(f_i).
$$

The reference itself is not scored: its intensity ratio is 1 by construction, and its
absolute mass error is the job of $\mathrm{mass}(F)$ (§3), so a calibration offset is
never penalized twice.

### 4.3 Fisher combination

Under the correct formula each term's p-value is roughly $U(0,1)$, so with $k$ scored
terms $\ell_1 \dots \ell_k$, $X = -2\sum_j \ell_j \sim \chi^2_{2k}$ (Fisher's method):

$$
\mathrm{iso}(F) = \log P\big(\chi^2_{2k} \ge X\big),
$$

floored at $-25$; $\mathrm{iso}=0$ if only the reference was scored. A good fit scores
about $-1$ whatever the envelope's size, whereas a plain sum of the $\ell_j$ drifts by
about $-1$ per term and lets rich envelopes (Br4) swamp every other term. The flip
side: with generous sigmas, every decent fit gets $p \approx 1$ and the term goes flat,
which is why the sigmas below need calibrating.

### 4.4 Intensity-dependent widths

Accurate peak-picking is harder at low intensity, so both sigmas are inflated for weak
peaks via piecewise-linear multipliers $\alpha(f), \beta(f)$ anchored at
$(\text{rel-intensity},\ \text{multiplier})$:

$$
\alpha:\ (1.0, 1.0),\ (0.2, 1.5),\ (0.02, 3.0);
\qquad
\beta:\ (1.0, 0.08),\ (0.2, 0.30),\ (0.02, 1.00),
$$

interpolated and clamped at the ends. The `ppm` input (`iso_ppm`) is treated as a
$\approx 3\sigma$ bound (hence the $/3$). These curves are hand-set and are the natural
thing to calibrate per instrument.

---

## 5. Combining and ranking

`FormulaScorer.score()` fills columns of `results.scores` (NaN = not computed):
`chem_logprior`, `mass_loglik`, `iso_loglik`, `log_posterior`, and `ms2_logit` when an
MS2 spectrum is given:

$$
\texttt{log\_posterior} =
w_\text{chem}\,\mathrm{chem}(\mathbf{x})
+ w_\text{mass}\,\mathrm{mass}(F)
+ w_\text{iso}\,\mathrm{iso}(F).
$$

The expensive terms run as a **cascade**. Isotope envelopes are simulated only for the
top `iso_top_n` candidates by $\mathrm{chem}+\mathrm{mass}$; the rest get the lowest
simulated value. The MS2 model runs only on the top `ms2_top_n` by the posterior so
far; the rest get the lowest MS2 value in the set, so being skipped is never rewarded.

Ranking (`sort_by_posterior`, which `annotate()` applies) adds the set-normalized MS2
term at the last moment, so it is always normalized over the candidates actually
present:

$$
\log \mathrm{post}(F) = \texttt{log\_posterior}(F)
+ w_\text{MS2}\,\log \operatorname{softmax}_F\!\big(\texttt{ms2\_logit}/T\big).
$$

Only $w_\text{MS2}/T$ affects the order; $T=1$ is the one setting where the MS2 term is
a calibrated log-probability.

Because ranking depends only on **differences** between candidates, any per-query
additive constant in a term is invisible; what matters is each term's spread and its
weight. The gate (§2.3) is what stops the prior's spread from swamping the data.

### Knob reference

All of these are arguments of `annotate()` (and of `FormulaScorer.score()`, except
the two MS2 ranking knobs, which belong to `sort_by_posterior`).

| parameter | term | effect |
|-----------|------|--------|
| `mass_sigma_ppm` | mass | instrument mass accuracy; smaller ⇒ mass error punished harder |
| `iso_ppm`, `iso_mz_match_da`, `iso_min_rel` | isotope | matching tolerances & pruning |
| `iso_top_n`, `ms2_top_n` | isotope, MS2 | cascade cut-offs (None = score every candidate) |
| `ms2_frag_ppm`, `ms2_batch_size`, `instrument` | MS2 | passed to the MS2 model |
| `chem_strength` | prior | penalty slope below the floor |
| `chem_softness` | prior | gate → density-reward interpolation (in class-$\sigma$ units); $0$ = hard gate |
| `chem_weight`, `mass_weight`, `iso_weight` | all | per-term weights (default $1$) |
| `ms2_weight`, `ms2_temperature` | MS2 | MS2 weight and softmax temperature at ranking |

---

## Appendix: symbols

| symbol | meaning |
|--------|---------|
| $\mathbf{x}$ | 11-D composition feature vector |
| $c(F)$ | composition class, `halogen` or `halofree` |
| $s_c(\mathbf{x})$ | raw GMM log-density under class $c$ |
| $\tau_c$ | class plausibility floor (0.5th percentile of training log-densities) |
| $\sigma_c$ | class spread (std of training log-densities); unit for `chem_softness` |
| $\ell_{\min}=-50$ | log floor |
| $\Delta_\text{ppm}$ | precursor mass error (ppm) |
| $\hat m_i, \hat p_i$ | predicted peak m/z, relative intensity |
| $m_i, f_i$ | matched observed peak m/z, reference-normalized intensity |
| $r$ | reference peak (tallest predicted) |
| $\alpha, \beta$ | intensity-dependent sigma inflators |
