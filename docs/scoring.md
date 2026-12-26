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
/ calibration. Each data term is **omitted (contributes $0$), not scored as a bad
match**, when its evidence is missing: $\mathrm{iso}$ when no observed envelope is
supplied (or M0 is absent), and $\mathrm{ms2}$ when no MS2 spectrum is given (or no
reranker is attached).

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
element counts (carbon count $C$ required; carbon-free formulae are scored $0$):

$$
\mathbf{x} = \Big(
\tfrac{H}{C},\ \tfrac{O}{C},\
N,\ S,\ P,\ \mathrm{Cl},\ \mathrm{Br},\ \mathrm{I},\
\mathrm{RDBE},\ \tfrac{\mathrm{RDBE}}{C},\
n_\text{het}
\Big),
$$

where $n_\text{het}$ is the number of distinct heteroatom **types** present, and the
ring-plus-double-bond equivalent is

$$
\mathrm{RDBE} = 1 + C - \tfrac{H}{2} + \tfrac{N + P}{2}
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
> removes that bias. Empirically the two class floors differ by ~16 nats.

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

This is a SIRIUS-style match (Böcker et al. 2013) between the candidate's **simulated**
ion envelope and the raw MS1 scan.

### 4.1 Simulate and match

1. Simulate the ion's isotope envelope with IsoSpecPy → predicted peaks
   $\{(\hat m_i,\, \hat p_i)\}$ (m/z, relative intensity), pruned below `iso_min_rel`.
2. For each predicted peak, take the **tallest observed** peak within $\pm$`iso_mz_match_da`
   in the scan → $(m_i, o_i)$, or $o_i = 0$ if none.
3. Let peak $0$ be the monoisotopic (lowest-m/z) peak. **If M0 is absent from the scan,
   return "unusable" ($\mathrm{iso}=\varnothing$)** — the MS1 can't speak to this
   candidate — and the term is omitted from the posterior.
4. Sum-normalize both envelopes: $p_i = \hat p_i / \sum_j \hat p_j$ (predicted),
   $f_i = o_i / \sum_j o_j$ (observed).

### 4.2 Tail-probability per-peak likelihood

Each peak match is scored not by a Gaussian density but by a **two-sided tail
probability** — the chance of a deviation at least this large under a Gaussian — which
is more forgiving of outliers:

$$
\ell(\delta, \sigma) = \log \operatorname{erfc}\!\left(\frac{|\delta|}{\sqrt{2}\,\sigma}\right),
$$

floored per peak at $-25$. (For a standard normal $Z$, $\operatorname{erfc}(|\delta| / \sqrt2\sigma)=P(|Z|\ge |\delta|/\sigma)$.)

The total isotope log-likelihood sums two contributions over the peaks.

**Intensity term** (all peaks, including M0). Compares observed vs predicted relative
intensity in log-space:

$$
\mathrm{iso}_\text{int} = \sum_i \ell\!\left(\log \tfrac{f_i}{p_i},\ \sigma^\text{int}_i\right),
\qquad
\sigma^\text{int}_i = \tfrac13 \log\!\big(1 + \beta(f_i)\big).
$$

A predicted-but-absent peak has $f_i \approx 0$, giving a large negative log-ratio → a
floored penalty (correct: the candidate predicts a peak that isn't there).

**Mass term** (non-M0 peaks only). Scored in **M0-anchored difference space** — the
spacing between isotopologue peaks is measured far more accurately than absolute m/z:

$$
\mathrm{iso}_\text{mass} = \sum_{i\neq 0} \ell\!\Big(
\underbrace{(m_i - m_0) - (\hat m_i - \hat m_0)}_{\text{spacing error}},\ \sigma^\text{mass}_i \Big),
\qquad
\sigma^\text{mass}_i = \frac{\text{ppm}\cdot 10^{-6}\, \hat m_i}{3}\,\alpha(f_i).
$$

M0's **absolute** mass error is deliberately excluded here — it's already the job of
the $\mathrm{mass}(F)$ term (§3), so the calibration offset is never penalized twice.

$$
\mathrm{iso}(F) = \mathrm{iso}_\text{int} + \mathrm{iso}_\text{mass}.
$$

### 4.3 Intensity-dependent widths

Accurate peak-picking is harder at low intensity, so both sigmas are inflated for weak
peaks via piecewise-linear multipliers $\alpha(f), \beta(f)$ anchored at
$(\text{rel-intensity},\ \text{multiplier})$:

$$
\alpha:\ (1.0, 1.0),\ (0.2, 1.5),\ (0.02, 3.0);
\qquad
\beta:\ (1.0, 0.08),\ (0.2, 0.30),\ (0.02, 1.00),
$$

interpolated and clamped at the ends. The `ppm` input is treated as a $\approx 3\sigma$
bound (hence the $/3$). These curves are the natural thing to calibrate per instrument.

> **Note on scale.** $\mathrm{iso}$ is a **sum over peaks**, so its magnitude grows with
> envelope richness / molecular size. When comparing candidates of very different sizes,
> this makes its effective weight drift — worth keeping in mind if you turn the posterior
> into a normalized probability.

---

## 5. Combining and ranking

Per candidate the scorer attaches four scalars — `chem_logprior`, `mass_loglik`,
`iso_loglik` (or `None`), and `log_posterior` — then ranks by `log_posterior`
descending:

$$
\log \mathrm{post}(F) =
w_\text{chem}\,\mathrm{chem}(\mathbf{x})
+ w_\text{mass}\,\mathrm{mass}(F)
+ \big[\,\mathrm{iso}(F)\neq\varnothing\,\big]\, w_\text{iso}\,\mathrm{iso}(F).
$$

Because ranking depends only on **differences** between candidates, any per-query
additive constant in a term is invisible; what matters is each term's spread and its
weight. The gate (§2.3) is what stops the prior's spread from swamping the data.

### Knob reference

| parameter | term | effect |
|-----------|------|--------|
| `mass_sigma_ppm` | mass | instrument mass accuracy; smaller ⇒ mass error punished harder |
| `iso_ppm`, `iso_mz_match_da`, `iso_min_rel` | isotope | matching tolerances & pruning |
| `chem_strength` | prior | penalty slope below the floor |
| `chem_softness` | prior | gate → density-reward interpolation (in class-$\sigma$ units); $0$ = hard gate |
| `w_chem`, `w_mass`, `w_iso` | all | per-term weights (default $1$) |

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
| $m_i, f_i$ | matched observed peak m/z, sum-normalized intensity |
| $\alpha, \beta$ | intensity-dependent sigma inflators |
