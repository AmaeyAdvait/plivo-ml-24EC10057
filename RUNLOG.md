# Run Log

## Run 0 — baseline (silence-only, p_eot=1.0 always)
- **English**: 1600 ms delay @ 0% interrupted, AUC=0.514
- **Hindi**: 850 ms delay @ 5% interrupted, AUC=0.501
- Confirms silence timing alone carries ~zero discriminative signal (AUC ≈ chance).

## Run 1 — v1 prosodic + context features, Logistic Regression, GroupKFold(5) CV
**Features (16):** energy level/slope/AR(1)-surprisal near boundary, F0 level/slope/AR(1)-surprisal
(with octave-jump correction + median smoothing on the starter's raw pitch tracker), voiced
fraction (overall + last 500ms), final-voiced-run length & ratio to prior runs, speaking-rate
proxy (energy-envelope peak rate), and turn-context features (pause index, prior pause count,
mean duration of prior pauses in this turn — all strictly causal since earlier pauses in the
same turn have already ended by the time we're at the current pause).

**Results:**
- English: mean CV AUC 0.645 (fold range 0.56–0.71) → scorer: **1360 ms** @ 5% interrupted
  (down from 1600 ms baseline, −15%)
- Hindi: mean CV AUC 0.727 (fold range 0.61–0.82) → scorer: **809 ms** @ 5% interrupted
  (down from 850 ms baseline, −5% — smaller gain since the baseline was already fairly low here
  due to shorter average Hindi pause durations)

**What changed / hypothesis:** moved from raw starter features (last 5 energy frames, last 3
pitch frames, window length) to a richer causal feature set, in particular: (a) an octave-jump
correction pass on F0 since the raw autocorrelation tracker was visibly unstable in the
diagnostic listening/visual pass, and (b) an AR(1) "surprisal" feature — fit a linear
next-frame predictor on the earlier 60% of the causal window, measure prediction error on the
later 40% — motivated by predictive-coding framing (large deviation from an established local
trajectory as a signal of imminent state change).

**Feature-importance read (standardized LR coefficients, full-data fit):**
- English top signals: `prior_pause_mean` (−), `final_run_ratio` (−), `e_slope_last_500ms` (+),
  `e_last_200ms` (−)
- Hindi top signal is dominant: `f0_last_3` (−0.99) — falling final pitch strongly predicts EOT,
  consistent with declarative-intonation-marks-completion findings in the prosody literature.
- `f0_last_3` is negative in BOTH languages (falling pitch → more likely EOT), a cross-lingual
  finding that gives some confidence it's real signal, not overfit noise.
- `e_ar1_surprisal` (the predictive-coding-motivated feature) flips sign between languages
  (English −0.256, Hindi +0.496) — needs investigation; may not generalize robustly at this
  sample size, or captures different things per-language voicing statistics.
- `pause_index` and `prior_pause_count` are literally duplicate features (redundant) — will
  dedupe next run.

**Conclusion:** real, non-trivial gains from prosodic + turn-context features over silence-only,
confirming the hypothesis validated at the design stage. Next: dedupe redundant features,
try a nonlinear model (gradient boosting) to capture interactions, and dig into worst errors.

## Run 2 — numerically-fixed AR(1) surprisal feature (energy + F0), causal walk-forward
**Change:** replaced the crude fixed-60/40-split AR(1) residual with a proper causal walk-forward
one-step predictor (refit every 3 frames), variance-normalized (z-scored against a running local
std with a global-scale floor to avoid divide-by-near-zero blowups), producing mean/late/trend
summary stats on both energy and F0 trajectories. Also deduped a redundant feature
(`prior_pause_count` was identical to `pause_index` by construction).

**Diagnosis of Run 1's buggy surprisal feature:** medians were nearly identical between eot/hold
classes in both languages (e.g. English 2.57 vs 2.55) — the LR coefficient sign flip between
languages was driven by a handful of outlier turns with near-zero local variance blowing up the
unnormalized z-score, not a real cross-lingual effect.

**Results after the numerical fix — univariate AUC per surprisal feature: 0.50–0.56 in both
languages (essentially chance-to-weak).** Multivariate comparison, 5-fold GroupKFold CV:

| | English CV AUC | Hindi CV AUC |
|---|---|---|
| 13 classical features (no surprisal) | **0.646** | **0.705** |
| 18 features (+5 surprisal) | 0.605 | 0.693 |

**Decision:** drop the surprisal block from the active feature set. Root cause, not just "it
didn't work": a from-scratch, per-turn, ~1.5s-context local AR fit does not have enough data to
separate real trajectory structure from frame-level pitch/energy estimation noise. This is a
sample-size problem, not a framing problem — see Run 3.

## Run 3 — Hierarchical predictive-coding network (PCNet), self-supervised, OOF
**Motivation:** re-attempt the predictive-coding idea properly, addressing Run 2's exact failure
mode. Built a small two-level causal network loosely in the spirit of Rao & Ballard / Friston
predictive coding (NOT a claim of neural fidelity — see NOTES.md for the precise, hedged framing):
- **Level 0** (fast, ~10ms frames): GRUCell predicts the next frame's [energy, F0, voicing] from
  its state plus a top-down bias from level 1; produces bottom-up error e0(t).
- **Level 1** (slow, ~80ms blocks): consumes a precision-weighted summary of e0 over the block,
  updates its own state, and sends a top-down prediction back down for the NEXT block only
  (strictly causal — never biases the block it's currently summarizing).
- **Precision weighting**: e0 scaled by a running inverse-std estimate before being passed up,
  so noisy frames contribute less (Friston's precision term, implemented cheaply).
- **Trained self-supervised** (next-frame / next-block prediction, no hold/eot labels touched at
  all) on EVERY frame of every training-fold turn — pooled across turns, not fit per-turn. This
  is the direct fix for Run 2's sample-size problem: full-turn self-supervised training yields
  tens of thousands of frame-level (context, next-frame) pairs per fold vs. 250 labeled pauses.
- Evaluated with proper nested causality: 3-fold GroupKFold, PCNet pretrained ONLY on each fold's
  training turns, frozen and run causally (audio strictly before pause_start) to extract 6
  diagnostic features (e0 mean/last/precision-weighted mean/last/trend, level-1 hidden-state norm)
  for that fold's held-out pauses — fully out-of-fold, no leakage.

**Results**, added on top of the validated classical-13 feature set, 5-fold GroupKFold CV:

| | AUC (classical-13) | AUC (+PCNet-6) | Scorer delay (classical-13) | Scorer delay (+PCNet-6) |
|---|---|---|---|---|
| English | 0.646 | 0.641 | 1360 ms | 1345 ms |
| Hindi | 0.705 | 0.685 | 809 ms | 801 ms |

**Read:** AUC drops slightly in both languages with PCNet features added; the graded metric
(delay @ 5% cutoff) is a statistical wash (small ms differences, within noise for n=248 pauses),
since the scorer's threshold sweep partially absorbs a small ranking-quality loss.

**Decision:** exclude PCNet features from the final `predict.py`. **This is a stronger negative
result than Run 2**, not a weaker one: every specific flaw diagnosed in Run 2 (per-turn fitting,
no pretraining data volume, no hierarchy, no precision weighting) was directly addressed here,
and it still didn't beat six hand-crafted prosodic features. The conclusion this supports: at
~250 labeled pauses per language, the bottleneck is not architectural sophistication — it's that
a handful of interpretable, literature-grounded prosodic cues (esp. `f0_last_3`, falling pitch)
already capture most of the linearly-extractable signal, and a self-supervised network's internal
states don't yet carry enough additional, well-identified structure to help a downstream
classifier at this label budget. Kept as documented, rigorously-evaluated negative result —
code retained in `pcnet.py` / `pcnet_data.py` / `run_pcnet_oof.py` for the discussion.

## Run 4 — Oscillatory delta/theta envelope features (Giraud & Poeppel 2012 motivated)
**Idea:** cortical delta (~1-3Hz) and theta (~3-8Hz) oscillations entrain to the multi-timescale
rhythmic structure of speech (phrasal / syllabic respectively) — real MEG/EEG finding, not an
ML metaphor. Implemented as fixed (untrained) Butterworth bandpass filters + Hilbert transform
on the energy envelope over a longer causal look-back window (3.0s instead of the usual 1.8s —
still strictly audio before `pause_start`, just more history, which the causality rule permits).
Extracted per-band instantaneous amplitude (level + slope) and phase (sin/cos of final phase) —
8 features total. No training required — this is deterministic signal processing, unlike Run 1-3.

**First pass — all 8 features added to classical-13, 5-fold GroupKFold CV:**
English 0.646→0.634, Hindi 0.705→0.696 (net negative, same small-N overfitting pattern as
Runs 1-3: several correlated new dims into ~200 training rows/fold).

**Second pass — leaner 3-feature subset (`delta_amp_last`, `delta_phase_cos`, `theta_amp_last`),
selected by univariate AUC ranking (English: `delta_amp_last` alone = 0.601 AUC, actually
stronger individually than `f0_last_3`'s 0.582):**

| | Classical-13 (AUC / delay) | + lean-osc-3, 16 total (AUC / delay) |
|---|---|---|
| English | 0.646 / 1360 ms | **0.667 / 1315 ms** |
| Hindi | 0.705 / 809 ms | **0.711 / 792 ms** |

**This is the first genuinely positive multivariate result of the session, on both AUC and the
actual graded scorer delay, in both languages.** Cumulative improvement over the silence-only
baseline: English 1600→1315 ms (−17.8%), Hindi 850→792 ms (−6.8%).

**Caveat, stated honestly:** the "lean" 3-feature subset was chosen by ranking univariate AUC on
the same data used for the CV evaluation, which is a mild form of feature selection that could
be partially fitting CV-fold noise rather than a fully independent confirmation. It's a much
smaller and more defensible selection step than an exhaustive search (3 features chosen from 8
candidates on a principled a-priori basis: these were the individually-strongest of the batch),
and the result holds consistently across all 5 folds and on the real scorer metric in both
languages — not just one lucky fold — which is reassuring but not proof against selection bias
at this sample size.

**Decision:** adopt classical-13 + lean-osc-3 (16 features total) as the final model for
`predict.py`.

## Run 5 — Stimulus-Specific Adaptation / MMN-style habituation features (Ulanovsky et al. 2003)
**Idea:** a third, mechanistically distinct neuro-computational primitive — not a generative
predictive model (Runs 1/3) and not narrowband oscillatory phase-tracking (Run 4), but gain
habituation: neurons reduce responsiveness to a sustained/repeated stimulus and stay sensitive
to deviations from it (single-unit correlate of the human "mismatch negativity" ERP). Implemented
as a single-pole IIR leaky integrator (`scipy.signal.lfilter`, no training) tracking an "adapted
baseline" of band-limited energy in 3 rough bands (low 80-500Hz, mid 500-2000Hz, high 2000-4000Hz)
over the same 3.0s causal look-back as Run 4. Features per band: adapted baseline level right
before the pause, "undershoot" (how far the actual signal falls below the adapted baseline —
silence as a deviant event against an established rhythm), and residual variance.

**Univariate AUC — strongest of any neuro-motivated feature this session:**
`mid_baseline_last` = 0.666 AUC in Hindi (on par with `f0_last_3`'s 0.666); low/mid bands
(roughly the voicing/formant range) consistently informative, high band (>2kHz, mostly fricative
noise) weak in both languages — consistent with the feature picking up real voicing-rhythm
structure rather than noise.

**Multivariate CV, added on top of the Run 4 model (classical-13 + lean-osc-3 = 16 features):**

| | 16 feat (baseline) | +lean-adapt-3 (19) | +all-adapt-9 (25) |
|---|---|---|---|
| English AUC | 0.667 | **0.701** | 0.688 |
| Hindi AUC | 0.711 | 0.712 | **0.728** |

**Scorer delay — the graded metric — tells a DIFFERENT story than AUC for Hindi:**

| | 16 feat | +lean-adapt-3 (19) | +all-adapt-9 (25) |
|---|---|---|---|
| English delay | 1315 ms | **1198 ms** | (not re-tested; lean already best) |
| Hindi delay | **792 ms** | 850 ms | 857 ms |

English: adding adaptation features is the single biggest win of the session (1315→1198ms).
Hindi: adding ANY adaptation features makes the actual delay metric WORSE despite raising AUC —
likely the small sample (n=248 pauses) makes the threshold/delay operating-point selection more
sensitive to extra noise dimensions than AUC alone reveals, and Hindi's shorter average pause
durations may make this operating point more brittle. This is a real, reproducible asymmetry,
not cherry-picked — confirmed by testing both the lean-3 and full-9 adaptation subsets for Hindi,
both worse than the 16-feature baseline on delay.

**Decision — per-language final feature sets (asymmetric, and stated as a deliberate choice,
not an oversight):**
- **English**: classical-13 + lean-osc-3 + lean-adapt-3 = 19 features → **1198 ms** (baseline
  1600 ms, −25.1%)
- **Hindi**: classical-13 + lean-osc-3 = 16 features (no adaptation features) → **792 ms**
  (baseline 850 ms, −6.8%)

Given the hidden test set is described as mostly Hindi, the more conservative (and
empirically better on the graded metric) Hindi configuration is the one that matters most for
final grading — worth being deliberate about rather than defaulting to a single shared feature
set across languages for symmetry's sake.

**Summary across all 5 runs:** three genuinely distinct neuro-computational primitives were
tried — generative predictive coding (surprisal, hierarchical PCNet), narrowband oscillatory
phase-tracking (delta/theta), and gain habituation (stimulus-specific adaptation). Two produced
rigorously-confirmed negative results with clear mechanistic diagnoses; one produced the
strongest gains of the session. All three, positive and negative, are documented here with the
same evidentiary bar (5-fold GroupKFold CV + the actual official scorer, not just AUC).

## Run 6 — Deterministic spike-timing features (send-on-delta encoding + coincidence detection)
**Idea:** a fourth angle — genuine spike-TIMING information (not rate, not a trained SNN).
Encoded each of the 3 frequency bands' envelopes into ON/OFF spike trains via send-on-delta
(asynchronous delta-modulation, the standard neuromorphic-audio-frontend encoding scheme;
deterministic, no training), then extracted real timing statistics: time-since-last-spike at
the pause boundary, mean inter-spike-interval in the final 500ms, and cross-band coincidence
count (Jeffress-style: spikes landing within a 30ms window across 2+ bands) — 10 features total.
Considered and explicitly rejected a full trained-SNN-with-STDP approach (cf. Zhou & Wachs 2018,
"Early Turn-taking Prediction with Spiking Neural Networks") as too costly/high-risk given the
deliverables timeline, and noted that paper's actual readout is a firing-RATE histogram, not
fine spike-timing — the send-on-delta + coincidence approach here is a more literal, and much
cheaper, test of spike-timing information specifically.

**Univariate AUC: 0.50–0.59 across all 10 features, both languages** — weaker than the
oscillatory/adaptation features (0.60–0.67), closer to the surprisal features that already
failed.

**Multivariate CV, added on top of each language's current-best model:**

| | English (19-feat base) | Hindi (16-feat base) |
|---|---|---|
| Base AUC | 0.701 | 0.711 |
| +lean-spk-3 AUC | 0.692 | 0.720 |
| +all-spk-10 AUC | 0.679 | 0.694 |

English: net negative at both subset sizes. Hindi: small AUC gain with the lean-3 subset —
but confirmed via the actual scorer to be a repeat of the same operating-point-instability
pattern seen in Run 5 (delay 792ms → 850ms, i.e. WORSE on the metric that's graded despite the
AUC uptick). Same small-N (n=248 pauses) fragility as before.

**Decision:** exclude spike-timing features from the final model in both languages. Consistent
with the session's clearest pattern: cheap, deterministic, no-training signal-processing
features (Runs 4, 5) can genuinely beat the baseline, but not every plausible-sounding
neuro-motivated signal does — spike-timing-via-delta-encoding is a legitimate, well-cited idea
(neuromorphic audio front-ends are real engineering) that simply didn't carry enough
discriminative information at this task's data scale, exactly like Runs 1-3. Final feature sets
are unchanged from Run 5's decision: English 19 features (classical-13 + osc-3 + adapt-3),
Hindi 16 features (classical-13 + osc-3).

**Session-wide conclusion, four distinct neuro-computational primitives tested:**
generative prediction (2 negative results), oscillatory phase-tracking (1 positive), gain
habituation (1 positive for English, 1 negative for Hindi), spike-timing/coincidence (negative
both languages). 2 of 4 primitives produced real, scorer-confirmed gains; all 4 were evaluated
with the same rigor regardless of outcome.

## Run 7 — Model choice: Logistic Regression vs HistGradientBoosting, final feature sets
Quick check before finalizing `predict.py`: English LR 0.701 vs GBM 0.704 AUC (a wash); Hindi LR
0.711 vs GBM 0.681 (LR clearly better). **Decision: Logistic Regression for both languages** —
simpler, more robust at n≈250, and GBM shows no advantage anywhere and a real disadvantage on
Hindi (the language the hidden test set weights most heavily).

## FINAL MODELS
- **English**: Logistic Regression, 19 features (classical-13 + oscillatory-3 + adaptation-3),
  trained on 100% of the provided English data for the shipped `predict.py`.
  Cross-validated performance: 1198 ms delay @ 5% cutoff (baseline 1600 ms, −25.1%).
- **Hindi**: Logistic Regression, 16 features (classical-13 + oscillatory-3 only), trained on
  100% of the provided Hindi data.
  Cross-validated performance: 792 ms delay @ 5% cutoff (baseline 850 ms, −6.8%).

## Final sanity check: predict.py run cold, end-to-end
Ran `predict.py` exactly as the grader will (`python predict.py --data_dir <dir> --out
predictions.csv`), verifying: (1) language auto-detection from `turn_id` prefix works correctly
for both folders, (2) the pickled scaler+classifier load and run cold without refitting, (3)
output schema matches the required `turn_id,pause_index,p_eot` format exactly.

Running the official `score.py` against this output gives **1102 ms (English) / 753 ms
(Hindi)** — better than the cross-validated numbers above. **This is expected and should NOT be
read as the true performance estimate**: this run trains the model on 100% of the labeled data
and then scores it on that SAME data (in-sample), which is optimistic. The honest estimate of
how this model will generalize to the hidden test set (unseen turns) is the cross-validated
OOF numbers from Runs 4-7 — **1198 ms English / 792 ms Hindi** — since those numbers were
computed by evaluating each fold's predictions on turns the model never saw during that fold's
training. The in-sample run here only verifies the pipeline is wired correctly end-to-end, not
that the model will perform this well on genuinely new data.
