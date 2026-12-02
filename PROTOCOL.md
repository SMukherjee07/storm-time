# Locked experimental protocol (v1, written before any model result)

Changes after this point must be logged in the "Amendments" section with a date and reason.

## 1. Question
Can a neural network constrained by a simple model of Earth's storm-time magnetic response
(Burton-type ring-current equation) predict storm strength more reliably than networks that
learn from historical patterns alone, especially for storms unlike those seen in training?

## 2. Data and availability rule
- Source: NASA OMNI2 hourly, annual files 1995-2026, snapshot with SHA-256 manifest.
- OMNI hour label h is the average over [h, h+1). A record is usable only at t_avail = t_start + 1 h.
- A forecast origin i is the last COMPLETED record. Horizon h targets the Dst record i+h.
- This is **retrospective forecasting under a stated availability assumption**, not a live warning system.
- Dst label tiers (final / provisional / quick-look) are read from the saved OMNIWeb documentation
  snapshot and stored per row as `label_version`.

## 3. Splits (chronological, UTC hour-start, inclusive)
| split | from | to | use |
|---|---|---|---|
| train | 1995-01-01 | 2015-12-31 | fit parameters |
| val | 2016-01-01 | 2018-12-31 | hyperparameters, early stopping, stacker out-of-fold folds |
| calib | 2019-01-01 | 2020-12-31 | conformal calibration only |
| test | 2021-01-01 | 2025-12-31 | final evaluation, touched once |
| extra | 2026-01-01 | latest | optional partial-year check |

Purge: an origin is kept only if its whole span [i-96+1, i+12] lies inside ONE split
(L = 96 h max lookback, H = 12 h max horizon). Code: `splits.make_sample_index`.
`splits.get_split(..., "test")` raises unless `allow_test=True` (final notebook only).

## 4. Targets and horizons
Primary endpoint: Dst(t+3 h). Secondary: 1, 6, 12 h.
Classes (regression-derived, nT): quiet > -30; weak (-50, -30]; moderate (-100, -50]; intense <= -100.

## 5. Inputs (identical information for every model)
Completed-hour history of: |B|, By_GSM, Bz_GSM, density, speed, pressure, temperature, Dst,
plus missing-value masks and time-since-valid. Derived: VBs, Newell coupling, sqrt(P), Dst*.
Causal imputation only (forward fill <= 3 h, never backward); the target is never imputed.
Values are flagged, never deleted, for being extreme.

## 6. Pressure and physics conventions
Dst* = Dst - b*sqrt(Pdyn) + c (constants VERIFY in `config.py`). Forecast mode converts back with the
last observed pressure (persistence). Oracle-input runs are labelled **diagnostic** everywhere.
Hybrid state update: D*(t+dt) = D* exp(-dt/tau) + Q tau (1 - exp(-dt/tau)).

## 7. Extreme-storm experiment (rule fixed before results)
Event = contiguous hours with Dst <= threshold, episodes merged if separated by < 24 h.
Held-out training events (threshold chosen from event counts in train; recorded in
`results/protocol_choices.json`): every training window whose input span or target overlaps
an event +/- 72 h is removed; the continuous time index is preserved.
"Stronger than anything in training" is claimed only if test-event minima actually exceed the training minima.

## 8. Evaluation
RMSE, MAE, r, MSE-skill vs persistence (per horizon), quiet vs storm errors, 4-class confusion matrix,
event detection (POD, FAR, CSI at -50 and -100 nT; predicted/observed episodes match if they overlap within +/-6 h),
event peak-magnitude and peak-timing error, parameter counts, training time.
Uncertainty: paired event bootstrap for event metrics, 7-day block bootstrap for hourly metrics,
observed conformal coverage reported overall and during storms (no nominal-coverage promise).

## 9. Model selection
Fixed configurations first; then a declared Optuna budget (about 30 trials per shortlisted model) on `val` only.
Seeds: 5 for finalists. Final refit on train+val, then one evaluation on test.
Stacker: ridge on rolling-origin out-of-fold predictions, preprocessing fitted inside each fold;
compared with the simple average and the best single model.

## Amendments
(none yet)


---
## Amendment 1 — 2026-11-27 (before any model training; test and 2026 blocks untouched)

### A1.1 Why
Notebook 03 showed the original split cannot support storm-conditional inference: val 2016–18 has 6 events ≤ −100 nT (deepest −176), calib 2019–20 has 12 events ≤ −50 and none ≤ −100. Tuning/selection on val is therefore noisy, and conformal storm-conditional coverage is unestimable on calib. Also the "val" tables in notebook 03 were inspected (baseline RMSEs), so val is **exploratory-development data**, not a clean holdout; this is disclosed here and in the paper.

### A1.2 Changes
| # | Was | Now |
|---|---|---|
| a | tune/select on val 2016–18 | **event-grouped blocked CV on the development pool** |
| b | calibrate conformal on calib 2019–20 | **ACI on the out-of-fold (OOF) residual stream** + Mondrian (by predicted class) |
| c | dev = train+val (1995–2018) | **dev pool = 1995–2020** (all final-label years). Calib 2019–20 was never used for fitting or selection, so it joins dev. *(Revert to 1995–2018 if you object; nothing downstream depends on it.)* |
| d | point CIs ad hoc | event/month-**cluster bootstrap** CIs on every reported metric |
| e | — | provenance stamp on every results file; test-lock hash; deviations log |
**Unchanged:** test = 2021–25 (provisional labels) and extra = 2026 stay locked; purge rule (whole span [i−95, i+12] in one set); classes; horizons 1–12 h; L = 96, H = 12; real data only.

### A1.3 Blocked CV (selection, tuning, stacking, conformal)
- Groups = calendar years of the dev pool. **K = 5 folds**, years assigned by greedy balancing of counts of Dst ≤ −50 and ≤ −100 events (fixed seed, saved to `results/cv_folds.json`). Every fold must contain ≥ 15 events ≤ −50 and ≥ 3 ≤ −100, else re-balance.
- **Embargo:** drop training origins whose span [i−95, i+12] comes within 72 h of any validation-year boundary; no event neighbourhood (±72 h of an event minimum, events merged < 24 h) may straddle a fold boundary.
- Caveat stated up front: folds are not strictly forward-in-time (solar-cycle drift). Mitigations: (i) the locked test is strictly forward; (ii) forward-chaining CV reported as a **sensitivity analysis** for the final model family only.
- Hyperparameters: Optuna (seeded TPE), objective = mean OOF storm-weighted Huber over 3 of the 5 folds; final OOF predictions use all 5 folds with the selected setting; epoch count = median best epoch; final test models are refit on the full dev pool.
- Stacking: ridge (non-negative weights) fitted on the pooled OOF predictions; compared with the simple average. Stack evaluated **only** on test.
- **Seeds:** 5 seeds per NN configuration; report mean ± SD; paired comparisons use seed-averaged predictions.

### A1.4 Conformal / uncertainty
Split-conformal scores from the OOF residual stream sorted by time; **adaptive conformal inference** α_{t+1} = α_t + γ(α − err_t) (γ ∈ {0.005, 0.01, 0.02} chosen on OOF); Mondrian groups by predicted intensity (Dst̂ ≤ −50 vs > −50). Report marginal and storm coverage with cluster-bootstrap CIs, plus interval width. Claim storm-conditional coverage only if the bootstrap CI contains the nominal level.

### A1.5 Pre-registered hypotheses and decision rules
Primary endpoints (test 2021–25, evaluated once): **P1** storm-hour RMSE (target Dst ≤ −50) at h = 3, 6, 12; **P2** event TSS at −100 nT, h = 6. Everything else is secondary/exploratory and labelled so.
| H | Quantity | Test | Supported if |
|---|---|---|---|
| H1 | GC(h) = (RMSE_frozen − RMSE_coupled)/(RMSE_frozen − RMSE_oracle) | month-cluster bootstrap, 95% CI | GC_NN-driver CI lies above GC_damped-persistence CI at ≥ 1 of h = 6, 12 |
| H2 | storm-hour RMSE, hybrid vs best black box (LSTM/TCN) on (a) 31 held-out events ≤ −150 (train-excluded) and (b) locked-test events | paired event-cluster bootstrap of loss difference | CI of (black-box − hybrid) > 0 in (a); (b) reported as confirmatory only if test minima exceed training minima |
| H3 | τ(v) identifiability | notebook 04: relative CI width of τ per VBs bin, profile likelihood later | CI width rises monotonically-ish with VBs and exceeds 50% in the top bin(s) |
| H4 | linear- vs saturating-tail Q on held-out extremes | paired event bootstrap | CI excludes 0; otherwise "no evidence of saturation" |
Multiplicity: Holm over {H1…H4} at family level 0.05; secondary results are reported with unadjusted CIs and flagged.
**Pre-registered null-result policy:** if a hypothesis is not supported it is reported as such, with the effect size and CI.

### A1.6 Baselines every learned model must beat (reported with CIs)
persistence; climatology; constant-τ Burton (train fit); OM2000 (constants verified against the paper); **damped-persistence driver** (T fit on train); empirical binned map (notebook 04). A learned component is only credited with what it adds over these.

### A1.7 Integrity
- **Test lock:** `results/test_lock.json` stores SHA-256 of the labels/drivers for rows ≥ 2021, written by notebook 04 before anything else; every notebook re-verifies it and raises on mismatch. A legitimate OMNI re-download (provisional → final revision) requires a logged deviation and a new lock.
- **One shot:** a single script `evaluate_test.py` (to be written Tue) is the only code path with `allow_test=True`; each invocation appends to `results/test_access_log.csv` (UTC, git SHA, purpose). More than one invocation is a deviation.
- **Provenance:** each results file carries git SHA (+dirty flag), data-file SHA-256, seeds, package versions (`stormtime.provenance.stamp`).
- **Label-version sensitivity:** report persistence/baseline RMSE for final-label years vs provisional-label years to separate label-revision effects from model effects.
- **Extreme-storm claim:** use the phrase "stronger than training" only if test-period minima exceed training minima; otherwise "held-out extremes".

### A1.8 Scientific notes from verification (2026-11-27)
- OM2000 constants (b = 7.26, c = 11, Q = −4.4(VBs − 0.49)₊, τ = 2.40·exp(9.74/(4.69 + VBs))) confirmed; the "VERIFY" flags in `config.py` can be cleared. OM2000 states its fit applies to Dst > −150 nT, which coincides with `EXTREME_THRESHOLD = −150`: H2/H4 therefore probe the regime outside the reference model's calibration.
- OM2000 implies τ(0) = 19.15 h. Notebook-03's τ = 16.25 h is a quiet-time-weighted constant consistent with this; the "~8 h" literature value is Burton-1975's storm-time constant. Correct this in `DATA_CARD.md`/website text.

### A1.9 Deviations log
| date | what | why | impact |
|---|---|---|---|
| 2026-11-27 | Amendment 1 | storm-poor val/calib | none on test |


### A1.10 Implementation notes and deviations (2026-11-27, after notebooks 04/04b/04c)
- **Added baselines:** zero-driver (pure recovery; no future driving) alongside frozen and damped-persistence. GC is reported against **both** frozen and zero-driver references, since frozen is a straw man at h >= 6.
- **Physics-model structure fixed from 04c** (not tuned on any hold-out): learned driver kernel over lags -3..+1 (M1 beat M0 by 9.6% MSE, CI excludes 0), learnable quiet-time offset (M1 delta = +5.7 nT [4.6, 6.9]). State-dependent tau(D*) is **not** in the core model (M3 gain 0.1%, a2 CI includes 0) and is an ablation only. The 04c second-timescale effect (phi2, +5.7% MSE) is handled by the optional neural residual head (`--resid`), not by a second reservoir.
- **Deviations (compute-driven):** 3 seeds (MLP/TCN/UDE) and 2 seeds (LSTM) instead of 5; LSTM/TCN/driver use 48-step (stride-2) histories; 60k random training samples per epoch; no Optuna on LSTM (fixed config). Each is logged here; the paper reports them.
- **Known limitations:** forecast-mode pressure is frozen at the origin; the coupled model fine-tunes only the driver forecaster (physics frozen); the 04c kernel coefficients are conditional on D*_t and are not an impulse response (simulate the fitted model for that).

### Addendum 2 (2026-11-29, before any test access)
- **Correction:** no Optuna search had been run for any model as of this date; all reported models use fixed configurations. Any later search will be logged here before test access.
- **Final refit:** each final model is refit on the full dev pool (1995-2020) with the same recipe as in cross-validation, including early stopping on two held-out inner years, instead of a fixed median best epoch. Model families whose frozen stack weight is below 0.001 (the MLP, as of this date) are not refit for the test.
- **Exploratory, not pre-registered:** onset-conditioned scores, threshold-free ROC/AUC, peak depth and timing errors, and adaptive conformal intervals were designed after development results were seen.
- **Test access control:** tools/evaluate_test.py is the only code path that loads 2021 and later. Its fit stage runs once and is logged in results/test_access_log.csv.

## Addendum 3 (2026-12-01): post-test analyses
- The one-shot test fit was run once and logged in results/test_access_log.csv; it has not been rerun.
- Hyper-parameter variant runs (TCN, folds 0,2,4, seed 0: lr 5e-4, lr 5e-3, stride 1) were run AFTER the test fit. They are informational only, did not change any reported model, and are excluded from the stack.
- Paired contrasts (RMSE, TSS, onset AUC, peak depth/timing) computed on test predictions were designed after seeing dev and test point estimates. They are post hoc and exploratory and are labelled as such wherever reported.
- P1 and P2 and the Holm-corrected H1-H4 family remain as pre-registered. No pre-registered endpoint, split, or stack rule was changed.
