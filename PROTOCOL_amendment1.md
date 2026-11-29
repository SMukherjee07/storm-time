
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
