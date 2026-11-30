# Post-test addendum: TCN sensitivity and website evidence

Recorded for the website update on 2026-11-29 (America/Denver). The supplied console output does not contain execution timestamps; the exact run date is not independently established here.

- TCN sensitivity variants: learning rate 5e-4, learning rate 5e-3, and stride 1; development folds 0, 2, 4; seed 0. Comparisons use matching folds and seed, with 95% calendar-month cluster intervals.
- These runs occurred after the test evaluation, according to the supplied sequence and accompanying account. They are exploratory and informational. They did not select, refit, or replace any reported final test model, stack weights, or uncertainty state.
- Eighteen comparisons are displayed. No multiplicity adjustment is documented in the supplied results. One seed does not quantify initialization variability; three folds do not cover the full five-fold design.
- The website transcribes the supplied test summary and sensitivity output. It computes no new paired test contrasts and does not retrain models. The original P1 paired intervals remain the basis of the supported storm-error claim.
- A paired stack-versus-persistence TSS interval, test onset AUC, and completed H2/H4 extreme-model comparisons were not supplied for this update. They remain pending. If test_contrasts.py is later run on saved test predictions, record that separately as post-hoc exploratory reanalysis; do not describe it as a fresh untouched test.
- P2's implemented hourly exceedance score differs from the original event-level endpoint. The website retains that deviation.

Transcribed results: experience/public/data/hp_sensitivity.csv. Evidence provenance: experience/public/data/evidence_notes.txt.
