# Storm-Time: physics-structured neural forecasting of geomagnetic storms (Dst, 1-12 h ahead)

CSCI 5122 neural networks class project. Real data only (NASA OMNI2 hourly + WDC Kyoto Dst, 1995-2026); no synthetic data in project code or results.
Website: open `site/index.html` (built by `python tools/build_site.py`).

## Question and design
Can the next 12 h of Dst be forecast from the previous 96 h of solar-wind data, and does a ring-current physics core (exact one-hour Burton map with learned injection, decay and driver kernel) help compared with MLP / LSTM / TCN black boxes and an ensemble?
Pre-registered hypotheses H1-H4 and primary endpoints are in `PROTOCOL.md` (Amendment 1 + addendum). Dev pool = 1995-2020 (final labels). 2021-2025 (test) and 2026 (extra) are hash-locked in `results/test_lock.json` and touched once, by `tools/evaluate_test.py`.

## Layout
- `src/stormtime/` data, features, events, splits, baselines, metrics, `burton_map.py`, `oof.py`, `onset.py`, `conformal.py`; `nn/` (torch models and trainer)
- `notebooks/` 01 acquire, 02 clean/EDA, 03 splits+baselines, 04 empirical Burton map, 04b diagnostics, 04c identification ladder
- `tools/` run_cv, stack, event_metrics, event_metrics_onset, onset_sweep, run_conformal, run_extreme, gc_report, evaluate_test, preflight, make_diagrams, make_figs_data, make_results_md, build_site
- `results/`, `figures/`, `site/`, `tests/`

## Reproduce (Windows cmd, repo root)
```
python -m venv .venv && .venv\Scripts\activate && python -m pip install -r requirements.txt
python -m pytest tests -q
jupyter nbconvert --execute notebooks/01_acquire_omni.ipynb notebooks/02_clean_eda.ipynb      (or run in VS Code)
python tools/run_cv.py --model tcn --seeds 0,1,2        # also mlp, lstm (--seeds 0,1), ude, ude --resid --tag ude_hybrid
python tools/run_cv.py --model ude --zero-only --tag ude_zero --seeds 0,1,2
python tools/run_cv.py --summarize ; python tools/stack.py ; python tools/gc_report.py
python tools/event_metrics.py ; python tools/event_metrics_onset.py ; python tools/onset_sweep.py ; python tools/run_conformal.py
python tools/run_extreme.py --models tcn,ude,ude_hybrid --seeds 0,1,2 ; python tools/run_extreme.py --models ude_lintail --seeds 0,1,2
python tools/evaluate_test.py --dry-run ; python tools/preflight.py ; python tools/evaluate_test.py     # the real run happens exactly once
python tools/make_diagrams.py ; python tools/make_figs_data.py ; python tools/make_results_md.py ; python tools/build_site.py
```
Data: raw `data/raw/omni2_YYYY.dat` (SPDF), clean `data/clean/omni_hourly_clean.parquet`. Deviations from the original plan (3 seeds, stride-2 histories, no Optuna) are logged in the PROTOCOL addendum.
