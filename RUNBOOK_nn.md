# Runbook — neural models + blocked CV (Windows cmd, repo root, .venv active)

## 0. Install + check (once)
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pytest tests -q                      # expect 19 passed (needs torch for the 7 nn tests)
    python tools/run_cv.py --model mlp --folds 0 --fast      # ~1 min smoke test, writes results/cv_folds.json (balanced year blocks)
    del /q results\cv\mlp\*                         # remove the smoke output

## 1. Real runs (each is resumable: existing .npz files are skipped). Use one cmd window per line if you have the cores.
    python tools/run_cv.py --model ude  --seeds 0,1,2                     # physics (kernel+tau+Q+offset) + frozen/damped/oracle + coupled driver model
    python tools/run_cv.py --model ude  --seeds 0,1,2 --resid --tag ude_hybrid   # + neural residual head
    python tools/run_cv.py --model mlp  --seeds 0,1,2
    python tools/run_cv.py --model tcn  --seeds 0,1,2
    python tools/run_cv.py --model lstm --seeds 0,1
Ablations (cheap, physics only): `--no-tau --tag ude_qonly` (tau frozen at OM2000 warm start), `--tail linear --tag ude_lintail` (H4).
Outputs: results/cv/<tag>/<model>_f<fold>_s<seed>.npz (OOF predictions + provenance), log files alongside.

## 2. Summary (pooled OOF over all folds, seed-averaged, month-cluster bootstrap CIs, GC)
    python tools/run_cv.py --summarize        # -> results/cv_summary.csv / .json
Paste the printed table + GC lines back.

## 3. Notes
- Only the dev pool 1995-2020 is loaded; rows >= 2021 are hashed against results/test_lock.json (raises on mismatch).
- Folds: 5 year-blocks balanced by storm counts; 72 h embargo; whole span [i-95,i+12] inside one set; inner early-stopping years held out per fold.
- All models predict Dst(i+1..i+12). Black boxes: Dst_i + 50*net(window). UDE: exact-map ODE with learned driver kernel (lags -3..+1), monotone Q(u)<=0, tau(u), quiet offset delta; oracle mode = diagnostic only.
- LSTM/TCN/driver use history stride 2 (48 steps over 96 h) for speed; `--stride 1` for full resolution.

## 4. After the CV runs (analysis of saved out-of-fold predictions; seconds, no training)
    python tools/stack.py            # leave-fold-out NNLS stack of tcn/lstm/mlp/coupled models -> results/stack_weights.json
    python tools/event_metrics.py    # POD/FAR/CSI/TSS (-50, -100), dev-tuned thresholds, 4-class confusion matrices -> figures/confusion_h6.png, h12.png

## 5. Extreme-storm experiment (H2/H4; trains once per model, ~1 CV-fold of compute each)
    python tools/run_extreme.py --models tcn,ude,ude_hybrid --seeds 0,1,2
    python tools/run_extreme.py --models ude_lintail --seeds 0,1,2      # H4: linear tail (compare with 'ude' free tail)
