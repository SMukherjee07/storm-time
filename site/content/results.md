## Setup recap

All numbers on this tab are copied from files in the results folder by tools/make_results_md.py. Development results come from five-fold blocked cross-validation over 1995-2020 (out-of-fold predictions, 72-hour embargo), so no forecast was made by a model that saw its own year. Held-out test results come from 2021-2025 and were produced once by tools/evaluate_test.py with a frozen model set, frozen stacking weights and frozen conformal state.

## Development: forecast error by model (out-of-fold, nT)

{{table:results/site_tables/dev_rmse.csv}}

Storm columns score only hours where the observed Dst was at or below -50 nT. The oracle and frozen-driver physics variants are diagnostics and are left out of this table; they appear in the information-gap analysis.

## Development: how much of the driver-information gap each model closes

{{table:results/site_tables/dev_gc_zero.csv}}

The coefficient is (RMSE with no future driving minus RMSE of the model) divided by (RMSE with no future driving minus RMSE with the true future driving). Zero means no better than pure recovery; one means as good as knowing the true future solar wind. Brackets are 95% month-cluster bootstrap intervals; one-hour-ahead values are omitted because the denominator is tiny there.

## Development: forecasting storm onset

{{table:results/site_tables/dev_onset_auc.csv}}

Only hours that are not yet in a storm are scored, so persistence has no skill by construction. AUC is the area under the detection-versus-false-alarm curve over all forecast thresholds, which compares models fairly even when their thresholds differ.

![ROC curves for storm onset from non-storm origins (development out-of-fold)](figures/onset_roc.png)

![Four-class confusion matrices, 6 h ahead (development out-of-fold)](figures/confusion_h6.png)

![Four-class confusion matrices, 12 h ahead (development out-of-fold)](figures/confusion_h12.png)

## Development: uncertainty (adaptive conformal intervals, 90% target)

{{table:results/site_tables/dev_conformal.csv}}

Coverage is on target overall and within each predicted-storm class, but it falls short for hours that turn out to be storms, because every model tends to forecast storms too shallow and the interval is centred on that forecast. We report this limitation rather than hide it.

![A 6-hour-ahead forecast with its conformal interval through the deepest development storm](figures/conformal_storm_h6.png)
