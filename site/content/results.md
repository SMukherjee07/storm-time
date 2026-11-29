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

## Held-out test, 2021-2025 (single run)

{{table:results/site_tables/test_p1.csv}}

Primary endpoint 1 (storm-hour RMSE, stack minus persistence, negative is better; brackets are 95% month-cluster intervals): h=3: -7.8 nT [-9.2, -6.4]; h=6: -12.1 nT [-14.3, -10.2]; h=12: -15.2 nT [-18.9, -12.1].

{{table:results/site_tables/test_p2.csv}}

Primary endpoint 2: true skill statistic (hit rate minus false-alarm rate) for hours at or below -100 nT, 6 hours ahead. Hourly exceedance scores mostly reward storms already in progress, so the onset table below is the stricter test.

{{table:results/site_tables/test_onset.csv}}

Deepest hour in the test period: -406 nT; deepest hour in the development pool: -422 nT. No test storm exceeded the deepest training storm, so the test does not probe extrapolation.

Label-version check (storm RMSE at 6 h): 2021-22: persistence 37.5, stack 22.6 nT (n=16,932); 2023-25: persistence 46.9, stack 35.0 nT (n=25,488). Test labels are provisional Kyoto values and may be revised.

{{table:results/site_tables/test_conformal.csv}}

![Four-class confusion matrices on the 2021-2025 test period, 6 h ahead](figures/test_confusion_h6.png)

![Four-class confusion matrices on the 2021-2025 test period, 12 h ahead](figures/test_confusion_h12.png)

## Extrapolation to unseen extreme storms

{{table:results/site_tables/extreme.csv}}

All events at or below -150 nT (plus a 72-hour margin) were removed from training; models were then scored on exactly those events. 'deep' columns score hours at or below -100 nT.
