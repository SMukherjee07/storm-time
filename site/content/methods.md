## Research questions and hypotheses

Our question is how far the next 12 hours of the Dst index can be forecast from the previous 96 hours of solar-wind and magnetic data, and whether building the ring-current physics into a neural network helps. We wrote four hypotheses down before touching the test years. H1: most of the error that remains comes from not knowing the future solar wind, which we measure with an information-gap coefficient. H2: the physics-structured model holds up better than black boxes on storms stronger than any it was trained on. H3: the decay time of the ring current cannot be measured precisely when the driving is strong. H4: the injection of energy saturates at high driving. Two primary scores were fixed in advance: storm-hour error at 3, 6 and 12 hours ahead, and a true skill statistic for hours at or below minus 100 nanoteslas at 6 hours. Null results are reported with the same weight as positive ones.

## Baselines and black-box neural networks

Persistence simply repeats the latest Dst and is surprisingly hard to beat at short range. The multilayer perceptron (MLP) flattens the 96-hour window into one long vector and passes it through two hidden layers. The LSTM is written from its equations in our own code: input, forget and output gates decide what a 64-unit memory keeps from each of 48 time steps. The temporal convolutional network (TCN) slides small filters over the history with growing gaps between taps, so five residual blocks see 126 hours while never looking at the future. All three predict the change from the latest Dst rather than Dst itself, so they start from persistence and only have to learn the correction.

![MLP architecture](figures/arch_mlp.png)

![LSTM architecture](figures/arch_lstm.png)

![TCN architecture](figures/arch_tcn.png)

## The physics-structured model

The core is the ring-current rule in its exact one-hour form: the next value equals a fraction a of the current value plus an injection term, where a depends on the decay time. Three pieces are learned from data: a small spread of weights over five lags that turns the raw driver into an effective driver, an injection curve that is forced to be monotone and never positive, and a decay-time curve bounded between 1.5 and 40 hours. They start from published empirical curves and are then trained, along with a learnable offset for the quiet-time level. The five-lag choice comes from a data study run before any network was built: letting the driver act over several lags reduced the squared error of the next-hour forecast by about 10% compared with using only the current hour, and dropping the lag that looks one hour ahead cost almost 5%. The forecast is assembled hour by hour and the pressure term is added back at the end.

![Driver kernel estimated directly from the data before any network was built: effect of the driver at each lag on the next-hour pressure-corrected Dst, at three driving levels with 95% intervals. The coefficients are conditional on the current Dst, so the early lags carry opposite-sign corrections and the bars are not an impulse response](figures/04c_kernel.png)

![Physics-structured model architecture](figures/arch_physics.png)

## Using the physics model for real forecasts

The physics core needs future solar-wind values that nobody has at forecast time. We therefore test several ways of supplying them. The oracle feeds the true future (a diagnostic that cannot be used in practice), the frozen version holds the last value, the damped version lets it fade, the zero version assumes no further driving, and the coupled version uses a small learned network, DriverNet, to predict the next 12 hours of driver. DriverNet is first pre-trained on driver prediction and then fine-tuned on the Dst error with the physics frozen. A hybrid variant adds a small residual network on top to correct what the physics misses. The information-gap coefficient is the share of the distance between the no-driving forecast and the oracle forecast that a model closes.

![Coupled model architecture](figures/arch_coupled.png)

## Training, stacking and uncertainty

All networks are trained with the AdamW optimiser and a one-cycle learning-rate schedule on a Huber loss that weights storm windows more heavily, so the models are not rewarded for ignoring rare large events. Each fold and seed trains on random subsamples of 60,000 windows per epoch, and the best epoch is chosen on two held-out inner years. Results are averaged over three seeds (two for the LSTM). The ensemble is a per-horizon non-negative least-squares combination of the MLP, LSTM, TCN, coupled and hybrid models and persistence, and its weights are fitted on out-of-fold predictions only. Uncertainty comes from adaptive conformal inference, which widens or narrows an interval from the recent record of errors and is calibrated separately for each predicted storm class.

## How the models are scored

Errors are reported in nanoteslas, overall and for storm hours only, with 95% intervals from a bootstrap that resamples whole calendar months so that neighbouring hours are not treated as independent. Event scores use hit rate, false-alarm rate and the true skill statistic, and a four-class confusion matrix shows which storm categories get confused. Because hours inside a storm already in progress are easy to forecast, we also score only the origins that are not yet in a storm, where persistence has no skill by construction. We compare models with a threshold-free curve for that onset task, and we report how deep and how well-timed the forecast peaks are.

## What was fixed in advance and what was added later

The hypotheses H1 to H4, the two primary scores, the cross-validation design, the stacking rule and the locked test years are recorded in a written protocol that was committed to GitHub before any test year was touched. Several development choices were made later and are logged as deviations in a protocol addendum: three seeds instead of five, two for the LSTM, and shorter histories for the recurrent and convolutional models. The onset-conditioned scores, the threshold-free curves, the peak depth and timing errors and the conformal-interval analysis were designed after we had seen development results, so we treat them as exploratory. They are reported with the same intervals as everything else, but they are not part of the pre-registered tests. The test years were used once, with models, ensemble weights and conformal state frozen beforehand.
