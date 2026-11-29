## The dataset

We use NASA's OMNI2 hourly data set, downloaded year by year as fixed-width text files (omni2_YYYY.dat) from the NASA Space Physics Data Facility. Each hourly record has 57 fields, including the magnetic field and plasma speed, density and pressure measured by spacecraft near the Sun-Earth line, shifted in time to the front of Earth's magnetic shield. The Dst index in the same records comes from the World Data Center for Geomagnetism in Kyoto. Our snapshot was taken on 27 November 2026 and holds 280,512 hourly rows from 1995 to 2026. The data are real measurements and none of them are synthetic or simulated. The Dst values are labelled by Kyoto as final up to 2020, provisional from 2021 to September 2026 and quick-look after that, which matters for how we test (see below).

{{links}}

## Cleaning, and why

The raw files keep all 57 fields untouched. Our cleaning step reads the fixed-width format, converts the documented fill values (such as 999.9 and 9999) into proper missing values, builds a real timestamp from the year, day and hour, and checks that every year has exactly the expected number of hours. We keep 23 columns that are relevant to the ring current and drop the rest. Spacecraft data have gaps, so gaps of up to three hours in the solar-wind inputs are filled by carrying the last measured value forward, which uses only the past and never the future, and longer gaps stay missing. A mask and an age column record which values were filled, and the Dst index we want to forecast is never filled. Extreme values are flagged but never deleted, because the rare extremes are exactly the storms we care about. We compared filling limits of 0, 3 and 6 hours and checked that the rule does not remove storm hours more often than quiet hours; the comparison is shown in the table below. As a sanity check, the deepest hours in our table match well-known storms, for example about minus 422 nanoteslas in November 2003 and minus 387 in March 2001.

{{table:results/imputation_policies.csv}}

![How long the gaps in Dst, solar-wind speed and the north-south magnetic field are, in hours](figures/02_gap_lengths.png)

![Missing data by variable and year in the cleaned table](figures/fig_missing_by_year.png)

## Features built from physics

Dynamic pressure pushes on Earth's magnetic field and shifts Dst even when no storm energy has arrived, so we subtract its estimated effect to get a pressure-corrected index, Dst star, which follows the ring-current rule more closely. The driver of the ring current is the solar-wind speed times the southward part of the magnetic field, called VBs; only southward fields open the shield, so northward values count as zero. The nine inputs to the black-box models are Dst star, VBs, a related coupling function, the square root of pressure, speed, density, the field strength and the two field components, plus one missing-data flag. Values are rescaled using the median and spread of the training years only, then compressed with an inverse hyperbolic sine so that rare extreme storms do not swamp everything else. Fitting the scaling on training years only prevents information from leaking from the test years.

![How often each Dst value occurs; storms are rare, so the axis is logarithmic](figures/fig_dst_hist.png)

## Forecast setup, splits and leakage control

A forecast is made at the last completed hour, which we call the origin, using the previous 96 hours of data, and it predicts the next 12 hours of Dst. We call Dst at or below minus 50 nanoteslas a storm hour and group hours into four classes: quiet, weak, moderate and intense. Because storms are rare and cluster in time, random shuffling would let a model memorise neighbouring hours, so we split by whole years instead. The development pool is 1995 to 2020 with final labels, divided into five blocks of years balanced by the number of storms, with a 72-hour gap kept between training and evaluation hours and every sample's whole 108-hour span kept inside one set. Two further years of the training blocks are held back for early stopping. The years 2021 to 2025 (and 2026 as an extra) are locked: a hash of their values is stored, every script re-checks it, and the development code never loads those rows.

![Storm events per year in the development pool; they follow the solar cycle](figures/fig_storms_per_year.png)

## What we learned about the data before modelling

Before building any neural network we measured the physics directly from the data. The ring current decays with a time constant that is long in quiet conditions and shorter during strong driving, and this decay time becomes very hard to measure precisely when the driving is strong because there are few such hours. A single decay rate is not enough to describe the recovery, and the driver acts over a short spread of lags rather than at one instant. These findings decided how the physics-based model is built, and they are reported in the Analysis tab.
