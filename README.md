# London House Price Prediction

Predicting the sale price of London homes with machine learning, using their location, size, property type and sale date.

- **Data:** 266,325 sales from 1995 to 2023 for training, and 16,547 sales from 2024 for testing
- **Models:** XGBoost, CatBoost, LightGBM, and a stacking ensemble that combines them
- **Best model:** the stacking ensemble, with a mean absolute error (MAE) of **£183,120 on the 2024 test set**, scored by Kaggle, and £146,543 in cross-validation. [Why they differ](#why-the-two-errors-differ)

![Average sale price by location](assets/price_map.png)

## Contents

- [Dataset](#dataset)
- [What the data shows](#what-the-data-shows)
- [Method](#method)
- [Results](#results)
- [Limitations](#limitations)
- [Running the notebook](#running-the-notebook)
- [Next steps](#next-steps)

## Dataset

The data comes from the Kaggle competition [London House Price Prediction: Advanced Techniques](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques). Each row is one sale. The data files are not included here, because they are subject to the competition rules.

| Group | Columns |
|---|---|
| Location | full address, postcode, outcode, latitude, longitude |
| Size | floor area, bedrooms, bathrooms, living rooms |
| Property | type, tenure, energy rating |
| Sale | month, year, **price** (target) |

Several columns have missing values:

| Column | Missing |
|---|---:|
| Energy rating | 21.33% |
| Bathrooms | 18.20% |
| Living rooms | 13.91% |
| Bedrooms | 9.33% |
| Floor area | 5.18% |
| Tenure | 2.15% |
| Property type | 0.19% |

## What the data shows

- **Prices are very skewed.** The median is £385,000 and the mean is £616,179, with a maximum of £100 million. A log transform reduces the skewness from 22.8 to 0.13.
- **Prices rose strongly over time,** which makes the sale year an important feature.
- **Size matters most among the numerical features.** Floor area has the highest correlation with price (0.48), followed by the number of bathrooms (0.43).
- **Location has a non-linear effect.** Latitude and longitude show little linear correlation with price, but the map above shows clear expensive areas.

![Average sale price by year](assets/price_by_year.png)

## Method

**1. Missing values**
- Property type: most frequent value
- Energy rating and tenure: most frequent value for the same property type
- Bathrooms, bedrooms, living rooms and floor area: iterative imputation with Bayesian Ridge

**2. Target.** The price is transformed with `log1p`, then clipped with the interquartile range (IQR) rule to limit the influence of extreme prices.

**3. Features**
- Energy rating: ordinal encoding from G to A
- Postcode (45,064 unique values): frequency encoding
- Outcode, tenure and property type: one-hot encoding
- Location: distance to ten UK cities, and 50 K-means location clusters

**4. Validation.** The rows are in date order, and `TimeSeriesSplit` with 5 folds always trains on earlier sales and validates on later ones. This matches the real task of predicting future prices.

**5. Tuning.** Optuna searched 100 parameter combinations for XGBoost.

**6. Stacking.** A Ridge regression combines the predictions of XGBoost, CatBoost and LightGBM.

## Results

Mean absolute error in 5-fold time-based cross-validation:

| Model | MAE | MAE (log scale) |
|---|---:|---:|
| XGBoost, baseline | £161,040 | 0.2782 |
| LightGBM | £157,510 | 0.2708 |
| XGBoost, tuned | £155,687 | 0.2689 |
| CatBoost | £150,704 | 0.2620 |
| **Stacking ensemble** | **£146,543** | **0.2472** |

- **Stacking works best,** with an error 9.0% lower than the baseline and 2.8% lower than CatBoost, the best single model.
- **The most important features** of the baseline model are the sale year, floor area and number of bathrooms.

**On the 2024 test set, the stacking ensemble has an MAE of £183,120.** This is the score Kaggle gave the submitted predictions. It is not computed in the notebook, because the test file has no prices.

### Why the two errors differ

The cross-validation errors are measured against **capped** prices, so the error on the most expensive homes is partly hidden. The test sales are also more recent than all the training data. The test score is therefore the better guide to real performance.

## Limitations

- **Large errors in pounds.** The average is strongly affected by very expensive homes, which the model is likely to underestimate because their prices are capped in training.
- **Preprocessing before validation.** Imputation, postcode frequencies, location clusters and price caps were computed on all training rows before cross-validation, so the validation folds are not fully independent.
- **Limited tuning.** Only XGBoost was tuned, on the same folds used to compare the models. LightGBM and CatBoost reuse several of its parameters.

## Running the notebook

Written with Python 3.13.

```bash
pip install -r requirements.txt
```

1. Download `train.csv`, `test.csv` and `sample_submission.csv` from the [competition page](https://www.kaggle.com/competitions/london-house-price-prediction-advanced-techniques/data), and put them in a folder named `Data` next to the notebook.
2. Run the notebook from top to bottom. The Optuna search took about 1.5 hours, and you can skip that cell because the best parameters are already filled in below it.
3. The predictions are saved to `StackingEnsemble.csv`.

```
├── london_house_price_prediction.ipynb   # analysis, preprocessing, models and predictions
├── requirements.txt
├── assets/                               # figures used in this README
└── README.md
```

## Next steps

- Measure the cross-validation error against the original, uncapped prices
- Move all preprocessing inside the cross-validation folds
- Tune CatBoost and LightGBM separately
- Report the error by price range, and as a percentage of the price
