# Experiment Log — Bahrain Real Estate Rental Price Prediction

- **Notebooks:** `notebooks/ML_comp_draft.ipynb` (baselines), `notebooks/ML_COMP_FINAL_2.ipynb` (final pipeline)
- **Validation Setup:** 80/20 train-validation split (`random_state=42`), later upgraded to 5-Fold Cross-Validation (`random_state=42`)
- **Evaluation Metric:** Mean Absolute Error (MAE) in BHD

## Draft Baseline Experiments (15 Dec 2026)

| Exp # | Date | Model | Features & Preprocessing | Validation MAE (BHD) | Kaggle Public Score | Observation |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 1 | 15 Dec | Median Baseline | Predicts training median (`450.00 BHD`) for all validation properties | 297.50 | — | Initial non-ML benchmark to beat. |
| 2 | 15 Dec | Linear Regression | 6 features (`bedrooms`, `bathrooms`, `area_sqm`, `governorate`, `property_type`, `city`); duplicate removal, training-median imputation, `"Unknown"` fill + `pd.get_dummies(drop_first=True)` | 165.50 | — | Cut MAE by `132.00 BHD` vs. median baseline, though linear predictions remain sensitive to extreme high-rent outliers (up to `25,000 BHD`). |
| 3 | 15 Dec | Random Forest Regressor (`n_estimators=100`, `random_state=42`) | Same 6 features and preprocessing as Exp 2 | 148.89 | — | Best draft model (`-16.61 BHD` MAE vs. Linear Regression). Captures nonlinear interactions between property size, type, and location. |

## Iterative Boosting & Final Experiments

| Exp # | Model | Target & Validation | Features & Preprocessing | Validation / OOF MAE (BHD) | Kaggle Public Score | Observation |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| 4 | CatBoost v1 | `log1p(y)`, 80/20 split | Native categoricals (3,000 iterations, `depth=7`) | 108.19 | — | Native categorical handling + `log1p` target gave a huge drop vs. Random Forest. |
| 5 | LightGBM | `log1p(y)`, 80/20 split | Basic v2 features (dates, ratios, agency/flags), native `category` dtype | 104.06 | — | Fast training; slightly behind CatBoost v2 because no raw text columns were used. |
| 6 | CatBoost v2 | `log1p(y)`, 80/20 split | Added `agency`/flags + native `text_features=["title", "description"]` (6,000 iterations, `depth=8`) | 101.91 | — | Text features in `title` and `description` pushed score down by `-6.28 BHD` vs. v1. |
| 7 | Blend: 70% CatBoost v2 + 30% LightGBM | Blended test predictions | Combined Exp 6 + Exp 5 | — | 100.04 | Blending two different boosting architectures improved leaderboard performance noticeably. |
| 8 | XGBoost (Single Split) | `log1p(y)`, 80/20 split | Basic v2 features (dates, ratios, missing count, flags), native categoricals (`5,000` trees) | 99.99 | — | First single model to break under `100 BHD` MAE. |
| 9 | 5-Fold Log XGBoost (v3) | `log1p(y)`, 5-Fold CV | Added 21 keyword flags from `title`/`description` + `title_len`, `desc_len` (`8,000` trees) | 99.80 | — | Trains on 100% of data across 5 folds (`Fold 5: 97.26`). Error analysis showed all top 10 worst errors were `Whole Building` listings (`46` train / `11` test). |
| 10 | 5-Fold Raw XGBoost (v4) | Raw `rent`, 5-Fold CV | Added `is_whole_building`, `wb_area`, `num_flats`, `num_floors`; clipped predictions `>= 50 BHD` | 97.78 | — | Optimizing raw BHD MAE directly fixed under-prediction on high-rent properties (`-2.02 BHD` vs. Log XGBoost). |
| **11** | **Final Blend: 70% Raw XGBoost + 30% Log XGBoost** | **5-Fold OOF Blend** | **Weighted combination of Exp 10 (0.7) + Exp 9 (0.3)** | **97.59** | **—** | **Best overall CV score (`-199.91 BHD` improvement vs. Exp 1 Median Baseline).** |

## Key Takeaways
* **Native categorical and text handling** strongly outperformed manual one-hot encoding (`pd.get_dummies`).
* **Error analysis drove the biggest final jump:** Only `16` listings in the `5,000–30,000 BHD` bracket caused `133,505 BHD` in total error on the log-target model. Every single one of the top 10 worst errors was a `Whole Building` listing.
* **Target choice matters for MAE:** Switching from `log1p(rent)` to raw `rent` directly minimized BHD error on luxury/multi-unit properties, and blending both (`70% Raw + 30% Log`) achieved the best final score (**`97.59` MAE**).
