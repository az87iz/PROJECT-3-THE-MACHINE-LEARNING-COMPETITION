# Experiment Log — Bahrain Real Estate Rental Price Prediction

- **Notebook:** `notebooks/ML_comp.ipynb`
- **Validation Setup:** 80/20 train-validation split (`random_state=42`)
- **Evaluation Metric:** Mean Absolute Error (MAE) in BHD

## Draft Baseline Experiments (15 Dec 2026)

| Exp # | Date | Model | Features & Preprocessing | Validation MAE (BHD) | Kaggle Public Score | Observation |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | 15 Dec | Median Baseline | Predicts training median (`450.00 BHD`) for all validation properties | `297.50` | — | Initial non-ML benchmark to beat. |
| 2 | 15 Dec | Linear Regression | 6 features (`bedrooms`, `bathrooms`, `area_sqm`, `governorate`, `property_type`, `city`); duplicate removal, training-median imputation for numeric columns, `"Unknown"` fill + `pd.get_dummies(drop_first=True)` for categoricals | `165.50` | — | Cut MAE by `132.00 BHD` vs. median baseline, though linear predictions remain sensitive to extreme high-rent outliers (up to `25,000 BHD`). |
| 3 | 15 Dec | Random Forest Regressor (`n_estimators=100`, `random_state=42`) | Same 6 features and preprocessing as Exp 2 | `148.89` | Pending Kaggle upload | Best draft model (`-16.61 BHD` MAE vs. Linear Regression). Captures nonlinear interactions between property size, type, and location. Used for initial draft submission. |

## Planned Next Experiments (16–21 Dec 2026)
- **Outlier & Target Analysis:** Inspect extreme listings (`rent > 5,000 BHD`, such as `Whole Building` entries and `0`-bedroom anomalies) and test `log1p(rent)` target transformation.
- **Expand Feature Set:** Test adding `latitude`, `longitude`, `furnished`, `include_w_e`, `amenities`, and `location`.
- **Feature Engineering:** Create ratios such as `area_per_bedroom`, `bathrooms_per_bedroom`, and `total_rooms`.
- **Model Exploration & Tuning:** Evaluate LightGBM, CatBoost, and XGBoost with cross-validation and hyperparameter tuning.
