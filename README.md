# Bahrain Real Estate Rental Price Prediction

## Project Overview
This project builds an end-to-end supervised machine learning regression pipeline to predict monthly rental prices (`rent` in BHD) across Bahrain for the Kaggle **Bahrain Real Estate Rental Price Prediction Challenge**. Models are evaluated using **Mean Absolute Error (MAE)**.

## Dataset Summary
* **Training set:** `27,763` listings across `37` columns
* **Test set:** `6,941` listings across `36` columns
* **Target variable:** `rent` (median: `450` BHD, IQR: `330–700` BHD, range: `50–25,000` BHD)
* **Key challenges:** Heavy missing values, high-cardinality categorical columns (`location`, `city`, `agency`, `agent_id`, `broker_id`), and extreme high-rent outliers (`Whole Building` listings).

## Repository Structure
* `notebooks/ML_COMP_FINAL_2.ipynb` — Clean, commented final pipeline covering feature engineering, single-split XGBoost, 5-fold Log XGBoost, error analysis, 5-fold Raw XGBoost, and the final Raw + Log blend
* `notebooks/ML_comp.ipynb` — Initial draft pipeline (inspection, EDA, preprocessing, and baseline models)
* `experiments.md` — Chronological log of modeling experiments, validation MAE scores, and iterative improvements

## Feature Engineering
* **Date Features:** `listing_year`, `listing_month`, `listing_dayofweek`
* **Structural Ratios & Flags:** `area_per_bed`, `bath_per_bed`, `bed_bath_sum`, `has_coords`, `missing_count`
* **Text Keyword Flags:** Binary flags from `title` and `description` (e.g., `sea view`, `pool`, `gym`, `balcony`, `villa`, `penthouse`, `studio`, `maid`, `ewa`, `furnished`) plus `title_len` and `desc_len`
* **Whole Building Features:** `is_whole_building`, `wb_area`, and extracted `num_flats` / `num_floors` counts

## Key Findings (Error Analysis)
* Only **`16` listings** (`5,000–30,000` BHD) accounted for **`133,505` BHD** in total error on the log-target model.
* All **top 10 worst predictions** were **`Whole Building`** listings (`46` in train, `11` in test; range `250–25,000` BHD, median `2,695` BHD).
* Switching from `log1p(y)` to a **raw-target MAE** model (and blending both) directly reduced error on high-rent properties.

## Modeling Progression

| Iteration | Model / Approach | Validation / OOF MAE (BHD) |
| :--- | :--- | :---: |
| Baseline | Random Forest Regressor (`n_estimators=100`, initial draft) | `148.89` |
| Model 1 | Single-Split XGBoost (`log1p` target, basic features) | `99.99` |
| Model 2 | 5-Fold XGBoost (`log1p` target + text keyword features) | `99.80` |
| Model 3 | 5-Fold Raw XGBoost (raw target + Whole Building features) | `97.78` |
| **Final** | **Blend: 70% Raw XGBoost + 30% Log XGBoost** | **`97.59`** |

## How to Run
1. Place `train.csv` and `test.csv` in the configured data directory.
2. Run the cells in `notebooks/ML_COMP_FINAL_2.ipynb` from top to bottom to reproduce all validation scores and generate `submission_xgb_v4_raw.csv` and `submission_xgb_v4_raw_plus_log.csv`.
