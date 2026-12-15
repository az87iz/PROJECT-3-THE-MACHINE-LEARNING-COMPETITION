# PROJECT-3-THE-MACHINE-LEARNING-COMPETITION

# Bahrain Real Estate Rental Price Prediction

## Project Overview
This project builds an end-to-end supervised machine learning regression pipeline to predict monthly rental prices (`rent` in BHD) across Bahrain for the Kaggle **Bahrain Real Estate Rental Price Prediction Challenge**. Models are evaluated using **Mean Absolute Error (MAE)**.

## Dataset Summary
- **Training set:** 27,763 listings across 37 columns
- **Test set:** 6,941 listings across 36 columns
- **Target variable:** `rent` (median: 450 BHD, IQR: 330–700 BHD, range: 50–25,000 BHD)
- **Baseline predictors:** `bedrooms`, `bathrooms`, `area_sqm`, `governorate`, `property_type`, and `city`

## Repository Structure
- `notebooks/ML_comp.ipynb` — End-to-end draft pipeline covering data inspection, EDA, preprocessing, baseline modeling, and Kaggle `submission.csv` generation
- `experiments.md` — Chronological log of modeling experiments, validation MAE scores, and iterative improvements

## Current Best Baseline
- **Model:** Random Forest Regressor (`n_estimators=100`, `random_state=42`)
- **Validation MAE (80/20 split):** `148.89 BHD`
