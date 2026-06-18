# Household Electricity Consumption Predictor

Predicting monthly household electricity consumption (kWh) across 4,000+ Australian homes using regularised linear regression.

## Overview

This project covers the full data science pipeline — from raw data with quality issues through to a validated, cross-checked predictive model — with a focus on *explaining every decision*, not just running code.

**Best model:** Lasso Regression — R² = 0.925, RMSE ≈ 1,031 kWh (cross-validated: R² = 0.926 ± 0.005)

## Key Findings

- **Household size** is the single strongest driver of consumption (~1,987 kWh per additional occupant/month)
- **Solar panels** reduce consumption by ~34% (~$1,200+/year in savings)
- **Combining solar + efficiency upgrade** saves ~$2,800/year
- ~14% of households show a "high energy stress" profile — large families, poor efficiency ratings, no solar — a data-driven target for energy support programs

## Pipeline

| Step | What |
|---|---|
| Data Engineering | 12-step pipeline: leakage removal, typo correction, outlier treatment, missing value imputation |
| Feature Engineering | Area/occupant ratio, temperature×occupant interaction, climate zones, Energy Stress Index, cyclic month encoding |
| EDA | Correlation analysis, PCA, k-means clustering (4 household segments), statistical significance testing |
| Modelling | OLS, Ridge, Lasso, Elastic Net — compared on validation RMSE |
| Evaluation | 5-fold cross-validation, residual diagnostics, regularisation path analysis, polynomial comparison |

## Models Compared

| Model | Test R² | Test RMSE |
|---|---|---|
| OLS (baseline) | ~0.924 | ~1,035 kWh |
| Ridge | ~0.924 | ~1,034 kWh |
| **Lasso (selected)** | **0.925** | **~1,031 kWh** |
| Elastic Net | ~0.924 | ~1,033 kWh |

Lasso was selected because it matched top performance while automatically zeroing out 8 redundant features, producing a simpler and more interpretable model.

## Tech Stack

- Python 3.x
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- SciPy
- Jupyter Notebook

## Dataset

The dataset (`energy_consumption_dataset.csv`) was provided as part of ICT706 coursework at the University of the Sunshine Coast and is not included in this repository. To run the notebook, place `energy_consumption_dataset.csv` in the same directory as the notebook file.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook energy_consumption_model.ipynb
```

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
scipy
jupyter
```

---

*ICT706 Machine Learning — University of the Sunshine Coast*
