# Predictive-Earth-Observation-For-Resilient-Automotive-Manufacturing-Dealership

Predicting vehicle insurance losses (`Expected_Loss_USD`) by combining daily climate data pulled from **Google Earth Engine** with an automotive loss dataset, then training and comparing several regression models.

The pipeline fetches ~10 years of daily temperature and precipitation for a location near Nairobi, Kenya, merges it with daily automotive records, and benchmarks tree-based ensembles against linear and kernel baselines.

---

## Overview

The workflow is a single notebook with five stages:

1. **Climate extraction** — Pull daily temperature and precipitation from the ERA5-LAND reanalysis dataset via Google Earth Engine (GEE).
2. **Data assembly** — Convert the GEE output to a pandas time series and merge it with the automotive dataset on `Date`.
3. **Feature prep** — One-hot encode the categorical `type_of_car` field and split into train/test sets.
4. **Modeling** — Train a Random Forest, tune it with `GridSearchCV`, and compare against Gradient Boosting, XGBoost, Linear Regression, and SVR.
5. **Evaluation** — Score every model on R², RMSE, and MAE, and summarise results in a comparison table.

---

## Data Sources

| Source | Dataset | Variables | Coverage |
|--------|---------|-----------|----------|
| Google Earth Engine | `ECMWF/ERA5_LAND/DAILY_AGGR` | 2 m air temperature, total precipitation | 2015-01-01 → 2025-06-30 (daily) |
| Local CSV | `Automotive-Daily-data.csv` | `type_of_car`, `Base_Loss_USD`, `flood_risk_flag`, `Prob_Cover_Deploy`, `Depreciation_Timeline_months`, `Expected_Loss_USD` | Daily, keyed on `Date` |

**Target variable:** `Expected_Loss_USD`

**Features used for modeling:** `Precipitation (mm)`, `Temperature (°C)`, `Base_Loss_USD`, `flood_risk_flag`, `Prob_Cover_Deploy`, `Depreciation_Timeline_months`, and the one-hot encoded `type_of_car` columns (`Sedan`, `Truck`, `Van`).

Raw units are converted during extraction: temperature from Kelvin to Celsius, and precipitation from metres to millimetres.

---

## Requirements

- Python 3.9+
- A Google Earth Engine account with a registered Cloud project (the notebook uses project ID `eecd-476912` — replace with your own).

Install dependencies:

```bash
pip install earthengine-api geemap folium
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
```

---

## Usage

1. **Authenticate with Earth Engine** (first run only):

   ```python
   import ee
   ee.Authenticate()
   ee.Initialize(project='your-gee-project-id')
   ```

2. **Place the automotive CSV** where the notebook expects it. The notebook reads:

   ```python
   data_car = pd.read_csv('/content/Automotive-Daily-data.csv')
   ```

   Update this path to match your environment (e.g. a local `data/` folder).

3. **Run the cells in order.** The GEE extraction (`geemap.ee_to_df`) is the slowest step, since it runs server-side over the full date range.

4. **Review outputs.** The notebook produces a climate time-series plot, a feature-importance chart (`feature_importance_plot.png`), and a model-comparison table.

---

## Results

All models predict `Expected_Loss_USD` on a 30% hold-out test set. Ranked by R²:

| Model | R² | RMSE (USD) | MAE (USD) |
|-------|------|-----------|-----------|
| **Tuned Random Forest** | **0.836** | **6,855.67** | **3,647.19** |
| Initial Random Forest | 0.832 | 6,949.12 | 3,666.88 |
| Gradient Boosting (Tuned) | 0.829 | 7,000.04 | 3,839.26 |
| Gradient Boosting (Initial) | 0.828 | 7,029.18 | 4,063.74 |
| XGBoost (Tuned) | 0.827 | 7,050.42 | 4,089.20 |
| XGBoost (Initial) | 0.799 | 7,590.55 | 4,088.16 |
| Linear Regression | 0.603 | 10,669.40 | 7,630.43 |
| SVR | -0.092 | 17,693.04 | 10,197.56 |

**Takeaways:**

- The **tuned Random Forest** is the best performer across all three metrics.
- Tree-based ensembles clearly outperform Linear Regression and SVR, which suggests the relationship between features and the target is non-linear.
- Hyperparameter tuning gave modest gains for every ensemble; the largest jump was for XGBoost (R² 0.799 → 0.827).
- By feature importance, `Base_Loss_USD` (~0.40), `Prob_Cover_Deploy` (~0.20), and `flood_risk_flag` (~0.18) dominate. Climate variables contribute less — temperature (~0.05) edges out precipitation.

---

## Notes & Caveats

- **Region of interest:** The ROI is first defined as a Nairobi bounding box (used only for the folium preview map), then reassigned to a single point, `ee.Geometry.Point([37.9062, -1.2921])`, before extraction. Climate values are therefore sampled at that single point, not averaged across the bounding box. Adjust the coordinates if you want a different location or an area-wide average.
- **Merge direction:** The climate frame is the base of a left join, so every climate day is retained and matched to the automotive record for that date.
- **Plot labels:** The climate chart title reads "Monthly … 2014–2024," but the underlying data is **daily** and spans **2015–mid-2025**. Cosmetic only.
- **Modeling considerations worth exploring:** The data is a time series, but the train/test split is random rather than chronological — a time-based split would give a more realistic estimate of forward-looking performance. `Base_Loss_USD` is also a very strong predictor of `Expected_Loss_USD`, so it's worth confirming it would be available at prediction time in a real deployment.

---

## Project Structure

```
.
├── README.md
├── Automotive-Daily-data.csv        # automotive loss dataset (not included)
├── notebook.ipynb                   # main analysis notebook
└── feature_importance_plot.png      # generated output
```
