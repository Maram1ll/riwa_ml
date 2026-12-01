# RIWA ML — Compost Maturity & Readiness Prediction

Machine learning pipeline for **Project RIWA** to predict compost germination index (`GI(%)`) and remaining days to maturity (`days_left`) strictly from real experimental batch data and sensor-compatible inputs.

**ML Contributor:** Maram

---

## Pipeline Overview

### 1. Data Filtering (`Synthetic == 0`)
- Source data is loaded read-only from `dataset.csv` (1,314 total rows).
- All synthetic rows (`Synthetic == 1`) are excluded from both training and evaluation.
- Only **real** experimental rows (`Synthetic == 0`) are used: **452 rows** across **46 unique batches**.

### 2. Feature Engineering (`X`)
Only **5 input features** are passed to the 5-feature models (all other columns such as `pH`, `Ammonia(mg/kg)`, `Nitrate(mg/kg)`, `TN(%)`, `TOC(%)`, `OM(%)`, `T Value`, `Score`, `Synthetic`, `Source`, and `Batch` are excluded from `X`):

| Model Feature | Source Column | Description |
| :--- | :--- | :--- |
| `day` | `Day` | Composting day |
| `temp` | `Temperature` | Compost temperature |
| `moisture` | `MC(%)` | Moisture content (%) |
| `ec` | `EC(ms/cm)` | Electrical conductivity (mS/cm) |
| `cn_initial` | `C/N Ratio` (Day 1) | First-day (`min(Day)`) C/N ratio of each `Batch`, broadcast across all rows of that batch |

### 3. Target Derivation (`y`)
- **`gi_pred`**: Direct regression target `GI(%)` (germination index percentage) across all 452 real rows.
- **`days_left`**: Remaining days until compost readiness (`GI(%) >= 80.0`):
  - For each real `Batch`, `ready_day` is the earliest `Day` where `GI(%) >= 80.0`.
  - Computed as `days_left = (ready_day - Day).clip(lower=0)`.
  - **44** real batches reach `GI(%) >= 80.0`; **2** real batches never reach the threshold (`NaN`) and are excluded only when training/evaluating `days_left`, leaving **438 valid rows**.

### 4. Leakage-Free Cross-Validation
- Evaluated with **5-fold `GroupKFold`** grouped by `Batch` (`GroupKFold(n_splits=5)`).
- Ensures all rows belonging to a held-out test batch remain completely unseen during training.
- Best models per target (selected by lowest 5-fold average MAE) are retrained on all valid real rows and saved to `models/`:
  - `models/gi_pred_model.joblib` — `RandomForestRegressor`
  - `models/days_left_model.joblib` — `XGBRegressor`

---

## 5-Fold GroupKFold Evaluation Results

Averaged across 5 `Batch`-grouped folds on real rows (`Synthetic == 0`):

| Model | Features Used | GI MAE | GI RMSE | GI R² | Days MAE | Days RMSE | Days R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Day-only Baseline** (`LinearRegression`) | `day` only | 18.253 | 24.275 | 0.290 | 4.849 | 7.170 | 0.136 |
| **Random Forest** (`RandomForestRegressor`) | All 5 features | **13.526** | **19.577** | **0.494** | 2.846 | 4.865 | 0.580 |
| **XGBoost** (`XGBRegressor`) | All 5 features | 14.334 | 20.591 | 0.461 | **2.800** | **4.707** | **0.637** |

- **Selected `gi_pred` model:** Random Forest (`RandomForestRegressor`, `n_estimators=200`, `random_state=42`)
- **Selected `days_left` model:** XGBoost (`XGBRegressor`, `n_estimators=300`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`)

Predicted-vs-actual scatter plots for all three models across both targets are saved in `plots/`:
- `plots/gi_daybaseline.png`, `plots/gi_random_forest.png`, `plots/gi_xgboost.png`
- `plots/days_daybaseline.png`, `plots/days_random_forest.png`, `plots/days_xgboost.png`

---

## Inference Interface (`riwa_inference.py`)

`riwa_inference.py` loads `models/gi_pred_model.joblib` and `models/days_left_model.joblib` and exposes:

```python
predict(day, temp, moisture, ec, cn_initial)
```

### Inputs
| Parameter | Type | Description |
| :--- | :--- | :--- |
| `day` | `float` | Current composting day |
| `temp` | `float` | Temperature reading |
| `moisture` | `float` | Moisture content (`%`) |
| `ec` | `float` | Electrical conductivity (`mS/cm`) |
| `cn_initial` | `float` | Initial Day-1 C/N ratio of the batch |

### Output
Returns a `dict` with two keys:

```python
{
    "gi_pred": float,     # Predicted Germination Index (%)
    "days_left": float    # Predicted remaining days until GI >= 80% (or None if model absent)
}
```

### Example Usage
```python
from riwa_inference import predict

result = predict(day=10.0, temp=45.0, moisture=52.0, ec=2.8, cn_initial=26.5)
print(result)
```

---

## Repository Structure

```text
riwa_ml/
├── dataset.csv                # Read-only source dataset
├── train_riwa.py              # Self-contained training, 5-fold GroupKFold CV & plotting script
├── riwa_inference.py          # Inference wrapper exposing predict(...)
├── models/
│   ├── gi_pred_model.joblib   # Trained RandomForestRegressor for GI(%)
│   └── days_left_model.joblib # Trained XGBRegressor for days_left
├── plots/
│   ├── gi_daybaseline.png
│   ├── gi_random_forest.png
│   ├── gi_xgboost.png
│   ├── days_daybaseline.png
│   ├── days_random_forest.png
│   └── days_xgboost.png
└── README.md
```

## Reproducing Training

Run from inside `riwa_ml/`:

```bash
python train_riwa.py
```
