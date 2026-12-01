# train_riwa.py
"""
Self‑contained training and evaluation script for the RIWA project.

Assumes the following packages are installed in the local environment:
- numpy
- pandas
- scikit-learn
- xgboost
- matplotlib
- joblib

All operations respect the security rules:
* dataset.csv is opened read‑only and never modified.
* Only real rows (Synthetic == 0) are used.
* No network access is performed.
* All outputs (plots, models) are written inside the riwa_ml folder.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

DATA_PATH = os.path.join(os.path.dirname(__file__), "dataset.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
PLOT_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

def load_and_prepare():
    """Load CSV, keep only real rows, compute cn_initial and days_left."""
    df = pd.read_csv(DATA_PATH)
    # Keep only real rows
    df_real = df[df["Synthetic"] == 0].copy()
    # Cast numeric columns
    num_cols = ["Day", "Temperature", "MC(%)", "EC(ms/cm)", "C/N Ratio", "GI(%)"]
    df_real[num_cols] = df_real[num_cols].astype(float)
    # cn_initial: first‑day C/N Ratio per Batch, broadcast to all rows of that batch
    first_day_idx = df_real.groupby("Batch")["Day"].idxmin()
    cn_initial_map = df_real.loc[first_day_idx, ["Batch", "C/N Ratio"]].set_index("Batch")["C/N Ratio"]
    df_real["cn_initial"] = df_real["Batch"].map(cn_initial_map)
    # days_left target
    ready_day = (
        df_real[df_real["GI(%)"] >= 80]
        .groupby("Batch")["Day"].min()
    )
    df_real["ready_day"] = df_real["Batch"].map(ready_day)
    df_real["days_left"] = (df_real["ready_day"] - df_real["Day"]).clip(lower=0)
    never_ready = ready_day.isna().sum()
    print(f"Number of real batches never reaching GI>=80: {never_ready}")
    return df_real, never_ready

def get_features_targets(df):
    X = df[["Day", "Temperature", "MC(%)", "EC(ms/cm)", "cn_initial"]].rename(columns={
        "Day": "day",
        "Temperature": "temp",
        "MC(%)": "moisture",
        "EC(ms/cm)": "ec"
    })
    y_gi = df["GI(%)"].values
    y_days = df["days_left"].values
    mask_days = ~np.isnan(y_days)
    return X, y_gi, y_days, mask_days

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    return mae, rmse, r2, y_pred

def run_cross_validation(df):
    X, y_gi, y_days, mask_days = get_features_targets(df)
    groups = df["Batch"].values
    gkf = GroupKFold(n_splits=5)
    metrics = {
        "DayBaseline_gi": [], "DayBaseline_days": [],
        "RF_gi": [], "RF_days": [],
        "XGB_gi": [], "XGB_days": []
    }
    preds_plot = {"DayBaseline_gi": [], "RF_gi": [], "XGB_gi": [],
                  "DayBaseline_days": [], "RF_days": [], "XGB_days": []}
    actual_plot = {"gi": [], "days": []}
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y_gi, groups)):
        print(f"\n=== Fold {fold+1} ===")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_gi_train, y_gi_test = y_gi[train_idx], y_gi[test_idx]
        y_days_train, y_days_test = y_days[train_idx], y_days[test_idx]
        mask_days_train = mask_days[train_idx]
        mask_days_test = mask_days[test_idx]
        # Day‑only baseline (LinearRegression)
        lr = LinearRegression()
        lr.fit(X_train[["day"]], y_gi_train)
        mae, rmse, r2, y_pred = evaluate_model(lr, X_test[["day"]], y_gi_test)
        metrics["DayBaseline_gi"].append((mae, rmse, r2))
        preds_plot["DayBaseline_gi"].extend(y_pred)
        actual_plot["gi"].extend(y_gi_test)
        if mask_days_test.any():
            lr.fit(X_train.loc[mask_days_train, ["day"]], y_days_train[mask_days_train])
            mae, rmse, r2, y_pred = evaluate_model(lr, X_test.loc[mask_days_test, ["day"]], y_days_test[mask_days_test])
            metrics["DayBaseline_days"].append((mae, rmse, r2))
            preds_plot["DayBaseline_days"].extend(y_pred)
            actual_plot["days"].extend(y_days_test[mask_days_test])
        # Random Forest
        rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_gi_train)
        mae, rmse, r2, y_pred = evaluate_model(rf, X_test, y_gi_test)
        metrics["RF_gi"].append((mae, rmse, r2))
        preds_plot["RF_gi"].extend(y_pred)
        if mask_days_test.any():
            rf.fit(X_train.loc[mask_days_train], y_days_train[mask_days_train])
            mae, rmse, r2, y_pred = evaluate_model(rf, X_test.loc[mask_days_test], y_days_test[mask_days_test])
            metrics["RF_days"].append((mae, rmse, r2))
            preds_plot["RF_days"].extend(y_pred)
        # XGBoost
        xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8,
                           random_state=42, n_jobs=-1, objective='reg:squarederror',
                           verbosity=0)
        xgb.fit(X_train, y_gi_train)
        mae, rmse, r2, y_pred = evaluate_model(xgb, X_test, y_gi_test)
        metrics["XGB_gi"].append((mae, rmse, r2))
        preds_plot["XGB_gi"].extend(y_pred)
        if mask_days_test.any():
            xgb.fit(X_train.loc[mask_days_train], y_days_train[mask_days_train])
            mae, rmse, r2, y_pred = evaluate_model(xgb, X_test.loc[mask_days_test], y_days_test[mask_days_test])
            metrics["XGB_days"].append((mae, rmse, r2))
            preds_plot["XGB_days"].extend(y_pred)
    # Aggregate metrics
    def avg(lst):
        arr = np.array(lst)
        return arr.mean(axis=0)
    summary = {
        "DayBaseline_gi": avg(metrics["DayBaseline_gi"]),
        "RF_gi": avg(metrics["RF_gi"]),
        "XGB_gi": avg(metrics["XGB_gi"]),
        "DayBaseline_days": avg(metrics["DayBaseline_days"]) if metrics["DayBaseline_days"] else (np.nan, np.nan, np.nan),
        "RF_days": avg(metrics["RF_days"]) if metrics["RF_days"] else (np.nan, np.nan, np.nan),
        "XGB_days": avg(metrics["XGB_days"]) if metrics["XGB_days"] else (np.nan, np.nan, np.nan)
    }
    print("\n=== 5‑Fold Average Metrics (MAE, RMSE, R2) ===")
    hdr = f"{'Model':<15} {'GI MAE':>10} {'GI RMSE':>10} {'GI R2':>10} {'Days MAE':>10} {'Days RMSE':>10} {'Days R2':>10}"
    print(hdr)
    print('-'*len(hdr))
    for name in ["DayBaseline", "RF", "XGB"]:
        gi = summary[f"{name}_gi"]
        days = summary.get(f"{name}_days", (np.nan,np.nan,np.nan))
        line = f"{name:<15} {gi[0]:10.3f} {gi[1]:10.3f} {gi[2]:10.3f} {days[0]:10.3f} {days[1]:10.3f} {days[2]:10.3f}"
        print(line)
    # Save best models (based on GI MAE)
    best_gi_name = min(["DayBaseline", "RF", "XGB"], key=lambda n: summary[f"{n}_gi"][0])
    best_days_name = min(["DayBaseline", "RF", "XGB"], key=lambda n: summary.get(f"{n}_days", (np.inf,))[0])
    # Re‑train on full data
    if best_gi_name == "DayBaseline":
        gi_model = LinearRegression()
        gi_model.fit(X[["day"]], y_gi)
    elif best_gi_name == "RF":
        gi_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        gi_model.fit(X, y_gi)
    else:
        gi_model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                random_state=42, n_jobs=-1, objective='reg:squarederror', verbosity=0)
        gi_model.fit(X, y_gi)
    joblib.dump(gi_model, os.path.join(MODEL_DIR, "gi_pred_model.joblib"))
    if mask_days.any():
        X_days = X[mask_days]
        y_days_valid = y_days[mask_days]
        if best_days_name == "DayBaseline":
            days_model = LinearRegression()
            days_model.fit(X_days[["day"]], y_days_valid)
        elif best_days_name == "RF":
            days_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
            days_model.fit(X_days, y_days_valid)
        else:
            days_model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                      subsample=0.8, colsample_bytree=0.8,
                                      random_state=42, n_jobs=-1, objective='reg:squarederror', verbosity=0)
            days_model.fit(X_days, y_days_valid)
        joblib.dump(days_model, os.path.join(MODEL_DIR, "days_left_model.joblib"))
    # Plot predicted vs actual
    def plot(y_true, y_pred, title, fname):
        plt.figure(figsize=(6,6))
        plt.scatter(y_true, y_pred, alpha=0.6, edgecolor='k')
        mn = min(np.min(y_true), np.min(y_pred))
        mx = max(np.max(y_true), np.max(y_pred))
        plt.plot([mn, mx], [mn, mx], 'r--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, fname))
        plt.close()
    plot(actual_plot['gi'], preds_plot['DayBaseline_gi'], 'Day‑only baseline: GI(%)', 'gi_daybaseline.png')
    plot(actual_plot['gi'], preds_plot['RF_gi'], 'Random Forest: GI(%)', 'gi_random_forest.png')
    plot(actual_plot['gi'], preds_plot['XGB_gi'], 'XGBoost: GI(%)', 'gi_xgboost.png')
    if actual_plot['days']:
        plot(actual_plot['days'], preds_plot['DayBaseline_days'], 'Day‑only baseline: days_left', 'days_daybaseline.png')
        plot(actual_plot['days'], preds_plot['RF_days'], 'Random Forest: days_left', 'days_random_forest.png')
        plot(actual_plot['days'], preds_plot['XGB_days'], 'XGBoost: days_left', 'days_xgboost.png')
    # Write inference script
    inference_path = os.path.join(os.path.dirname(__file__), "riwa_inference.py")
    with open(inference_path, "w") as f:
        f.write("""import joblib, os, numpy as np\n\nMODEL_DIR = r'""" + MODEL_DIR + """'\n_gi_model = joblib.load(os.path.join(MODEL_DIR, 'gi_pred_model.joblib'))\n_days_path = os.path.join(MODEL_DIR, 'days_left_model.joblib')\n_days_model = joblib.load(days_path) if os.path.exists(days_path) else None\n\ndef predict(day, temp, moisture, ec, cn_initial):\n    X = np.array([[day, temp, moisture, ec, cn_initial]])\n    gi = float(_gi_model.predict(X)[0])\n    days = float(_days_model.predict(X)[0]) if _days_model is not None else None\n    return {'gi_pred': gi, 'days_left': days}\n""")
    print('Inference script saved to riwa_inference.py')

def main():
    df, never = load_and_prepare()
    run_cross_validation(df)

if __name__ == "__main__":
    main()
