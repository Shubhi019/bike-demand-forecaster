# notebooks/analysis.py
# Data load, validation, EDA, model vs baseline, permutation importances.
# Reproduces the headline result: HistGradientBoosting cuts MAE 62% vs baseline.

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday",
            "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]

def mape(a, p):
    a, p = np.array(a, float), np.array(p, float)
    return np.mean(np.abs((a - p) / a)) * 100

# 1. LOAD & VALIDATE
df = pd.read_csv("../data/hour.csv")
assert df.isnull().sum().sum() == 0 and df.duplicated().sum() == 0  # 0 nulls, 0 dups
X, y = df[FEATURES], df["cnt"]

# 2. CHRONOLOGICAL 80/20 SPLIT (time series — never shuffle)
cut = int(len(df) * 0.8)
Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]

# 3. NAIVE BASELINE: mean cnt per hour, learned on train
hour_mean = ytr.groupby(Xtr["hr"]).mean()
base_pred = Xte["hr"].map(hour_mean).values

# 4. MODEL
model = HistGradientBoostingRegressor(
    max_iter=400, max_depth=6, learning_rate=0.05, random_state=42
)
model.fit(Xtr, ytr)
xgb_pred = np.clip(model.predict(Xte), 0, None)

# 5. EVALUATE  (report MAE — MAPE is inflated by near-zero overnight hours)
print(f"Baseline  MAE {mean_absolute_error(yte, base_pred):.1f}  MAPE {mape(yte, base_pred):.1f}%")
print(f"Model     MAE {mean_absolute_error(yte, xgb_pred):.1f}  MAPE {mape(yte, xgb_pred):.1f}%")

# 6. PERMUTATION IMPORTANCE  (more meaningful than split-count for HGBR)
perm = permutation_importance(model, Xte, yte, n_repeats=5, random_state=42)
imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
print("\nTop drivers:\n", imp.head(6).round(2).to_string())

# 7. WEATHER EFFECT
ws = df.groupby("weathersit")["cnt"].mean()
print(f"\nClear avg {ws.get(1):.0f} | Light rain avg {ws.get(3):.0f} "
      f"-> {(ws.get(1)-ws.get(3))/ws.get(1)*100:.0f}% lower in light rain")
