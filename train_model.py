# train_model.py
# Trains the bike-demand model once and saves it as an artifact for the app.
# Run:  python train_model.py   ->  creates app/bike_model.joblib

import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["season", "yr", "mnth", "hr", "holiday", "weekday",
            "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]

def main():
    df = pd.read_csv("data/hour.csv")
    X, y = df[FEATURES], df["cnt"]

    model = HistGradientBoostingRegressor(
        max_iter=400, max_depth=6, learning_rate=0.05, random_state=42
    )
    model.fit(X, y)

    joblib.dump({"model": model, "features": FEATURES}, "app/bike_model.joblib")
    print("Saved app/bike_model.joblib")

if __name__ == "__main__":
    main()
