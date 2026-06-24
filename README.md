# 🚲 Bike Demand Forecaster

Predict hourly bike-share rental demand from time and weather conditions, so operations can stage bike rebalancing *ahead* of demand instead of reacting after stations run dry.

**Live app:** https://bike-demand-forecaster-app.hub.zerve.cloud
**Built on:** [Zerve](https://www.zerve.ai/) (agentic data platform) — data → model → deployed app, end to end.

---

## The problem

A bike-share operator needs to know how many bikes will be rented in a given hour to position inventory efficiently. This project trains a model on two years of real hourly usage and serves it as an interactive app where you enter the hour and weather and get a predicted rental count.

## Dataset

[UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) — 17,379 hourly records across two years from a real bike-share system. No missing or duplicate rows.

Key variables: hour, season, working-day flag, weather situation, temperature, humidity, windspeed → target: `cnt` (rentals that hour).

## Approach

- Loaded and validated the hourly data (17,379 rows, 0 nulls, 0 duplicates).
- EDA on how demand moves with hour-of-day and weather.
- **Chronological** train/test split (last 20% held out — never shuffled, since it's a time series).
- Trained a **HistGradientBoostingRegressor** (scikit-learn) and benchmarked it against a naive mean-by-hour baseline using MAE and MAPE.
- Used **permutation importance** to explain *why* the model works.
- Serialized the trained model and deployed it as an interactive **Streamlit** app.

## Results

| Metric | Naive baseline | Model |
|---|---|---|
| MAE | 113.7 | **43.1** |
| MAPE | 82.0% | 44.0% |

The model cuts prediction error by **62% on MAE** versus the baseline. (MAE is the headline metric — MAPE is inflated by overnight hours where rentals are near zero, so a small absolute miss becomes a huge percentage.)

## Key insight

Demand is overwhelmingly **commute-shaped** — hour-of-day is by far the strongest predictor, followed by working-day status, with morning (8am) and evening (5–6pm) peaks and negligible overnight demand. **Weather is a strong secondary lever:** light rain/snow cuts average rentals ~46% vs clear conditions.

**Operational takeaway:** concentrate rebalancing around the two weekday commute peaks and scale back in poor weather, rather than spreading effort evenly across the day.

## Run it locally

```bash
pip install -r requirements.txt
python train_model.py          # trains and saves app/bike_model.joblib
streamlit run app/main.py      # launches the app
```

## Repo structure

```
bike-demand-forecaster/
├── README.md
├── requirements.txt
├── train_model.py          # trains HGBR, saves the model artifact
├── notebooks/
│   └── analysis.py         # data load, EDA, baseline comparison, importances
├── app/
│   └── main.py             # Streamlit app
└── data/
    └── hour.csv            # UCI Bike Sharing (download from link above)
```

---

*Built by [Shubhi Bajpai](https://www.linkedin.com/in/shubhi019) · [GitHub](https://github.com/Shubhi019)*
