"""Run once in Google Colab:  !python train_model.py   (takes several minutes)"""
import os
import sys
import time
from datetime import date, timedelta

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import streamlit
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from aqi_core import CITIES, FEATURES, add_features, daily_aqi, fetch_hourly

START = "2023-01-01"
END = str(date.today() - timedelta(days=1))
os.makedirs("raw", exist_ok=True)

frames = []
for city, (lat, lon) in CITIES.items():
    path = f"raw/{city}.csv"
    if os.path.exists(path):  # already downloaded: safe to re-run
        hourly = pd.read_csv(path, index_col="time", parse_dates=True)
    else:
        hourly = fetch_hourly([(lat, lon)], start_date=START, end_date=END)[0]
        hourly.to_csv(path)
        time.sleep(12)  # stay inside the free API limit
    d = add_features(daily_aqi(hourly), lat, lon)
    d["Target"] = d["AQI"].shift(-1)  # tomorrow's AQI
    d["City"] = city
    frames.append(d.dropna(subset=["AQI", "Target"]))
    print(city, len(frames[-1]), "days")

data = pd.concat(frames).rename_axis("Date").reset_index()
year = (data["Date"] + pd.Timedelta(days=1)).dt.year
last = year.max()
train, val, test = data[year <= last - 2], data[year == last - 1], data[year == last]
print(f"\nTrain: {len(train)}  Validation ({last - 1}): {len(val)}  Test ({last}): {len(test)}")


def evaluate(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    print(f"{name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2_score(actual, predicted):.3f}")
    return mae


models = {
    "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                                           max_features=0.5, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4,
                            subsample=0.8, colsample_bytree=0.8, random_state=42),
}
print("\n--- Validation ---")
evaluate("Baseline (tomorrow = today)", val["Target"], val["AQI"])
scores = {}
for name, model in models.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), model)
    pipe.fit(train[FEATURES], train["Target"])
    scores[name] = evaluate(name, val["Target"], pipe.predict(val[FEATURES]))

best = min(scores, key=scores.get)
print("\nBest model:", best)
final = make_pipeline(SimpleImputer(strategy="median"), models[best])
both = pd.concat([train, val])
final.fit(both[FEATURES], both["Target"])

print(f"\n--- Test {last} ---")
evaluate("Baseline", test["Target"], test["AQI"])
evaluate(best, test["Target"], final.predict(test[FEATURES]))

joblib.dump({"model": final, "name": best, "features": FEATURES,
             "trained_until": END}, "aqi_model.pkl", compress=3)

libs = [("streamlit", streamlit), ("pandas", pd), ("numpy", np), ("scikit-learn", sklearn),
        ("shap", shap), ("joblib", joblib)]
with open("requirements.txt", "w") as f:
    for name, lib in libs:
        f.write(f"{name}=={lib.__version__}\n")
    import xgboost
    f.write(f"xgboost=={xgboost.__version__}\nrequests\n")
print("\nSaved aqi_model.pkl and requirements.txt. Python", sys.version.split()[0])
