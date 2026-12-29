"""Shared code for training and the website: data download, Indian AQI, features."""
import time
import pandas as pd
import requests

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"

API_NAMES = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "NO2",
             "sulphur_dioxide": "SO2", "ozone": "O3", "carbon_monoxide": "CO"}
POLLUTANTS = list(API_NAMES.values())

# State / UT capitals and major cities (used for training and the India overview)
CITIES = {
    "Amaravati": (16.51, 80.52), "Itanagar": (27.08, 93.61), "Guwahati": (26.14, 91.74),
    "Patna": (25.59, 85.14), "Raipur": (21.25, 81.63), "Panaji": (15.49, 73.83),
    "Ahmedabad": (23.02, 72.57), "Gurugram": (28.46, 77.03), "Shimla": (31.10, 77.17),
    "Ranchi": (23.34, 85.31), "Bengaluru": (12.97, 77.59), "Thiruvananthapuram": (8.52, 76.94),
    "Bhopal": (23.26, 77.41), "Mumbai": (19.08, 72.88), "Imphal": (24.82, 93.94),
    "Shillong": (25.58, 91.89), "Aizawl": (23.73, 92.72), "Kohima": (25.67, 94.11),
    "Bhubaneswar": (20.30, 85.82), "Chandigarh": (30.73, 76.78), "Jaipur": (26.91, 75.79),
    "Gangtok": (27.33, 88.61), "Chennai": (13.08, 80.27), "Hyderabad": (17.39, 78.49),
    "Agartala": (23.83, 91.29), "Lucknow": (26.85, 80.95), "Dehradun": (30.32, 78.03),
    "Kolkata": (22.57, 88.36), "Port Blair": (11.62, 92.73), "Silvassa": (20.27, 73.01),
    "New Delhi": (28.61, 77.21), "Srinagar": (34.08, 74.80), "Leh": (34.15, 77.58),
    "Kavaratti": (10.57, 72.64), "Puducherry": (11.94, 79.81), "Coimbatore": (11.02, 76.96),
}

# CPCB National AQI: concentration at the top of each band.
# Units are ug/m3, except CO which is mg/m3.
INDEX_POINTS = [0, 50, 100, 200, 300, 400, 500]
BREAKPOINTS = {
    "PM2.5": [0, 30, 60, 90, 120, 250, 380],
    "PM10": [0, 50, 100, 250, 350, 430, 510],
    "NO2": [0, 40, 80, 180, 280, 400, 520],
    "SO2": [0, 40, 80, 380, 800, 1600, 2400],
    "O3": [0, 50, 100, 168, 208, 748, 1000],
    "CO": [0, 1, 2, 10, 17, 34, 50],
}


def get_json(url, params, tries=5):
    for attempt in range(tries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 429 and attempt < tries - 1:  # too many requests
            time.sleep(65)
            continue
        r.raise_for_status()
        return r.json()


def fetch_hourly(coords, **period):
    """coords is a list of (lat, lon). Returns one hourly table per place."""
    params = {"latitude": ",".join(str(c[0]) for c in coords),
              "longitude": ",".join(str(c[1]) for c in coords),
              "hourly": ",".join(API_NAMES), "domains": "cams_global",
              "timezone": "Asia/Kolkata", **period}
    result = get_json(AIR_URL, params)
    result = result if isinstance(result, list) else [result]
    tables = []
    for item in result:
        df = pd.DataFrame(item["hourly"]).rename(columns=API_NAMES)
        df["time"] = pd.to_datetime(df["time"])
        tables.append(df.set_index("time").astype(float))
    return tables


def sub_index(value, pollutant):
    if pd.isna(value):
        return float("nan")
    points = BREAKPOINTS[pollutant]
    value = max(value, 0)
    for i in range(1, len(points)):
        if value <= points[i]:
            low, high = points[i - 1], points[i]
            return INDEX_POINTS[i - 1] + (value - low) * (INDEX_POINTS[i] - INDEX_POINTS[i - 1]) / (high - low)
    return 500.0


def daily_aqi(hourly):
    """Daily values the CPCB way: 24h mean, but highest 8h mean for CO and O3."""
    h = hourly.asfreq("h").copy()
    h["CO"] = h["CO"] / 1000  # ug/m3 to mg/m3
    day = h.resample("D").mean().where(h.resample("D").count() >= 16)
    for p in ["CO", "O3"]:
        day[p] = h[p].rolling(8, min_periods=6).mean().resample("D").max()
        day.loc[h[p].resample("D").count() < 16, p] = float("nan")
    for p in POLLUTANTS:
        day[f"SI_{p}"] = day[p].apply(sub_index, args=(p,))
    si = day[[f"SI_{p}" for p in POLLUTANTS]]
    enough = (si.count(axis=1) >= 3) & (day["PM2.5"].notna() | day["PM10"].notna())
    day["AQI"] = si.max(axis=1).where(enough)
    day["Main"] = si[enough].idxmax(axis=1).str.replace("SI_", "")
    return day


def add_features(day, lat, lon):
    d = day.copy()
    for lag in [1, 2, 6]:
        d[f"AQI_lag{lag}"] = d["AQI"].shift(lag)
    for w in [3, 7]:
        d[f"AQI_avg{w}"] = d["AQI"].rolling(w, min_periods=1).mean()
    d["Month"] = d.index.month
    d["Latitude"], d["Longitude"] = lat, lon
    return d


FEATURES = POLLUTANTS + ["AQI", "AQI_lag1", "AQI_lag2", "AQI_lag6",
                         "AQI_avg3", "AQI_avg7", "Month", "Latitude", "Longitude"]


def category(aqi):
    for limit, name in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
                        (300, "Poor"), (400, "Very Poor")]:
        if aqi <= limit:
            return name
    return "Severe"


def search_city(name):
    """Any city or town in India."""
    result = get_json(GEO_URL, {"name": name, "countryCode": "IN", "count": 10})
    return result.get("results", [])
