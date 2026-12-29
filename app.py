import joblib
import pandas as pd
import shap
import streamlit as st

from aqi_core import (BREAKPOINTS, CITIES, POLLUTANTS, add_features, category,
                      daily_aqi, fetch_hourly, search_city)

st.set_page_config(page_title="India AQI Forecast", layout="wide")

SOURCES = {
    "PM2.5": "vehicle exhaust, burning of crop waste or garbage, industry, cooking fuel",
    "PM10": "road and construction dust, industry",
    "NO2": "vehicles and power plants",
    "SO2": "coal burning, power plants, refineries",
    "O3": "forms in sunlight from vehicle and industry gases",
    "CO": "incomplete burning: vehicles and fires",
}


@st.cache_resource
def load_model():
    return joblib.load("aqi_model.pkl")


@st.cache_data(ttl=3600, show_spinner="Getting latest air data...")
def load_places(coords):
    return fetch_hourly(list(coords), past_days=30, forecast_days=2)


@st.cache_data(ttl=86400)
def find(name):
    return search_city(name)


def predict(hourly, lat, lon, saved):
    day = add_features(daily_aqi(hourly), lat, lon)
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    X = day.loc[[today], saved["features"]]
    return day, today, X, float(saved["model"].predict(X)[0])


saved = load_model()
st.title("India AQI Forecast and Pollution Dashboard")

query = st.sidebar.text_input("Type any city or town in India", "Chennai")
OLD_NAMES = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
             "calcutta": "Kolkata", "mysore": "Mysuru", "mangalore": "Mangaluru",
             "trivandrum": "Thiruvananthapuram", "cochin": "Kochi", "poona": "Pune",
             "gurgaon": "Gurugram", "trichy": "Tiruchirappalli", "pondicherry": "Puducherry",
             "vizag": "Visakhapatnam", "baroda": "Vadodara", "allahabad": "Prayagraj"}
typed = query.strip()
name = OLD_NAMES.get(typed.lower(), typed)
matches = find(name) if len(name) >= 2 else []
if not matches:
    st.warning("No place found. Check the spelling.")
    st.stop()
place = st.sidebar.selectbox(
    "Choose the place", matches,
    format_func=lambda m: ", ".join(x for x in [m["name"], m.get("admin2"), m.get("admin1")] if x))
lat, lon = place["latitude"], place["longitude"]

hourly = load_places(((lat, lon),))[0]
day, today, X, pred = predict(hourly, lat, lon, saved)
if pd.isna(X["AQI"].iloc[0]):
    st.error("Today's data is not available for this place yet.")
    st.stop()
now = day.loc[today]
tomorrow = today + pd.Timedelta(days=1)

tab1, tab2, tab3 = st.tabs(["Tomorrow's AQI", "Pollutants (causes)", "All India"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Today ({today:%d %b})", f"{now['AQI']:.0f}", category(now["AQI"]), delta_color="off")
    c2.metric(f"Our forecast ({tomorrow:%d %b})", f"{pred:.0f}", category(pred), delta_color="off")
    ref = day["AQI"].get(tomorrow)
    if pd.notna(ref):
        c3.metric("CAMS forecast (for comparison)", f"{ref:.0f}", category(ref), delta_color="off")
    if pred > 200:
        st.error("Limit outdoor activity.")
    elif pred > 100:
        st.warning("Sensitive people should take care.")
    else:
        st.success("Air quality is expected to be acceptable.")
    st.subheader("Last 30 days")
    st.line_chart(day.loc[:today, "AQI"])
    st.subheader("What influenced this forecast")
    model = saved["model"]
    filled = pd.DataFrame(model[0].transform(X), columns=saved["features"])
    values = shap.TreeExplainer(model[1]).shap_values(filled)[0]
    effect = pd.Series(values, index=saved["features"])
    st.bar_chart(effect[effect.abs().sort_values(ascending=False).head(8).index])
    st.caption("Positive bars raise the forecast, negative bars lower it.")

with tab2:
    main = now["Main"]
    st.subheader(f"Main pollutant today: {main}")
    st.write(f"Common sources of {main}: {SOURCES[main]}.")
    st.caption("These are general sources, not a measurement of what caused it in this place.")
    index = pd.Series({p: now[f"SI_{p}"] for p in POLLUTANTS}, name="Sub-index")
    st.bar_chart(index)
    st.caption("The AQI equals the highest sub-index.")
    st.dataframe(pd.DataFrame({
        "Level today": [round(now[p], 2) for p in POLLUTANTS],
        "Unit": ["mg/m3" if p == "CO" else "ug/m3" for p in POLLUTANTS],
        "'Good' limit": [BREAKPOINTS[p][1] for p in POLLUTANTS],
        "Sub-index": index.round(0).values,
    }, index=POLLUTANTS))
    pick = st.selectbox("Trend of one pollutant", POLLUTANTS)
    st.line_chart(day.loc[:today, pick])

with tab3:
    if st.button("Forecast all capitals and major cities"):
        rows = []
        tables = load_places(tuple(CITIES.values()))
        for (city, (a, b)), table in zip(CITIES.items(), tables):
            d, t, x, p = predict(table, a, b, saved)
            if pd.notna(x["AQI"].iloc[0]):
                rows.append({"City": city, "Today": round(d.loc[t, "AQI"]),
                             "Tomorrow": round(p), "Category": category(p),
                             "Main pollutant": d.loc[t, "Main"], "lat": a, "lon": b})
        table = pd.DataFrame(rows).sort_values("Tomorrow", ascending=False)
        colours = {"Good": "#009933", "Satisfactory": "#84cf33", "Moderate": "#e6c700",
                   "Poor": "#ff8c00", "Very Poor": "#e60000", "Severe": "#7e0023"}
        table["colour"] = table["Category"].map(colours)
        st.map(table, latitude="lat", longitude="lon", color="colour", size=25000)
        st.dataframe(table.drop(columns=["lat", "lon", "colour"]), hide_index=True)

st.caption(f"Data: CAMS global model via Open-Meteo.com (about 45 km grid), not ground station "
           f"readings. Today's value includes forecast hours for the rest of the day. "
           f"Model: {saved['name']}, trained up to {saved['trained_until']}.")

