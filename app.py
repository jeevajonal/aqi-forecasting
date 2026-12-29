import streamlit as st
import pandas as pd
import joblib
import shap

st.title("AQI Forecasting and Pollution Analysis")

saved = joblib.load('aqi_model.pkl')
model, features = saved['model'], saved['features']
data = pd.read_csv('cleaned_data.csv', parse_dates=['Date'])

city = st.selectbox("City", sorted(data['City'].unique()))
d = data[data['City'] == city].sort_values('Date').reset_index(drop=True)

for lag in [1, 2, 6]:
    d[f'AQI_lag{lag}'] = d['AQI'].shift(lag)
for w in [3, 7]:
    d[f'AQI_avg{w}'] = d['AQI'].rolling(w, min_periods=1).mean()
d['Month'] = d['Date'].dt.month

valid = d[(d['Date'] >= '2019-01-01') & d['AQI'].notna()]
if valid.empty:
    st.warning("No data from 2019 onwards for this city.")
    st.stop()

dates = valid['Date'].dt.date.tolist()
day = st.selectbox("Forecast from date", dates, index=len(dates) - 1)
row = valid[valid['Date'].dt.date == day]

X = row.reindex(columns=features, fill_value=0)
X[f'City_{city}'] = 1
pred = model.predict(X)[0]

def category(a):
    for limit, name in [(50, 'Good'), (100, 'Satisfactory'), (200, 'Moderate'),
                        (300, 'Poor'), (400, 'Very Poor')]:
        if a <= limit:
            return name
    return 'Severe'

next_day = day + pd.Timedelta(days=1)
c1, c2 = st.columns(2)
c1.metric(f"Actual AQI on {day}", f"{row['AQI'].iloc[0]:.0f}")
c2.metric(f"Predicted AQI for {next_day}", f"{pred:.0f}")

message = f"Predicted category: {category(pred)}"
if pred > 200:
    st.error(message + ". Limit outdoor activity.")
elif pred > 100:
    st.warning(message + ". Sensitive people should take care.")
else:
    st.success(message)

st.subheader("AQI trend")
st.line_chart(d.set_index('Date')['AQI'])

st.subheader("What influenced this prediction")
filled = pd.DataFrame(model[0].transform(X), columns=features)
values = shap.TreeExplainer(model[1]).shap_values(filled)[0]
effect = pd.Series(values, index=features)
top = effect.abs().sort_values(ascending=False).head(8).index
st.bar_chart(effect[top])
st.caption("Positive bars raise the prediction; negative bars lower it. "
           "Forecasts use historical data up to 2020, not live readings.")
