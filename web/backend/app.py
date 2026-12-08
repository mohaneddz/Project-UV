from datetime import datetime, timedelta
import os

from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
ALGERIA_DATA = os.path.join(DATA_DIR, 'algeria', 'Algeria.csv')
COUNTRIES_UV_DIR = os.path.join(DATA_DIR, 'countries', 'uv')

UV_COLUMNS = ('ALLSKY_SFC_UV_INDEX', 'UV_INDEX', 'uv_index')

# The dataset stores daily mean UV. WHO categories refer to the solar noon peak, so the
# mean is multiplied by this assumed factor (not fitted to measurements).
PEAK_FACTOR = 3.8

# Rough typical peak UV by country, used only when a country has no UV data of its own.
# These are assumptions, not measurements.
ASSUMED_PEAK_UV = {
    'Algeria': 9.0, 'Argentina': 7.5, 'Australia': 11.0, 'Brazil': 10.0, 'Canada': 5.5,
    'China': 7.0, 'Egypt': 9.5, 'France': 6.0, 'Germany': 5.5, 'India': 9.0,
    'Indonesia': 11.0, 'Italy': 7.0, 'Japan': 6.5, 'Kenya': 11.0, 'Mexico': 9.0,
    'Morocco': 8.5, 'Nigeria': 10.0, 'Russia': 4.5, 'Saudi Arabia': 10.0,
    'South Africa': 9.0, 'Spain': 8.0, 'Sweden': 4.0, 'Tunisia': 8.5, 'Turkey': 7.5,
    'Uganda': 10.5, 'United Kingdom': 5.0, 'United States': 7.0, 'USA': 7.0,
}
DEFAULT_PEAK_UV = 7.0

CLIMATOLOGY_WINDOW_DAYS = 7

FORECAST_DISCLAIMER = (
    "Climatology, not a weather forecast: each value is the historical average for that "
    "time of year at one NASA POWER grid point."
)
PREDICT_DISCLAIMER = (
    "Illustrative estimate from a hand-tuned formula around the historical average. "
    "It is not a trained model and the cloud, aerosol and hour effects are assumptions."
)

_data_cache = {}


def get_available_countries():
    countries = ['Algeria']
    if os.path.exists(COUNTRIES_UV_DIR):
        for name in os.listdir(COUNTRIES_UV_DIR):
            if name.endswith('.csv'):
                countries.append(name[:-4])
    return sorted(set(countries))


def load_country_data(country):
    if country in _data_cache:
        return _data_cache[country]

    if country == 'Algeria':
        path = ALGERIA_DATA
    elif country in get_available_countries():
        path = os.path.join(COUNTRIES_UV_DIR, f'{country}.csv')
    else:
        return None

    if not os.path.exists(path):
        return None

    try:
        df = pd.read_csv(path, parse_dates=['Date'])
    except Exception as exc:
        print(f"Error loading {country}: {exc}")
        return None

    _data_cache[country] = df
    return df


def find_uv_column(df):
    for col in UV_COLUMNS:
        if col in df.columns and df[col].notna().sum() > 100:
            return col
    return None


def window_mean(df, column, date):
    """Mean of a column on days within +/- CLIMATOLOGY_WINDOW_DAYS of this day of year."""
    if column is None or column not in df.columns:
        return None
    doy = df['Date'].dt.dayofyear
    gap = (doy - date.timetuple().tm_yday).abs()
    gap = np.minimum(gap, 365 - gap)
    values = df.loc[gap <= CLIMATOLOGY_WINDOW_DAYS, column].dropna()
    return float(values.mean()) if len(values) else None


def get_condition(uv_val):
    if uv_val < 3:
        return "Clear"
    if uv_val < 6:
        return "Partly Cloudy"
    if uv_val < 8:
        return "Sunny"
    return "Very Sunny"


def get_risk_level(uv_index):
    if uv_index < 3:
        return "Low"
    if uv_index < 6:
        return "Moderate"
    if uv_index < 8:
        return "High"
    if uv_index < 11:
        return "Very High"
    return "Extreme"


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})


@app.route('/api/countries', methods=['GET'])
def list_countries():
    return jsonify({"countries": get_available_countries()})


@app.route('/api/forecast', methods=['GET'])
def get_forecast():
    """Seven days of climatological UV for a country, plus monthly and yearly history."""
    country = request.args.get('country', 'Algeria')
    df = load_country_data(country)
    if df is None:
        return jsonify({"error": f"No data available for {country}"}), 404

    uv_col = find_uv_column(df)
    assumed_peak = ASSUMED_PEAK_UV.get(country, DEFAULT_PEAK_UV)
    uv_source = "historical data" if uv_col else "assumed baseline"
    temp_col = 'T2M' if 'T2M' in df.columns else None
    ozone_col = 'TO3' if 'TO3' in df.columns else None

    today = datetime.now()
    forecast_data = []
    for offset in range(7):
        date = today + timedelta(days=offset)
        mean_uv = window_mean(df, uv_col, date)
        peak_uv = mean_uv * PEAK_FACTOR if mean_uv is not None else assumed_peak
        avg_temp = window_mean(df, temp_col, date)
        avg_ozone = window_mean(df, ozone_col, date)

        forecast_data.append({
            "date": date.strftime('%Y-%m-%d'),
            "uv_max": round(peak_uv, 2),
            "uv_avg": round(mean_uv if mean_uv is not None else peak_uv / PEAK_FACTOR, 2),
            "temp_c": round(avg_temp, 1) if avg_temp is not None else None,
            "ozone": round(avg_ozone, 1) if avg_ozone is not None else None,
            "condition": get_condition(peak_uv),
        })

    monthly_avg = []
    yearly_trend = []
    if uv_col:
        by_month = df.groupby(df['Date'].dt.month)[uv_col].mean().dropna()
        for month, raw_avg in by_month.items():
            monthly_avg.append({
                "month": int(month),
                "month_name": datetime(2000, int(month), 1).strftime('%b'),
                "uv_avg": round(float(raw_avg), 2),
                "uv_peak": round(float(raw_avg) * PEAK_FACTOR, 2),
            })

        by_year = df.groupby(df['Date'].dt.year)[uv_col].mean().dropna().tail(15)
        for year, raw_avg in by_year.items():
            yearly_trend.append({"year": int(year), "avg_uv": round(float(raw_avg) * PEAK_FACTOR, 2)})

    current_uv = forecast_data[0]['uv_max']
    return jsonify({
        "location": country,
        "method": "climatology",
        "uv_source": uv_source,
        "disclaimer": FORECAST_DISCLAIMER,
        "forecast": forecast_data,
        "current_uv": current_uv,
        "current_temp": forecast_data[0]['temp_c'],
        "risk_level": get_risk_level(current_uv),
        "monthly_averages": monthly_avg,
        "yearly_trend": yearly_trend,
    })


@app.route('/api/predict/uv', methods=['POST'])
def predict_uv():
    """Illustrative UV estimate from simple multiplicative adjustments around the average."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        country = data.get('country', 'Algeria')
        ozone = float(data.get('ozone', 300))
        cloud_cover = float(data.get('cloud_cover', 50))
        aerosol = float(data.get('aerosol', 1.5))
        temperature = float(data.get('temperature', 25))
        hour = float(data.get('hour', 12))
    except (TypeError, ValueError):
        return jsonify({"error": "ozone, cloud_cover, aerosol, temperature and hour must be numbers"}), 400

    df = load_country_data(country)
    baseline_uv = ASSUMED_PEAK_UV.get(country, DEFAULT_PEAK_UV)
    country_avg_ozone = 300.0
    country_avg_temp = 25.0

    if df is not None:
        uv_col = find_uv_column(df)
        if uv_col:
            seasonal_mean = window_mean(df, uv_col, datetime.now())
            if seasonal_mean is not None and seasonal_mean > 0.1:
                baseline_uv = seasonal_mean * PEAK_FACTOR
        if 'TO3' in df.columns and df['TO3'].notna().any():
            country_avg_ozone = float(df['TO3'].mean())
        if 'T2M' in df.columns and df['T2M'].notna().any():
            country_avg_temp = float(df['T2M'].mean())

    solar_factor = 1 - (abs(12 - hour) / 12) * 0.8
    ozone_factor = 1 + ((country_avg_ozone - ozone) / country_avg_ozone) * 0.3
    cloud_factor = 1 - (cloud_cover / 100) * 0.7
    aerosol_factor = 1 - (aerosol / 5) * 0.2
    temp_factor = 1 + ((temperature - country_avg_temp) / max(country_avg_temp, 10)) * 0.1

    uv_prediction = baseline_uv * solar_factor * ozone_factor * cloud_factor * aerosol_factor * temp_factor
    uv_prediction = max(0.0, min(12.0, uv_prediction))

    return jsonify({
        "prediction": round(uv_prediction, 2),
        "risk_level": get_risk_level(uv_prediction),
        "country": country,
        "country_baseline": round(float(baseline_uv), 2),
        "method": "heuristic",
        "disclaimer": PREDICT_DISCLAIMER,
        "factors": {
            "solar_position": round(solar_factor, 3),
            "ozone_effect": round(ozone_factor, 3),
            "cloud_effect": round(cloud_factor, 3),
            "aerosol_effect": round(aerosol_factor, 3),
            "temperature_effect": round(temp_factor, 3),
        },
        "status": "Estimated",
    })


if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1', port=5000)
