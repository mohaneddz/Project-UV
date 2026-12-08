"""Score tree models as a nowcast and as a true forecast, next to simple baselines.

Nowcast:  may use same-day weather (radiation, temperature, ...) from the predicted day.
Forecast: only calendar features and the target's own past values.

Usage:  python compare_models.py [--test-days 1095]
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from utils import baselines, preprocess

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

DATA_PATH = os.path.join('data', 'algeria', 'Algeria.csv')
TARGET = 'ALLSKY_SFC_UV_INDEX'
TARGETS = [TARGET, 'TO3']

# UVA, UVB and the radiation columns are (almost) the UV index itself, so they are
# never allowed as features. Same-day all-sky shortwave is the one the notebook kept.
EXCLUDED = ['ALLSKY_SFC_UVA', 'ALLSKY_SFC_UVB', 'ALLSKY_SFC_LW_DWN', 'ALLSKY_KT', 'CLRSKY_SFC_SW_DWN']


def models():
    out = {'RandomForest': lambda: RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)}
    if LGBMRegressor is not None:
        out['LightGBM'] = lambda: LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1)
    return out


def run(test_days):
    _, _, full = preprocess.full_pipeline(DATA_PATH, test_days=test_days, target_col=TARGET)
    full = full.drop(columns=EXCLUDED, errors='ignore')
    rows = []

    for mode, forecast_mode in (('nowcast', False), ('forecast', True)):
        X_train, X_test, y_train, y_test, _ = preprocess.prepare_for_ml(
            full, TARGETS, test_days=test_days, forecast_mode=forecast_mode
        )
        for name, build in models().items():
            model = build().fit(X_train, y_train[TARGET])
            pred = model.predict(X_test)
            rows.append((f'{name} ({mode})', baselines.rmse(y_test[TARGET], pred), baselines.mae(y_test[TARGET], pred)))

    y_true = y_test[TARGET]
    for name, pred in (
        ('Persistence', baselines.persistence(full[TARGET], y_true.index)),
        ('Climatology (day of year)', baselines.climatology(full[TARGET], y_true.index)),
    ):
        rows.append((name, baselines.rmse(y_true, pred), baselines.mae(y_true, pred)))

    table = pd.DataFrame(rows, columns=['Model', 'RMSE', 'MAE']).sort_values('RMSE').reset_index(drop=True)
    return table, len(y_true), y_true.index.min().date(), y_true.index.max().date()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-days', type=int, default=1095, help='length of the hold-out window in days')
    args = parser.parse_args()

    table, n, start, end = run(args.test_days)
    print(f'Hold-out: {n} days ({start} to {end})\n')
    print(table.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    os.makedirs('output', exist_ok=True)
    table.to_csv(os.path.join('output', 'model_comparison.csv'), index=False)
    print('\nSaved output/model_comparison.csv')


if __name__ == '__main__':
    main()
