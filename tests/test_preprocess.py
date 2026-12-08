import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, relative_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preprocess = load_module('preprocess', 'utils/preprocess.py')
baselines = load_module('baselines', 'utils/baselines.py')


def make_frame(days=60, missing_head=20):
    index = pd.date_range('2020-01-01', periods=days, freq='D')
    uv = pd.Series(np.linspace(1.0, 2.0, days), index=index)
    uv.iloc[:missing_head] = np.nan
    return pd.DataFrame({
        'ALLSKY_SFC_UV_INDEX': uv,
        'TO3': np.linspace(280, 320, days),
        'T2M': np.linspace(10, 20, days),
    }, index=index)


def test_interpolation_never_invents_leading_values():
    df = make_frame()
    filled = preprocess.handle_missing_values(df)
    assert filled['ALLSKY_SFC_UV_INDEX'].iloc[:20].isna().all()


def test_interpolation_bridges_only_short_interior_gaps():
    df = make_frame(missing_head=0)
    df.iloc[10:13, 0] = np.nan
    df.iloc[20:35, 0] = np.nan
    filled = preprocess.handle_missing_values(df, limit=7)
    assert filled['ALLSKY_SFC_UV_INDEX'].iloc[10:13].notna().all()
    assert filled['ALLSKY_SFC_UV_INDEX'].iloc[28:35].isna().all()


def test_trim_leading_missing_starts_at_first_observation():
    df = make_frame()
    trimmed = preprocess.trim_leading_missing(df, 'ALLSKY_SFC_UV_INDEX')
    assert trimmed.index[0] == df.index[20]
    assert trimmed['ALLSKY_SFC_UV_INDEX'].notna().all()


def test_rolling_features_exclude_the_current_day():
    df = make_frame(missing_head=0)
    out = preprocess.create_rolling_features(df, ['ALLSKY_SFC_UV_INDEX'], windows=[3])
    day = df.index[10]
    expected = df['ALLSKY_SFC_UV_INDEX'].iloc[7:10].mean()
    assert out.loc[day, 'ALLSKY_SFC_UV_INDEX_rolling_mean_3'] == pytest.approx(expected)


def test_lag_features_use_past_values():
    df = make_frame(missing_head=0)
    out = preprocess.create_lag_features(df, ['ALLSKY_SFC_UV_INDEX'], lags=[1])
    assert out['ALLSKY_SFC_UV_INDEX_lag_1'].iloc[5] == df['ALLSKY_SFC_UV_INDEX'].iloc[4]


def test_forecast_mode_keeps_only_history_and_calendar():
    df = make_frame(days=120, missing_head=0)
    targets = ['ALLSKY_SFC_UV_INDEX', 'TO3']
    *_, features = preprocess.prepare_for_ml(df, targets, test_days=10, forecast_mode=True)
    assert 'T2M' not in features
    assert 'ALLSKY_SFC_UV_INDEX_lag_1' in features
    assert 'month' in features

    *_, nowcast_features = preprocess.prepare_for_ml(df, targets, test_days=10, forecast_mode=False)
    assert 'T2M' in nowcast_features


def test_split_keeps_time_order():
    df = make_frame(missing_head=0)
    train, test = preprocess.split_train_test(df, test_days=10)
    assert train.index.max() < test.index.min()
    assert len(test) == 10


def test_climatology_ignores_the_test_period():
    index = pd.date_range('2019-01-01', '2021-12-31', freq='D')
    series = pd.Series(1.0, index=index)
    series.loc['2021-06-01':] = 100.0
    test_index = pd.date_range('2021-06-01', '2021-06-05', freq='D')
    assert baselines.climatology(series, test_index).max() == pytest.approx(1.0)


def test_persistence_is_yesterday():
    index = pd.date_range('2021-01-01', periods=5, freq='D')
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=index)
    assert baselines.persistence(series, index[2:]).tolist() == [2.0, 3.0, 4.0]
