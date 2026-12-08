"""Reference forecasts every model has to beat."""

import numpy as np
import pandas as pd


def persistence(series, test_index):
    """Predict each day as the previous day's value."""
    return series.shift(1).reindex(test_index)


def climatology(series, test_index):
    """Predict each day as the training average for the same day of year.

    Only observations before the first test day are used, so nothing leaks in.
    """
    history = series.loc[: test_index[0]].iloc[:-1]
    by_day = history.groupby(history.index.dayofyear).mean()
    return pd.Series(test_index.dayofyear, index=test_index).map(by_day)


def rmse(y_true, y_pred):
    mask = ~(np.isnan(np.asarray(y_true, float)) | np.isnan(np.asarray(y_pred, float)))
    diff = np.asarray(y_true, float)[mask] - np.asarray(y_pred, float)[mask]
    return float(np.sqrt(np.mean(diff ** 2)))


def mae(y_true, y_pred):
    mask = ~(np.isnan(np.asarray(y_true, float)) | np.isnan(np.asarray(y_pred, float)))
    return float(np.mean(np.abs(np.asarray(y_true, float)[mask] - np.asarray(y_pred, float)[mask])))
