"""Data preprocessing utilities for UV time series prediction."""

import pandas as pd
import numpy as np


def load_data(filepath, date_col=None, date_format=None):
    """Load CSV data and convert date column to datetime index.
    
    Args:
        filepath: Path to CSV file
        date_col: Name of date column (auto-detected if None)
        date_format: Date format string (auto-detected if None)
        
    Returns:
        DataFrame with datetime index
    """
    df = pd.read_csv(filepath, dtype=str)
    
    # Auto-detect date column and format
    if date_col is None:
        if 'Date' in df.columns:
            date_col = 'Date'
            date_format = '%Y-%m-%d'
        elif 'YYYYMMDD' in df.columns:
            date_col = 'YYYYMMDD'
            date_format = '%Y%m%d'
        else:
            raise ValueError("Could not detect date column. Expected 'Date' or 'YYYYMMDD'.")
    
    if date_format is None:
        if date_col == 'Date':
            date_format = '%Y-%m-%d'
        elif date_col == 'YYYYMMDD':
            date_format = '%Y%m%d'
        else:
            raise ValueError(f"Unknown date column '{date_col}'. Provide date_format.")
    
    df[date_col] = pd.to_datetime(df[date_col], format=date_format)
    df.set_index(date_col, inplace=True)
    df = df.sort_index()

    # If the frequency can be inferred, regularize the index so time-series models
    # see a consistent spacing (missing dates become NaN for later interpolation).
    inferred_freq = pd.infer_freq(df.index)
    if inferred_freq:
        df = df.asfreq(inferred_freq)

    return df


def convert_to_numeric(df):
    """Convert all columns to numeric type.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with numeric columns
    """
    df_numeric = df.copy()
    for col in df_numeric.columns:
        df_numeric[col] = pd.to_numeric(df_numeric[col], errors='coerce')
    return df_numeric


def trim_leading_missing(df, target_col):
    """Drop rows before the first real observation of ``target_col``.

    NASA UV columns start years after the meteorological columns. Filling that
    gap would invent data, so the series is cut where real observations begin.
    """
    if target_col not in df.columns:
        return df
    first = df[target_col].first_valid_index()
    return df if first is None else df.loc[first:]


def handle_missing_values(df, method='interpolate', fill_value=None, limit=7):
    """Handle missing values in DataFrame without inventing data at the edges.

    Args:
        df: Input DataFrame
        method: 'interpolate', 'ffill', 'bfill', 'drop', or 'fill'
        fill_value: Value to use if method='fill'
        limit: Longest gap (in rows) that interpolation or filling may bridge

    Returns:
        DataFrame with short interior gaps filled. Leading and trailing gaps
        are left as NaN so they can be dropped or trimmed explicitly.
    """
    df_clean = df.copy()

    if method == 'interpolate':
        df_clean = df_clean.interpolate(method='linear', limit=limit, limit_area='inside')
    elif method == 'ffill':
        df_clean = df_clean.ffill(limit=limit)
    elif method == 'bfill':
        df_clean = df_clean.bfill(limit=limit)
    elif method == 'drop':
        df_clean = df_clean.dropna()
    elif method == 'fill' and fill_value is not None:
        df_clean = df_clean.fillna(fill_value)

    return df_clean


def create_lag_features(df, columns, lags=[1, 7, 14, 30]):
    """Create lagged features for time series.
    
    Args:
        df: Input DataFrame
        columns: List of column names to create lags for
        lags: List of lag periods
        
    Returns:
        DataFrame with added lag features
    """
    df_lagged = df.copy()
    
    for col in columns:
        if col in df.columns:
            for lag in lags:
                df_lagged[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    return df_lagged


def create_rolling_features(df, columns, windows=[7, 14, 30]):
    """Create rolling window statistics over past days only (shifted by one day).
    
    Args:
        df: Input DataFrame
        columns: List of column names
        windows: List of window sizes
        
    Returns:
        DataFrame with rolling features
    """
    df_rolling = df.copy()
    
    for col in columns:
        if col in df.columns:
            for window in windows:
                df_rolling[f'{col}_rolling_mean_{window}'] = df[col].shift(1).rolling(window).mean()
                df_rolling[f'{col}_rolling_std_{window}'] = df[col].shift(1).rolling(window).std()
    
    return df_rolling


def create_time_features(df):
    """Extract time-based features from datetime index.
    
    Args:
        df: DataFrame with datetime index
        
    Returns:
        DataFrame with time features
    """
    df_time = df.copy()
    
    df_time['year'] = df_time.index.year
    df_time['month'] = df_time.index.month
    df_time['day'] = df_time.index.day
    df_time['dayofweek'] = df_time.index.dayofweek
    df_time['dayofyear'] = df_time.index.dayofyear
    df_time['quarter'] = df_time.index.quarter
    df_time['is_weekend'] = (df_time.index.dayofweek >= 5).astype(int)
    
    return df_time


def split_train_test(df, test_days=30):
    """Split data into train and test sets.
    
    Args:
        df: Input DataFrame
        test_days: Number of days for test set
        
    Returns:
        Tuple of (train_df, test_df)
    """
    if test_days >= len(df):
        test_days = max(1, len(df) - 1)

    train_size = len(df) - test_days
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    return train_df, test_df


CALENDAR_FEATURES = ('year', 'month', 'day', 'dayofweek', 'dayofyear', 'quarter', 'is_weekend')


def is_history_or_calendar(col, target_cols):
    """True for calendar columns and lag/rolling features built from the targets."""
    return col in CALENDAR_FEATURES or any(col.startswith(f'{t}_') for t in target_cols)


def prepare_for_ml(df, target_cols, feature_cols=None, test_days=30, forecast_mode=False):
    """Prepare data for ML models with features and train/test split.
    
    Args:
        df: Input DataFrame
        target_cols: List of target column names
        feature_cols: List of feature column names (None = all except targets)
        test_days: Number of days for test set
        forecast_mode: If True, only calendar and own-history (lag/rolling)
            features are used, so nothing from the predicted day leaks in.
            If False the same-day weather columns are kept (a nowcast).

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names)
    """
    # Create features
    df_features = create_time_features(df)
    df_features = create_lag_features(df_features, target_cols, lags=[1, 7, 14])
    df_features = create_rolling_features(df_features, target_cols, windows=[7, 14])
    df_features = df_features.sort_index()
    
    # Drop rows with NaN (from lag/rolling)
    df_features = df_features.dropna()
    
    # Define features
    if feature_cols is None:
        feature_cols = [col for col in df_features.columns if col not in target_cols]
        if forecast_mode:
            feature_cols = [col for col in feature_cols if is_history_or_calendar(col, target_cols)]
    
    # Split
    train_df, test_df = split_train_test(df_features, test_days)
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_cols]
    X_test = test_df[feature_cols]
    y_test = test_df[target_cols]
    
    return X_train, X_test, y_train, y_test, feature_cols


def prepare_sequences(data, lookback=30):
    """Prepare sequences for deep learning models.
    
    Args:
        data: Numpy array or Series
        lookback: Number of timesteps to look back
        
    Returns:
        Tuple of (X, y) arrays
    """
    X, y = [], []
    
    for i in range(lookback, len(data)):
        X.append(data[i-lookback:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)


def full_pipeline(filepath, test_days=365, target_col=None):
    """Complete preprocessing pipeline.

    Args:
        filepath: Path to data file
        test_days: Number of days for test set
        target_col: Column whose first real observation marks the start of the
            usable series. Defaults to the UV index column when present.

    Returns:
        Tuple of (train_df, test_df, full_df)
    """
    df = load_data(filepath)
    df = convert_to_numeric(df)

    if target_col is None:
        for candidate in ('ALLSKY_SFC_UV_INDEX', 'UVIEF'):
            if candidate in df.columns:
                target_col = candidate
                break

    if target_col is not None:
        df = trim_leading_missing(df, target_col)

    df = handle_missing_values(df, method='interpolate')
    df = df.dropna(subset=[target_col]) if target_col else df

    train_df, test_df = split_train_test(df, test_days)

    return train_df, test_df, df
