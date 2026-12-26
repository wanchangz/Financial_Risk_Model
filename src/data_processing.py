"""Shared sample preparation for the training and reporting scripts."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def create_features(df):
    """Match each company's observations to the same month one year earlier."""
    keys = [config.COMPANY_ID_COL, config.YEAR_COL, config.MONTH_COL]
    df = df.sort_values(keys).copy()
    if df.duplicated(keys).any():
        raise ValueError("Expected one report per company, year and month")

    # Name the ratios after the actual fields available in the sample.
    df['assets_to_equity'] = df['total_assets'] / df['total_equity']
    df['current_assets_to_short_term_debt'] = df['total_current_assets'] / df['short_term_debt']

    metrics = ['revenue', 'net_profit', 'total_assets']
    previous = df[keys + metrics].copy()
    previous[config.YEAR_COL] += 1
    previous = previous.set_index(keys).reindex(pd.MultiIndex.from_frame(df[keys]))
    previous.index = df.index
    for col in metrics:
        df[f'{col}_yoy_growth'] = df[col] / previous[col] - 1

    # A missing or zero comparison amount cannot support a growth estimate.
    derived = ['assets_to_equity', 'current_assets_to_short_term_debt']
    derived.extend(f'{col}_yoy_growth' for col in metrics)
    df[derived] = df[derived].replace([np.inf, -np.inf], np.nan).fillna(0)
    return df


def split_sample(df):
    """Reserve entire companies and exclude reports at or after a known default."""
    if not df[config.TARGET_COL].isin([0, 1]).all() or df[config.COMPANY_ID_COL].isna().any():
        raise ValueError("Each report requires a company ID and a binary default label")
    report = df[config.YEAR_COL] * 100 + df[config.MONTH_COL]
    event = df[config.DEFAULT_YEAR_COL] * 100 + df[config.DEFAULT_MONTH_COL]
    eligible = df.loc[~(df[config.TARGET_COL].eq(1) & report.ge(event))]
    outcomes = eligible.groupby(config.COMPANY_ID_COL, sort=True)[config.TARGET_COL].max()
    if outcomes.nunique() != 2 or outcomes.value_counts().min() < 2:
        raise ValueError("Need at least two companies in each class to split the sample")
    train_ids, test_ids = train_test_split(
        outcomes.index, test_size=0.2, stratify=outcomes, random_state=42
    )
    train = eligible[eligible[config.COMPANY_ID_COL].isin(train_ids)]
    test = eligible[eligible[config.COMPANY_ID_COL].isin(test_ids)]
    if test[config.TARGET_COL].nunique() != 2 or train[config.TARGET_COL].nunique() != 2:
        raise ValueError("Both training and evaluation require both classes")
    return create_features(train), create_features(test)


def predictors(df):
    return df.drop(columns=[
        config.TARGET_COL, config.COMPANY_ID_COL, config.YEAR_COL, config.MONTH_COL,
        config.DEFAULT_YEAR_COL, config.DEFAULT_MONTH_COL, 'report_period'
    ], errors='ignore').replace([np.inf, -np.inf], np.nan)
