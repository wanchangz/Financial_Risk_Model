"""Paths and defaults for the bundled demonstration."""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
SAMPLE_DATA_PATH = os.path.join(DATA_DIR, 'sample_data.csv')
XGB_MODEL_SAVE_PATH = os.path.join(MODELS_DIR, 'xgboost_model.joblib')
TRAINING_COLUMNS_PATH = os.path.join(MODELS_DIR, 'training_columns.txt')

COMPANY_ID_COL = 'company_id'
TARGET_COL = 'default_status'
YEAR_COL = 'year'
MONTH_COL = 'month'
DEFAULT_YEAR_COL = 'default_year'
DEFAULT_MONTH_COL = 'default_month'
DECISION_THRESHOLD = 0.5
