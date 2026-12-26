"""One source of held-out predictions for both reports."""

import os

import joblib
import pandas as pd

import config
from data_processing import predictors, split_sample


def load_predictions():
    if not os.path.isfile(config.XGB_MODEL_SAVE_PATH):
        raise FileNotFoundError("Missing model. Run python src/train.py first.")
    saved = joblib.load(config.XGB_MODEL_SAVE_PATH)
    _, test = split_sample(pd.read_csv(config.SAMPLE_DATA_PATH))
    if not isinstance(saved, dict) or saved.get('test_ids') != test[config.COMPANY_ID_COL].unique().tolist():
        raise ValueError("Model has no matching holdout. Run python src/train.py again.")
    model = saved['model']
    X = predictors(test)
    probabilities = model.predict_proba(X)[:, 1]
    os.makedirs(config.IMAGES_DIR, exist_ok=True)
    return model, test[config.TARGET_COL], probabilities
