"""Train the demo model on the training companies only."""

import os

import joblib
import pandas as pd
from xgboost import XGBClassifier

import config
from data_processing import predictors, split_sample


def main():
    df = pd.read_csv(config.SAMPLE_DATA_PATH)
    train, test = split_sample(df)
    print(f"Training rows {len(train)}, held-out rows {len(test)}, excluded {len(df)-len(train)-len(test)}")
    X = predictors(train)
    y = train[config.TARGET_COL]
    model = XGBClassifier(
        objective='binary:logistic', eval_metric='logloss', random_state=42,
        scale_pos_weight=(y == 0).sum() / (y == 1).sum()
    )
    model.fit(X, y)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    # Keep the split with the estimator so legacy full-sample models cannot
    # accidentally produce a report labelled as held out.
    joblib.dump({
        'model': model,
        'test_ids': test[config.COMPANY_ID_COL].unique().tolist(),
    }, config.XGB_MODEL_SAVE_PATH)
    with open(config.TRAINING_COLUMNS_PATH, 'w', encoding='utf-8') as f:
        f.writelines(f"{col}\n" for col in X.columns)
    print(f"Saved model to {config.XGB_MODEL_SAVE_PATH}")


if __name__ == '__main__':
    main()
