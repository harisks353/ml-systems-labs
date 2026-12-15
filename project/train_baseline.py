import json
import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath("lab04/src"))
from pipeline import LeakageFreePreprocessor, run_ingestion, run_validation


def main() -> None:
    np.random.seed(42)
    os.makedirs("project", exist_ok=True)

    df_raw = run_ingestion()
    run_validation(df_raw)

    target_col = "class" if "class" in df_raw.columns else "income"
    y = (df_raw[target_col].str.contains(">50K")).astype(int)
    X = df_raw.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )

    train_data = pd.concat([X_train, y_train], axis=1).drop_duplicates()
    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col]

    for df_part in [X_train, X_test]:
        df_part["capital_net"] = (
            pd.to_numeric(df_part["capital-gain"], errors="coerce").fillna(0)
            - pd.to_numeric(df_part["capital-loss"], errors="coerce").fillna(0)
        )
        age_clamped = (pd.to_numeric(df_part["age"], errors="coerce").fillna(38) - 16).clip(lower=1)
        df_part["hours_per_age"] = (
            pd.to_numeric(df_part["hours-per-week"], errors="coerce").fillna(40) / age_clamped
        )

    preprocessor = LeakageFreePreprocessor().fit(X_train)
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    t0 = time.perf_counter()
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_trans, y_train)
    train_time_sec = round(time.perf_counter() - t0, 4)

    preds = model.predict(X_test_trans)
    probs = model.predict_proba(X_test_trans)[:, 1]

    model_path = "project/baseline_model.joblib"
    joblib.dump({"preprocessor": preprocessor, "model": model}, model_path)
    model_size_kb = round(os.path.getsize(model_path) / 1024.0, 2)

    metrics = {
        "project": "UCI Adult Income Prediction (>50K)",
        "pipeline_source": "lab04/src/pipeline.py",
        "model_type": "LogisticRegression",
        "seed": 42,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_features": int(X_train_trans.shape[1]),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "train_time_sec": train_time_sec,
        "model_size_kb": model_size_kb,
    }

    with open("project/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved project/baseline_model.joblib and project/metrics.json:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()