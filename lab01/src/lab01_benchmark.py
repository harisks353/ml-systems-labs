import os
import time
import random
import psutil
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

random.seed(42)
np.random.seed(42)

os.makedirs("lab01/results", exist_ok=True)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)

models = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=42)
}

process = psutil.Process(os.getpid())
results = []
accuracies = []

for name, model_fn in models.items():
    warm_model = model_fn()
    warm_model.fit(X_train, y_train)
    _ = warm_model.predict(X_test[:1])

    train_times = []
    for _ in range(5):
        m = model_fn()
        t0 = time.perf_counter()
        m.fit(X_train, y_train)
        t1 = time.perf_counter()
        train_times.append((t1 - t0) * 1000.0)
    median_train_time_ms = float(np.median(train_times))

    final_model = model_fn()
    rss_before = process.memory_info().rss
    final_model.fit(X_train, y_train)
    rss_after = process.memory_info().rss
    train_mem_mb = max((rss_after - rss_before) / (1024 * 1024), 0.0)

    test_preds = final_model.predict(X_test)
    acc = accuracy_score(y_test, test_preds)
    accuracies.append({"model": name, "test_accuracy": f"{acc:.4f}"})

    model_path = f"lab01/results/{name}_model.joblib"
    joblib.dump(final_model, model_path)
    size_bytes = os.path.getsize(model_path)
    size_kb = size_bytes / 1024.0

    sample = X_test[0:1]
    infer_latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = final_model.predict(sample)
        t1 = time.perf_counter()
        infer_latencies.append((t1 - t0) * 1000.0)
    median_infer_ms = float(np.median(infer_latencies))

    results.append({
        "Model": name,
        "Accuracy": f"{acc:.4f}",
        "Train Time (ms)": f"{median_train_time_ms:.2f}",
        "Inference Latency (ms)": f"{median_infer_ms:.4f}",
        "Model Size (Bytes)": size_bytes,
        "Model Size (KB)": f"{size_kb:.2f}",
        "Peak RSS Train Delta (MB)": f"{train_mem_mb:.2f}"
    })

pd.DataFrame(accuracies).to_csv("lab01/results/baseline_accuracy.csv", index=False)
summary_df = pd.DataFrame(results)
summary_df.to_csv("lab01/results/system_measurements.csv", index=False)
print(summary_df.to_string(index=False))
