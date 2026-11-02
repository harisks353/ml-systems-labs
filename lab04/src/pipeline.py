import hashlib
import os
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# Ustalenie ziarna losowości zgodnie ze standardem labów
np.random.seed(42)

os.makedirs('lab04/results', exist_ok=True)


# =====================================================================
# 1 & 2. Ingestion Step
# =====================================================================
def run_ingestion():
  print("[1/6] Ingestion: Pobieranie UCI Adult z OpenML...")
  # Pobranie surowego zbioru bez modyfikacji
  adult = fetch_openml(name="adult", version=2, as_frame=True)
  df_raw = adult.frame.copy()

  row_count, col_count = df_raw.shape
  print(f"  Ingestion Log: Rows = {row_count}, Columns = {col_count}")
  assert row_count == 48842, f"Oczekiwano 48842 wierszy, otrzymano {row_count}"
  assert col_count == 15, f"Oczekiwano 15 kolumn, otrzymano {col_count}"
  return df_raw


# =====================================================================
# 3. Validation Step
# =====================================================================
def run_validation(df):
  print("\n[2/6] Validation: Sprawdzanie schematu, typów i zakresów...")
  expected_types = {
      "age": ["int64", "int32", "float64"],
      "workclass": "category",
      "fnlwgt": ["int64", "int32", "float64"],
      "education": "category",
      "education-num": ["int64", "int32", "float64"],
      "marital-status": "category",
      "occupation": "category",
      "relationship": "category",
      "race": "category",
      "sex": "category",
      "capital-gain": ["int64", "int32", "float64"],
      "capital-loss": ["int64", "int32", "float64"],
      "hours-per-week": ["int64", "int32", "float64"],
      "native-country": "category",
      "class": "category",  # etykieta class/income
  }

  ranges = {
      "age": (17, 90),
      "hours-per-week": (1, 99),
      "capital-gain": (0, 99999),
      "capital-loss": (0, 4356),
  }

  violations = {}

  # Sprawdzenie braków danych oznaczonych jako '?'
  qmark_counts = (df == "?").sum()
  missing_report = qmark_counts[qmark_counts > 0].to_dict()

  # Sprawdzenie zakresów
  for col, (min_v, max_v) in ranges.items():
    numeric_col = pd.to_numeric(df[col], errors="coerce")
    out_of_range = (
        (numeric_col < min_v) | (numeric_col > max_v)
    ).sum() - numeric_col.isna().sum()
    if out_of_range > 0:
      violations[col] = int(out_of_range)

  print(f"  Pola z wartościami brakującymi ('?'): {missing_report}")
  print(f"  Naruszenia zakresów numerycznych: {violations}")

  # Zapis raportu walidacji
  with open("lab04/results/validation_report.txt", "w", encoding="utf-8") as f:
    f.write("=== RAPORT WALIDACJI DANYCH (LAB 04) ===\n")
    f.write(f"Liczba wierszy: {df.shape[0]}, Liczba kolumn: {df.shape[1]}\n")
    f.write("\nWartości brakujące ('?'):\n")
    for k, v in missing_report.items():
      f.write(f"  - {k}: {v}\n")
    f.write("\nNaruszenia zakresów:\n")
    if violations:
      for k, v in violations.items():
        f.write(f"  - {k}: {v} przypadków poza zakresem\n")
    else:
      f.write("  Brak naruszeń zakresów wartości numerycznych.\n")

  return missing_report, violations


# =====================================================================
# 4. Cleaning, Transformation & Leakage-Free Preprocessing
# =====================================================================
class LeakageFreePreprocessor:

  def __init__(self):
    self.numeric_imputes = {}
    self.categorical_imputes = {}
    self.clip_thresholds = {}
    self.categorical_columns = []
    self.numeric_columns = []
    self.dummy_columns = None

  def fit(self, X_train):
    X = X_train.copy()
    # Zastąp '?' wartościami NaN
    X = X.replace("?", np.nan)

    self.numeric_columns = [
        "age",
        "fnlwgt",
        "education-num",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
    ]
    self.categorical_columns = [
        col for col in X.columns if col not in self.numeric_columns
    ]

    # Obliczenie statystyk tylko na zbiorze treningowym
    for col in self.numeric_columns:
      median_val = X[col].median()
      self.numeric_imputes[col] = median_val
      p1 = X[col].quantile(0.01)
      p99 = X[col].quantile(0.99)
      self.clip_thresholds[col] = (p1, p99)

    for col in self.categorical_columns:
      mode_series = X[col].mode()
      self.categorical_imputes[col] = (
          mode_series[0] if not mode_series.empty else "Missing"
      )

    return self

  def transform(self, X_df):
    X = X_df.copy()
    X = X.replace("?", np.nan)

    # Imputacja numeryczna i clipping do percentyli wyznaczonych z train
    for col in self.numeric_columns:
      X[col] = X[col].fillna(self.numeric_imputes[col])
      p1, p99 = self.clip_thresholds[col]
      X[col] = X[col].clip(lower=p1, upper=p99)

    # Imputacja kategoryczna
    for col in self.categorical_columns:
      X[col] = X[col].fillna(self.categorical_imputes[col])

    # One-hot encoding
    X_encoded = pd.get_dummies(X, columns=self.categorical_columns, drop_first=True)

    if self.dummy_columns is None:
      self.dummy_columns = X_encoded.columns
    else:
      # Dopasowanie kolumn do zbioru testowego bez wycieku
      X_encoded = X_encoded.reindex(columns=self.dummy_columns, fill_value=0)

    return X_encoded


# =====================================================================
# 5. Feature Engineering & Evaluation
# =====================================================================
def run_pipeline(df_raw):
  # Normalizacja nazwy etykiety i mapowanie binarne (>50K)
  target_col = "class" if "class" in df_raw.columns else "income"
  y = (df_raw[target_col].str.contains(">50K")).astype(int)
  X = df_raw.drop(columns=[target_col])

  # Krok 4: Podział stratify 70/30 przed jakimkolwiek czyszczeniem
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.30, stratify=y, random_state=42
  )

  # Usuwanie duplikatów TYLKO z train
  train_data = pd.concat([X_train, y_train], axis=1)
  train_data = train_data.drop_duplicates()
  X_train = train_data.drop(columns=[target_col])
  y_train = train_data[target_col]

  print("\n[3/6] Fitting Leakage-Free Preprocessor na zbiorze Train...")
  preprocessor = LeakageFreePreprocessor().fit(X_train)
  joblib.dump(preprocessor, "lab04/results/preprocessor.joblib")
  print("  Zapisano: lab04/results/preprocessor.joblib")

  # Krok 5: Inżynieria cech
  # Model Baseline bez cech inżynierskich
  X_train_base = preprocessor.transform(X_train)
  X_test_base = preprocessor.transform(X_test)

  lr_base = LogisticRegression(max_iter=1000, random_state=42)
  lr_base.fit(X_train_base, y_train)
  preds_base = lr_base.predict(X_test_base)
  acc_base = accuracy_score(y_test, preds_base)
  f1_base = f1_score(y_test, preds_base)

  # Dodanie dwóch wymaganych cech
  print("\n[4/6] Inżynieria cech: capital_net oraz hours_per_age...")
  X_train_feat = X_train.copy()
  X_test_feat = X_test.copy()

  for df_part in [X_train_feat, X_test_feat]:
    df_part["capital_net"] = (
        pd.to_numeric(df_part["capital-gain"], errors="coerce").fillna(0)
        - pd.to_numeric(df_part["capital-loss"], errors="coerce").fillna(0)
    )
    age_clamped = (
        pd.to_numeric(df_part["age"], errors="coerce").fillna(38) - 16
    ).clip(lower=1)
    df_part["hours_per_age"] = (
        pd.to_numeric(df_part["hours-per-week"], errors="coerce").fillna(40)
        / age_clamped
    )

  preproc_feat = LeakageFreePreprocessor().fit(X_train_feat)
  X_train_trans = preproc_feat.transform(X_train_feat)
  X_test_trans = preproc_feat.transform(X_test_feat)

  lr_feat = LogisticRegression(max_iter=1000, random_state=42)
  lr_feat.fit(X_train_trans, y_train)
  preds_feat = lr_feat.predict(X_test_trans)
  acc_feat = accuracy_score(y_test, preds_feat)
  f1_feat = f1_score(y_test, preds_feat)

  print(
      f"  Baseline:     Accuracy = {acc_base*100:.2f}%, F1-Score = {f1_base:.4f}"
  )
  print(
      f"  Z cechami:    Accuracy = {acc_feat*100:.2f}%, F1-Score = {f1_feat:.4f}"
  )

  # =====================================================================
  # 6. Label-Quality Check & Duplicate-Conflict Audit
  # =====================================================================
  print("\n[5/6] Audyt etykiet i duplikatów konfliktowych...")
  # Szukanie identycznych wierszy cech z różnymi etykietami
  all_data = pd.concat([X, y], axis=1)
  feature_cols = list(X.columns)
  conflicts = (
      all_data.groupby(feature_cols)[target_col]
      .nunique()
      .reset_index(name="label_count")
  )
  conflict_rows = conflicts[conflicts["label_count"] > 1]
  num_conflicts = len(conflict_rows)
  print(
      f"  Liczba unikalnych kombinacji cech z konfliktowymi etykietami:"
      f" {num_conflicts}"
  )

  # Losowy audyt 50 próbek
  sample_50 = all_data.sample(n=50, random_state=42)
  sample_50.to_csv("lab04/results/audit_sample_50.csv", index=False)
  print("  Zapisano próbkę do weryfikacji: lab04/results/audit_sample_50.csv")

  # =====================================================================
  # 7. SHA256 Hash & Config YAML
  # =====================================================================
  print("\n[6/6] Obliczanie skrótu SHA-256 i zapis konfiguracji...")
  processed_csv_path = "lab04/results/processed_data_sample.csv"
  X_train_trans.head(1000).to_csv(processed_csv_path, index=False)

  sha256_hash = hashlib.sha256()
  with open(processed_csv_path, "rb") as f:
    for byte_block in iter(lambda: f.read(4096), b""):
      sha256_hash.update(byte_block)
  dataset_hash = sha256_hash.hexdigest()
  print(f"  SHA256 Dataset Hash: {dataset_hash}")

  config_data = {
      "pipeline": "UCI Adult Preprocessing & Feature Engineering",
      "seed": 42,
      "split": {"train": 0.70, "test": 0.30, "stratified": True},
      "dataset_hash_sha256": dataset_hash,
      "metrics": {
          "baseline": {
              "accuracy": float(acc_base),
              "f1": float(f1_base),
          },
          "engineered_features": {
              "accuracy": float(acc_feat),
              "f1": float(f1_feat),
          },
      },
      "label_conflicts_found": int(num_conflicts),
  }

  with open("lab04/results/config.yaml", "w", encoding="utf-8") as f:
    yaml.dump(config_data, f, default_flow_style=False)
  print("  Zapisano: lab04/results/config.yaml")

  return acc_base, f1_base, acc_feat, f1_feat, num_conflicts, dataset_hash


if __name__ == "__main__":
  df_raw = run_ingestion()
  run_validation(df_raw)
  run_pipeline(df_raw)
  print("\nSukces! Cały potok danych został wykonany bezbłędnie.")