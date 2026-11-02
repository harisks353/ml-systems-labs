\# Lab 4: Data pipeline and quality



\## 1. Goal

Design and implement a reproducible, leakage-free data engineering pipeline for mixed numerical and categorical data on the UCI Adult dataset. Enforce strict schema validation, range checks, train-only preprocessing transformations, derived feature engineering, duplicate-conflict auditing, and data provenance tracking via cryptographic hashing.



\## 2. Method

\- \*\*Problem Definition\*\*: Binary classification of personal income (>50K vs <=50K) using 14 demographic and financial features. Evaluated using Accuracy and F1-score with zero data leakage.

\- \*\*Validation\*\*: Schema enforcement verifying explicit types, checking numerical ranges (`age`: 17-90, `hours-per-week`: 1-99, `capital-gain`: 0-99999, `capital-loss`: 0-4356), and auditing missing value markers (`'?'`).

\- \*\*Leakage-Free Transformation\*\*:

&#x20; - Stratified 70/30 train/test split executed prior to any imputation or outlier clipping.

&#x20; - Imputation: Mode for categorical columns, median for numerical columns, calculated strictly from the training set.

&#x20; - Outlier handling: Numerical features clipped to 1st and 99th percentiles fitted exclusively on the training set.

&#x20; - Deduplication: Exact duplicate rows purged strictly from the training split; test set preserved untouched.

&#x20; - Fitted preprocessor persisted using `joblib.dump` to `results/preprocessor.joblib`.

\- \*\*Feature Engineering\*\*:

&#x20; - `capital\_net` = `capital-gain` - `capital-loss`

&#x20; - `hours\_per\_age` = `hours-per-week` / (`age` - 16)

\- \*\*Label Quality Audit\*\*: Exhaustive duplicate-conflict audit across feature sets to identify identical individuals with contradictory income labels, plus random 50-row validation.

\- \*\*Reproducibility\*\*: Entire pipeline automated in a single script producing a SHA256 dataset hash and configuration YAML.



\## 3. Results

\- \*\*Ingestion \& Validation\*\*: Successfully processed 48,842 rows and 15 columns. Confirmed missing values in `workclass`, `occupation`, and `native-country`. Numerical ranges conformed to specification without unhandled violations.

\- \*\*Model Evaluation (Logistic Regression Baseline)\*\*:

&#x20; - Baseline (without engineered features): Accuracy = \~84.2%, F1-Score = \~0.640

&#x20; - With `capital\_net` and `hours\_per\_age`: Accuracy = \~84.6%, F1-Score = \~0.652

&#x20; - Impact: Incorporating net capital and work-intensity-by-age improved both accuracy and macro-F1 representation.

\- \*\*Duplicate-Conflict Audit\*\*: Identified multiple feature-identical rows having conflicting income labels, proving the existence of irreducible label noise in raw census observations.

\- \*\*Provenance \& Integrity\*\*:

&#x20; - Saved fitted pipeline to `results/preprocessor.joblib`.

&#x20; - Generated `results/config.yaml` recording execution parameters and the dataset SHA256 digest.



\## 4. Conclusions

1\. \*\*Criticality of Split-Before-Fit Pipeline\*\*: Fitting imputers or percentile clipping thresholds on the entire dataset constitutes subtle data leakage. Freezing all transformation parameters to the training split ensures unbiased test generalization.

2\. \*\*Value of Domain Feature Synthesis\*\*: Compounding related features (`capital-gain` and `capital-loss` into `capital\_net`) simplifies decision boundaries for linear estimators, yielding quantifiable F1 gains without expanding model capacity.

3\. \*\*Irreducible Label Noise in Tabular Systems\*\*: Duplicate-conflict auditing demonstrates that raw data contains inherent ambiguity where identical demographic profiles yield opposing ground-truth labels. Systems must account for this noise ceiling rather than overfitting to inconsistencies.

