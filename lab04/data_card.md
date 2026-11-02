\# Data Card: UCI Adult / Census Income



\## 1. Dataset Overview

\- \*\*Name\*\*: Adult (Census Income)

\- \*\*Source\*\*: UCI Machine Learning Repository via OpenML (`name='adult'`, `version=2`, ID: 1590).

\- \*\*Target Task\*\*: Binary classification predicting whether an individual earns more than $50,000/year (`>50K` vs `<=50K`).

\- \*\*Dimensions\*\*: 48,842 rows and 15 columns (14 features + 1 target).



\## 2. License \& Attribution

\- \*\*License\*\*: Creative Commons Attribution 4.0 International (CC BY 4.0) / Public Domain.

\- \*\*Original Donor\*\*: Ronny Kohavi and Barry Becker, Data Mining and Visualization, Silicon Graphics (1996).



\## 3. Dataset Characteristics \& Schema

\- \*\*Input Features (14)\*\*:

&#x20; - Numeric (6): `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`.

&#x20; - Categorical (8): `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`.

\- \*\*Target (1)\*\*: `class` / `income` (`>50K`, `<=50K`).

\- \*\*Missing Values Policy\*\*: Missing entries are encoded as `'?'`. Imputation uses median for numerical features and mode for categorical features, fitted exclusively on the training split.



\## 4. Known Biases \& Demographic Disparities

\- \*\*Gender Imbalance\*\*: The dataset significantly overrepresents males (\~67% male, \~33% female). The target variable `>50K` is disproportionately associated with male individuals due to historical 1994 wage disparities.

\- \*\*Racial Imbalance\*\*: Approximately 85% of records represent white individuals, leading to lower statistical power and higher error rates for minority demographic slices.

\- \*\*Macroeconomic Temporal Shift\*\*: The data reflects US Census records from 1994. Dollar-denominated thresholds ($50,000) and capital distributions do not reflect modern inflation or contemporary economic reality.



\## 5. Privacy \& Ethical Considerations

\- \*\*PII Anonymization\*\*: Direct identifiers (names, Social Security numbers) were purged prior to dataset release. The `fnlwgt` (final sampling weight) is a census proxy weight.

\- \*\*Re-identification Risk\*\*: High-dimensional combinations of demographic attributes (`age`, `education`, `occupation`, `native-country`) create small demographic clusters, posing potential k-anonymity re-identification risks if linked with external census voter registries.



