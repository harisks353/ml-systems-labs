# Lab 11: Robust, Secure, and Responsible AI

Evaluating a machine learning system solely on clean, independent and identically distributed test data hides critical vulnerabilities to sensor noise, adversarial perturbations, demographic bias, and corrupted production inputs. In this lab, I measured Fashion-MNIST CNN degradation across Gaussian noise, blur, and brightness shifts, evaluated white-box FGSM attacks and adversarial training trade-offs, audited demographic parity and equalized odds on the UCI Adult Census dataset with per-group threshold mitigation, authored a formal `model_card.md`, hardened my individual project tabular pipeline against corrupted inputs and slice errors, and tested INT8 weight bit-flip sensitivity.

**Corruption robustness curves (Task 1).** Evaluating the baseline `OversizedCNN` across three natural corruption families (`results/corruption_curves.png` and `results/corruption_results.csv`) shows that high-frequency spatial details drive classification accuracy:

| Corruption Type | Severity | Test Accuracy | Drop vs. Clean (`0.7365`) |
| :--- | ---: | ---: | ---: |
| `Gaussian Noise` | `sigma = 0.00` | `0.7365` | `0.0000` |
| `Gaussian Noise` | `sigma = 0.05` | `0.7060` | `-0.0305` |
| `Gaussian Noise` | `sigma = 0.10` | `0.6335` | `-0.1030` |
| `Gaussian Noise` | `sigma = 0.20` | `0.4470` | `-0.2895` |
| `Gaussian Blur` | `radius = 0` | `0.7365` | `0.0000` |
| `Gaussian Blur` | `radius = 1` | `0.5435` | `-0.1930` |
| `Gaussian Blur` | `radius = 2` | `0.3745` | `-0.3620` |
| `Brightness Factor` | `0.50` | `0.6750` | `-0.0615` |
| `Brightness Factor` | `0.75` | `0.7075` | `-0.0290` |
| `Brightness Factor` | `1.00` | `0.7365` | `0.0000` |
| `Brightness Factor` | `1.25` | `0.7330` | `-0.0035` |
| `Brightness Factor` | `1.50` | `0.7200` | `-0.0165` |

Gaussian blur causes the steepest degradation—dropping accuracy by `36.20` percentage points (`73.65%` down to `37.45%` at `radius = 2`) because blurring erases subtle texture boundaries between visually similar garments (`Shirt`, `T-shirt/top`, `Pullover`, and `Coat`). Gaussian noise produces a steady decline (`44.70%` at `sigma = 0.20`), whereas global brightness scaling is relatively benign (`67.50%` to `73.30%`) because internal standardization partially compensates for multiplicative contrast changes.

**FGSM attack and adversarial training trade-off (Task 2).** Applying Fast Gradient Sign Method perturbations $x_{\text{adv}} = \text{clip}(x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}), 0, 1)$ across $\epsilon \in [0, 0.10]$ completely collapses the undefended model, whereas adversarial training (`2` epochs on `50%` clean + `50%` FGSM $\epsilon = 0.03$ batches) dramatically improves robustness (`results/fgsm_tradeoff.png` and `results/fgsm_results.csv`):

| FGSM Epsilon ($\epsilon$) | Undefended Accuracy | Adversarially Trained Accuracy | Robustness Gain |
| :--- | ---: | ---: | ---: |
| `0.00` (Clean) | `0.7365` | `0.9030` | `+0.1665` |
| `0.01` | `0.6545` | `0.8700` | `+0.2155` |
| `0.02` | `0.5680` | `0.8320` | `+0.2640` |
| `0.05` | `0.2500` | `0.7195` | `+0.4695` |
| `0.10` | `0.0270` | `0.4710` | `+0.4440` |

On the undefended model, a barely perceptible perturbation of $\epsilon = 0.05$ cuts accuracy from `73.65%` to `25.00%`, and $\epsilon = 0.10$ reduces it to near-random guessing (`2.70%`). After adversarial training at $\epsilon = 0.03$, robust accuracy jumps to `71.95%` at $\epsilon = 0.05$ (`+46.95%` gain) and `47.10%` at $\epsilon = 0.10$ (`+44.40%` gain). Because the baseline model was under-converged after `3` clean epochs, the extra `2` epochs of mixed clean-and-adversarial updates also acted as a strong regularizer that raised clean accuracy to `90.30%`, though against stronger $\epsilon = 0.10$ attacks robust accuracy still trails clean accuracy by `43.20` percentage points—illustrating the fundamental clean-versus-robust capacity trade-off.

**Group fairness auditing and threshold mitigation on Adult Census (Task 3).** Training a Logistic Regression pipeline with `sex` and `race` strictly excluded from the input features yielded `84.83%` overall test accuracy (`12,211` test samples), yet evaluation across held-out sensitive attributes exposed clear group disparities (`results/fairness_metrics.csv`):

| Setting & Attribute | Group | Count | Accuracy | Positive Rate | TPR | FPR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Baseline (sex)` | `Female` | `4,057` | `0.9241` | `0.0786` | `0.5121` | `0.0241` |
| `Baseline (sex)` | `Male` | `8,154` | `0.8106` | `0.2498` | `0.5998` | `0.0978` |
| `Baseline (race)` | `Amer-Indian-Eskimo` | `126` | `0.9127` | `0.1111` | `0.6364` | `0.0609` |
| `Baseline (race)` | `Asian-Pac-Islander` | `369` | `0.7995` | `0.2385` | `0.5729` | `0.1209` |
| `Baseline (race)` | `Black` | `1,186` | `0.9115` | `0.0818` | `0.4722` | `0.0278` |
| `Baseline (race)` | `Other` | `88` | `0.8977` | `0.0909` | `0.4545` | `0.0390` |
| `Baseline (race)` | `White` | `10,442` | `0.8417` | `0.2058` | `0.5932` | `0.0734` |
| `Mitigated (sex)` | `Female (thr=0.31)` | `4,057` | `0.9066` | `0.1237` | `0.6358` | `0.0594` |
| `Mitigated (sex)` | `Male (thr=0.54)` | `8,154` | `0.8113` | `0.2281` | `0.5650` | `0.0818` |

On the unmitigated baseline, `Male` applicants are predicted `>50K` more than three times as often as `Female` applicants (`0.2498` vs. `0.0786`, giving a **demographic parity difference of `0.1712`**) and receive higher true positive rates (`0.5998` vs. `0.5121`, giving an **equalized odds difference of `0.0877`**). Across `race`, the baseline exhibits a **demographic parity difference of `0.1567`** (`Asian-Pac-Islander` `0.2385` vs. `Black` `0.0818`) and an **equalized odds difference of `0.1819`** (`Amer-Indian-Eskimo` TPR `0.6364` vs. `Other` TPR `0.4545`). Applying **per-group decision thresholds** (`0.31` for `Female`, `0.54` for `Male`) reduces sex demographic parity difference by `39.0%` (`0.1712` down to `0.1044`) and lowers equalized odds difference from `0.0877` to `0.0708`, while trading off just `0.54` percentage points of overall accuracy (`84.83%` to `84.29%`).

**Model card documentation (Task 4).** A complete model card documenting intended use, dataset splits, clean/robust/fairness benchmarks, proxy-feature limitations, and deployment safeguards is saved in `lab11/model_card.md`.

**Individual project hardening and error-slice analysis (Task 5).** Auditing my Adult Income tabular pipeline across age slices revealed substantial error concentration in mid-career working cohorts (`Age 46–65`: `79.09%` accuracy across `3,194` samples; `Age 65+`: `80.90%` across `445` samples; `Age 26–45`: `82.80%` across `6,122` samples) compared to young adults (`Age 17–25`: `98.12%` across `2,450` samples, where income labels are overwhelmingly `<=50K`). When subjected to tabular input corruption (`20%` random missing numeric entries plus `10%` extreme data-entry outliers such as `hours_per_week = 999` and `capital_gain = 1e7`), unhardened accuracy dropped by `6.57` percentage points (`84.83%` down to `78.26%`) because extreme outliers distorted standardized linear features. Adding domain-range sanitization before imputation (`hours_per_week` outside `[1, 100]` and `capital_gain` outside `[0, 99999]` mapped to `NaN` and imputed to training medians alongside L2 regularization `C=0.5`) eliminated outlier-driven prediction spikes and recovered `+5.26` percentage points on corrupted data (`0.7826` up to `0.8351`, saved in `results/project_hardening.csv`).

**Optional stretch: INT8 weight bit-flip sensitivity (Task 6).** Quantizing the `256 x 256` dense classifier layer (`model.classifier[1].weight`) to `INT8` and flipping individual bit positions across `5%` of weights (`results/bit_flip_results.csv`) confirmed that **Bit 7 (the MSB / sign bit)** causes the largest accuracy drop (`-1.40` percentage points, from `73.65%` to `72.25%`) because flipping the sign bit reverses weight polarity and introduces a `±128`-step magnitude jump, whereas flipping lower-order mantissa bits (`Bits 0–6`) changes weight values by small magnitudes and leaves accuracy virtually unchanged (`73.70%–74.00%`).