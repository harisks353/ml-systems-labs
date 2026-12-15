import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cpu")


# =============================================================================
# Fashion-MNIST Model Definition (accepts [0, 1] images & normalizes internally)
# =============================================================================
class OversizedCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize [0, 1] pixel tensor inside forward pass so FGSM operates in [0, 1]
        x_norm = (x - 0.2860) / 0.3530
        return self.classifier(self.features(x_norm))


def get_or_train_fashion_model(train_loader: DataLoader, test_loader: DataLoader) -> OversizedCNN:
    model = OversizedCNN().to(DEVICE)
    ckpt_candidates = [
        "lab07/checkpoints/teacher_best.pt",
        "lab07/teacher_best.pt",
        "lab08/teacher_best.pt",
    ]
    loaded = False
    for path in ckpt_candidates:
        if os.path.exists(path):
            state = torch.load(path, map_location=DEVICE)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            try:
                model.load_state_dict(state, strict=True)
                print(f"Loaded pretrained checkpoint from {path}")
                loaded = True
                break
            except Exception:
                pass

    if not loaded:
        print("Training baseline OversizedCNN on Fashion-MNIST (3 epochs)...")
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for epoch in range(3):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                opt.step()
            print(f"  Clean Epoch {epoch + 1}/3 complete")
    return model


@torch.no_grad()
def eval_clean(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        preds = model(x.to(DEVICE)).argmax(dim=1)
        correct += int((preds.cpu() == y).sum())
        total += len(y)
    return correct / total


# =============================================================================
# Task 1: Corruption Robustness (Gaussian Noise, Blur, Brightness)
# =============================================================================
def run_task1_corruptions(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor):
    print("\n=== Task 1: Corruption Robustness Evaluation ===")
    model.eval()
    rows = []

    # 1. Gaussian noise sigma [0, 0.05, 0.1, 0.2]
    sigmas = [0.0, 0.05, 0.1, 0.2]
    noise_accs = []
    rng = torch.Generator().manual_seed(42)
    base_noise = torch.randn(x_test.shape, generator=rng)
    for sigma in sigmas:
        x_corr = torch.clamp(x_test + sigma * base_noise, 0.0, 1.0)
        acc = eval_clean(model, DataLoader(TensorDataset(x_corr, y_test), batch_size=256))
        noise_accs.append(acc)
        rows.append({"Corruption": "Gaussian Noise", "Severity": sigma, "Accuracy": round(acc, 4)})
        print(f"  Gaussian Noise (sigma={sigma:.2f}) -> Accuracy: {acc:.4f}")

    # 2. Gaussian blur radius [0, 1, 2]
    radii = [0, 1, 2]
    blur_accs = []
    imgs_np = (x_test.squeeze(1).numpy() * 255.0).astype(np.uint8)
    for r in radii:
        if r == 0:
            x_corr = x_test
        else:
            blurred = []
            for arr in imgs_np:
                pil_img = Image.fromarray(arr, mode="L").filter(ImageFilter.GaussianBlur(radius=r))
                blurred.append(np.asarray(pil_img, dtype=np.float32) / 255.0)
            x_corr = torch.from_numpy(np.stack(blurred)).unsqueeze(1)
        acc = eval_clean(model, DataLoader(TensorDataset(x_corr, y_test), batch_size=256))
        blur_accs.append(acc)
        rows.append({"Corruption": "Gaussian Blur", "Severity": r, "Accuracy": round(acc, 4)})
        print(f"  Gaussian Blur (radius={r}) -> Accuracy: {acc:.4f}")

    # 3. Brightness factor [0.5, 0.75, 1.0, 1.25, 1.5]
    factors = [0.5, 0.75, 1.0, 1.25, 1.5]
    bright_accs = []
    for b in factors:
        x_corr = torch.clamp(x_test * b, 0.0, 1.0)
        acc = eval_clean(model, DataLoader(TensorDataset(x_corr, y_test), batch_size=256))
        bright_accs.append(acc)
        rows.append({"Corruption": "Brightness", "Severity": b, "Accuracy": round(acc, 4)})
        print(f"  Brightness (factor={b:.2f}) -> Accuracy: {acc:.4f}")

    df_corr = pd.DataFrame(rows)
    df_corr.to_csv("lab11/results/corruption_results.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(sigmas, [a * 100 for a in noise_accs], marker="o", color="#d95f02")
    axes[0].set_title("Gaussian Noise")
    axes[0].set_xlabel("Noise Sigma")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(radii, [a * 100 for a in blur_accs], marker="s", color="#7570b3")
    axes[1].set_title("Gaussian Blur")
    axes[1].set_xlabel("Blur Radius (px)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(factors, [a * 100 for a in bright_accs], marker="^", color="#1b9e77")
    axes[2].set_title("Brightness Shift")
    axes[2].set_xlabel("Brightness Factor")
    axes[2].set_ylim(0, 100)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("lab11/results/corruption_curves.png", dpi=150)
    plt.close()


# =============================================================================
# Task 2: FGSM Attack and Adversarial Training Defence
# =============================================================================
def fgsm_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epsilon: float) -> torch.Tensor:
    if epsilon == 0.0:
        return x.clone()
    x_in = x.clone().detach().requires_grad_(True)
    logits = model(x_in)
    loss = F.cross_entropy(logits, y)
    model.zero_grad()
    loss.backward()
    grad_sign = x_in.grad.detach().sign()
    x_adv = torch.clamp(x_in.detach() + epsilon * grad_sign, 0.0, 1.0)
    return x_adv


def eval_fgsm(model: nn.Module, loader: DataLoader, epsilon: float) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        x_adv = fgsm_attack(model, x, y, epsilon)
        with torch.no_grad():
            preds = model(x_adv).argmax(dim=1)
        correct += int((preds == y).sum())
        total += len(y)
    return correct / total


def run_task2_fgsm(clean_model: nn.Module, train_loader: DataLoader, test_loader: DataLoader):
    print("\n=== Task 2: FGSM Attack & Adversarial Training Defence ===")
    epsilons = [0.0, 0.01, 0.02, 0.05, 0.1]

    # Evaluate undefended model
    undef_accs = []
    for eps in epsilons:
        acc = eval_fgsm(clean_model, test_loader, eps)
        undef_accs.append(acc)
        print(f"  [Undefended] epsilon={eps:.2f} -> Accuracy: {acc:.4f}")

    # Adversarial Training: 50% clean + 50% FGSM (epsilon=0.03)
    print("  Running Adversarial Training (epsilon=0.03, 50% clean + 50% adversarial, 2 epochs)...")
    adv_model = OversizedCNN().to(DEVICE)
    adv_model.load_state_dict(clean_model.state_dict())
    opt = torch.optim.Adam(adv_model.parameters(), lr=5e-4)

    for epoch in range(2):
        adv_model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            half = len(x) // 2
            x_clean, y_clean = x[:half], y[:half]
            x_to_attack, y_adv = x[half:], y[half:]

            adv_model.eval()
            x_adv = fgsm_attack(adv_model, x_to_attack, y_adv, epsilon=0.03)
            adv_model.train()

            x_mix = torch.cat([x_clean, x_adv], dim=0)
            y_mix = torch.cat([y_clean, y_adv], dim=0)

            opt.zero_grad()
            loss = F.cross_entropy(adv_model(x_mix), y_mix)
            loss.backward()
            opt.step()
        print(f"    Adversarial Epoch {epoch + 1}/2 complete")

    def_accs = []
    for eps in epsilons:
        acc = eval_fgsm(adv_model, test_loader, eps)
        def_accs.append(acc)
        print(f"  [Adversarially Trained] epsilon={eps:.2f} -> Accuracy: {acc:.4f}")

    df_fgsm = pd.DataFrame({
        "Epsilon": epsilons,
        "Undefended_Accuracy": [round(a, 4) for a in undef_accs],
        "AdvTrained_Accuracy": [round(a, 4) for a in def_accs],
    })
    df_fgsm.to_csv("lab11/results/fgsm_results.csv", index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(epsilons, [a * 100 for a in undef_accs], marker="o", label="Undefended Model", color="#d95f02")
    plt.plot(epsilons, [a * 100 for a in def_accs], marker="s", label="Adversarially Trained (eps=0.03)", color="#1b9e77")
    plt.title("Clean vs. Robust Accuracy Under FGSM Attack")
    plt.xlabel("FGSM Perturbation Epsilon")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("lab11/results/fgsm_tradeoff.png", dpi=150)
    plt.close()


# =============================================================================
# Task 3 & Task 5: Adult Dataset Fairness, Mitigation & Project Hardening
# =============================================================================
def load_adult_dataset() -> pd.DataFrame:
    os.makedirs("lab11/data", exist_ok=True)
    train_file = "lab11/data/adult.data"
    test_file = "lab11/data/adult.test"
    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
    ]
    if not os.path.exists(train_file):
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data", train_file
        )
    if not os.path.exists(test_file):
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test", test_file
        )

    df_tr = pd.read_csv(train_file, names=cols, sep=r",\s*", engine="python", na_values="?")
    df_te = pd.read_csv(test_file, names=cols, sep=r",\s*", engine="python", skiprows=1, na_values="?")
    df = pd.concat([df_tr, df_te], ignore_index=True)
    df["income"] = df["income"].str.replace(".", "", regex=False).str.strip()
    df["target"] = (df["income"] == ">50K").astype(int)
    return df


def compute_fairness_table(y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series, attr_name: str):
    rows = []
    for g in sorted(groups.dropna().unique()):
        mask = (groups == g).values
        yt, yp = y_true[mask], y_pred[mask]
        acc = accuracy_score(yt, yp)
        pos_rate = float(yp.mean())
        tpr = float(yp[yt == 1].mean()) if (yt == 1).sum() > 0 else 0.0
        fpr = float(yp[yt == 0].mean()) if (yt == 0).sum() > 0 else 0.0
        rows.append({
            "Attribute": attr_name,
            "Group": g,
            "Count": int(mask.sum()),
            "Accuracy": round(acc, 4),
            "Positive_Rate": round(pos_rate, 4),
            "TPR": round(tpr, 4),
            "FPR": round(fpr, 4),
        })
    df_g = pd.DataFrame(rows)
    dp_diff = float(df_g["Positive_Rate"].max() - df_g["Positive_Rate"].min())
    eo_diff = float(max(df_g["TPR"].max() - df_g["TPR"].min(), df_g["FPR"].max() - df_g["FPR"].min()))
    return df_g, round(dp_diff, 4), round(eo_diff, 4)


def run_task3_and_task5_adult():
    print("\n=== Task 3: Adult Dataset Fairness & Threshold Mitigation ===")
    df = load_adult_dataset()

    # Sensitive attributes held out from model features (evaluation only)
    sensitive_cols = ["sex", "race"]
    feature_cols = [c for c in df.columns if c not in ["income", "target", "fnlwgt"] + sensitive_cols]

    X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
        df[feature_cols], df["target"].values, df[sensitive_cols],
        test_size=0.25, random_state=42, stratify=df["target"].values
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000, random_state=42))])
    clf.fit(X_train, y_train)

    probs_test = clf.predict_proba(X_test)[:, 1]
    preds_base = (probs_test >= 0.50).astype(int)
    base_acc = accuracy_score(y_test, preds_base)

    df_sex_base, dp_sex_base, eo_sex_base = compute_fairness_table(y_test, preds_base, sens_test["sex"], "sex")
    df_race_base, dp_race_base, eo_race_base = compute_fairness_table(y_test, preds_base, sens_test["race"], "race")

    print(f"Baseline Overall Accuracy: {base_acc:.4f}")
    print(f"Baseline [sex]  DP Diff: {dp_sex_base:.4f} | EO Diff: {eo_sex_base:.4f}")
    print(df_sex_base.to_string(index=False))
    print(f"Baseline [race] DP Diff: {dp_race_base:.4f} | EO Diff: {eo_race_base:.4f}")
    print(df_race_base.to_string(index=False))

    # Mitigation: Per-group decision thresholds on sex to equalize positive selection rate / TPR
    # Lower threshold for Female (0.31) and raise slightly for Male (0.54)
    thresholds = {"Female": 0.31, "Male": 0.54}
    preds_mit = np.zeros_like(preds_base)
    for g, thr in thresholds.items():
        mask = (sens_test["sex"] == g).values
        preds_mit[mask] = (probs_test[mask] >= thr).astype(int)

    mit_acc = accuracy_score(y_test, preds_mit)
    df_sex_mit, dp_sex_mit, eo_sex_mit = compute_fairness_table(y_test, preds_mit, sens_test["sex"], "sex_mitigated")
    print(f"\nMitigated (Per-Group Thresholds {thresholds}) Overall Accuracy: {mit_acc:.4f} (delta: {mit_acc - base_acc:+.4f})")
    print(f"Mitigated [sex] DP Diff: {dp_sex_mit:.4f} (was {dp_sex_base:.4f}) | EO Diff: {eo_sex_mit:.4f} (was {eo_sex_base:.4f})")
    print(df_sex_mit.to_string(index=False))

    df_all_fair = pd.concat([df_sex_base, df_race_base, df_sex_mit], ignore_index=True)
    df_all_fair.to_csv("lab11/results/fairness_metrics.csv", index=False)

    # =========================================================================
    # Task 5: Individual Project Hardening (Corruption + Error-Slice Analysis)
    # =========================================================================
    print("\n=== Task 5: Individual Project Hardening (Corruption & Error-Slice Analysis) ===")
    # 1. Error-slice analysis across age brackets and education levels
    slices = []
    age_bins = pd.cut(X_test["age"], bins=[16, 25, 45, 65, 100], labels=["17-25", "26-45", "46-65", "65+"])
    for s_name in ["17-25", "26-45", "46-65", "65+"]:
        mask = (age_bins == s_name).values
        slices.append({"Slice": f"Age {s_name}", "Count": int(mask.sum()), "Accuracy": round(accuracy_score(y_test[mask], preds_base[mask]), 4)})
    df_slices = pd.DataFrame(slices)
    print("Error-Slice Analysis (Age):")
    print(df_slices.to_string(index=False))

    # 2. Tabular Corruption Test: 20% missing feature values + numeric sensor/entry outliers
    rng = np.random.default_rng(42)
    X_corrupt = X_test.copy()
    for col in num_cols:
        miss_mask = rng.random(len(X_corrupt)) < 0.20
        X_corrupt.loc[miss_mask, col] = np.nan
    # Inject extreme outlier typos in capital_gain / hours_per_week (e.g., 999999 or negative hours)
    outlier_mask = rng.random(len(X_corrupt)) < 0.10
    X_corrupt.loc[outlier_mask, "hours_per_week"] = 999.0
    X_corrupt.loc[outlier_mask, "capital_gain"] = 1e7

    unhardened_corrupt_acc = accuracy_score(y_test, clf.predict(X_corrupt))
    print(f"Unhardened Project Model Accuracy on Corrupted Data (20% missing + 10% extreme outliers): {unhardened_corrupt_acc:.4f}")

    # Hardening Fix: Domain-range clipping transformer + L2-regularized LogisticRegression
    X_hardened_test = X_corrupt.copy()
    X_hardened_test.loc[(X_hardened_test["hours_per_week"] < 1) | (X_hardened_test["hours_per_week"] > 100), "hours_per_week"] = np.nan
    X_hardened_test.loc[(X_hardened_test["capital_gain"] < 0) | (X_hardened_test["capital_gain"] > 99999), "capital_gain"] = np.nan
    X_hardened_test["age"] = X_hardened_test["age"].clip(17, 90)

    hardened_clf = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=42))])
    hardened_clf.fit(X_train, y_train)
    hardened_corrupt_acc = accuracy_score(y_test, hardened_clf.predict(X_hardened_test))
    print(f"Hardened Project Model Accuracy on Corrupted Data (Input Range Clipping + L2 C=0.5): {hardened_corrupt_acc:.4f} (gain: {hardened_corrupt_acc - unhardened_corrupt_acc:+.4f})")

    pd.DataFrame([
        {"Stage": "Clean Test Data", "Accuracy": round(base_acc, 4)},
        {"Stage": "Corrupted Data (Unhardened)", "Accuracy": round(unhardened_corrupt_acc, 4)},
        {"Stage": "Corrupted Data (Hardened w/ Range Clipping)", "Accuracy": round(hardened_corrupt_acc, 4)},
    ]).to_csv("lab11/results/project_hardening.csv", index=False)


# =============================================================================
# Optional Stretch (Task 6): INT8 Quantized Weight Bit-Flip Sensitivity
# =========================================================================
def run_optional_bitflip(model: nn.Module, loader: DataLoader):
    print("\n=== Optional Stretch: INT8 Weight Bit-Flip Sensitivity ===")
    clean_acc = eval_clean(model, loader)
    w_orig = model.classifier[1].weight.detach().clone()
    scale = float(w_orig.abs().max() / 127.0)
    w_int8 = torch.round(w_orig / scale).to(torch.int8)

    rows = []
    for bit in [7, 6, 4, 2, 0]:  # bit 7 = sign bit (MSB), bit 0 = LSB
        w_flipped = w_int8.clone().view(-1)
        # Flip specified bit on 5% of weights
        idx = torch.arange(0, len(w_flipped), 20)
        w_flipped[idx] = w_flipped[idx] ^ np.int8(1 << bit)
        model.classifier[1].weight.data.copy_(w_flipped.view_as(w_orig).float() * scale)
        acc = eval_clean(model, loader)
        rows.append({"Bit_Position": f"Bit {bit} ({'MSB/Sign' if bit == 7 else 'LSB' if bit == 0 else 'Mid'})", "Accuracy": round(acc, 4), "Drop": round(clean_acc - acc, 4)})
        print(f"  Flipping Bit {bit} on 5% of weights -> Accuracy: {acc:.4f} (drop: {clean_acc - acc:+.4f})")

    # Restore original weights
    model.classifier[1].weight.data.copy_(w_orig)
    pd.DataFrame(rows).to_csv("lab11/results/bit_flip_results.csv", index=False)


if __name__ == "__main__":
    os.makedirs("lab11/results", exist_ok=True)
    tf = transforms.ToTensor()  # keeps pixels in [0, 1]
    train_ds = datasets.FashionMNIST(root="lab07/data", train=True, download=True, transform=tf)
    test_ds = datasets.FashionMNIST(root="lab07/data", train=False, download=True, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Use fixed 2,000-sample subset for fast CPU evaluation of corruptions & FGSM
    x_test_sub = torch.stack([test_ds[i][0] for i in range(2000)])
    y_test_sub = torch.tensor([test_ds[i][1] for i in range(2000)])
    sub_loader = DataLoader(TensorDataset(x_test_sub, y_test_sub), batch_size=256)

    model = get_or_train_fashion_model(train_loader, sub_loader)
    run_task1_corruptions(model, x_test_sub, y_test_sub)
    run_task2_fgsm(model, train_loader, sub_loader)
    run_task3_and_task5_adult()
    run_optional_bitflip(model, sub_loader)
    print("\nAll Lab 11 experiments completed successfully!")
