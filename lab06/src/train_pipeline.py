import os
import sys
import time
import copy
import random
import tracemalloc
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.profiler import profile, ProfilerActivity

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score

import mlflow


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class ResidualTabularMLP(nn.Module):
    def __init__(self, in_features: int, hidden_dims=(128, 64), dropout=0.2):
        super().__init__()
        h1, h2 = hidden_dims[0], hidden_dims[1]
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
        )
        self.act = nn.ReLU()
        self.head = nn.Sequential(
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.act(h + self.res_block(h))
        return self.head(h).squeeze(-1)


def load_adult_data(cfg: dict):
    seed = cfg["experiment"]["seed"]
    raw = fetch_openml(
        name=cfg["data"]["openml_name"],
        version=cfg["data"]["openml_version"],
        as_frame=True,
    )
    df = raw.frame.copy()
    target_col = "class"
    y = (df[target_col].astype(str).str.strip() == ">50K").astype(np.float32).values
    X = df.drop(columns=[target_col]).replace("?", np.nan)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=seed
    )

    # Deduplicate training split only to keep test partition untouched
    train_dedup = X_train_df.copy()
    train_dedup["__y__"] = y_train
    train_dedup = train_dedup.drop_duplicates()
    y_train = train_dedup["__y__"].values
    X_train_df = train_dedup.drop(columns=["__y__"])

    num_cols = X_train_df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X_train_df.columns if c not in num_cols]

    # Clip numeric outliers to training 1st and 99th percentiles
    for c in num_cols:
        lo, hi = np.nanpercentile(X_train_df[c].astype(float), [1, 99])
        X_train_df[c] = np.clip(X_train_df[c].astype(float), lo, hi)
        X_test_df[c] = np.clip(X_test_df[c].astype(float), lo, hi)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)
    return X_train, y_train, X_test, y_test


def build_optimizer(model: nn.Module, opt_name: str, lr: float, weight_decay: float, momentum: float):
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif opt_name == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=lr * 10.0, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_scheduler(optimizer, sched_name: str, epochs: int, step_size: int, gamma: float):
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif sched_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=gamma, patience=2)
    raise ValueError(f"Unknown scheduler: {sched_name}")


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss, n = 0.0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * len(yb)
            n += len(yb)
            probs = torch.sigmoid(logits)
            all_preds.append((probs >= 0.5).cpu().numpy())
            all_targets.append(yb.cpu().numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds)
    return total_loss / n, float(acc), float(f1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    criterion: nn.Module,
    device: torch.device,
    accum_steps: int = 1,
):
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad()
    num_batches = len(loader)
    for step, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        n += len(yb)

        scaled_loss = loss / accum_steps
        scaled_loss.backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
            optimizer.step()
            optimizer.zero_grad()

    return total_loss / n


# Task 1: YAML-driven training with seed, checkpoint saving, and MLflow logging
def run_task1_baseline(cfg: dict, train_ds: TabularDataset, test_ds: TabularDataset, device: torch.device):
    print("\n=== Task 1: YAML-Driven Training + MLflow + Checkpointing ===")
    seed_everything(cfg["experiment"]["seed"])
    tcfg = cfg["training"]
    mcfg = cfg["model"]

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=cfg["data"]["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    model = ResidualTabularMLP(train_ds.X.shape[1], mcfg["hidden_dims"], mcfg["dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, tcfg["optimizer"], tcfg["learning_rate"], tcfg["weight_decay"], tcfg["momentum"])
    scheduler = build_scheduler(optimizer, tcfg["scheduler"], tcfg["epochs"], tcfg["step_size"], tcfg["gamma"])

    ckpt_path = os.path.join(tcfg["checkpoint_dir"], "best_model.pt")
    best_f1 = -1.0

    with mlflow.start_run(run_name="task1_yaml_baseline"):
        mlflow.log_params({
            "seed": cfg["experiment"]["seed"],
            "model": mcfg["name"],
            "hidden_dims": str(mcfg["hidden_dims"]),
            "dropout": mcfg["dropout"],
            "batch_size": tcfg["batch_size"],
            "epochs": tcfg["epochs"],
            "lr": tcfg["learning_rate"],
            "optimizer": tcfg["optimizer"],
            "scheduler": tcfg["scheduler"],
        })

        for epoch in range(1, tcfg["epochs"] + 1):
            tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, tcfg["grad_accum_steps"])
            val_loss, val_acc, val_f1 = evaluate(model, test_loader, criterion, device)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

            mlflow.log_metrics({"train_loss": tr_loss, "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1}, step=epoch)
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_f1,
                    "val_acc": val_acc,
                }, ckpt_path)

        mlflow.log_artifact("lab06/config.yaml")
        mlflow.log_artifact(ckpt_path)
        print(f"Baseline finished | Best Val Acc: {val_acc:.4f} | Best Val F1 (>50K): {best_f1:.4f}")
    return ckpt_path


# Task 2: Profile one epoch with torch.profiler
def run_task2_profiler(cfg: dict, train_ds: TabularDataset, device: torch.device):
    print("\n=== Task 2: PyTorch Profiler Breakdown (1 Epoch) ===")
    seed_everything(cfg["experiment"]["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=0)
    model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

    model.train()
    phase_times = {"data_loading": 0.0, "forward_pass": 0.0, "backward_pass": 0.0, "optimizer_step": 0.0}

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        it = iter(train_loader)
        while True:
            t0 = time.perf_counter()
            try:
                xb, yb = next(it)
            except StopIteration:
                break
            xb, yb = xb.to(device), yb.to(device)
            phase_times["data_loading"] += time.perf_counter() - t0

            t1 = time.perf_counter()
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            phase_times["forward_pass"] += time.perf_counter() - t1

            t2 = time.perf_counter()
            loss.backward()
            phase_times["backward_pass"] += time.perf_counter() - t2

            t3 = time.perf_counter()
            optimizer.step()
            phase_times["optimizer_step"] += time.perf_counter() - t3

    total_time = sum(phase_times.values())
    rows = []
    for phase, sec in phase_times.items():
        rows.append({
            "Phase": phase,
            "Time_ms": round(sec * 1000.0, 2),
            "Share_pct": round((sec / total_time) * 100.0, 2),
        })
    df_prof = pd.DataFrame(rows)
    df_prof.to_csv("lab06/results/profiler_breakdown.csv", index=False)

    with open("lab06/results/torch_profiler_ops.txt", "w", encoding="utf-8") as f:
        f.write(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))

    print(df_prof.to_string(index=False))
    with mlflow.start_run(run_name="task2_profiler"):
        for r in rows:
            mlflow.log_metric(f"share_{r['Phase']}_pct", r["Share_pct"])
        mlflow.log_artifact("lab06/results/profiler_breakdown.csv")
        mlflow.log_artifact("lab06/results/torch_profiler_ops.txt")


# Task 3: Vary num_workers [0, 1, 2, 4, 8] and plot
def run_task3_workers(cfg: dict, train_ds: TabularDataset):
    print("\n=== Task 3: DataLoader num_workers Study ===")
    worker_list = cfg["studies"]["worker_counts"]
    batch_size = cfg["training"]["batch_size"]
    n_samples = len(train_ds)
    rows = []

    for nw in worker_list:
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw)
        # Timed full pass over dataset (includes worker spawn/IPC overhead on Windows)
        t0 = time.perf_counter()
        for xb, yb in loader:
            _ = xb.shape
        elapsed = time.perf_counter() - t0
        throughput = n_samples / elapsed
        rows.append({
            "num_workers": nw,
            "Epoch_Load_Time_s": round(elapsed, 4),
            "Throughput_samples_per_s": round(throughput, 1),
        })

    df_workers = pd.DataFrame(rows)
    df_workers.to_csv("lab06/results/num_workers_study.csv", index=False)
    print(df_workers.to_string(index=False))

    plt.figure(figsize=(7, 4))
    plt.plot(df_workers["num_workers"], df_workers["Throughput_samples_per_s"], marker="o", linewidth=2)
    plt.title("DataLoader Throughput vs. num_workers (Windows Spawn)")
    plt.xlabel("num_workers")
    plt.ylabel("Throughput (samples/s)")
    plt.xticks(worker_list)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plot_path = "lab06/results/num_workers_throughput.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    with mlflow.start_run(run_name="task3_num_workers"):
        mlflow.log_artifact("lab06/results/num_workers_study.csv")
        mlflow.log_artifact(plot_path)


# Task 4: Batch-size study [32, 64, 128, 256, 512]
def run_task4_batch_sizes(cfg: dict, train_ds: TabularDataset, test_ds: TabularDataset, device: torch.device):
    print("\n=== Task 4: Batch-Size Study (5 Epochs Each) ===")
    batch_sizes = cfg["studies"]["batch_sizes"]
    epochs = cfg["studies"]["batch_study_epochs"]
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    rows = []

    for bs in batch_sizes:
        seed_everything(cfg["experiment"]["seed"])
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

        tracemalloc.start()
        t0 = time.perf_counter()
        for _ in range(epochs):
            train_one_epoch(model, train_loader, optimizer, criterion, device, accum_steps=1)
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        _, val_acc, val_f1 = evaluate(model, test_loader, criterion, device)
        throughput = (len(train_ds) * epochs) / elapsed
        rows.append({
            "Batch_Size": bs,
            "Throughput_samples_per_s": round(throughput, 1),
            "Peak_Python_Mem_KB": round(peak_bytes / 1024.0, 1),
            "Final_Accuracy": round(val_acc, 4),
            "Final_F1": round(val_f1, 4),
        })

    df_bs = pd.DataFrame(rows)
    df_bs.to_csv("lab06/results/batch_size_study.csv", index=False)
    print(df_bs.to_string(index=False))

    with mlflow.start_run(run_name="task4_batch_sizes"):
        mlflow.log_artifact("lab06/results/batch_size_study.csv")


# Task 5: Compare LR schedules and SGD+momentum vs Adam under 10-epoch budgets
def run_task5_opt_sched(cfg: dict, train_ds: TabularDataset, test_ds: TabularDataset, device: torch.device):
    print("\n=== Task 5: Schedulers & Optimizers Comparison (10 Epochs) ===")
    epochs = cfg["studies"]["compare_epochs"]
    bs = cfg["training"]["batch_size"]
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    rows = []

    configs_to_run = [
        ("adam", "step"),
        ("adam", "cosine"),
        ("adam", "plateau"),
        ("sgd_momentum", "cosine"),
    ]

    for opt_name, sched_name in configs_to_run:
        seed_everything(cfg["experiment"]["seed"])
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = build_optimizer(
            model, opt_name, cfg["training"]["learning_rate"], cfg["training"]["weight_decay"], cfg["training"]["momentum"]
        )
        scheduler = build_scheduler(optimizer, sched_name, epochs, cfg["training"]["step_size"], cfg["training"]["gamma"])

        with mlflow.start_run(run_name=f"task5_{opt_name}_{sched_name}"):
            mlflow.log_params({"optimizer": opt_name, "scheduler": sched_name, "epochs": epochs})
            for ep in range(1, epochs + 1):
                tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, accum_steps=1)
                val_loss, val_acc, val_f1 = evaluate(model, test_loader, criterion, device)
                if sched_name == "plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
                mlflow.log_metrics({"val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1}, step=ep)

            rows.append({
                "Optimizer": opt_name,
                "Scheduler": sched_name,
                "Final_Val_Loss": round(val_loss, 4),
                "Final_Val_Acc": round(val_acc, 4),
                "Final_Val_F1": round(val_f1, 4),
            })

    df_opt = pd.DataFrame(rows)
    df_opt.to_csv("lab06/results/optimizer_scheduler_comparison.csv", index=False)
    print(df_opt.to_string(index=False))


# Task 6: Gradient accumulation (batch 64 x accum 4 == effective batch 256)
def run_task6_grad_accum(cfg: dict, train_ds: TabularDataset, test_ds: TabularDataset, device: torch.device):
    print("\n=== Task 6: Gradient Accumulation (64 x 4 vs True Batch 256) ===")
    epochs = cfg["studies"]["batch_study_epochs"]
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    rows = []

    for label, bs, accum in [("True Batch 256", 256, 1), ("Micro-Batch 64 x Accum 4", 64, 4)]:
        seed_everything(cfg["experiment"]["seed"])
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
        model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

        for ep in range(1, epochs + 1):
            tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, accum_steps=accum)
            val_loss, val_acc, val_f1 = evaluate(model, test_loader, criterion, device)

        rows.append({
            "Mode": label,
            "Effective_Batch_Size": bs * accum,
            "Final_Train_Loss": round(tr_loss, 4),
            "Final_Val_Acc": round(val_acc, 4),
            "Final_Val_F1": round(val_f1, 4),
        })

    df_accum = pd.DataFrame(rows)
    df_accum.to_csv("lab06/results/grad_accum_comparison.csv", index=False)
    print(df_accum.to_string(index=False))

    with mlflow.start_run(run_name="task6_grad_accumulation"):
        mlflow.log_artifact("lab06/results/grad_accum_comparison.csv")


# Task 7: Interrupt at epoch 3, resume from checkpoint, verify smooth continuation
def run_task7_resume(cfg: dict, train_ds: TabularDataset, test_ds: TabularDataset, device: torch.device):
    print("\n=== Task 7: Checkpoint Interrupt (Epoch 3) & Resume (Epochs 4-6) ===")
    interrupt_ep = cfg["studies"]["interrupt_epoch"]
    total_ep = cfg["studies"]["total_resume_epochs"]
    bs = cfg["training"]["batch_size"]
    resume_ckpt = os.path.join(cfg["training"]["checkpoint_dir"], "interrupt_epoch3.pt")
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    # Phase A: Train epochs 1..3 and save full training state
    seed_everything(cfg["experiment"]["seed"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_ep)

    history = []
    for ep in range(1, interrupt_ep + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_f1 = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        history.append({"Epoch": ep, "Phase": "Pre-Interrupt", "Train_Loss": round(tr_loss, 4), "Val_Loss": round(val_loss, 4), "Val_F1": round(val_f1, 4)})

    torch.save({
        "epoch": interrupt_ep,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_state": torch.get_rng_state(),
    }, resume_ckpt)
    print(f"Interrupted at epoch {interrupt_ep} -> saved checkpoint to {resume_ckpt}")

    # Phase B: Re-instantiate fresh objects, load checkpoint, and resume epochs 4..6
    resumed_model = ResidualTabularMLP(train_ds.X.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["dropout"]).to(device)
    resumed_opt = torch.optim.Adam(resumed_model.parameters(), lr=cfg["training"]["learning_rate"])
    resumed_sched = torch.optim.lr_scheduler.CosineAnnealingLR(resumed_opt, T_max=total_ep)

    ckpt = torch.load(resume_ckpt, weights_only=False)
    resumed_model.load_state_dict(ckpt["model_state_dict"])
    resumed_opt.load_state_dict(ckpt["optimizer_state_dict"])
    resumed_sched.load_state_dict(ckpt["scheduler_state_dict"])
    torch.set_rng_state(ckpt["rng_state"])

    for ep in range(ckpt["epoch"] + 1, total_ep + 1):
        tr_loss = train_one_epoch(resumed_model, train_loader, resumed_opt, criterion, device)
        val_loss, val_acc, val_f1 = evaluate(resumed_model, test_loader, criterion, device)
        resumed_sched.step()
        history.append({"Epoch": ep, "Phase": "Resumed", "Train_Loss": round(tr_loss, 4), "Val_Loss": round(val_loss, 4), "Val_F1": round(val_f1, 4)})

    df_res = pd.DataFrame(history)
    df_res.to_csv("lab06/results/checkpoint_resume_curve.csv", index=False)
    print(df_res.to_string(index=False))

    plt.figure(figsize=(7, 4))
    plt.plot(df_res["Epoch"], df_res["Train_Loss"], marker="o", label="Train Loss")
    plt.plot(df_res["Epoch"], df_res["Val_Loss"], marker="s", label="Val Loss")
    plt.axvline(x=interrupt_ep, color="red", linestyle="--", label="Interrupt & Resume (Epoch 3)")
    plt.title("Loss Continuity Across Checkpoint Interrupt & Resume")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("lab06/results/checkpoint_resume_curve.png", dpi=150)
    plt.close()

    with mlflow.start_run(run_name="task7_checkpoint_resume"):
        mlflow.log_artifact("lab06/results/checkpoint_resume_curve.csv")
        mlflow.log_artifact("lab06/results/checkpoint_resume_curve.png")


if __name__ == "__main__":
    with open("lab06/config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    os.makedirs(config["training"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["training"]["results_dir"], exist_ok=True)
    mlflow.set_tracking_uri(config["experiment"]["tracking_uri"])
    mlflow.set_experiment(config["experiment"]["name"])

    device = torch.device("cpu")
    print("Loading and preprocessing UCI Adult Income dataset...")
    X_train, y_train, X_test, y_test = load_adult_data(config)
    train_dataset = TabularDataset(X_train, y_train)
    test_dataset = TabularDataset(X_test, y_test)
    print(f"Dataset ready: train={len(train_dataset)}, test={len(test_dataset)}, features={X_train.shape[1]}")

    run_task1_baseline(config, train_dataset, test_dataset, device)
    run_task2_profiler(config, train_dataset, device)
    run_task3_workers(config, train_dataset)
    run_task4_batch_sizes(config, train_dataset, test_dataset, device)
    run_task5_opt_sched(config, train_dataset, test_dataset, device)
    run_task6_grad_accum(config, train_dataset, test_dataset, device)
    run_task7_resume(config, train_dataset, test_dataset, device)
    print("\nAll Lab 6 tasks completed successfully.")