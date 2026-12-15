import os
import platform
import random
import subprocess
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pynvml; pynvml.nvmlDeviceGetCount = lambda: 0; from codecarbon import EmissionsTracker


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cpu_name() -> str:
    try:
        out = subprocess.check_output(
            ["powershell", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


class OversizedCNN(nn.Module):
    def __init__(self, c1=64, c2=128, c3=256, fc_dim=256, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)
        self.relu3 = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(c3 * 3 * 3, fc_dim)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(fc_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool(self.relu3(self.bn3(self.conv3(x))))
        x = x.reshape(x.size(0), -1)
        x = self.dropout(self.relu4(self.fc1(x)))
        return self.fc2(x)


def timed_runs_pytorch(model: nn.Module, x: torch.Tensor, warmup: int = 10, reps: int = 100):
    model.eval()
    cold_times_ms = []
    warm_times_ms = []
    with torch.no_grad():
        for _ in range(warmup):
            t0 = time.perf_counter()
            _ = model(x)
            cold_times_ms.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = model(x)
            warm_times_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(cold_times_ms), np.array(warm_times_ms)


def timed_runs_ort(sess: ort.InferenceSession, x_np: np.ndarray, warmup: int = 10, reps: int = 100):
    cold_times_ms = []
    warm_times_ms = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], {"input": x_np})
        cold_times_ms.append((time.perf_counter() - t0) * 1000.0)
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], {"input": x_np})
        warm_times_ms.append((time.perf_counter() - t0) * 1000.0)
    return np.array(cold_times_ms), np.array(warm_times_ms)


if __name__ == "__main__":
    seed_everything(42)
    os.makedirs("lab09/results", exist_ok=True)

    cpu_name = get_cpu_name()
    logical_cores = os.cpu_count() or 4
    default_threads = torch.get_num_threads()
    print(f"Hardware Detected: {cpu_name} | Logical Cores: {logical_cores} | Default PyTorch Threads: {default_threads}")

    # Load Lab 7 Fashion-MNIST CNN checkpoint
    model = OversizedCNN()
    model.load_state_dict(torch.load("lab07/checkpoints/teacher_dense.pt", map_location="cpu", weights_only=True))
    model.eval()

    # =========================================================================
    # Task 2: Single-Sample Latency (p50, p95, p99) & Cold-Start Analysis
    # =========================================================================
    print("\n=== Task 2: Single-Sample Latency Percentiles & Cold-Start Effects ===")
    x_single = torch.randn(1, 1, 28, 28)
    cold_ms, warm_ms = timed_runs_pytorch(model, x_single, warmup=10, reps=100)

    p50 = float(np.percentile(warm_ms, 50))
    p95 = float(np.percentile(warm_ms, 95))
    p99 = float(np.percentile(warm_ms, 99))
    mean_ms = float(np.mean(warm_ms))
    std_ms = float(np.std(warm_ms))
    throughput_b1 = 1000.0 / p50

    print(f"First Cold-Start Run (#1): {cold_ms[0]:.3f} ms | Warm-up Mean (10 runs): {np.mean(cold_ms):.3f} ms")
    print(f"Warmed 100 runs -> p50: {p50:.3f} ms | p95: {p95:.3f} ms | p99: {p99:.3f} ms | Mean: {mean_ms:.3f} +/- {std_ms:.3f} ms | Throughput: {throughput_b1:.1f} samples/s")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.hist(warm_ms, bins=20, color="#1f77b4", edgecolor="black", alpha=0.85)
    ax1.axvline(p50, color="green", linestyle="--", linewidth=1.8, label=f"p50 = {p50:.2f} ms")
    ax1.axvline(p95, color="orange", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.2f} ms")
    ax1.axvline(p99, color="red", linestyle="--", linewidth=1.8, label=f"p99 = {p99:.2f} ms")
    ax1.set_title("Single-Sample Latency Distribution (100 Warmed Runs)")
    ax1.set_xlabel("Latency (ms)")
    ax1.set_ylabel("Frequency")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    all_trace = np.concatenate([cold_ms, warm_ms])
    ax2.plot(range(1, 11), cold_ms, "ro-", label="Cold-Start / Warm-up (1-10)")
    ax2.plot(range(11, 111), warm_ms, "b.-", alpha=0.75, label="Steady-State Runs (11-110)")
    ax2.set_title("Run-by-Run Latency Trace (Cold-Start vs. Steady State)")
    ax2.set_xlabel("Run Index")
    ax2.set_ylabel("Latency (ms)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("lab09/results/latency_histogram.png", dpi=150)
    plt.close()

    # =========================================================================
    # Task 3: Throughput vs. Batch Size [1, 2, 4, 8, 16, 32, 64, 128]
    # =========================================================================
    print("\n=== Task 3: Throughput Scaling vs. Batch Size ===")
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    batch_rows = []
    for bs in batch_sizes:
        xb = torch.randn(bs, 1, 28, 28)
        _, w_ms = timed_runs_pytorch(model, xb, warmup=10, reps=100)
        med_ms = float(np.percentile(w_ms, 50))
        tp = (bs * 1000.0) / med_ms
        batch_rows.append({"Batch_Size": bs, "Median_Latency_ms": round(med_ms, 3), "Throughput_samples_per_sec": round(tp, 1)})

    df_batch = pd.DataFrame(batch_rows)
    df_batch.to_csv("lab09/results/batch_throughput.csv", index=False)
    print(df_batch.to_string(index=False))

    plt.figure(figsize=(7.5, 4.3))
    plt.plot(df_batch["Batch_Size"], df_batch["Throughput_samples_per_sec"], "o-", color="#2ca02c", linewidth=2)
    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, [str(b) for b in batch_sizes])
    plt.title("Inference Throughput vs. Batch Size (CPU FP32)")
    plt.xlabel("Batch Size (log2 scale)")
    plt.ylabel("Throughput (samples / sec)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("lab09/results/batch_throughput.png", dpi=150)
    plt.close()

    # =========================================================================
    # Task 4: CPU Thread Scaling [1, 2, 4, 8, max] vs. Ideal Linear Speedup
    # =========================================================================
    print("\n=== Task 4: CPU Thread Count Scaling ===")
    candidate_threads = sorted(list({t for t in [1, 2, 4, 8, logical_cores] if t <= logical_cores}))
    x_bench_threads = torch.randn(32, 1, 28, 28)
    thread_rows = []
    base_1t_ms = None

    for nt in candidate_threads:
        torch.set_num_threads(nt)
        _, w_ms = timed_runs_pytorch(model, x_bench_threads, warmup=10, reps=100)
        med_ms = float(np.percentile(w_ms, 50))
        if nt == 1:
            base_1t_ms = med_ms
        speedup = base_1t_ms / med_ms
        thread_rows.append({
            "Threads": nt,
            "Median_Latency_b32_ms": round(med_ms, 3),
            "Actual_Speedup": round(speedup, 2),
            "Ideal_Linear_Speedup": nt,
            "Parallel_Efficiency_pct": round((speedup / nt) * 100.0, 1),
        })

    torch.set_num_threads(default_threads)
    df_threads = pd.DataFrame(thread_rows)
    df_threads.to_csv("lab09/results/thread_scaling.csv", index=False)
    print(df_threads.to_string(index=False))

    plt.figure(figsize=(7.5, 4.3))
    plt.plot(df_threads["Threads"], df_threads["Actual_Speedup"], "o-", color="#d62728", linewidth=2, label="Measured Speedup (batch=32)")
    plt.plot(df_threads["Threads"], df_threads["Ideal_Linear_Speedup"], "--", color="gray", linewidth=1.8, label="Ideal Linear Speedup")
    plt.xticks(candidate_threads, [str(t) for t in candidate_threads])
    plt.title("CPU Thread Scaling vs. Ideal Linear Speedup")
    plt.xlabel("PyTorch Intra-Op Thread Count")
    plt.ylabel("Speedup Relative to 1 Thread")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("lab09/results/thread_scaling.png", dpi=150)
    plt.close()

    # =========================================================================
    # Task 5: Roofline-Style Microbenchmarks (GEMM FLOP/s vs. Element-wise Add Bandwidth)
    # =========================================================================
    print("\n=== Task 5: Roofline-Style Microbenchmarks ===")
    roofline_rows = []

    # 5a. Matrix Multiplication: FLOPs = 2 * n^3, Bytes moved (FP32) = 3 * 4 * n^2
    for n in [128, 256, 512, 1024, 2048]:
        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        for _ in range(10):
            _ = torch.matmul(a, b)
        reps_gemm = 100 if n <= 1024 else 30
        times_s = []
        for _ in range(reps_gemm):
            t0 = time.perf_counter()
            _ = torch.matmul(a, b)
            times_s.append(time.perf_counter() - t0)
        med_s = float(np.median(times_s))
        flops = 2.0 * (n ** 3)
        bytes_moved = 3.0 * 4.0 * (n ** 2)
        gflops = (flops / med_s) / 1e9
        ai = flops / bytes_moved  # Arithmetic Intensity (FLOPs/byte) = n / 6
        roofline_rows.append({
            "Workload": f"MatMul ({n}x{n})",
            "Arithmetic_Intensity_FLOP_per_Byte": round(ai, 2),
            "Median_Time_ms": round(med_s * 1000.0, 4),
            "Achieved_GFLOP_s": round(gflops, 2),
            "Achieved_Bandwidth_GB_s": round((bytes_moved / med_s) / 1e9, 2),
        })

    # 5b. Element-wise Add: Bytes moved (FP32: read A, read B, write C) = 3 * 4 * N
    N_elem = 16_777_216  # 16M float32 elements (~64 MB per vector, exceeds L3 cache)
    v1 = torch.randn(N_elem, dtype=torch.float32)
    v2 = torch.randn(N_elem, dtype=torch.float32)
    for _ in range(10):
        _ = v1 + v2
    add_times_s = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = v1 + v2
        add_times_s.append(time.perf_counter() - t0)
    med_add_s = float(np.median(add_times_s))
    add_flops = float(N_elem)
    add_bytes = 3.0 * 4.0 * float(N_elem)
    add_gflops = (add_flops / med_add_s) / 1e9
    add_bw_gbs = (add_bytes / med_add_s) / 1e9
    add_ai = add_flops / add_bytes  # 1 / 12 = 0.0833 FLOPs/byte

    roofline_rows.append({
        "Workload": f"Elementwise Add (N={N_elem:,})",
        "Arithmetic_Intensity_FLOP_per_Byte": round(add_ai, 4),
        "Median_Time_ms": round(med_add_s * 1000.0, 4),
        "Achieved_GFLOP_s": round(add_gflops, 2),
        "Achieved_Bandwidth_GB_s": round(add_bw_gbs, 2),
    })

    df_roof = pd.DataFrame(roofline_rows)
    df_roof.to_csv("lab09/results/roofline_microbenchmarks.csv", index=False)
    print(df_roof.to_string(index=False))

    # Plot Empirical Roofline Chart
    peak_gflops_emp = df_roof["Achieved_GFLOP_s"].max()
    peak_bw_emp = add_bw_gbs
    ai_grid = np.logspace(-1.5, 2.7, 200)
    roof_curve = np.minimum(peak_gflops_emp, peak_bw_emp * ai_grid)

    plt.figure(figsize=(8.0, 4.6))
    plt.loglog(ai_grid, roof_curve, "k--", linewidth=1.8, label=f"Empirical Roofline Ceiling ({peak_bw_emp:.1f} GB/s, {peak_gflops_emp:.1f} GFLOP/s)")
    for _, r in df_roof.iterrows():
        plt.scatter(r["Arithmetic_Intensity_FLOP_per_Byte"], r["Achieved_GFLOP_s"], s=85, zorder=5)
        plt.annotate(
            r["Workload"],
            (r["Arithmetic_Intensity_FLOP_per_Byte"], r["Achieved_GFLOP_s"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
        )
    plt.title("Roofline Analysis: Matrix Multiply vs. Element-Wise Add")
    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)")
    plt.ylabel("Achieved Performance (GFLOP/s)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("lab09/results/roofline_plot.png", dpi=150)
    plt.close()

    # =========================================================================
    # Task 6: Energy & Carbon Footprint Estimation with CodeCarbon
    # =========================================================================
    print("\n=== Task 6: Energy & Carbon Footprint Estimation (CodeCarbon) ===")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="lab07/data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="lab07/data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    # 1-epoch Training Run
    train_model = OversizedCNN()
    optimizer = torch.optim.Adam(train_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    tracker_train = EmissionsTracker(gpu_ids=[], 
        project_name="lab09_train_1epoch",
        output_dir="lab09/results",
        log_level="error",
        save_to_file=False,
    )
    tracker_train.start()
    t0 = time.perf_counter()
    train_model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(train_model(xb), yb)
        loss.backward()
        optimizer.step()
    train_dur_s = time.perf_counter() - t0
    train_co2_kg = float(tracker_train.stop() or 0.0)
    train_energy_kwh = float(tracker_train.final_emissions_data.energy_consumed)

    # Full Test-Set Inference Run (10,000 images)
    tracker_inf = EmissionsTracker(gpu_ids=[], 
        project_name="lab09_inference_10k",
        output_dir="lab09/results",
        log_level="error",
        save_to_file=False,
    )
    tracker_inf.start()
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for xb, _ in test_loader:
            _ = model(xb)
    inf_dur_s = time.perf_counter() - t0
    inf_co2_kg = float(tracker_inf.stop() or 0.0)
    inf_energy_kwh = float(tracker_inf.final_emissions_data.energy_consumed)

    df_carbon = pd.DataFrame([
        {
            "Run_Type": "Training (1 Epoch, 60k images)",
            "Duration_sec": round(train_dur_s, 2),
            "Energy_kWh": f"{train_energy_kwh:.6f}",
            "Emissions_gCO2eq": round(train_co2_kg * 1000.0, 4),
        },
        {
            "Run_Type": "Inference (Full Test Set, 10k images)",
            "Duration_sec": round(inf_dur_s, 2),
            "Energy_kWh": f"{inf_energy_kwh:.6f}",
            "Emissions_gCO2eq": round(inf_co2_kg * 1000.0, 4),
        },
    ])
    df_carbon.to_csv("lab09/results/carbon_estimates.csv", index=False)
    print(df_carbon.to_string(index=False))

    # =========================================================================
    # Task 7: PyTorch vs. ONNX Runtime Controlled Comparison (100 Reps, Seed 42)
    # =========================================================================
    print("\n=== Task 7: PyTorch vs. ONNX Runtime Controlled Comparison ===")
    seed_everything(42)
    ort_sess = ort.InferenceSession("lab08/onnx/teacher_fp32.onnx", providers=["CPUExecutionProvider"])
    x_pt = torch.randn(1, 1, 28, 28)
    x_np = x_pt.numpy()

    _, pt_runs = timed_runs_pytorch(model, x_pt, warmup=10, reps=100)
    _, ort_runs = timed_runs_ort(ort_sess, x_np, warmup=10, reps=100)

    pt_med, pt_mean, pt_std = float(np.median(pt_runs)), float(np.mean(pt_runs)), float(np.std(pt_runs))
    ort_med, ort_mean, ort_std = float(np.median(ort_runs)), float(np.mean(ort_runs)), float(np.std(ort_runs))
    diff_mean = pt_mean - ort_mean
    combined_std = float(np.sqrt(pt_std**2 + ort_std**2))
    exceeds_var = abs(diff_mean) > combined_std

    df_rt = pd.DataFrame([
        {"Runtime": "PyTorch FP32 (CPU)", "p50_ms": round(pt_med, 3), "p95_ms": round(float(np.percentile(pt_runs, 95)), 3), "Mean_ms": round(pt_mean, 3), "Std_ms": round(pt_std, 3)},
        {"Runtime": "ONNX Runtime FP32 (CPU)", "p50_ms": round(ort_med, 3), "p95_ms": round(float(np.percentile(ort_runs, 95)), 3), "Mean_ms": round(ort_mean, 3), "Std_ms": round(ort_std, 3)},
    ])
    df_rt.to_csv("lab09/results/runtime_comparison.csv", index=False)
    print(df_rt.to_string(index=False))
    print(f"Mean Difference (PyTorch - ORT): {diff_mean:.3f} ms | Combined Run-to-Run Std: {combined_std:.3f} ms | Exceeds Variation: {exceeds_var}")
    print("\nAll Lab 9 benchmarks completed successfully.")
