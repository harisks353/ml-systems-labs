import os
import time
import copy
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import onnx
import onnxruntime as ort


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Architecture matching Lab 7 Teacher & Structured Pruned CNN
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


# Quantizable wrapper with QuantStub / DeQuantStub for Static PTQ
class QuantizableCNN(nn.Module):
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.model = copy.deepcopy(base_model)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

    def fuse_model(self):
        self.eval()
        torch.ao.quantization.fuse_modules(
            self.model,
            [
                ["conv1", "bn1", "relu1"],
                ["conv2", "bn2", "relu2"],
                ["conv3", "bn3", "relu3"],
                ["fc1", "relu4"],
            ],
            inplace=True,
        )


# Compact Student CNN matching Lab 7
class StudentCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.relu4 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool(self.relu3(self.bn3(self.conv3(x))))
        x = x.reshape(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        return self.fc2(x)


def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb).argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += yb.size(0)
    return correct / total


def measure_latency_ms(model: nn.Module, batch_size: int = 1, runs: int = 150) -> float:
    model.eval()
    x = torch.randn(batch_size, 1, 28, 28)
    with torch.no_grad():
        for _ in range(15):
            _ = model(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def save_and_get_size_kb(obj, path: str) -> float:
    torch.save(obj, path)
    return os.path.getsize(path) / 1024.0


# Task 1: Manual Symmetric Quantization (8-bit, 4-bit, 2-bit; Per-Tensor vs Per-Channel)
def manual_symmetric_quantize_dequantize(w: torch.Tensor, bits: int, per_channel: bool = False):
    qmax = (2 ** (bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit, 1 for 2-bit
    qmin = -qmax  # symmetric range [-qmax, +qmax] with zero-point = 0

    if not per_channel:
        max_abs = w.abs().max().clamp(min=1e-8)
        scale = max_abs / qmax
        w_int = torch.clamp(torch.round(w / scale), qmin, qmax)
        w_dequant = w_int * scale
    else:
        # Channel axis = 0 (out_channels)
        flat = w.view(w.shape[0], -1)
        max_abs = flat.abs().max(dim=1).values.clamp(min=1e-8)
        scale = (max_abs / qmax).view(-1, *([1] * (w.ndim - 1)))
        w_int = torch.clamp(torch.round(w / scale), qmin, qmax)
        w_dequant = w_int * scale

    mse = float(F.mse_loss(w_dequant, w).item())
    sqnr_db = float(10.0 * torch.log10((w.pow(2).mean()) / max(mse, 1e-12)).item())
    return w_int, w_dequant, mse, sqnr_db


def apply_static_ptq(fp32_model: nn.Module, calib_loader: DataLoader, backend: str = "fbgemm") -> nn.Module:
    torch.backends.quantized.engine = backend
    qmodel = QuantizableCNN(fp32_model)
    qmodel.fuse_model()
    qmodel.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(qmodel, inplace=True)

    qmodel.eval()
    with torch.no_grad():
        for xb, _ in calib_loader:
            _ = qmodel(xb)

    torch.ao.quantization.convert(qmodel, inplace=True)
    return qmodel


if __name__ == "__main__":
    seed_everything(42)
    os.makedirs("lab08/results", exist_ok=True)
    os.makedirs("lab08/checkpoints", exist_ok=True)
    os.makedirs("lab08/onnx", exist_ok=True)

    backend = "fbgemm"
    torch.backends.quantized.engine = backend
    print(f"Active PyTorch Quantization Backend: {backend}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="lab07/data", train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root="lab07/data", train=False, download=True, transform=transform)

    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
    calib_indices = random.sample(range(len(train_ds)), 500)
    calib_loader = DataLoader(Subset(train_ds, calib_indices), batch_size=64, shuffle=False, num_workers=0)

    # Load Lab 7 checkpoints
    teacher = OversizedCNN()
    teacher.load_state_dict(torch.load("lab07/checkpoints/teacher_dense.pt", map_location="cpu", weights_only=True))
    teacher.eval()

    pruned_50 = OversizedCNN(c1=32, c2=64, c3=128, fc_dim=256)
    pruned_50.load_state_dict(torch.load("lab07/checkpoints/teacher_struct_50.pt", map_location="cpu", weights_only=True))
    pruned_50.eval()

    student_dist = StudentCNN()
    student_dist.load_state_dict(torch.load("lab07/checkpoints/student_distilled.pt", map_location="cpu", weights_only=True))
    student_dist.eval()

    # =========================================================================
    # Task 1: Manual Quantization (8-bit, 4-bit, 2-bit; Per-Tensor vs Per-Channel)
    # =========================================================================
    print("\n=== Task 1: Manual Weight Tensor Quantization (teacher.conv2.weight) ===")
    w_sample = teacher.conv2.weight.detach().clone()
    print(f"Tensor shape: {tuple(w_sample.shape)} | Total elements: {w_sample.numel():,} | Min: {w_sample.min():.4f} | Max: {w_sample.max():.4f}")

    manual_rows = []
    for bits in [8, 4, 2]:
        _, _, mse_pt, sqnr_pt = manual_symmetric_quantize_dequantize(w_sample, bits=bits, per_channel=False)
        _, _, mse_pc, sqnr_pc = manual_symmetric_quantize_dequantize(w_sample, bits=bits, per_channel=True)
        manual_rows.append({
            "Bit_Width": f"{bits}-bit",
            "QMax": (2 ** (bits - 1)) - 1,
            "Per_Tensor_MSE": f"{mse_pt:.8f}",
            "Per_Channel_MSE": f"{mse_pc:.8f}",
            "MSE_Reduction_Ratio": round(mse_pt / max(mse_pc, 1e-12), 2),
            "Per_Tensor_SQNR_dB": round(sqnr_pt, 2),
            "Per_Channel_SQNR_dB": round(sqnr_pc, 2),
        })

    df_manual = pd.DataFrame(manual_rows)
    df_manual.to_csv("lab08/results/manual_quantization_mse.csv", index=False)
    print(df_manual.to_string(index=False))

    # =========================================================================
    # Task 2: Post-Training Dynamic Quantization (fbgemm)
    # =========================================================================
    print("\n=== Task 2: Post-Training Dynamic Quantization (fbgemm) ===")
    dyn_teacher = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(teacher), {nn.Linear}, dtype=torch.qint8
    )
    dyn_acc = evaluate(dyn_teacher, test_loader)
    dyn_size_kb = save_and_get_size_kb(dyn_teacher.state_dict(), "lab08/checkpoints/teacher_dynamic_int8.pt")
    dyn_lat_b1 = measure_latency_ms(dyn_teacher, batch_size=1)
    dyn_lat_b64 = measure_latency_ms(dyn_teacher, batch_size=64)
    print(f"Dynamic INT8 (Linear) -> Acc: {dyn_acc:.4f} | Size: {dyn_size_kb:.1f} KB | Lat(b=1): {dyn_lat_b1:.3f} ms | Lat(b=64): {dyn_lat_b64:.3f} ms")

    # =========================================================================
    # Task 3: Post-Training Static Quantization (Calibrated on 500 Train Images)
    # =========================================================================
    print("\n=== Task 3: Post-Training Static Quantization (500-image Calibration) ===")
    stat_teacher = apply_static_ptq(teacher, calib_loader, backend=backend)
    stat_acc = evaluate(stat_teacher, test_loader)
    stat_size_kb = save_and_get_size_kb(stat_teacher.state_dict(), "lab08/checkpoints/teacher_static_int8.pt")
    stat_lat_b1 = measure_latency_ms(stat_teacher, batch_size=1)
    stat_lat_b64 = measure_latency_ms(stat_teacher, batch_size=64)
    print(f"Static INT8 (Conv+Linear) -> Acc: {stat_acc:.4f} | Size: {stat_size_kb:.1f} KB | Lat(b=1): {stat_lat_b1:.3f} ms | Lat(b=64): {stat_lat_b64:.3f} ms")

    # =========================================================================
    # Task 4: ONNX Export, Numerical Verification (< 1e-4), and ONNX Runtime Latency
    # =========================================================================
    print("\n=== Task 4: ONNX Export & ONNX Runtime Verification ===")
    onnx_path = "lab08/onnx/teacher_fp32.onnx"
    dummy_input = torch.randn(1, 1, 28, 28)

    torch.onnx.export(
        teacher,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    ort_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    # Verify numerical agreement on a batch of 64 real test images
    test_batch_x, _ = next(iter(test_loader))
    test_batch_x = test_batch_x[:64]
    with torch.no_grad():
        pt_out = teacher(test_batch_x).numpy()
    ort_out = ort_sess.run(["logits"], {"input": test_batch_x.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_abs_diff < 1e-4, f"ONNX output mismatch: {max_abs_diff}"

    # Measure ONNX Runtime latency (batch=1 and batch=64)
    x_b1_np = np.random.randn(1, 1, 28, 28).astype(np.float32)
    x_b64_np = np.random.randn(64, 1, 28, 28).astype(np.float32)
    for _ in range(15):
        _ = ort_sess.run(["logits"], {"input": x_b1_np})
    ort_times_b1 = []
    for _ in range(150):
        t0 = time.perf_counter()
        _ = ort_sess.run(["logits"], {"input": x_b1_np})
        ort_times_b1.append((time.perf_counter() - t0) * 1000.0)
    ort_lat_b1 = float(np.median(ort_times_b1))

    for _ in range(15):
        _ = ort_sess.run(["logits"], {"input": x_b64_np})
    ort_times_b64 = []
    for _ in range(150):
        t0 = time.perf_counter()
        _ = ort_sess.run(["logits"], {"input": x_b64_np})
        ort_times_b64.append((time.perf_counter() - t0) * 1000.0)
    ort_lat_b64 = float(np.median(ort_times_b64))
    onnx_size_kb = os.path.getsize(onnx_path) / 1024.0

    print(f"ONNX Checker: PASSED | Max Abs Diff vs PyTorch: {max_abs_diff:.2e} (< 1e-4)")
    print(f"ONNX File Size: {onnx_size_kb:.1f} KB | ORT Lat(b=1): {ort_lat_b1:.3f} ms | ORT Lat(b=64): {ort_lat_b64:.3f} ms")

    # =========================================================================
    # Task 5: Combined Compression Table (7 Variants) & Accuracy vs Latency/Size Plot
    # =========================================================================
    print("\n=== Task 5: Unified Compression & Quantization Comparison (7 Variants) ===")
    base_acc = evaluate(teacher, test_loader)
    base_size = save_and_get_size_kb(teacher.state_dict(), "lab08/checkpoints/variant_baseline.pt")
    base_lat_b1 = measure_latency_ms(teacher, batch_size=1)
    base_lat_b64 = measure_latency_ms(teacher, batch_size=64)

    pruned_acc = evaluate(pruned_50, test_loader)
    pruned_size = save_and_get_size_kb(pruned_50.state_dict(), "lab08/checkpoints/variant_pruned50.pt")
    pruned_lat_b1 = measure_latency_ms(pruned_50, batch_size=1)
    pruned_lat_b64 = measure_latency_ms(pruned_50, batch_size=64)

    dist_acc = evaluate(student_dist, test_loader)
    dist_size = save_and_get_size_kb(student_dist.state_dict(), "lab08/checkpoints/variant_distilled.pt")
    dist_lat_b1 = measure_latency_ms(student_dist, batch_size=1)
    dist_lat_b64 = measure_latency_ms(student_dist, batch_size=64)

    # Pruned + Static INT8 Quantization
    pruned_stat = apply_static_ptq(pruned_50, calib_loader, backend=backend)
    pruned_q_acc = evaluate(pruned_stat, test_loader)
    pruned_q_size = save_and_get_size_kb(pruned_stat.state_dict(), "lab08/checkpoints/variant_pruned50_static_int8.pt")
    pruned_q_lat_b1 = measure_latency_ms(pruned_stat, batch_size=1)
    pruned_q_lat_b64 = measure_latency_ms(pruned_stat, batch_size=64)

    # Distilled + Static INT8 Quantization
    dist_stat = apply_static_ptq(student_dist, calib_loader, backend=backend)
    dist_q_acc = evaluate(dist_stat, test_loader)
    dist_q_size = save_and_get_size_kb(dist_stat.state_dict(), "lab08/checkpoints/variant_distilled_static_int8.pt")
    dist_q_lat_b1 = measure_latency_ms(dist_stat, batch_size=1)
    dist_q_lat_b64 = measure_latency_ms(dist_stat, batch_size=64)

    variants = [
        {"Variant": "1. Baseline Teacher (FP32)", "Test_Acc": round(base_acc * 100, 2), "Size_KB": round(base_size, 1), "Lat_b1_ms": round(base_lat_b1, 3), "Lat_b64_ms": round(base_lat_b64, 3)},
        {"Variant": "2. Pruned 50% Structured (FP32)", "Test_Acc": round(pruned_acc * 100, 2), "Size_KB": round(pruned_size, 1), "Lat_b1_ms": round(pruned_lat_b1, 3), "Lat_b64_ms": round(pruned_lat_b64, 3)},
        {"Variant": "3. Distilled Student (FP32)", "Test_Acc": round(dist_acc * 100, 2), "Size_KB": round(dist_size, 1), "Lat_b1_ms": round(dist_lat_b1, 3), "Lat_b64_ms": round(dist_lat_b64, 3)},
        {"Variant": "4. Dynamic Quant (Teacher INT8)", "Test_Acc": round(dyn_acc * 100, 2), "Size_KB": round(dyn_size_kb, 1), "Lat_b1_ms": round(dyn_lat_b1, 3), "Lat_b64_ms": round(dyn_lat_b64, 3)},
        {"Variant": "5. Static Quant (Teacher INT8)", "Test_Acc": round(stat_acc * 100, 2), "Size_KB": round(stat_size_kb, 1), "Lat_b1_ms": round(stat_lat_b1, 3), "Lat_b64_ms": round(stat_lat_b64, 3)},
        {"Variant": "6. Pruned 50% + Static INT8", "Test_Acc": round(pruned_q_acc * 100, 2), "Size_KB": round(pruned_q_size, 1), "Lat_b1_ms": round(pruned_q_lat_b1, 3), "Lat_b64_ms": round(pruned_q_lat_b64, 3)},
        {"Variant": "7. Distilled + Static INT8", "Test_Acc": round(dist_q_acc * 100, 2), "Size_KB": round(dist_q_size, 1), "Lat_b1_ms": round(dist_q_lat_b1, 3), "Lat_b64_ms": round(dist_q_lat_b64, 3)},
    ]
    df_variants = pd.DataFrame(variants)
    df_variants.to_csv("lab08/results/variants_comparison.csv", index=False)
    print(df_variants.to_string(index=False))

    # Plot Accuracy vs Latency (b=1) and Accuracy vs Size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728", "#17becf", "#e377c2"]

    for i, row in df_variants.iterrows():
        ax1.scatter(row["Lat_b1_ms"], row["Test_Acc"], color=colors[i], s=90, label=row["Variant"])
        ax1.annotate(f"V{i+1}", (row["Lat_b1_ms"], row["Test_Acc"]), xytext=(5, 4), textcoords="offset points", fontsize=9)

        ax2.scatter(row["Size_KB"], row["Test_Acc"], color=colors[i], s=90, label=row["Variant"])
        ax2.annotate(f"V{i+1}", (row["Size_KB"], row["Test_Acc"]), xytext=(5, 4), textcoords="offset points", fontsize=9)

    ax1.set_title("Test Accuracy vs. Single-Image CPU Latency (b=1)")
    ax1.set_xlabel("Median CPU Latency (ms)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_title("Test Accuracy vs. Model Disk Size (KB)")
    ax2.set_xlabel("Serialized Checkpoint Size (KB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig("lab08/results/quantization_tradeoffs.png", dpi=150)
    plt.close()
    print("\nAll Lab 8 quantization & ONNX tasks completed successfully.")
