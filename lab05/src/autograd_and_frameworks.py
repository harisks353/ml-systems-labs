import os
import time
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
os.makedirs("lab05/results", exist_ok=True)


# 1, 2, 3. Scalar automatic-differentiation engine
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return Value(other) + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1.0)

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Only scalar powers supported"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += (other * (self.data ** (other - 1.0))) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        if self.data >= 0:
            z = math.exp(-self.data)
            s = 1.0 / (1.0 + z)
        else:
            z = math.exp(self.data)
            s = z / (1.0 + z)
        out = Value(s, (self,), "sigmoid")

        def _backward():
            self.grad += (s * (1.0 - s)) * out.grad

        out._backward = _backward
        return out

    def log(self):
        eps = 1e-12
        val = max(self.data, eps)
        out = Value(math.log(val), (self,), "log")

        def _backward():
            self.grad += (1.0 / val) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# 4. Verify against PyTorch autograd and numerical gradients
print("=== Task 4: Autograd Verification ===")
a_vals = [1.5, -2.0, 0.5]
b_vals = [2.0, 1.5, -1.0]
c_vals = [-1.0, 3.5, 0.2]

a_v = [Value(x) for x in a_vals]
b_v = [Value(x) for x in b_vals]
c_v = [Value(x) for x in c_vals]
terms_v = [((a_v[i] * b_v[i] + c_v[i]) ** 2).relu() for i in range(3)]
loss_v = sum(terms_v, Value(0.0))
loss_v.backward()

a_t = torch.tensor(a_vals, dtype=torch.float64, requires_grad=True)
b_t = torch.tensor(b_vals, dtype=torch.float64, requires_grad=True)
c_t = torch.tensor(c_vals, dtype=torch.float64, requires_grad=True)
loss_t = torch.relu((a_t * b_t + c_t) ** 2).sum()
loss_t.backward()

eps = 1e-6


def f_num(av, bv, cv):
    return sum(max(0.0, (av[i] * bv[i] + cv[i]) ** 2) for i in range(3))


num_grads_a, num_grads_b, num_grads_c = [], [], []
for i in range(3):
    ap, am = list(a_vals), list(a_vals)
    ap[i] += eps
    am[i] -= eps
    num_grads_a.append((f_num(ap, b_vals, c_vals) - f_num(am, b_vals, c_vals)) / (2 * eps))

    bp, bm = list(b_vals), list(b_vals)
    bp[i] += eps
    bm[i] -= eps
    num_grads_b.append((f_num(a_vals, bp, c_vals) - f_num(a_vals, bm, c_vals)) / (2 * eps))

    cp, cm = list(c_vals), list(c_vals)
    cp[i] += eps
    cm[i] -= eps
    num_grads_c.append((f_num(a_vals, b_vals, cp) - f_num(a_vals, b_vals, cm)) / (2 * eps))

max_diff_pt = max(
    max(abs(a_v[i].grad - a_t.grad[i].item()) for i in range(3)),
    max(abs(b_v[i].grad - b_t.grad[i].item()) for i in range(3)),
    max(abs(c_v[i].grad - c_t.grad[i].item()) for i in range(3)),
)
max_diff_num = max(
    max(abs(a_v[i].grad - num_grads_a[i]) for i in range(3)),
    max(abs(b_v[i].grad - num_grads_b[i]) for i in range(3)),
    max(abs(c_v[i].grad - num_grads_c[i]) for i in range(3)),
)

print(f"Max abs diff vs PyTorch:   {max_diff_pt:.3e} (< 1e-6: {max_diff_pt < 1e-6})")
print(f"Max abs diff vs Numerical: {max_diff_num:.3e} (< 1e-6: {max_diff_num < 1e-6})")
assert max_diff_pt < 1e-6 and max_diff_num < 1e-6


# 5. Train tiny model (2 -> 8 -> 1, sigmoid, BCE) on make_moons vs PyTorch
print("\n=== Task 5: make_moons Training (2 -> 8 -> 1, Sigmoid, BCE) ===")
X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)


class ScalarMLP:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = [[Value(rng.normal(0, 0.5)) for _ in range(8)] for _ in range(2)]
        self.b1 = [Value(0.0) for _ in range(8)]
        self.W2 = [Value(rng.normal(0, 0.5)) for _ in range(8)]
        self.b2 = Value(0.0)

    def parameters(self):
        params = []
        for row in self.W1:
            params.extend(row)
        params.extend(self.b1)
        params.extend(self.W2)
        params.append(self.b2)
        return params

    def forward(self, x_row):
        h = []
        for j in range(8):
            act = self.b1[j] + x_row[0] * self.W1[0][j] + x_row[1] * self.W1[1][j]
            h.append(act.relu())
        logit = self.b2
        for j in range(8):
            logit = logit + h[j] * self.W2[j]
        return logit.sigmoid()


def train_scalar_mlp(epochs=30, lr=0.1):
    model = ScalarMLP(seed=42)
    params = model.parameters()
    t0 = time.perf_counter()
    for _ in range(epochs):
        total_loss = Value(0.0)
        for i in range(len(X_train)):
            pred = model.forward(X_train[i])
            yt = float(y_train[i])
            loss_i = -(Value(yt) * pred.log() + Value(1.0 - yt) * (Value(1.0) - pred).log())
            total_loss = total_loss + loss_i
        loss = total_loss * (1.0 / len(X_train))
        for p in params:
            p.grad = 0.0
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    preds = [1 if model.forward(x).data >= 0.5 else 0 for x in X_test]
    acc = np.mean(np.array(preds) == y_test)
    return elapsed_ms, float(acc)


class TorchMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def train_torch_mlp(epochs=30, lr=0.1):
    torch.manual_seed(42)
    model = TorchMLP()
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    Xte = torch.tensor(X_test, dtype=torch.float32)

    t0 = time.perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(Xt)
        loss = criterion(out, yt)
        loss.backward()
        optimizer.step()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        preds = (model(Xte).squeeze(1).numpy() >= 0.5).astype(int)
    acc = np.mean(preds == y_test)
    return elapsed_ms, float(acc)


scalar_times, torch_times = [], []
scalar_acc, torch_acc = 0.0, 0.0
for _ in range(5):
    ts, scalar_acc = train_scalar_mlp(epochs=30, lr=0.1)
    tt, torch_acc = train_torch_mlp(epochs=30, lr=0.1)
    scalar_times.append(ts)
    torch_times.append(tt)

med_scalar_ms = float(np.median(scalar_times))
med_torch_ms = float(np.median(torch_times))

df_train = pd.DataFrame([
    {"Engine": "Scalar Value Autograd (Python)", "Median_Train_ms": round(med_scalar_ms, 2), "Test_Accuracy": round(scalar_acc, 4)},
    {"Engine": "PyTorch Vectorized Autograd", "Median_Train_ms": round(med_torch_ms, 2), "Test_Accuracy": round(torch_acc, 4)},
])
df_train.to_csv("lab05/results/training_comparison.csv", index=False)
print(df_train.to_string(index=False))


# 6. Graph inspection, eager vs traced/compiled, and non-contiguous tensor cost
print("\n=== Task 6: Graph Inspection, Eager vs Traced/Compiled & Contiguity ===")
bench_model = nn.Sequential(
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
).eval()

sample_in = torch.randn(256, 64)

traced_model = torch.jit.trace(bench_model, sample_in)
with open("lab05/results/traced_graph.txt", "w", encoding="utf-8") as f:
    f.write(str(traced_model.graph))
print("Saved IR graph to lab05/results/traced_graph.txt")

compile_supported = False
compiled_model = None
try:
    if hasattr(torch, "compile"):
        compiled_model = torch.compile(bench_model)
        with torch.no_grad():
            _ = compiled_model(sample_in)
        compile_supported = True
except Exception as e:
    print(f"torch.compile unsupported ({type(e).__name__}), falling back to torch.jit.trace.")

with torch.no_grad():
    for _ in range(10):
        _ = bench_model(sample_in)
        _ = traced_model(sample_in)
        if compile_supported:
            _ = compiled_model(sample_in)

eager_lat, traced_lat, compiled_lat = [], [], []
with torch.no_grad():
    for _ in range(200):
        t0 = time.perf_counter()
        _ = bench_model(sample_in)
        eager_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = traced_model(sample_in)
        traced_lat.append((time.perf_counter() - t0) * 1000.0)

        if compile_supported:
            t0 = time.perf_counter()
            _ = compiled_model(sample_in)
            compiled_lat.append((time.perf_counter() - t0) * 1000.0)

base_tensor = torch.randn(1024, 1024, dtype=torch.float32)
non_contig_tensor = base_tensor.t()
contig_clone = non_contig_tensor.contiguous()

print(f"Base tensor: shape={tuple(base_tensor.shape)}, dtype={base_tensor.dtype}, stride={base_tensor.stride()}, is_contiguous={base_tensor.is_contiguous()}")
print(f"Transposed view: shape={tuple(non_contig_tensor.shape)}, dtype={non_contig_tensor.dtype}, stride={non_contig_tensor.stride()}, is_contiguous={non_contig_tensor.is_contiguous()}")

for _ in range(10):
    _ = contig_clone * 2.0 + 1.0
    _ = non_contig_tensor * 2.0 + 1.0

contig_times, non_contig_times = [], []
for _ in range(200):
    t0 = time.perf_counter()
    _ = contig_clone * 2.0 + 1.0
    contig_times.append((time.perf_counter() - t0) * 1000.0)

    t0 = time.perf_counter()
    _ = non_contig_tensor * 2.0 + 1.0
    non_contig_times.append((time.perf_counter() - t0) * 1000.0)

exec_rows = [
    {"Benchmark": "Eager execution (batch=256)", "Median_ms": round(float(np.median(eager_lat)), 4)},
    {"Benchmark": "TorchScript traced execution (batch=256)", "Median_ms": round(float(np.median(traced_lat)), 4)},
    {"Benchmark": "Contiguous tensor elementwise op (1024x1024)", "Median_ms": round(float(np.median(contig_times)), 4)},
    {"Benchmark": "Non-contiguous transposed view op (1024x1024)", "Median_ms": round(float(np.median(non_contig_times)), 4)},
]
if compile_supported:
    exec_rows.insert(2, {"Benchmark": "torch.compile execution (batch=256)", "Median_ms": round(float(np.median(compiled_lat)), 4)})

df_exec = pd.DataFrame(exec_rows)
df_exec.to_csv("lab05/results/execution_modes.csv", index=False)
print("\n--- Execution Modes & Contiguity Timings ---")
print(df_exec.to_string(index=False))