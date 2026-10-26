import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torchinfo import summary
from thop import profile

# Ustalenie ziarna losowości zgodnie ze standardem labów
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =====================================================================
# 1. Dataset: Fashion-MNIST
# =====================================================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

full_train = datasets.FashionMNIST(root='data', train=True, download=True, transform=transform)
test_set = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform)

train_set, val_set = random_split(full_train, [55000, 5000], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

# =====================================================================
# 2. Architektury modeli
# =====================================================================
class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.net(x)

class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2), # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 16 patchy o wymiarze 7x7 (49 pikseli)
        self.patch_proj = nn.Linear(49, 64)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, 64) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, batch_first=True, activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        B = x.size(0)
        # x: (B, 1, 28, 28) -> patchify do (B, 16, 49)
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7) # (B, 1, 4, 4, 7, 7)
        patches = patches.contiguous().view(B, 16, 49)
        
        h = self.patch_proj(patches) + self.pos_embed
        h = self.transformer(h)
        h = h.mean(dim=1) # Mean pooling
        return self.fc(h)

models = {
    "MLP": MLPModel().to(device),
    "CNN": CNNModel().to(device),
    "Attention": AttentionModel().to(device)
}

# =====================================================================
# 3. Analiza kosztów: Parametry, FLOPs i Latency
# =====================================================================
print("\n--- MODEL SUMMARIES & FLOPS ---")
flops_thop = {}
params_count = {}

for name, model in models.items():
    model.eval()
    dummy = torch.randn(1, 1, 28, 28).to(device)
    
    # torchinfo
    info = summary(model, input_size=(1, 1, 28, 28), verbose=0)
    params_count[name] = info.total_params
    
    # thop profile
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    flops_thop[name] = 2 * macs  # 1 MAC = 2 FLOPs
    print(f"[{name}] Params: {params_count[name]:,} | Measured FLOPs (thop): {flops_thop[name]:,.0f}")

# Pomiar opóźnienia (Latency)
print("\n--- INFERENCE LATENCY BENCHMARKS ---")
latency_b1 = {}
latency_b128 = {}

def measure_latency(model, batch_size, runs):
    model.eval()
    dummy = torch.randn(batch_size, 1, 28, 28).to(device)
    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy)
    
    times = []
    for _ in range(runs):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return float(torch.tensor(times).median().item())

for name, model in models.items():
    latency_b1[name] = measure_latency(model, batch_size=1, runs=100)
    latency_b128[name] = measure_latency(model, batch_size=128, runs=20)
    print(f"[{name}] Latency batch=1: {latency_b1[name]:.4f} ms | batch=128: {latency_b128[name]:.4f} ms")

# =====================================================================
# 4. Trening modeli (5 epok, Adam, lr=1e-3, batch=128)
# =====================================================================
print("\n--- TRAINING MODELS (5 EPOCHS) ---")
criterion = nn.CrossEntropyLoss()
test_accuracies = {}

for name, model in models.items():
    print(f"Training {name}...")
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                preds = model(X_val).argmax(dim=1)
                val_correct += (preds == y_val).sum().item()
                val_total += y_val.size(0)
        val_acc = (val_correct / val_total) * 100.0
        print(f"  Epoch {epoch}/5 - Loss: {total_loss/len(train_loader):.4f} - Val Acc: {val_acc:.2f}%")
        
    # Test accuracy
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for X_test, y_test in test_loader:
            X_test, y_test = X_test.to(device), y_test.to(device)
            preds = model(X_test).argmax(dim=1)
            test_correct += (preds == y_test).sum().item()
            test_total += y_test.size(0)
    test_accuracies[name] = (test_correct / test_total) * 100.0
    print(f"-> {name} Final Test Accuracy: {test_accuracies[name]:.2f}%\n")

# =====================================================================
# 5. Wykresy kompromisów (Trade-off plots)
# =====================================================================
os.makedirs('results', exist_ok=True)

fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Accuracy vs Parameters
axs[0].scatter([params_count[m] / 1e3 for m in models], [test_accuracies[m] for m in models], color=['blue', 'green', 'red'], s=120)
for m in models:
    axs[0].annotate(f"{m}\n({test_accuracies[m]:.1f}%)", (params_count[m] / 1e3 + 2, test_accuracies[m] - 0.4))
axs[0].set_title("Test Accuracy vs. Parameter Count")
axs[0].set_xlabel("Parameters (Thousands)")
axs[0].set_ylabel("Accuracy (%)")
axs[0].grid(True, linestyle="--", alpha=0.6)

# Plot 2: Accuracy vs Latency (batch=1)
axs[1].scatter([latency_b1[m] for m in models], [test_accuracies[m] for m in models], color=['blue', 'green', 'red'], s=120)
for m in models:
    axs[1].annotate(f"{m}", (latency_b1[m] + 0.05, test_accuracies[m] - 0.4))
axs[1].set_title("Test Accuracy vs. Inference Latency (Batch=1)")
axs[1].set_xlabel("Latency (ms)")
axs[1].set_ylabel("Accuracy (%)")
axs[1].grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig('results/tradeoff_plots.png', dpi=300)
plt.close()
print("Plots successfully saved to 'results/tradeoff_plots.png'!")