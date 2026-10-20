import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# -------------------------------------------------------------
# 1. PRZYGOTOWANIE DANYCH
# -------------------------------------------------------------
print("[1/4] Przygotowywanie danych...")
digits = load_digits()
X = digits.data.astype(np.float64) / 16.0  # Skalowanie przez 16
y = digits.target

# One-hot encoding dla 10 klas
num_samples = y.shape[0]
Y_onehot = np.zeros((num_samples, 10), dtype=np.float64)
Y_onehot[np.arange(num_samples), y] = 1.0

# Podział 70/30 ze stratyfikacją
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y_onehot, test_size=0.30, stratify=y, random_state=42
)

# -------------------------------------------------------------
# 2. DEFINICJA SIECI NEURONOWEJ
# -------------------------------------------------------------
class NeuralNetwork:
    def __init__(self, W=16):
        # Inicjalizacja z rozkładu N(0, 0.01)
        self.W1 = np.random.normal(0.0, 0.01, size=(64, W))
        self.b1 = np.zeros(W)
        self.W2 = np.random.normal(0.0, 0.01, size=(W, W))
        self.b2 = np.zeros(W)
        self.W3 = np.random.normal(0.0, 0.01, size=(W, 10))
        self.b3 = np.zeros(10)

    def relu(self, Z):
        return np.maximum(0.0, Z)

    def softmax(self, Z):
        # Odejmujemy max dla stabilności numerycznej
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward(self, X):
        self.A0 = X
        self.Z1 = self.A0 @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        self.A3 = self.softmax(self.Z3)
        return self.A3

    def compute_loss(self, Y_hat, Y):
        m = Y.shape[0]
        # Cross-entropy loss
        return -np.sum(Y * np.log(np.clip(Y_hat, 1e-15, 1.0))) / m

    def backward(self, Y):
        m = Y.shape[0]
        
        # Gradient wyjścia
        dZ3 = (self.A3 - Y) / m
        self.dW3 = self.A2.T @ dZ3
        self.db3 = np.sum(dZ3, axis=0)

        # Gradient warstwy 2
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (self.Z2 > 0)
        self.dW2 = self.A1.T @ dZ2
        self.db2 = np.sum(dZ2, axis=0)

        # Gradient warstwy 1
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (self.Z1 > 0)
        self.dW1 = self.A0.T @ dZ1
        self.db1 = np.sum(dZ1, axis=0)

    def update(self, lr):
        self.W1 -= lr * self.dW1
        self.b1 -= lr * self.db1
        self.W2 -= lr * self.dW2
        self.b2 -= lr * self.db2
        self.W3 -= lr * self.dW3
        self.b3 -= lr * self.db3

# -------------------------------------------------------------
# 3. GRADIENT CHECKING (DOWÓD 1 NA ZALICZENIE)
# -------------------------------------------------------------
print("\n[2/4] Weryfikacja gradientu (Gradient Checking)...")
np.random.seed(42)
test_nn = NeuralNetwork(W=16)
X_sample = X_train[:5]
Y_sample = Y_train[:5]

Y_hat = test_nn.forward(X_sample)
test_nn.backward(Y_sample)

epsilon = 1e-5
passed = 0

print(f"{'Waga':<6} {'Indeks':<10} {'Analityczny':<14} {'Numeryczny':<14} {'Błąd względny':<14} {'Status'}")
for i in range(10):
    # Wybieramy losową wagę z W1, W2 lub W3
    target = np.random.choice(['W1', 'W2', 'W3'])
    mat = getattr(test_nn, target)
    r = np.random.randint(0, mat.shape[0])
    c = np.random.randint(0, mat.shape[1])
    
    orig_val = mat[r, c]
    
    # Nudge +eps
    mat[r, c] = orig_val + epsilon
    loss_plus = test_nn.compute_loss(test_nn.forward(X_sample), Y_sample)
    
    # Nudge -eps
    mat[r, c] = orig_val - epsilon
    loss_minus = test_nn.compute_loss(test_nn.forward(X_sample), Y_sample)
    
    # Przywrócenie wagi
    mat[r, c] = orig_val
    
    num_grad = (loss_plus - loss_minus) / (2 * epsilon)
    an_grad = getattr(test_nn, 'd' + target)[r, c]
    
    rel_error = np.abs(num_grad - an_grad) / (np.abs(num_grad) + np.abs(an_grad) + 1e-15)
    is_ok = rel_error < 1e-6
    if is_ok:
        passed += 1
    print(f"{target:<6} ({r},{c}){' ':<5} {an_grad:<14.5e} {num_grad:<14.5e} {rel_error:<14.5e} {'PASS' if is_ok else 'FAIL'}")

print(f"-> Wynik: {passed}/10 wag zaliczonych pomyślnie!")

# -------------------------------------------------------------
# 4. PĘTLA UCZENIA I WYKRESY (DOWÓD 2 NA ZALICZENIE)
# -------------------------------------------------------------
print("\n[3/4] Uczenie modeli dla różnych szerokości W i learning rate...")
os.makedirs('results', exist_ok=True)
history = {}
m = X_train.shape[0]

for W in [16, 64]:
    for lr in [0.001, 0.01, 0.1]:
        name = f"W={W}, lr={lr}"
        nn = NeuralNetwork(W=W)
        losses = []
        
        for epoch in range(50):
            # Mieszanie danych
            perm = np.random.permutation(m)
            X_s, Y_s = X_train[perm], Y_train[perm]
            
            for start in range(0, m, 32):
                end = min(start + 32, m)
                X_b, Y_b = X_s[start:end], Y_s[start:end]
                
                Y_pred = nn.forward(X_b)
                nn.backward(Y_b)
                nn.update(lr)
            
            epoch_loss = nn.compute_loss(nn.forward(X_train), Y_train)
            losses.append(epoch_loss)
            
        history[name] = losses
        test_acc = np.mean(np.argmax(nn.forward(X_test), axis=1) == np.argmax(Y_test, axis=1)) * 100
        print(f"  {name:<16} -> Końcowa dokładność (test accuracy): {test_acc:.2f}%")

# Rysowanie wykresu
plt.figure(figsize=(10, 6))
for name, losses in history.items():
    plt.plot(range(1, 51), losses, label=name)
plt.title("Loss Curves over 50 Epochs")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig('results/loss_curves.png')
plt.close()
print("-> Wykres zapisany w folderze jako 'results/loss_curves.png'")

# -------------------------------------------------------------
# 5. POMIAR CZASÓW (DOWÓD 3 NA ZALICZENIE)
# -------------------------------------------------------------
print("\n[4/4] Pomiar czasów forward vs. backward...")
nn_timing = NeuralNetwork(W=64)
batch_X = X_train[:32]
batch_Y = Y_train[:32]

f_times, b_times = [], []
for _ in range(100):
    t0 = time.perf_counter()
    nn_timing.forward(batch_X)
    t1 = time.perf_counter()
    nn_timing.backward(batch_Y)
    t2 = time.perf_counter()
    
    f_times.append((t1 - t0) * 1000)
    b_times.append((t2 - t1) * 1000)

med_f = np.median(f_times)
med_b = np.median(b_times)
print(f"Mediana Forward:  {med_f:.4f} ms")
print(f"Mediana Backward: {med_b:.4f} ms")
print(f"Stosunek Backward / Forward: {med_b / med_f:.2f}x")
print("\nGotowe! Wszystkie 3 dowody zostały wygenerowane.")