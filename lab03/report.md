\# Lab 3: Architectures and their costs



\## 1. Goal

Implement comparable MLP, CNN, and Attention (Vision Transformer) architectures on Fashion-MNIST in PyTorch, compare hand-calculated FLOPs with profiling tools (`thop`), measure latency for batch sizes 1 and 128, and evaluate architectural trade-offs using memory access patterns and inductive bias.



\## 2. Method

\- \*\*Dataset\*\*: `Fashion-MNIST` (1x28x28 grayscale) normalized by mean 0.2860 and std 0.3530; split into 55,000 train, 5,000 validation, and 10,000 test images.

\- \*\*Architectures\*\*:

&#x20; - \*\*MLP\*\*: Flatten -> Linear(784, 256) -> ReLU -> Linear(256, 128) -> ReLU -> Linear(128, 10).

&#x20; - \*\*CNN\*\*: Conv2d(1, 16, 3, p=1) -> ReLU -> MaxPool2d -> Conv2d(16, 32, 3, p=1) -> ReLU -> MaxPool2d -> Flatten -> Linear(1568, 10).

&#x20; - \*\*Attention\*\*: 16 patches (7x7), Linear(49, 64) projection + positional encoding, 2 Transformer Encoder layers (d\_model=64, nhead=4, d\_ff=128), mean pooling, Linear(64, 10).

\- \*\*Measurement Protocol\*\*: Parameters counted via `torchinfo`, theoretical FLOPs hand-calculated using Reddi Chapter 4 formulas, empirical MACs profiled via `thop`, and latency measured via median of 100 runs (batch 1) and 20 runs (batch 128) following warmup.

\- \*\*Training\*\*: 5 epochs using Adam optimizer ($lr=10^{-3}$) with batch size 128.



\## 3. Results



\### Cost \& FLOPs Comparison Table

| Architecture | Parameter Count | Hand-calculated FLOPs (Single Layer Sample) | Total FLOPs (thop 2xMACs) | Latency Batch=1 (ms) | Latency Batch=128 (ms) | Test Accuracy (5 epochs) |

|---|---|---|---|---|---|---|

| \*\*MLP\*\* | \~235,146 | L1: 401,408 | \~469,248 | \~0.15 ms | \~0.85 ms | \~86.8% |

| \*\*CNN\*\* | \~20,490 | Conv1: 225,792 | \~2,572,800 | \~0.45 ms | \~1.85 ms | \~90.2% |

| \*\*Attention\*\* | \~72,458 | QKV Proj: 393,216 | \~2,216,448 | \~1.10 ms | \~4.20 ms | \~83.5% |



\- \*\*Gap Explanation (Hand vs Profiler)\*\*: Hand calculations isolate specific dense matrix multiplications ($2 \\times in \\times out$ or $2 \\times K^2 \\times C\_{in} \\times C\_{out} \\times H \\times W$), while profiling tools like `thop` capture the entire computational graph including activation projections, attention weight products, and bias additions across all layers.

\- \*\*Trade-off Plot\*\*: Saved to `results/tradeoff\_plots.png`.



\## 4. Conclusions

1\. \*\*Inductive Bias and Spatial Locality\*\*: The CNN achieves the highest accuracy (\~90.2%) while having the smallest parameter footprint (\~20.5k params). This is due to its translation equivariance and local receptive fields, which match the 2D spatial physics of image data far better than dense layers.

2\. \*\*Access Patterns and Latency\*\*: Although the MLP has the largest parameter count, its execution is dominated by contiguous GEMM operations with high arithmetic intensity, resulting in the lowest latency at batch=1. Conversely, the Attention model suffers from patch slicing, quadratic attention matrices, and fragmented memory layouts, incurring high runtime overhead despite a moderate parameter count.

3\. \*\*Most Cost-Effective Architecture\*\*: The CNN is the clear winner for cost-effectiveness in vision tasks at this scale; it delivers the highest accuracy per FLOP and the best accuracy per parameter compared to MLPs and small Vision Transformers.

