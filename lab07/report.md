# Lab 7: Compression: pruning and distillation

Compressing neural networks reduces memory footprint and compute demand, though disk savings do not automatically translate into faster CPU execution unless matrix dimensions physically shrink. In this lab, I trained an oversized baseline CNN on Fashion-MNIST (`60,000` training images, `10,000` test images), evaluated global unstructured, layer-wise unstructured, and structured L2-norm filter pruning, compared dense versus sparse file storage and CPU latency, and trained a compact student CNN with and without knowledge distillation.

**Oversized baseline teacher CNN.** The baseline architecture (`OversizedCNN` with `64 -> 128 -> 256` conv channels and a `256`-unit hidden layer) contains `963,210` parameters (`29,945,344` MACs per image) and takes up `3773.7 KB` on disk in standard dense `.pt` format[cite: 4, 6]. After 8 training epochs on Fashion-MNIST, it reached `92.32%` test accuracy with a median CPU inference latency of `1.308 ms` at `batch=1` and `20.982 ms` at `batch=64`[cite: 4, 6].

**Magnitude pruning: global, layer-wise, and structured.** Ranking weights by absolute magnitude and fine-tuning for 3 epochs with fixed binary masks across target sparsities `[0, 0.25, 0.5, 0.75, 0.9, 0.95]` shows that unstructured pruning preserves—and slightly regularizes—baseline accuracy even at extreme sparsity[cite: 5]:

| Target Sparsity | Global Unstructured Acc | Layer-Wise Unstructured Acc |
| ---: | ---: | ---: |
| `0%` | `92.32%` | `92.32%` |
| `25%` | `93.48%` | `93.19%` |
| `50%` | `93.36%` | `93.03%` |
| `75%` | `93.16%` | `92.25%` |
| `90%` | `93.32%` | `88.74%` |
| `95%` | `92.36%` | `84.71%` |

Global pruning substantially outperforms layer-wise pruning at high sparsity (`90%–95%`, holding `92.36%` vs. `84.71%` at `95%` sparsity) because it removes redundant parameters from the oversized `fc1` layer (`2,304 -> 256`) rather than forcing early convolutional layers with few parameters to drop essential edge filters[cite: 5]. For structured L2-norm filter pruning, physically removing entire output channels at `[10%, 25%, 50%]` and fine-tuning for 3 epochs shrinks parameter count and produces real CPU speedups (all three curves are plotted in `results/sparsity_curves.png`)[cite: 5]:

| Filter Removal Ratio | Remaining Params | Test Accuracy | Disk Size (KB) | Latency (`b=1`) |
| ---: | ---: | ---: | ---: | ---: |
| `0%` | `963,210` | `92.32%` | `3773.7` | `1.327 ms` |
| `10%` | `832,557` | `93.34%` | `3263.7` | `1.262 ms` |
| `25%` | `653,994` | `92.76%` | `2565.8` | `1.156 ms` |
| `50%` | `390,858` | `92.41%` | `1536.3` | `1.128 ms` |

**Storage format and CPU latency analysis.** Saving the 90% globally pruned model in dense `.pt` format still writes all zeroed entries to disk (`3773.7 KB`), whereas converting sparse matrices to `torch.sparse_coo_tensor` reduces file size to `2877.0 KB` (COO stores explicit `(row, col)` indices alongside non-zero values, so savings are modest at `90%` sparsity compared to `50%` structured pruning at `1536.3 KB`)[cite: 4, 5]:

| Model / Storage Format | Disk Size (KB) | Latency (`b=1`) | Latency (`b=64`) |
| :--- | ---: | ---: | ---: |
| Teacher Dense (`0%` pruned) | `3773.7` | `1.308 ms` | `20.982 ms` |
| Global `90%` Pruned (Dense `.pt`) | `3773.7` | `1.218 ms` | `21.197 ms` |
| Global `90%` Pruned (Sparse COO `.pt`) | `2877.0` | `1.218 ms` | `21.197 ms` |
| Structured `50%` Pruned (Dense `.pt`) | `1536.3` | `1.128 ms` | `9.585 ms` |

Despite having 90% zeros, unstructured pruning yields virtually no CPU speedup (`1.218 ms` vs. `1.308 ms` at `batch=1`, and `21.197 ms` vs. `20.982 ms` at `batch=64`), whereas `50%` structured filter pruning cuts `batch=64` latency by more than half (`20.982 ms -> 9.585 ms`)[cite: 4, 5]. Standard CPU BLAS/MKLDNN kernels execute tiled, SIMD-vectorized operations over contiguous dense memory blocks; irregular zero patterns still execute full dense multiply-adds, and sparse coordinate/CSR lookups add pointer-chasing and cache-miss overhead that outweighs skipping arithmetic unless sparsity exceeds ~98% on specialized kernels.

**Knowledge distillation (`T=4, alpha=0.5`) vs. plain student.** Training a compact `StudentCNN` (`98,666` parameters, `1,994,240` MACs—a `9.8x` parameter reduction and `15.0x` MAC reduction compared to the teacher) for 8 epochs yields the following comparison[cite: 4]:

| Model | Params | MACs | Disk Size (KB) | Test Accuracy | Latency (`b=1`) | Latency (`b=64`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher (`OversizedCNN`) | `963,210` | `29,945,344` | `3773.7` | `92.32%` | `1.308 ms` | `20.982 ms` |
| Plain Student (`StudentCNN`) | `98,666` | `1,994,240` | `393.9` | `90.14%` | `0.769 ms` | `6.162 ms` |
| Distilled Student (`T=4, alpha=0.5`) | `98,666` | `1,994,240` | `394.0` | `89.63%` | `0.804 ms` | `5.089 ms` |

On Fashion-MNIST, the compact `StudentCNN` achieves `89.63%` with soft-target distillation (`T=4, alpha=0.5`) versus `90.14%` with standard cross-entropy training (`-0.51%` difference after 8 epochs), because high-temperature softening (`T=4`) slightly dampens hard-label gradient updates during a short 8-epoch schedule when the teacher already has near-one-hot confidence on simple grayscale silhouettes[cite: 4]. Regardless, the student model reduces disk footprint by `9.6x` (`394.0 KB` vs. `3773.7 KB`) and speeds up batched CPU inference by `3.4x–4.1x` (`5.089–6.162 ms` vs. `20.982 ms` at `batch=64`) while staying within ~2.5% of the oversized teacher's accuracy[cite: 4].

**Efficiency pillars summary (Reddi, Ch. 9).**

| Efficiency Pillar | Oversized Teacher Baseline | Compressed (Pruned / Distilled Student) |
| :--- | :--- | :--- |
| **Data** | `60,000` Fashion-MNIST `28x28` images with one-hot hard labels[cite: 4] | Same input images; distillation adds soft teacher probabilities (`T=4`) encoding inter-class similarity[cite: 4] |
| **Model** | `963,210` parameters (`3773.7 KB` dense)[cite: 4] | `90%` sparse COO: `2877.0 KB`; Structured `50%`: `1536.3 KB`; Student: `98,666` parameters (`394.0 KB`)[cite: 4, 5] |
| **Compute** | `29,945,344` MACs/image (`1.308 ms` at `b=1`, `20.982 ms` at `b=64`)[cite: 4] | Unstructured `90%` gives no dense CPU speedup (`21.197 ms` at `b=64`); Student uses `1,994,240` MACs (`5.089 ms` at `b=64`)[cite: 4, 5] |
| **Energy** | Large weight reads from DRAM (`~3.8 MB`) and `29.9M` dense MACs per inference[cite: 4] | Compact student weights (`~394 KB`) fit inside CPU L2 cache and cut MACs `15.0x`, directly lowering energy per prediction[cite: 4] |

Overall, unstructured magnitude pruning preserves accuracy up to 95% sparsity and reduces storage when paired with sparse serialization, while structured channel removal and compact student architectures are required to achieve real wall-clock latency and energy reductions on standard CPU hardware[cite: 4, 5].
