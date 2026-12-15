# Lab 8: Quantization and export

Dropping neural network weights from 32-bit floating point (`FP32`) down to 8-bit integers (`INT8`) cuts file size by roughly four times and speeds up CPU math, provided both weights and activations are quantized for the target hardware backend. In this lab, I quantized a weight tensor manually across 8, 4, and 2 bits, tested dynamic and static post-training quantization using PyTorch's `fbgemm` backend, exported the model to ONNX to check numerical accuracy and runtime speed, and compared seven compressed model variants side by side.

**Manual weight tensor quantization.** I extracted the `teacher.conv2.weight` tensor (`128 x 64 x 3 x 3 = 73,728` weights, ranging from `-0.2546` to `0.2034`) and quantized it symmetrically with zero-point `0` and scale $\max(|w|) / q_{\max}$. Comparing single per-tensor scaling against per-channel scaling (one scale per output filter) shows how quickly rounding error grows at lower bit widths:

| Bit Width | $q_{\max}$ | Per-Tensor MSE | Per-Channel MSE | MSE Reduction | Per-Tensor SQNR | Per-Channel SQNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8-bit` | `127` | `0.00000033` | `0.00000012` | `2.79x` | `37.45 dB` | `41.89 dB` |
| `4-bit` | `7` | `0.00011032` | `0.00003959` | `2.79x` | `12.25 dB` | `16.70 dB` |
| `2-bit` | `1` | `0.00180959` | `0.00136410` | `1.33x` | `0.10 dB` | `1.33 dB` |

Moving from 8-bit down to 4-bit increases the mean squared error by more than 300 times (`3.3e-7` to `1.1e-4`), and 2-bit quantization (`{-1, 0, +1}`) destroys most of the signal (`0.10 dB` SQNR). Per-channel scaling cuts the error by `2.79x` at 8-bit and 4-bit because different convolution filters have very different weight ranges; forcing every filter to share one global scale wastes precision on filters with smaller weights.

**Post-training dynamic quantization (`fbgemm`).** Using `quantize_dynamic` with the `fbgemm` backend (built for Intel and AMD x86 CPUs) converts the `Linear` layers (`fc1` and `fc2`) to `INT8` while leaving the `Conv2d` layers in `FP32`. This preserved accuracy at `92.34%` (compared to `92.32%` for the `FP32` teacher) and shrank the checkpoint size from `3773.9 KB` down to `2039.9 KB` since `fc1` holds most of the parameters. However, latency came out to `1.842 ms` at `b=1` and `23.865 ms` at `b=64`, making single-image inference slightly slower than the `1.604 ms` baseline because the convolution layers stayed in `FP32` and the runtime had to calculate activation ranges dynamically before every linear layer.

**Post-training static quantization (`500`-image calibration).** Fusing `Conv2d + BatchNorm2d + ReLU` and `Linear + ReLU` blocks and calibrating activation observers on `500` random Fashion-MNIST training images converts both convolution and linear layers to `INT8`. The static `INT8` model achieved `92.03%` accuracy (only `0.29%` below the `FP32` teacher), cut the file size nearly fourfold to `963.3 KB`, and reduced latency to `1.287 ms` at `b=1` and `8.668 ms` at `b=64` (almost three times faster than `FP32` on batched inference). Static quantization locks in fixed scaling factors for every layer's activations based on what it sees during calibration, so those 500 images must represent real deployment inputs. If the calibration set comes from a narrow or shifted distribution (such as a single clothing class or unnormalized images), the recorded activation ranges will either clip real high-magnitude activations or waste integer resolution across unused bins.

**ONNX export and ONNX Runtime check.** I exported the `FP32` teacher model to `lab08/onnx/teacher_fp32.onnx` (`3761.6 KB`, opset 17) and validated the graph with `onnx.checker`. On a batch of 64 test images, the maximum absolute difference between PyTorch and ONNX Runtime outputs was `7.63e-06`, well within the `1e-4` tolerance. Running the exported graph in ONNX Runtime on CPU dropped median latency to `0.192 ms` at `b=1` and `8.526 ms` at `b=64` because ONNX Runtime fuses operations and avoids Python interpreter overhead.

**Comparing all seven model variants.** Combining structured pruning (`50%` channels removed) and knowledge distillation (`StudentCNN`) with static `INT8` quantization shows the full trade-off across accuracy, size, and CPU speed (plotted in `results/quantization_tradeoffs.png`):

| Variant | Test Accuracy | Disk Size (KB) | Latency (`b=1`) | Latency (`b=64`) |
| :--- | ---: | ---: | ---: | ---: |
| `1. Baseline Teacher (FP32)` | `92.32%` | `3773.9` | `1.604 ms` | `24.457 ms` |
| `2. Pruned 50% Structured (FP32)` | `92.41%` | `1536.4` | `1.182 ms` | `9.847 ms` |
| `3. Distilled Student (FP32)` | `89.63%` | `394.1` | `0.929 ms` | `4.811 ms` |
| `4. Dynamic Quant (Teacher INT8)` | `92.34%` | `2039.9` | `1.842 ms` | `23.865 ms` |
| `5. Static Quant (Teacher INT8)` | `92.03%` | `963.3` | `1.287 ms` | `8.668 ms` |
| `6. Pruned 50% + Static INT8` | `92.38%` | `401.0` | `1.111 ms` | `3.923 ms` |
| `7. Distilled + Static INT8` | `89.41%` | `111.5` | `1.108 ms` | `2.799 ms` |

**Deployment target recommendations.** For **Cloud** deployment, I would choose **Variant 1 (`Baseline Teacher FP32` via ONNX Runtime)** or **Variant 5 (`Static Quant Teacher INT8`)**, since cloud servers have plenty of memory and ONNX Runtime delivers `0.192 ms` single-sample latency and `92.32%` accuracy with zero retraining. For an **Edge** gateway, **Variant 6 (`Pruned 50% + Static INT8`)** gives the strongest overall balance, reaching `92.38%` accuracy (slightly higher than the uncompressed teacher) in just `401.0 KB` with `3.923 ms` batched latency. For **Mobile** apps, **Variant 6 (`Pruned 50% + Static INT8`)** (or **Variant 3** if floating-point fallback is preferred) keeps the binary small enough for fast downloads and low battery draw while maintaining over `92%` accuracy using the `qnnpack` backend on ARM chips. Finally, for **TinyML** microcontrollers with tight on-chip SRAM limits (`128–256 KB`), **Variant 7 (`Distilled + Static INT8`)** is the best fit because its `111.5 KB` footprint and `2.799 ms` batched integer execution fit directly inside strict memory budgets.