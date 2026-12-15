# Lab 9: Benchmarking and acceleration concepts

Measuring machine learning performance honestly requires more than timing a single forward pass, because operating system scheduling, CPU frequency scaling, cache warm-up, and thread contention can easily distort single-run numbers. In this lab, I wrote a controlled benchmark protocol before collecting measurements, analyzed single-sample latency percentiles and cold-start effects, tested batch-size throughput and CPU thread scaling, ran a roofline microbenchmark comparing matrix multiplication against element-wise addition, estimated training and inference energy and carbon emissions with CodeCarbon, and compared PyTorch against ONNX Runtime under identical conditions.

**Controlled benchmark protocol (Task 1, Ch. 12.4 checklist).** Before running any timing code, I fixed the benchmark parameters to eliminate uncontrolled variables. The target workload is single-sample (`batch=1`) and batched CPU inference on the `OversizedCNN` Fashion-MNIST classifier (`963,210` parameters, `FP32` precision) using a fixed random seed (`42`) and a `12th Gen Intel Core i7-12650H` processor (`10` physical cores—`6` Performance cores and `4` Efficiency cores—with `16` logical threads, running on Windows with Python 3.11, PyTorch CPU, and ONNX Runtime `CPUExecutionProvider`). Each measurement configuration executes `10` warm-up iterations followed by `100` timed repetitions using `time.perf_counter()`, reporting median (`p50`), tail (`p95`, `p99`), mean, standard deviation, and throughput (`samples/sec`). All measurements were collected with the laptop plugged into AC power, background browsers and heavy apps closed, and the discrete GPU idle so CPU power and thermal headroom remained consistent.

**Single-sample latency percentiles and cold-start effects (Task 2).** Running `batch=1` inference on `OversizedCNN` produced a massive gap between the very first un-warmed invocation and steady-state execution (plotted in `results/latency_histogram.png`). The first cold-start run took `49.614 ms` (`34.5x` slower than steady state), and the average across the `10` warm-up iterations was `7.266 ms` due to initial oneDNN/MKL kernel selection, page faults, and bringing model weights into L1/L2/L3 CPU caches. Once warmed, the `100` steady-state runs settled at a `p50` median latency of `1.440 ms` (`694.6 samples/sec`), `p95` of `1.960 ms`, `p99` of `2.056 ms`, and a mean of `1.493 ± 0.203 ms`, with minor right-tail spikes caused by background OS timer interrupts.

**Throughput scaling across batch sizes (Task 3).** Sweeping batch sizes from `1` to `128` (`results/batch_throughput.png`) shows strong throughput gains at small batches that plateau and slightly regress once activations spill out of CPU cache:

| Batch Size | Median Latency (ms) | Throughput (samples/sec) |
| ---: | ---: | ---: |
| `1` | `1.420` | `704.0` |
| `2` | `2.308` | `866.4` |
| `4` | `3.989` | `1002.7` |
| `8` | `4.628` | `1728.6` |
| `16` | `6.887` | `2323.2` |
| `32` | `10.717` | `2985.9` |
| `64` | `22.368` | `2861.2` |
| `128` | `49.468` | `2587.5` |

Throughput climbs steadily from `704.0 samples/sec` at `batch=1` up to a peak of `2985.9 samples/sec` at `batch=32` (`4.24x` higher throughput) as matrix-matrix operations amortize Python dispatch overhead and better utilize AVX2 vector units. Beyond `batch=32`, throughput stops improving and drops to `2861.2 samples/sec` at `batch=64` and `2587.5 samples/sec` at `batch=128` because the intermediate feature maps exceed the CPU's L2/L3 cache capacity, shifting execution toward main DRAM bandwidth limits.

**CPU thread scaling vs. ideal linear speedup (Task 4).** Varying PyTorch's intra-op thread count across `[1, 2, 4, 8, 16]` on `batch=32` (`results/thread_scaling.png`) highlights Amdahl's law and hybrid-core architecture effects:

| Threads | Median Latency (`b=32`, ms) | Actual Speedup | Ideal Linear Speedup | Parallel Efficiency |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `44.645` | `1.00x` | `1` | `100.0%` |
| `2` | `24.302` | `1.84x` | `2` | `91.9%` |
| `4` | `13.553` | `3.29x` | `4` | `82.4%` |
| `8` | `11.704` | `3.81x` | `8` | `47.7%` |
| `16` | `11.021` | `4.05x` | `16` | `25.3%` |

Scaling stays close to ideal up to `4` threads (`3.29x` speedup, `82.4%` parallel efficiency) because those threads run on dedicated high-frequency Performance cores. Increasing to `8` and `16` threads yields diminishing returns (`3.81x` and `4.05x` speedup, dropping parallel efficiency to `25.3%`) because the i7-12650H only has `6` physical P-cores, Hyper-Threading shares execution ports on the same physical core, E-cores run at lower clock speeds, and OpenMP barrier synchronization plus shared memory bandwidth cap further scaling.

**Roofline-style microbenchmark and workload classification (Task 5).** Comparing square `FP32` matrix multiplications ($2n^3$ FLOPs, $12n^2$ bytes moved, arithmetic intensity $n/6$) against a large `16,777,216`-element `FP32` vector addition ($N$ FLOPs, $12N$ bytes moved, arithmetic intensity `0.0833 FLOPs/byte`) separates compute-bound from memory-bound regimes (`results/roofline_plot.png`):

| Workload | Arithmetic Intensity (FLOPs/Byte) | Median Time (ms) | Achieved GFLOP/s | Achieved Bandwidth (GB/s) |
| :--- | ---: | ---: | ---: | ---: |
| `MatMul (128x128)` | `21.33` | `0.0596` | `70.43` | `3.30` |
| `MatMul (256x256)` | `42.67` | `0.1639` | `204.73` | `4.80` |
| `MatMul (512x512)` | `85.33` | `0.7598` | `353.32` | `4.14` |
| `MatMul (1024x1024)` | `170.67` | `4.8798` | `440.08` | `2.58` |
| `MatMul (2048x2048)` | `341.33` | `35.5437` | `483.34` | `1.42` |
| `Elementwise Add (N=16,777,216)` | `0.0833` | `11.7877` | `1.42` | `17.08` |

The `12th Gen Intel Core i7-12650H` has a published theoretical peak of roughly `752 GFLOP/s` (`FP32` AVX2 FMA across `6` P-cores at `4.7 GHz` and `4` E-cores at `3.5 GHz`) and `76.8 GB/s` theoretical dual-channel DDR5-4800 memory bandwidth. In our runs, large matrix multiplications (`1024x1024` and `2048x2048`) have high arithmetic intensity (`170.67` and `341.33 FLOPs/byte`) and reach `440.08` to `483.34 GFLOP/s` (`~64%` of theoretical multi-core peak, hitting the sustained `45 W` thermal ceiling), classifying large **MatMul as compute-bound**. By contrast, **Element-wise Add is strictly memory-bound**: with an arithmetic intensity of only `0.0833 FLOPs/byte`, it achieves just `1.42 GFLOP/s` (`<0.2%` of compute peak) while saturating `17.08 GB/s` of sustained single-stream DRAM bandwidth.

**Energy and carbon footprint estimation with CodeCarbon (Task 6).** Using `CodeCarbon` (with GPU polling disabled so only CPU and DRAM power are tracked on the active CPU device), I measured energy consumption and equivalent carbon emissions for one full training epoch (`60,000` Fashion-MNIST images) versus one full test-set inference pass (`10,000` images):

| Run Type | Duration (sec) | Energy Consumed (kWh) | Estimated Emissions (gCO2eq) |
| :--- | ---: | ---: | ---: |
| `Training (1 Epoch, 60k images)` | `71.11` | `0.000956` | `0.6053` |
| `Inference (Full Test Set, 10k images)` | `5.14` | `0.000069` | `0.0437` |

One training epoch consumed `0.000956 kWh` and `0.6053 gCO2eq`, which is nearly `14x` higher than a full test-set inference run (`0.000069 kWh` and `0.0437 gCO2eq`), though in production deployment inference runs millions of times over a model's lifetime and often dominates total carbon cost. These values are **estimates** rather than exact physical measurements because `CodeCarbon` models CPU/RAM power using TDP heuristics and background OS power counters rather than a hardware wall meter, uses static regional grid carbon-intensity averages (which fluctuate hour-by-hour depending on renewable vs. fossil generation), and omits embodied hardware manufacturing emissions as well as AC adapter conversion losses.

**PyTorch vs. ONNX Runtime controlled comparison (Task 7).** Running the exact same `OversizedCNN` model in PyTorch `FP32` and ONNX Runtime `FP32` (`CPUExecutionProvider`) under identical conditions (`batch=1`, `10` warm-up runs, `100` repetitions, `seed=42`) yields:

| Runtime | `p50` (ms) | `p95` (ms) | Mean (ms) | Run-to-Run Std (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `PyTorch FP32 (CPU)` | `1.615` | `1.953` | `1.673` | `0.225` |
| `ONNX Runtime FP32 (CPU)` | `0.403` | `0.610` | `0.405` | `0.116` |

ONNX Runtime reduces median single-sample latency from `1.615 ms` down to `0.403 ms` (`4.01x` faster) and reduces mean latency by `1.268 ms` (`1.673 ms` vs. `0.405 ms`). Because the mean difference (`1.268 ms`) is **5.0 times larger** than the combined run-to-run standard deviation ($\sqrt{0.225^2 + 0.116^2} = 0.253\text{ ms}$), the speedup is statistically real and clearly exceeds normal run-to-run measurement noise, driven by ONNX Runtime's static graph optimization (`Conv + BatchNorm + ReLU` fusion) and lower C++ execution dispatch overhead.
