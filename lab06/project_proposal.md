# Individual Project Proposal: Edge-Deployable Real-Time Tabular Credit & Income Risk Scorer

**Student Name:** Haris Mohammed  
**Student ID:** 70454  
**Course:** Machine Learning Systems  

---

### 1. Problem Statement
Financial screening and micro-lending pre-qualification engines require real-time risk scoring on local edge terminals and offline branch workstations without transmitting sensitive applicant personally identifiable information (PII) to external cloud APIs. Standard gradient-boosted ensembles or unoptimized neural networks either exceed strict client-side memory budgets or incur unacceptable CPU inference latency under concurrent requests. This project designs, compresses, and packages a privacy-preserving local inference pipeline capable of classifying high-risk versus low-risk income brackets strictly on commodity CPU hardware.

### 2. Dataset & Evaluation Protocol
- **Dataset:** UCI Adult Income Dataset (`48,842` records, `14` demographic, educational, and employment attributes; binary target `>50K` vs. `<=50K` with a 76.1% / 23.9% class split)[cite: 16].
- **Preprocessing & Reproducibility:** Leakage-free 70/30 stratified split (`seed=42`) with median numeric imputation, 1st/99th percentile outlier clipping, mode categorical imputation, and one-hot encoding (`105` post-encoding input features)[cite: 16].
- **Primary Success Metric:** Positive-class (`>50K`) **F1-score $\ge 0.67$** (preserving at least 98% of the uncompressed teacher model's F1-score) alongside overall test accuracy $\ge 84.5\%$.

### 3. Deployment Constraints
- **Target Runtime Environment:** Local CPU-only execution (`ONNX Runtime` / PyTorch CPU, single-threaded batch=1 real-time scoring and batch=32 micro-batching).
- **Latency Constraint:** p95 end-to-end single-request inference latency **$\le 50\text{ ms}$** (targeting $< 2\text{ ms}$ per request including preprocessing).
- **Model Artifact Size Constraint:** Serialized model binary size **$\le 5\text{ MB}$** (targeting $< 150\text{ KB}$ on disk).

### 4. Planned Optimization & Compression Strategy
1. **Architecture & Baseline Training:** Train a full-precision `FP32` `ResidualTabularMLP` (`105 -> 256 -> 128 -> 1` with BatchNorm and dropout) using cosine annealing and `BCEWithLogitsLoss` as the teacher baseline.
2. **Post-Training Dynamic & Static INT8 Quantization:** Apply PyTorch FX / ONNX Runtime `INT8` weight and activation quantization to convert `Linear` layers from 32-bit floats to 8-bit integers, cutting artifact size by ~3.5x–4x while accelerating CPU VNNI/AVX2 matrix-vector products.
3. **Structured Magnitude Pruning & Knowledge Distillation:** Prune 40% of low-magnitude hidden channels in the dense residual blocks and fine-tune via logit-level knowledge distillation from the unpruned teacher to recover any F1-score degradation before final `INT8` export and latency/size benchmarking.