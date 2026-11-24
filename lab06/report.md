# Lab 6: Training pipelines and project proposal

Instead of keeping all training settings hardcoded inside a single Python script, moving them into a YAML configuration file makes experiments easy to reproduce and compare. In this lab, I built a YAML-driven PyTorch training pipeline (`src/train_pipeline.py` controlled by `config.yaml`) for the UCI Adult Income dataset (`34,165` training rows after deduplication, `14,653` test rows, and `105` features after encoding) using a residual tabular MLP (`105 -> 128 -> 64 -> 1` with BatchNorm and dropout)[cite: 16, 17, 18, 19]. I also used MLflow to log runs, profiled one epoch on CPU, tested worker counts and batch sizes, compared optimizers and learning-rate schedules, checked gradient accumulation, and verified checkpoint recovery[cite: 16, 17, 18, 19].

**YAML-driven pipeline and MLflow tracking.** All hyperparameters, file paths, and random seeds (`seed=42`) are loaded from `lab06/config.yaml` and recorded in a local MLflow tracking folder (`lab06/mlruns`), along with per-epoch metrics and saved files (`config.yaml` and `checkpoints/best_model.pt`). After 10 epochs (`batch_size=128`, Adam with `lr=0.001`, and `CosineAnnealingLR`), the baseline model reached `86.30%` validation accuracy and a `0.6940` F1-score on the positive (`>50K`) income class[cite: 19].

**Single-epoch profiling breakdown (`torch.profiler`).** Timing one full training epoch (`batch_size=128`, `num_workers=0`) across its four main steps shows that data loading takes the largest share of CPU time on this small tabular model[cite: 19]:

| Training Phase | Time (ms) | Share (%) |
| :--- | ---: | ---: |
| Data loading (`DataLoader` iteration & batching) | `688.47` | `34.79%` |
| Forward pass (`model(x)` + `BCEWithLogitsLoss`) | `413.00` | `20.87%` |
| Backward pass (`loss.backward()`) | `369.22` | `18.66%` |
| Optimizer step (`optimizer.step()`) | `508.32` | `25.69%` |

Because the model's linear layers (`105x128` and `128x128`) are small, C++ math routines finish the forward and backward passes very quickly. As a result, Python overhead from fetching samples one by one in `DataLoader` (`34.79%`) and updating Adam's state (`25.69%`) makes up over half of the total epoch time[cite: 18, 19].

**DataLoader `num_workers` bottleneck on Windows.** Testing `num_workers` across `[0, 1, 2, 4, 8]` (plotted in `results/num_workers_throughput.png`) shows why multiprocessing slows down lightweight in-memory datasets on Windows[cite: 18, 19]:

| `num_workers` | Epoch Load Time (s) | Throughput (samples/s) |
| ---: | ---: | ---: |
| `0` | `0.2012` | `169,795.7` |
| `1` | `10.6546` | `3,206.6` |
| `2` | `8.8433` | `3,863.4` |
| `4` | `14.7342` | `2,318.7` |
| `8` | `21.2307` | `1,609.2` |

With `num_workers=0`, the data is already sitting in RAM and loads in `0.2012` seconds (`169,795.7` samples/s)[cite: 18, 19]. When `num_workers >= 1`, Windows has to spawn separate Python processes and pass tensors between them, which drops speed by more than 40x (`1,609.2` samples/s with 8 workers)[cite: 18, 19]. Extra workers only help when reading slow files from disk or decoding heavy images.

**Batch-size study.** Training for 5 epochs with batch sizes `[32, 64, 128, 256, 512]` shows how larger batches improve training speed while keeping Python memory steady[cite: 17, 18]:

| Batch Size | Throughput (samples/s) | Peak Python Memory (KB) | Final Accuracy | Final F1 (`>50K`) |
| ---: | ---: | ---: | ---: | ---: |
| `32` | `6,475.4` | `1,441.7` | `86.07%` | `0.6611` |
| `64` | `12,752.8` | `1,356.7` | `86.22%` | `0.6682` |
| `128` | `20,740.7` | `1,372.7` | `86.43%` | `0.6824` |
| `256` | `30,071.9` | `1,407.1` | `86.21%` | `0.6764` |
| `512` | `38,030.9` | `1,468.9` | `86.26%` | `0.6818` |

Larger batches reduce the number of Python loop iterations per epoch, pushing throughput nearly 6x higher from `6,475.4` samples/s (`batch_size=32`) to `38,030.9` samples/s (`batch_size=512`), while `batch_size=128` gave the highest 5-epoch accuracy (`86.43%`) and F1-score (`0.6824`)[cite: 17, 18].

**Optimizer and learning-rate schedule comparison.** Over 10 epochs (`batch_size=128`), `SGD + momentum` (`lr=0.01`, `momentum=0.9`) with `CosineAnnealingLR` reached the lowest validation loss (`0.3020`) and highest F1-score (`0.6882`), performing slightly better than Adam with `CosineAnnealingLR` (`0.3100` loss, `0.6855` F1), `StepLR` (`0.3118` loss, `0.6845` F1), and `ReduceLROnPlateau` (`0.3112` loss, `0.6841` F1)[cite: 16, 17]. Smoothly lowering the learning rate with cosine decay avoids sudden jumps and helps the model generalize well on tabular features[cite: 16, 17].

**Gradient accumulation.** Simulating a batch size of `256` by accumulating gradients over 4 mini-batches of `64` produced nearly identical results to training with a true batch size of `256` for 5 epochs: final training loss was `0.2999` vs. `0.2958`, validation accuracy was `86.03%` vs. `85.90%`, and validation F1 was `0.6886` vs. `0.6883`[cite: 16, 17]. The tiny difference comes from `BatchNorm1d` computing batch averages over 64 rows at a time instead of 256.

**Checkpoint interruption and resume.** Stopping training at epoch 3, saving the model weights, optimizer state, scheduler state, and PyTorch random number generator state to `checkpoints/interrupt_epoch3.pt`, and resuming epochs 4–6 in a fresh model instance kept the loss curve smooth (`Train_Loss`: `0.3313 -> 0.3084 -> 0.3020` before stopping; `0.2972 -> 0.2911 -> 0.2858` after resuming, plotted in `results/checkpoint_resume_curve.png`) without any sudden jump in loss[cite: 16, 17]. My one-page individual project proposal is saved in `lab06/project_proposal.md`.
