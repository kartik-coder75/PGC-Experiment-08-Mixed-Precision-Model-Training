# Mixed Precision Model Training (FP32 vs AMP) with Batch Size Tuning

Train a small CNN on a single NVIDIA GPU in standard FP32 and with PyTorch Automatic Mixed Precision (AMP), then sweep batch sizes (32, 64, 128, 256) to measure **time per epoch**, **peak GPU memory** and **test accuracy**.

| | |
|---|---|
| **Platform** | Single-GPU workstation (NVIDIA GPU with CUDA) |
| **Tools** | Python, PyTorch (CUDA build), torchvision, matplotlib, nvidia-smi |
| **Dataset** | MNIST (loaded once and kept entirely on the GPU) |

---

## Table of Contents

1. [Aim and Learning Outcomes](#1-aim-and-learning-outcomes)
2. [Background](#2-background)
3. [Repository Structure](#3-repository-structure)
4. [Network Architecture](#4-network-architecture)
5. [Experimental Setup](#5-experimental-setup)
6. [Procedure](#6-procedure)
7. [Results](#7-results)
8. [Observations and Analysis](#8-observations-and-analysis)
9. [Conclusion](#10-conclusion)
10. [Common Problems](#11-common-problems)

---

## 1. Aim and Learning Outcomes

**Aim:** Train a small neural network on the GPU, then reduce training time using mixed precision and batch size tuning.

After this experiment you can:

- Train a neural network on the GPU and measure time per epoch, accuracy and GPU memory.
- Enable automatic mixed precision in PyTorch and explain what it changes.
- Compare FP32 and mixed precision using time, memory and accuracy.
- Find the largest batch size that fits in GPU memory, with and without AMP.
- Explain why these techniques cut training time and cloud GPU cost in industry.

---

## 2. Background

**FP32 vs FP16.** FP32 uses 32 bits per number, FP16 uses 16. FP16 tensors take half the memory and move through the GPU faster. NVIDIA Tensor Cores multiply FP16 matrices much faster than standard FP32 units. FP16 has a smaller range and lower precision, so it cannot be used blindly everywhere.

**Automatic Mixed Precision (AMP).** Inside `torch.autocast`, heavy operations (convolutions, matrix multiplications) run in FP16, while sensitive operations (such as the loss) stay in FP32. Model weights are always stored in FP32.

**Loss scaling.** Very small gradients can underflow to zero in FP16. `GradScaler` multiplies the loss by a large factor before the backward pass so gradients stay representable, then divides the factor back out before the weight update.

**Batch size.** A larger batch gives the GPU more work at once, which is usually faster per epoch but needs more memory. AMP stores many tensors in FP16, so it can allow larger batches on the same GPU.

```mermaid
flowchart LR
    A[Input batch] --> B["autocast: Conv / Linear in FP16"]
    B --> C["Loss in FP32"]
    C --> D["GradScaler: scale loss"]
    D --> E["Backward pass"]
    E --> F["Unscale gradients"]
    F --> G["Optimizer step on FP32 weights"]
    G --> H["Update loss scale"]
```

---

## 3. Repository Structure

```
pgc_exp8/
├── lab_common.py           # data loading, network, training and evaluation, result saving
├── step0_check.py          # GPU / CUDA / Tensor Core check
├── step2_fp32.py           # FP32 baseline (batch 128)
├── step3_see_autocast.py   # shows dtype behaviour inside autocast
├── step3_amp.py            # AMP run (batch 128)
├── step4_batch_sweep.py    # 2 modes x 4 batch sizes, OOM-safe
├── step5_compare.py        # table, speed-up, memory saving, chart
├── results.csv             # all saved runs
├── comparison.png          # time and memory bar charts
└── data/                   # downloaded dataset
```

---

## 4. Network Architecture

A small convolutional network (about **0.96 M** trainable parameters), large enough to keep the GPU busy. Each block is `Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU`, optionally followed by `MaxPool2d(2)`.

```mermaid
flowchart TD
    I["Input: 1 x 28 x 28"] --> B1["Block 1: Conv 1 to 64, BN, ReLU (28 x 28)"]
    B1 --> B2["Block 2: Conv 64 to 128, BN, ReLU, MaxPool (14 x 14)"]
    B2 --> B3["Block 3: Conv 128 to 256, BN, ReLU, MaxPool (7 x 7)"]
    B3 --> B4["Block 4: Conv 256 to 256, BN, ReLU (7 x 7)"]
    B4 --> P["AdaptiveAvgPool2d(1) + Flatten (256)"]
    P --> L["Linear 256 to 10"]
    L --> O["Class logits"]
```

| Layer | Output shape (MNIST) | Parameters |
|---|---|---|
| Conv 1→64 + BN + ReLU | 64 × 28 × 28 | 768 |
| Conv 64→128 + BN + ReLU + MaxPool | 128 × 14 × 14 | 74,112 |
| Conv 128→256 + BN + ReLU + MaxPool | 256 × 7 × 7 | 295,680 |
| Conv 256→256 + BN + ReLU | 256 × 7 × 7 | 590,592 |
| AdaptiveAvgPool + Flatten | 256 | 0 |
| Linear 256→10 | 10 | 2,570 |
| **Total** | | **963,722** |

---

## 5. Experimental Setup

| Setting | Value |
|---|---|
| Dataset | MNIST (60,000 train / 10,000 test), normalised with training mean and std |
| Data placement | Entire dataset held on the GPU, so the CPU data loader cannot affect timing |
| Optimizer | Adam, learning rate 1e-3 |
| Loss | Cross-entropy |
| Epochs | 5 per run |
| Seed | `torch.manual_seed(0)` for every run |
| cuDNN | `torch.backends.cudnn.benchmark = True` |
| AMP | `torch.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler` |
| Timing | Epoch 1 is a warm-up (cuDNN algorithm selection) and is excluded from the average epoch time |
| Memory | Peak allocated memory during training minus the memory already holding the dataset |

### Hardware and software used

| Item | Value |
|---|---|
| GPU name | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 15.9 GB |
| Compute capability | 12.0 |
| Tensor Cores available | Yes (compute capability ≥ 7.0) |
| PyTorch version | 2.14.1+cu130 |
| Dataset used | MNIST |

---

## 6. Procedure

### Step 0: Set up and check the GPU

```bash
nvidia-smi
pip install torch torchvision matplotlib
python step0_check.py
```

`step0_check.py` prints the PyTorch version, CUDA availability, GPU name, compute capability, total memory, and whether Tensor Cores are likely present (compute capability ≥ 7.0).

Output on the test machine:

```
PyTorch version : 2.14.1+cu130
CUDA available  : True
GPU name        : NVIDIA GeForce RTX 5060 Ti
Compute capab.  : 12.0
GPU memory (GB) : 15.9
Tensor Cores    : probably yes (compute capability 7.0 or higher)
```

> Note: GTX 16-series cards report 7.5 but have no Tensor Cores.

### Step 1: Create the shared code (`lab_common.py`)

One file used by every later step, so all runs are trained identically. It contains:

- `load_data()` loads the dataset, converts to `N x C x H x W` float tensors, normalises, and moves everything to the GPU.
- `Net` is the CNN described in [Section 4](#4-network-architecture).
- `evaluate(model, use_amp)` computes test accuracy in chunks of 1000 samples.
- `run_experiment(use_amp, batch_size, epochs=5, lr=1e-3)` runs a full training and returns a dict with mode, batch size, epochs, average epoch time, total time, final accuracy and peak memory.
- `save_result(result)` appends one row to `results.csv`.

Core of the training loop:

```python
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

for i in range(0, n, batch_size):
    idx = order[i:i + batch_size]
    x, y = train_x[idx], train_y[idx]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

Run `python lab_common.py` once: it downloads the dataset and prints nothing else if the file is correct.

### Step 2: FP32 baseline

```python
from lab_common import run_experiment, save_result

result = run_experiment(use_amp=False, batch_size=128)
print(result)
save_result(result)
```

```bash
python step2_fp32.py
```

Run `nvidia-smi -l 1` in a second terminal to watch utilisation and memory.

### Step 3: Automatic mixed precision

**Part A: see what autocast does** (`step3_see_autocast.py`)

```python
model = Net(IN_CH).to(device)
with torch.autocast("cuda", dtype=torch.float16):
    out = model(train_x[:8])
print("Weights are stored in :", next(model.parameters()).dtype)
print("Output is computed in :", out.dtype)
```

Output: weights are `torch.float32`, output is `torch.float16`. This is the "mixed" in mixed precision.

**Part B: train with AMP** (`step3_amp.py`): identical to Step 2 with `use_amp=True`.

```bash
python step3_see_autocast.py
python step3_amp.py
```

### Step 4: Batch size sweep

`step4_batch_sweep.py` runs all 8 combinations (FP32/AMP × batch 32, 64, 128, 256). A `torch.cuda.OutOfMemoryError` is caught, recorded as `OOM`, and the sweep continues.

```bash
python step4_batch_sweep.py
```

To search for the maximum batch size, change `BATCH_SIZES` to `[512, 1024, 2048]` (and 4096) and run again until a mode reports OUT OF MEMORY.

> `nvidia-smi` shows memory *reserved* by PyTorch, which is slightly higher than needed. The script reports peak *allocated* memory, which is more exact, and those values are used in the tables.

### Step 5: Compare all runs

```bash
python step5_compare.py
```

Prints the comparison table, AMP speed-up, memory saving and accuracy difference per batch size, the largest batch size that fits, and saves `comparison.png` (time per epoch and peak GPU memory bar charts, FP32 vs AMP).

---

## 7. Results

### Table 1: System details

| Item | Value |
|---|---|
| GPU name | NVIDIA GeForce RTX 5060 Ti |
| GPU memory (GB) | 15.9 |
| Compute capability | 12.0 |
| Tensor Cores available? | Yes |
| PyTorch version | 2.14.1+cu130 |
| Dataset used | MNIST |

### Table 2: FP32 vs mixed precision (batch size 128, standalone runs of Steps 2 and 3)

| Metric | FP32 | AMP | Change (AMP vs FP32) |
|---|---|---|---|
| Average time per epoch (s) | 15.11 | 11.42 | −3.69 s (−24.4%) |
| Total training time (s) | 78.09 | 59.16 | −18.93 s (−24.2%) |
| Final test accuracy (%) | 95.65 | 96.87 | +1.22 points |
| Peak GPU memory (MB) | 2673 | 752 | −1921 MB (−71.9%) |
| Speed-up (FP32 time / AMP time) | 1.00× | **1.32×** | 1.32× faster |

Per-epoch log of these two runs:

| Epoch | FP32 time (s) | FP32 test acc (%) | AMP time (s) | AMP test acc (%) |
|---|---|---|---|---|
| 1 | 17.64 | 86.35 | 13.50 | 88.33 |
| 2 | 15.04 | 97.81 | 11.40 | 97.09 |
| 3 | 15.10 | 97.94 | 11.40 | 98.12 |
| 4 | 15.06 | 98.52 | 11.43 | 98.59 |
| 5 | 15.25 | 95.65 | 11.43 | 96.87 |

### Table 3: Batch size sweep (all 8 runs, from `results.csv`)

| Batch size | FP32 time (s) | FP32 mem (MB) | FP32 acc (%) | AMP time (s) | AMP mem (MB) | AMP acc (%) |
|---|---|---|---|---|---|---|
| 32 | 12.63 | 2673 | 97.29 | 12.68 | 689 | 97.94 |
| 64 | 12.20 | 784 | 98.18 | 11.09 | 449 | 97.53 |
| 128 | 14.39 | 832 | 96.30 | 11.39 | 449 | 96.01 |
| 256 | 21.41 | 1381 | 97.07 | 15.92 | 539 | 93.43 |

No run hit an out-of-memory error.

### AMP compared with FP32 per batch size

| Batch size | Speed-up | Memory saved | Accuracy difference |
|---|---|---|---|
| 32 | 1.00× | 74% | +0.65 points |
| 64 | 1.10× | 43% | −0.65 points |
| 128 | 1.26× | 46% | −0.29 points |
| 256 | 1.34× | 61% | −3.64 points |

### Table 4: Largest batch size that fits in GPU memory

| Mode | Largest batch size that fits (tested) | Peak memory at that size (MB) |
|---|---|---|
| FP32 | 256 | 1381 |
| AMP | 256 | 539 |

Both modes fit every tested batch size (up to 256) on the 15.9 GB GPU without running out of memory. At batch 256, AMP used about 61% less memory than FP32, so its memory headroom for larger batches is considerably greater.

### Comparison chart

`comparison.png` (generated by `step5_compare.py`) contains two grouped bar charts of FP32 vs AMP across batch sizes 32, 64, 128 and 256: time per epoch (s) and peak GPU memory (MB).

---

## 8. Observations and Analysis

- **Time.** AMP is faster at every batch size except 32, where the two are equal (12.63 s vs 12.68 s). The speed-up grows with batch size, from 1.00× at 32 to 1.34× at 256, because larger batches give the Tensor Cores more FP16 work per step.
- **Memory.** AMP used 43% to 74% less peak memory than FP32 at the same batch size. In both modes, memory rises as batch size grows (AMP: 449 MB at 64 and 128, 539 MB at 256; FP32: 784 MB at 64, 832 MB at 128, 1381 MB at 256).
- **Accuracy.** FP32 and AMP end at similar accuracy (96% to 98%) for batch sizes 32 to 128. Differences come from the final-epoch snapshot: with a constant learning rate of 1e-3, a single seed and BatchNorm, test accuracy moves by 1 to 3 points between consecutive epochs in both modes (for example FP32 at batch 128 goes 98.52% → 95.65% between epochs 4 and 5). The −3.64 point gap at batch 256 sits inside that fluctuation, since FP32 at batch 256 also dipped to 94.94% at epoch 3.
- **Batch size vs time.** On this fast GPU with a small model, larger batches did **not** shorten epochs: FP32 was fastest at batch 64 (12.20 s) and slowest at 256 (21.41 s). With the dataset already on the GPU there is no data loader bottleneck, and batch 32 already keeps the GPU reasonably busy, so extra batch size mostly adds per-step memory traffic. AMP softens this effect (15.92 s vs 21.41 s at batch 256).
- **Peak memory of the first run in a process.** The first run in each process shows a much higher FP32 peak (2673 MB) than later runs (784 to 832 MB at batch 64 and 128). This is most likely temporary workspace allocated while cuDNN benchmarking selects algorithms, and it is why the standalone FP32 run at batch 128 shows 2673 MB while the same configuration inside the sweep shows 832 MB. Compare memory within the sweep (Table 3) for a like-for-like view, and use Table 2 for the standalone Step 2 / Step 3 runs.

---

## 9. Conclusion

On an NVIDIA GeForce RTX 5060 Ti (compute capability 12.0, Tensor Cores available), mixed precision reduced average epoch time from 15.11 s to 11.42 s at batch 128 (1.32× speed-up, about 24% less total training time) and cut peak GPU memory by 46% to 74% across batch sizes. Accuracy was not meaningfully affected: both modes reached roughly 96% to 98% for batch sizes 32 to 128, and the observed differences lie within normal epoch-to-epoch variation. Mixed precision therefore delivered a larger and more reliable benefit than increasing batch size, which in this setup did not reduce epoch time.

---

## 10. Common Problems

| Problem | What to do |
|---|---|
| `CUDA available: False` | A CPU-only PyTorch is installed. Install the CUDA build from pytorch.org and update the NVIDIA driver. |
| Dataset download fails | The machine may have no internet. Copy the `data` folder next to the scripts. |
| CUDA out of memory at batch 32 to 256 | Close other GPU programs (browsers, notebooks) or use the lighter MNIST dataset. |
| AMP is not faster | The GPU may lack Tensor Cores or the batch is too small to keep it busy. Report what you see and explain. |
| Times vary a lot between runs | Do not run other heavy programs at the same time. Repeat the run and report the lower time. |
| Runs take too long | Set `EPOCHS = 3` in `lab_common.py` (all runs must use the same value). |
| A run looks wrong | Delete `results.csv` and repeat the steps. If a run is repeated without deleting it, the newest row is used. |

---

**Industry relevance:** Mixed precision and batch size tuning are standard ways to cut training time and cloud GPU cost.
