# lab_common.py — shared code for Experiment 7 (Mixed Precision Training)
import csv
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

DATASET = "MNIST"        # Configured for MNIST
EPOCHS = 5               # use 3 if your GPU is slow
RESULTS_FILE = "results.csv"
FIELDS = [
    "mode", "batch_size", "epochs", "avg_epoch_s",
    "total_s", "final_acc", "peak_mem_mb"
]

assert torch.cuda.is_available(), "No CUDA GPU found. Check your PyTorch install."
device = torch.device("cuda")
torch.backends.cudnn.benchmark = True


# 1. Data: load once and keep everything on the GPU
def load_data():
    ds_class = getattr(torchvision.datasets, DATASET)
    train_ds = ds_class("./data", train=True, download=True)
    test_ds = ds_class("./data", train=False, download=True)

    def to_tensor(ds):
        x = torch.as_tensor(ds.data)
        if x.ndim == 3:
            x = x.unsqueeze(-1)  # MNIST has no channel axis
        x = x.permute(0, 3, 1, 2).float() / 255.0
        y = torch.as_tensor(ds.targets)
        return x, y

    x_train, y_train = to_tensor(train_ds)
    x_test, y_test = to_tensor(test_ds)

    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return (
        x_train.to(device), y_train.to(device),
        x_test.to(device), y_test.to(device)
    )


train_x, train_y, test_x, test_y = load_data()
IN_CH = train_x.shape[1]  # N x C x H x W (1 channel for MNIST)


# 2. A small convolutional neural network
def block(c_in, c_out, pool):
    layers = [
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU()
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    def __init__(self, in_ch=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *block(in_ch, 64, False),
            *block(64, 128, True),
            *block(128, 256, True),
            *block(256, 256, False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


# 3. Test accuracy
@torch.no_grad()
def evaluate(model, use_amp):
    model.eval()
    correct = 0
    for i in range(0, len(test_x), 1000):
        x, y = test_x[i:i + 1000], test_y[i:i + 1000]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
    return 100.0 * correct / len(test_x)


# 4. One complete training run
def run_experiment(use_amp, batch_size, epochs=EPOCHS, lr=1e-3):
    label = "AMP" if use_amp else "FP32"
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()  # data already on the GPU
    torch.cuda.reset_peak_memory_stats()

    model = Net(IN_CH).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n = len(train_x)
    epoch_times = []
    acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        torch.cuda.synchronize()
        start = time.time()
        order = torch.randperm(n, device=device)

        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            x, y = train_x[idx], train_y[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        torch.cuda.synchronize()
        epoch_times.append(time.time() - start)
        acc = evaluate(model, use_amp)
        print(
            f"[{label}] batch={batch_size} epoch {epoch}/{epochs} "
            f"time={epoch_times[-1]:.2f}s loss={loss.item():.3f} "
            f"test acc={acc:.2f}%"
        )

    peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / 1024**2
    # Epoch 1 is a warm-up, so the average skips it.
    avg_time = sum(epoch_times[1:]) / max(len(epoch_times) - 1, 1)

    return {
        "mode": label,
        "batch_size": batch_size,
        "epochs": epochs,
        "avg_epoch_s": round(avg_time, 2),
        "total_s": round(sum(epoch_times), 2),
        "final_acc": round(acc, 2),
        "peak_mem_mb": round(peak_mb)
    }


# 5. Save one row to results.csv
def save_result(result):
    new_file = not os.path.exists(RESULTS_FILE)
    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(result)