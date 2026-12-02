import gc
import torch
from lab_common import run_experiment, save_result, EPOCHS

BATCH_SIZES = [32, 64, 128, 256]

for use_amp in (False, True):
    for bs in BATCH_SIZES:
        label = "AMP" if use_amp else "FP32"
        result = None
        try:
            result = run_experiment(use_amp, bs)
        except torch.cuda.OutOfMemoryError:
            result = None

        if result is None:
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[{label}] batch={bs} -> OUT OF MEMORY")
            result = {
                "mode": label,
                "batch_size": bs,
                "epochs": EPOCHS,
                "avg_epoch_s": "OOM",
                "total_s": "OOM",
                "final_acc": "OOM",
                "peak_mem_mb": "OOM"
            }
        save_result(result)