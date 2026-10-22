"""GPU smoke test: confirms the Kaggle bridge works end to end.

Prints the GPU inventory, checks PyTorch CUDA, runs a short fp16/fp32 matmul
benchmark on each GPU, trains a tiny model for a few steps, and writes
metrics.json to /kaggle/working (which the fetch workflow downloads).
"""
import json
import os
import platform
import subprocess
import time

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
metrics = {"python": platform.python_version()}

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    metrics["nvidia_smi"] = smi.stdout.strip().splitlines()
except Exception as exc:  # no GPU attached
    metrics["nvidia_smi"] = f"unavailable: {exc}"
print("nvidia-smi:", metrics["nvidia_smi"], flush=True)

import torch  # noqa: E402

metrics["torch"] = torch.__version__
metrics["cuda_available"] = torch.cuda.is_available()
metrics["gpus"] = []
if torch.cuda.is_available():
    metrics["cuda"] = torch.version.cuda
    for i in range(torch.cuda.device_count()):
        dev = torch.device(f"cuda:{i}")
        props = torch.cuda.get_device_properties(i)
        result = {"index": i, "name": props.name, "memory_gb": round(props.total_memory / 1e9, 1)}
        for dtype, label in ((torch.float32, "fp32"), (torch.float16, "fp16")):
            n = 4096
            a = torch.randn(n, n, device=dev, dtype=dtype)
            b = torch.randn(n, n, device=dev, dtype=dtype)
            for _ in range(3):
                a @ b
            torch.cuda.synchronize(dev)
            reps = 20
            t0 = time.perf_counter()
            for _ in range(reps):
                a @ b
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            result[f"{label}_tflops"] = round(2 * n**3 * reps / dt / 1e12, 2)
        metrics["gpus"].append(result)
        print("GPU", result, flush=True)

    # Tiny training loop to confirm autograd + optimizer on GPU
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4096, 256, device="cuda")
    y = torch.randint(0, 10, (4096,), device="cuda")
    losses = []
    for step in range(200):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 199:
            losses.append(round(loss.item(), 4))
    metrics["toy_training_losses"] = losses
    print("toy losses:", losses, flush=True)

metrics["internet"] = False
try:
    import urllib.request
    urllib.request.urlopen("https://pypi.org/simple/", timeout=10)
    metrics["internet"] = True
except Exception:
    pass

with open(os.path.join(OUT, "metrics.json"), "w") as fh:
    json.dump(metrics, fh, indent=2)
print(json.dumps(metrics, indent=2))
