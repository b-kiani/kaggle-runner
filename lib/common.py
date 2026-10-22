"""Shared helpers for experiments: logging, seeding, JSON output, environment capture."""
import json
import os
import platform
import random
import time

import numpy as np

T0 = time.time()
OUT_ROOT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("out")


def out_dir(*parts):
    p = os.path.join(OUT_ROOT, *parts)
    os.makedirs(p, exist_ok=True)
    return p


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def save_json(obj, *parts):
    path = os.path.join(OUT_ROOT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_default)
    return path


def environment():
    env = {"python": platform.python_version(), "machine": platform.machine(),
           "processor": platform.processor(), "cpus": os.cpu_count()}
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    env["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    for mod in ("sklearn", "xgboost", "lightgbm", "catboost", "tabm", "tabpfn", "pandas", "numpy"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    return env
