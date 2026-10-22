"""Consistent CPU inference benchmark for every model.

All models are timed in the same process on the same CPU with ONE thread, so differences come from
the models rather than parallelism. Two numbers per model:
  * latency_us_b1   : median wall time to classify one flow (batch of 1), in microseconds;
  * us_per_flow_b1024 / throughput: median time per flow when classifying batches of 1024 flows.
Call `limit_threads()` before importing numpy-heavy libraries in a fresh process for strict
single-thread timing; `set_runtime_threads()` also pins torch/xgboost/lightgbm at runtime.
"""
import gc
import os
import time

import numpy as np


def limit_threads(n=1):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = str(n)


def set_runtime_threads(n=1):
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:
        pass


def time_predict(predict_fn, X, n_single=300, n_batches=20, batch=1024, warmup=20, seed=0):
    """predict_fn(X2d) -> labels. Returns timing statistics in microseconds."""
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32)
    idx = rng.integers(0, len(X), size=n_single + warmup)
    for i in idx[:warmup]:
        predict_fn(X[i:i + 1])
    singles = []
    for i in idx[warmup:]:
        t = time.perf_counter_ns()
        predict_fn(X[i:i + 1])
        singles.append((time.perf_counter_ns() - t) / 1e3)
    per_flow = []
    for _ in range(n_batches):
        s = int(rng.integers(0, max(1, len(X) - batch)))
        xb = X[s:s + batch]
        t = time.perf_counter_ns()
        predict_fn(xb)
        per_flow.append((time.perf_counter_ns() - t) / 1e3 / len(xb))
    gc.collect()
    return {
        "latency_us_b1_median": float(np.median(singles)),
        "latency_us_b1_p95": float(np.percentile(singles, 95)),
        "us_per_flow_b1024_median": float(np.median(per_flow)),
        "throughput_flows_per_s_b1024": float(1e6 / np.median(per_flow)),
    }
