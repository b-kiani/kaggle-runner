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
    # one fixed random permutation: every model sees the same batches, and batches are random
    # mixtures of the evaluation traffic (matters for input-dependent cost: cascades, early exits)
    take = rng.permutation(len(X))[: min(len(X), n_batches * batch + n_single + warmup)]
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32)[take])
    idx = rng.integers(0, len(X), size=n_single + warmup)
    for i in idx[:warmup]:
        predict_fn(X[i:i + 1])
    singles = []
    for i in idx[warmup:]:
        t = time.perf_counter_ns()
        predict_fn(X[i:i + 1])
        singles.append((time.perf_counter_ns() - t) / 1e3)
    per_flow = []
    predict_fn(X[:batch])  # warm-up at batch size
    for b in range(n_batches):
        xb = X[(b * batch) % max(1, len(X) - batch):][:batch]
        t = time.perf_counter_ns()
        predict_fn(xb)
        per_flow.append((time.perf_counter_ns() - t) / 1e3 / len(xb))
    gc.collect()
    return {
        "latency_us_b1_all": [float(v) for v in singles],
        "latency_us_b1_median": float(np.median(singles)),
        "latency_us_b1_p95": float(np.percentile(singles, 95)),
        "us_per_flow_b1024_median": float(np.median(per_flow)),
        "us_per_flow_b1024_mean": float(np.mean(per_flow)),
        "us_per_flow_b1024_all": [float(v) for v in per_flow],
        "throughput_flows_per_s_b1024": float(1e6 / np.median(per_flow)),
    }


def bench_all(fns, X, rounds=3, n_single=300, n_batches=21, batch=1024, seed=0, log=None):
    """Interleaved benchmark of several predictors on the same machine, one thread.

    In each of `rounds` rounds every predictor (in a freshly shuffled order) classifies the same random
    single flows and the same random batches of `batch` flows; per-call times are pooled over rounds.
    Interleaving spreads slow drifts of the machine (thermal, co-tenancy) over all predictors."""
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(seed)
    pooled = {k: {"single": [], "batch": []} for k in fns}
    with threadpool_limits(1):
        set_runtime_threads(1)
        for r in range(rounds):
            order = list(fns)
            rng.shuffle(order)
            for k in order:
                t = time_predict(fns[k], X, n_single=max(1, n_single // rounds), n_batches=max(1, n_batches // rounds),
                                 batch=batch, seed=seed + 1000 * r)
                pooled[k]["single"] += t["latency_us_b1_all"]
                pooled[k]["batch"] += t["us_per_flow_b1024_all"]
            if log:
                log("bench round", r + 1, "of", rounds)
    out = {}
    for k, v in pooled.items():
        s, b = np.asarray(v["single"]), np.asarray(v["batch"])
        out[k] = {"latency_us_b1_median": float(np.median(s)), "latency_us_b1_p95": float(np.percentile(s, 95)),
                  "us_per_flow_b1024_median": float(np.median(b)), "us_per_flow_b1024_mean": float(np.mean(b)),
                  "us_per_flow_b1024_iqr": [float(np.percentile(b, 25)), float(np.percentile(b, 75))],
                  "throughput_flows_per_s_b1024": float(1e6 / np.median(b)),
                  "n_single": int(len(s)), "n_batches": int(len(b)), "rounds": rounds}
    return out
