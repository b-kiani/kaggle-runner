"""Install the few packages the Kaggle image may lack (internet is enabled for kernels)."""
import importlib
import subprocess
import sys

PKGS = {
    "tabm": "tabm",
    "rtdl_num_embeddings": "rtdl_num_embeddings",
    "pytabkit": "pytabkit",
    "tabpfn": "tabpfn",
    "tabpfn_extensions": "tabpfn-extensions",
    "pymoo": "pymoo",
    "threadpoolctl": "threadpoolctl",
    "catboost": "catboost",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
}


def ensure(modules=None):
    modules = modules or list(PKGS)
    missing = []
    for mod in modules:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(PKGS.get(mod, mod))
    if missing:
        print("pip install", missing, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)
    versions = {}
    for mod in modules:
        try:
            m = importlib.import_module(mod)
            versions[mod] = getattr(m, "__version__", "?")
        except Exception as exc:
            versions[mod] = f"unavailable: {exc}"
    return versions
