"""Per-flow leaf-level export used by the revision-2 analyses (analysis/revision2.py)."""
import numpy as np


def export_leaves(d, art, path, extra=None):
    """Compact per-flow arrays (screener leaf, expert label, true label, specialist labels) of every split, so that any
    certification procedure can be re-run without the feature matrices."""
    tree, yhat = art["tree"], art["yhat"]
    r = art["routers"]["certified"]
    out = {"leaves": r.leaves_.astype(np.int32), "leaf_class": r.leaf_class_.astype(np.int16),
           "mask_efficient": r.exit_mask_, "mask_secure": art["routers"]["certified_secure"].exit_mask_,
           "classes": np.array(d["classes"]), "benign": np.array(d["benign_index"])}
    for key in ("certified", "certified_secure"):
        ce = art["routers"][key].class_eps_ or {}
        out[f"eps_{key}"] = np.array([ce.get(k, np.nan) for k in range(len(d["classes"]))])
        out[f"start_{key}"] = np.array(str(art["routers"][key].chosen_mode_))
    for sp in ("val", "cal_a", "cal_b", "cal_b_src", "test"):
        if sp not in d:
            continue
        X = d[sp]["X"]
        out[f"leaf_{sp}"] = tree.apply(X).astype(np.int32)
        out[f"ref_{sp}"] = yhat[sp].astype(np.int16)
        out[f"y_{sp}"] = d[sp]["y"].astype(np.int16)
        out[f"count_{sp}"] = d[sp]["count"].astype(np.int32)
        if sp != "val":
            out[f"spec_{sp}"] = art["specs"]["certified"].predict(X).astype(np.int16)
            out[f"specsec_{sp}"] = art["specs"]["certified_secure"].predict(X).astype(np.int16)
    out.update(extra or {})
    np.savez_compressed(path, **out)
