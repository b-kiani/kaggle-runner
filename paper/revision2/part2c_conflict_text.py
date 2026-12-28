M1, I2 = DS[1], DS[2]
pc = lambda x, n=1: f"{100 * x:.{n}f}%"  # noqa: E731
at = lambda ds, m: f"{cm_(ds, m, 'at_1pct').mean():.0f} of {CF[ds][m][0]['classes']}"  # noqa: E731
cr = {ds: np.mean([r["rows"]["conflicting_rows"] for r in CF[ds]["majority"]]) for ds in CF}
exits = {ds: rc_(ds, "majority", "share_conf").mean() for ds in CF}
assert min(exits.values()) > 0.99
conf = ('**Label-conflicting vectors.** Our pools exclude feature vectors that occur with more than one label, but a gateway will see such flows. We therefore repeated the whole pipeline on CICIoMT2024 and CIC IIoT 2025, five seeds each, with these vectors kept, either under the label that most of '
        'their raw rows carry or in an additional class "conflict" (Appendix Table A9). '
        f'**Budgets.** They did not change: at the requested 1%, {at(M1, "majority")} classes of CICIoMT2024 were certified with the majority label and {at(M1, "class")} with the conflict class ({at(M1, "removed")} without the vectors), and on CIC IIoT 2025 still only the benign class. '
        f'**Fast-path share.** On unique vectors it was {pc(cm_(M1, "majority", "share").mean())} and {pc(cm_(M1, "class", "share").mean())} on CICIoMT2024 ({pc(cm_(M1, "removed", "share").mean())} without the vectors) and {pc(cm_(I2, "majority", "share").mean())} and {pc(cm_(I2, "class", "share").mean())} on '
        f'CIC IIoT 2025 ({pc(cm_(I2, "removed", "share").mean())}). On raw rows it rose from {pc(rc_(M1, "removed", "share").mean())} to {pc(rc_(M1, "majority", "share").mean())} and from {pc(rc_(I2, "removed", "share").mean())} to {pc(rc_(I2, "majority", "share").mean())}, because conflicting vectors repeat very often '
        '(over all raw rows they hold 61% of the rows but 4% of the distinct vectors of CICIoMT2024, and 35% of the rows of CIC IIoT 2025, where nearly all of them are one single vector, with all 71 features equal to zero, that occurs with 34 different labels) '
        f'and more than 99% of their rows took the fast path, where tree and expert agree on them. Violation rates stayed at or below '
        f'{pc(max(max(cm_(ds, m, "viol").mean() for m in MODE) for ds in CF))}. '
        f'**Accuracy.** This is where the conflicts count. Macro-F1 on raw rows, each with its own label, fell from {rw_(M1, "removed", "f1_certa").mean():.3f} to {rw_(M1, "majority", "f1_certa").mean():.3f} on CICIoMT2024 and from {rw_(I2, "removed", "f1_certa").mean():.3f} to {rw_(I2, "majority", "f1_certa").mean():.3f} on '
        f'CIC IIoT 2025, and by about the same amount for the expert, because at most one label of an ambiguous vector can be predicted. The certificate compares the fast path with the expert, so ambiguous labels hardly affect it; they lower the ground-truth accuracy, which it does not cover. The macro-F1 values of the main study are '
        'therefore optimistic for traffic that contains such flows.')
CONFLICT_LIM = (f' The pools also exclude label-conflicting vectors; keeping them left the budgets unchanged but lowered macro-F1 on raw rows by {rw_(M1, "removed", "f1_certa").mean() - rw_(M1, "majority", "f1_certa").mean():.2f} on CICIoMT2024 and CIC IIoT 2025 (Appendix Table A9).')
assert abs((rw_(M1, "removed", "f1_certa").mean() - rw_(M1, "majority", "f1_certa").mean()) - (rw_(I2, "removed", "f1_certa").mean() - rw_(I2, "majority", "f1_certa").mean())) < 0.006

# ------------------------------------------------------------ Table 14: shares counted within the sample
i14 = d.find("Table 14 shows where the gap")
d.edit(i14, ('Accuracy stays high under every protocol', 'These shares are counted within the sample, where a conflict is seen only if both labels were drawn. Over all raw rows, conflicting vectors hold 2.1%, 61% and 35% of the rows of the three datasets. Accuracy stays high under every protocol'))
_s = json.load(open(os.path.join(ROOT, ".results/results/rcf-ciciomt2024/run/kaggle_output/conflict_stats.json")))["stats"]["all"]
_t = json.load(open(os.path.join(ROOT, ".results/results/rcf-ciciiot2025/run/kaggle_output/conflict_stats.json")))["stats"]
assert round(100 * _s["rows_in_conflicting_vectors"] / _s["rows"]) == 61 and round(100 * _s["conflicting_vectors"] / _s["unique_vectors"]) == 4
assert round(100 * sum(v["rows_in_conflicting_vectors"] for v in _t.values()) / sum(v["rows"] for v in _t.values())) == 35 and sum(v["rows"] for v in _t.values()) == 227191
assert _t["train"]["largest_conflicting_vectors"][0]["n_labels"] == 34 and _t["train"]["largest_conflicting_vectors"][0]["nonzero_features"] == 0
d.edit('Relation to prior results.', ('about a third of the raw rows sit in label-conflicting vectors;', '35–61% of all raw rows sit in label-conflicting vectors;'),
       ('and to the marginal procedures of Table 11, which violate per-class budgets.', 'and to the marginal procedures of Table 11, which hold their own budgets but do not bound the recall of single classes.'))
