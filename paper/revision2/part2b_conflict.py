# ============================================================ Section 4.10: conflicting vectors, correlated windows
BL = js("blocks_scenario.json")
bk = CERT[DS[2]]["blocks"]
CONFLICT_TABLE = []
CONFLICT_LIM = ""
i = d.find("Table 14.") - 1
corr = ('**Correlated windows.** Proposition 1 assumes i.i.d. flows, but consecutive windows of a scenario are correlated, and random re-splits place neighbouring windows on both sides. We therefore repeated the re-splits of Table 5 on '
        'CIC IIoT 2025 with contiguous blocks of windows. With every scenario cut into 20, 10, 4 or 2 blocks, '
        f'{100 * bk["20"]["v_own"]:.1f}%, {100 * bk["10"]["v_own"]:.1f}%, {100 * bk["4"]["v_own"]:.1f}% and {100 * bk["2"]["v_own"]:.1f}% of 1,000 re-splits violated a budget (0.1% with single windows). When whole scenarios were held out '
        f'({BL["per_seed"][0]["scenarios"]} scenarios with a median of {BL["per_seed"][0]["median_windows"]:.0f} windows; seven classes have only one scenario), the fast-path share fell to {100 * BL["share"]:.1f}% and {100 * BL["v_any"]:.1f}% of the re-splits violated '
        f'a budget, more than the nominal 5%: {100 * BL["v_rec"]:.1f}% a per-class, {100 * BL["v_cons"]:.1f}% the disagreement and {100 * BL["v_miss"]:.1f}% the miss budget. The certificate thus tolerates correlation inside the sessions on which it was '
        'calibrated, but it does not extend to unseen scenarios, in line with the capture-level result of Section 4.11. Calibration flows should therefore come from as many sessions as possible.')
d.items[i + 1:i + 1] = [d.para(T, corr)]
