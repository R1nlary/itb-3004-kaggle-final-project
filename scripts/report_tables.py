"""Print the Markdown tables used in PROJECT.md from reports/results/*.csv.

Keeps the report's numbers identical to what the notebooks produced.
Usage:  python scripts/report_tables.py
"""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports" / "results"


def f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}".replace("-", "−")


def cv_families():
    pf = pd.read_csv(R / "cv_per_fold_families.csv")
    order = ["dummy_prior", "rule_PAY_0", "logreg", "random_forest", "lightgbm"]
    print("| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | sd | range | mean Brier |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in order:
        s = pf[pf.model == m].sort_values("fold")
        a = s.roc_auc
        print(f"| {m} | " + " | ".join(f(v) for v in a) +
              f" | {f(a.mean())} | {f(a.std(ddof=1))} | {f(a.max() - a.min())} | {f(s.brier.mean())} |")


def sweeps():
    for name in ["cv_lgbm_num_leaves.csv", "cv_logreg_alpha.csv"]:
        t = pd.read_csv(R / name)
        print(f"\n{name}: " + ", ".join(f"{r.iloc[0]:g}: {f(r['mean AUC'])}±{f(r['std AUC'])}" for _, r in t.iterrows()))


def test_table():
    t = pd.read_csv(R / "test_results.csv")
    print("\n| model | ROC-AUC [95 % bootstrap CI] | PR-AUC | Brier | cal. intercept | cal. slope |")
    print("|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        print(f"| {r.model} | {f(r.roc_auc)} {r.auc_95ci} | {f(r.pr_auc)} | {f(r.brier)} | "
              f"{f(r.cal_intercept, 2)} | {f(r.cal_slope, 2)} |")


def groups():
    g = pd.read_csv(R / "test_group_errors.csv")
    print("\n| grouping | group | n | defaults | AUC | Brier | FNR | FPR |")
    print("|---|---|---|---|---|---|---|---|")
    for _, r in g.iterrows():
        print(f"| {r.iloc[0]} | {r.iloc[1]} | {int(r.n):,} | {int(r.defaults)} | {f(r.roc_auc)} | "
              f"{f(r.brier)} | {f(r.FNR)} | {f(r.FPR)} |")


def paper(cond):
    s = pd.read_csv(R / f"paper_summary_{cond}.csv")
    d = pd.read_csv(R / f"paper_deltas_{cond}.csv").set_index(["model", "correction"])
    print(f"\n[{cond}]\n| model · correction | AUC | ΔAUC vs none (folds improved) | Brier | cal. intercept | "
          "cal. slope | mean pred. | sens@0.5 | spec@0.5 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, r in s.iterrows():
        key = (r.model, r.correction)
        if key in d.index:
            dd = d.loc[key]
            delta = f"{'+' if dd['ΔAUC mean'] >= 0 else ''}{f(dd['ΔAUC mean'])} ({dd['folds AUC improved']})"
        else:
            delta = "–"
        short = {"logreg": "LR", "random_forest": "RF"}[r.model]
        print(f"| {short} · {r.correction} | {f(r.roc_auc_mean)} | {delta} | {f(r.brier_mean)} | "
              f"{f(r.cal_intercept_mean, 2)} | {f(r.cal_slope_mean, 2)} | {f(r.mean_pred_mean, 2)} | "
              f"{f(r['sens@0.5_mean'], 2)} | {f(r['spec@0.5_mean'], 2)} |")


if __name__ == "__main__":
    cv_families()
    sweeps()
    test_table()
    groups()
    paper("full")
    paper("reduced")
    print("\n", pd.read_csv(R / "paper_threshold_shift.csv").to_string())
