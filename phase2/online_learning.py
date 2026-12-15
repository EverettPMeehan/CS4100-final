import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split

from common import get_plt, load_full, save_table, FIG_DIR, RESULTS_DIR, SEED
from stacking import Columns

N_REPEATS = 20
BASE_FRACS = [0.10, 0.25]
BATCH = 25
BETAS = [0.5, 0.8, 0.95]
MAIN_BETA = 0.8

EXPERTS = {
    "RF": lambda: Columns("RF"),
    "RF + FS": lambda: Columns("RF", 10),
    "GB": lambda: Columns("GB"),
    "LR": lambda: Columns("LR"),
}
STATIC = ["RF", "GB"]

def wm_bound(m_star, beta, K):
    return (m_star * np.log(1 / beta) + np.log(K)) / np.log(2 / (1 + beta))

def run_repeat(r, X, y, base_frac):
    rng = np.random.default_rng(SEED + r)
    base_idx, stream_idx = train_test_split(np.arange(len(y)), train_size=base_frac,
                                            stratify=y, random_state=SEED + r)
    stream_idx = rng.permutation(stream_idx)
    batches = [stream_idx[i:i + BATCH] for i in range(0, len(stream_idx), BATCH)]

    static = {s: EXPERTS[s]().fit(X[base_idx], y[base_idx]) for s in STATIC}
    experts = {e: make().fit(X[base_idx], y[base_idx]) for e, make in EXPERTS.items()}
    names = list(EXPERTS)
    weights = {b: np.ones(len(names)) for b in BETAS}

    preds = {f"Static {s}": [] for s in STATIC}
    preds.update({f"Retrained {e}": [] for e in names})
    preds.update({f"WM (beta={b})": [] for b in BETAS})
    preds.update({f"Randomized WM (beta={b})": [] for b in BETAS})
    truth, batch_id = [], []
    seen = list(base_idx)

    for bi, idx in enumerate(batches):
        for s in STATIC:
            preds[f"Static {s}"].extend(static[s].predict(X[idx]))
        E = np.column_stack([experts[e].predict(X[idx]) for e in names])
        for j, e in enumerate(names):
            preds[f"Retrained {e}"].extend(E[:, j])

        for i, yi in enumerate(y[idx]):
            for b in BETAS:
                w = weights[b]
                vote1 = w[E[i] == 1].sum()
                preds[f"WM (beta={b})"].append(int(vote1 > w.sum() - vote1))
                k = rng.choice(len(names), p=w / w.sum())
                preds[f"Randomized WM (beta={b})"].append(int(E[i, k]))
                w[E[i] != yi] *= b
        truth.extend(y[idx])
        batch_id.extend([bi] * len(idx))

        seen.extend(idx)
        if bi < len(batches) - 1:
            experts = {e: make().fit(X[seen], y[seen]) for e, make in EXPERTS.items()}

    truth = np.array(truth)
    batch_id = np.array(batch_id)
    rows, curve = [], []
    for method, p in preds.items():
        p = np.array(p)
        rows.append({"base_frac": base_frac, "repeat": r, "method": method,
                     "f1": f1_score(truth, p, zero_division=0),
                     "bal_acc": balanced_accuracy_score(truth, p),
                     "accuracy": (p == truth).mean(),
                     "mistakes": int((p != truth).sum())})
        for bi in range(len(batches)):
            upto = batch_id <= bi
            curve.append({"base_frac": base_frac, "repeat": r, "method": method, "batch": bi,
                          "students_streamed": int(upto.sum()),
                          "cum_f1": f1_score(truth[upto], p[upto], zero_division=0)})
    final_w = {f"w_{e}": weights[MAIN_BETA][j] / weights[MAIN_BETA].sum()
               for j, e in enumerate(names)}
    return rows, curve, {"base_frac": base_frac, "repeat": r, **final_w}

def main():
    Xdf, y = load_full()
    X = Xdf.to_numpy(dtype=float)
    print(f"Online learning: {len(y)} students, base sets {BASE_FRACS}, batches of {BATCH}, "
          f"{N_REPEATS} random orderings each")

    jobs = [(r, bf) for bf in BASE_FRACS for r in range(N_REPEATS)]
    out = Parallel(n_jobs=-1)(delayed(run_repeat)(r, X, y, bf) for r, bf in jobs)
    res = pd.DataFrame([x for rows, _, _ in out for x in rows])
    curve = pd.DataFrame([x for _, c, _ in out for x in c])
    wts = pd.DataFrame([w for _, _, w in out])
    res.to_csv(RESULTS_DIR / "online_raw.csv", index=False)

    metrics = ["f1", "bal_acc", "accuracy", "mistakes"]
    summ = res.groupby(["base_frac", "method"], sort=False)[metrics].agg(["mean", "std"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    save_table(summ.reset_index(), "online_summary")

    wm = f"WM (beta={MAIN_BETA})"
    pairs = [("Static RF", "Retrained RF"), ("Static GB", "Retrained GB"),
             ("Static RF", wm), ("Static GB", wm), ("Retrained RF", wm), ("Retrained GB", wm)]
    comps = []
    for bf, g in res.groupby("base_frac"):
        for metric in ["f1", "bal_acc", "accuracy"]:
            piv = g.pivot(index="repeat", columns="method", values=metric)
            for a, b in pairs:
                d = piv[b] - piv[a]
                comps.append({"base_frac": bf, "baseline": a, "challenger": b, "metric": metric,
                              "baseline_mean": piv[a].mean(), "challenger_mean": piv[b].mean(),
                              "mean_diff": d.mean(), "win_rate": (d > 0).mean(),
                              "n_orderings": len(d)})
    comps = pd.DataFrame(comps)
    save_table(comps.round(4), "online_paired")

    exp_cols = [f"Retrained {e}" for e in EXPERTS]
    bound_rows = []
    for bf, g in res.groupby("base_frac"):
        mis = g.pivot(index="repeat", columns="method", values="mistakes")
        m_star = mis[exp_cols].min(axis=1)
        for b in BETAS:
            bound = wm_bound(m_star, b, len(EXPERTS))
            bound_rows.append({"base_frac": bf, "beta": b,
                               "best_expert_mistakes": m_star.mean(),
                               "WM_mistakes": mis[f"WM (beta={b})"].mean(),
                               "randomized_WM_mistakes": mis[f"Randomized WM (beta={b})"].mean(),
                               "AIMA_bound": bound.mean(),
                               "WM_regret": (mis[f"WM (beta={b})"] - m_star).mean(),
                               "bound_held_all_orderings": bool((mis[f"WM (beta={b})"] <= bound).all())})
    bound_rows = pd.DataFrame(bound_rows)
    save_table(bound_rows.round(2), "online_wm_bound")
    wsum = wts.drop(columns="repeat").groupby("base_frac").mean().round(3).reset_index()
    save_table(wsum, "online_wm_final_weights")

    show = ["Static RF", "Static GB", "Retrained RF", "Retrained GB", wm]
    plt = get_plt()
    if plt is not None:
        fig, axes = plt.subplots(1, len(BASE_FRACS), figsize=(13, 4.5), sharey=True)
        for ax, bf in zip(axes, BASE_FRACS):
            cb = curve[curve.base_frac == bf]
            for m in show:
                g = cb[cb.method == m].groupby("students_streamed").cum_f1
                x = g.mean().index
                mu, se = g.mean().values, g.std().values / np.sqrt(N_REPEATS)
                ls = ":" if m.startswith("Static") else "-"
                ax.plot(x, mu, ls=ls, marker="o", ms=3, label=m, lw=2.2 if "WM" in m else 1.5)
                ax.fill_between(x, mu - se, mu + se, alpha=0.12)
            ax.set_title(f"base set = {bf:.0%} of students (~{int(round(bf * len(y)))})")
            ax.set_xlabel("students streamed so far")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("cumulative prequential F1")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Online learning: test-then-train over {N_REPEATS} random orderings (mean ± s.e.)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "online_learning_curve.png", dpi=150)

    print(summ.to_string())
    print(comps[comps.metric != "accuracy"].round(3).to_string(index=False))
    print(bound_rows.round(2).to_string(index=False))
    print(wsum.to_string(index=False))

if __name__ == "__main__":
    main()