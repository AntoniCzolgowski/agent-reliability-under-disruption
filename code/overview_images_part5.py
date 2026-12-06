"""Explanatory images for the Overview sections of the GradientBoosting and XGBoost tabs (o15 to o18), all with toy numbers.
o15 gradient boosting as a running sum of small trees, each fitted to the residuals (the negative gradient of log loss); o16 the learning
rate and overfitting, training and validation loss as trees are added on a toy problem; o17 XGBoost's regularized objective: how lambda
shrinks leaf values and gamma prices each split; o18 early stopping with a patience window.
Usage: python overview_images_part5.py --out ../site/src/assets/figures
"""
import argparse
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": "#0b0b0b", "axes.labelcolor": "#52514e", "xtick.color": "#898781", "ytick.color": "#898781",
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
GREY, INK = "#898781", "#52514e"
sig = lambda z: 1 / (1 + np.exp(-z))


def toy(n=16, seed=5):
    """Sixteen toy people: regularity (0 to 1) and whether their routine broke; breaking grows likelier with regularity, as in the data."""
    rng = np.random.default_rng(seed); x = np.sort(rng.uniform(0.02, 0.98, n)); y = (rng.random(n) < 0.12 + 0.55 * x ** 2).astype(float)
    return x, y


def boost(x, y, rounds, lr, depth=1):
    """Gradient boosting for log loss written out: start at the log odds, fit a small regression tree to the residuals y - p, add it times lr."""
    F = np.full(len(x), np.log(y.mean() / (1 - y.mean()))); trees, hist = [], [F.copy()]
    for _ in range(rounds):
        r = y - sig(F); t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=2).fit(x[:, None], r)
        # the leaf value is the Newton step: sum of residuals over sum of p(1 - p) in the leaf
        leaf = t.apply(x[:, None]); p = sig(F); val = {l: r[leaf == l].sum() / max((p * (1 - p))[leaf == l].sum(), 1e-9) for l in np.unique(leaf)}
        step = np.array([val[l] for l in leaf]); F = F + lr * step; trees.append((t, val)); hist.append(F.copy())
    return trees, hist


def predict(trees, x, F0, lr, upto):
    F = np.full(len(x), F0)
    for t, val in trees[:upto]: F = F + lr * np.array([val[l] for l in t.apply(x[:, None])])
    return F


def running_sum(out):
    x, y = toy(); lr = 0.3; trees, hist = boost(x, y, 40, lr); F0 = hist[0][0]; xx = np.linspace(0, 1, 300)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.3})
    ax = axes[0]; p0 = sig(hist[0]); r0 = y - p0
    ax.scatter(x, y, s=46, color=[C[1] if v else C[0] for v in y], zorder=3); ax.axhline(sig(F0), color="#0b0b0b", lw=2)
    for xi, yi in zip(x, y): ax.plot([xi, xi], [sig(F0), yi], color=GREY, lw=1, ls=":")
    ax.text(0.02, sig(F0) + 0.04, f"start: everyone at the base rate, p = {sig(F0):.2f}", fontsize=8.5)
    ax.set(xlim=(0, 1), ylim=(-0.08, 1.08), xlabel="regularity (toy)", ylabel="broke (1) or held (0)", title="1. Start from the base rate;\nthe residuals y - p are what is left")
    ax = axes[1]; t1, v1 = trees[0]; step1 = np.array([v1[l] for l in t1.apply(xx[:, None])]) * lr
    ax.bar(x, r0, width=0.025, color=[C[1] if v > 0 else C[0] for v in r0], alpha=0.8, label="residual of each person, y - p")
    ax.plot(xx, step1, color="#0b0b0b", lw=2.2, label=f"tree 1 (one split), times learning rate {lr}"); ax.axhline(0, color=GREY, lw=1)
    thr = t1.tree_.threshold[0]; ax.axvline(thr, color=INK, lw=1, ls="--"); ax.text(thr + 0.01, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 0.5, f"split at {thr:.2f}", fontsize=8.5, color=INK)
    ax.set(xlim=(0, 1), xlabel="regularity (toy)", ylabel="residual, and the tree's correction to the score", title="2. Each tree is fitted to the residuals,\nthe negative gradient of log loss")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[2]; ax.scatter(x, y, s=40, color=[C[1] if v else C[0] for v in y], zorder=3, alpha=0.8)
    for k, col in zip([0, 1, 5, 20, 40], ["#c3c2b7", C[3], C[2], C[0], C[6]]): ax.plot(xx, sig(predict(trees, xx, F0, lr, k)), color=col, lw=2.2 if k else 1.5, label=("1 tree" if k == 1 else f"{k} trees") if k else "start")
    ax.set(xlim=(0, 1), ylim=(-0.08, 1.08), xlabel="regularity (toy)", ylabel="predicted risk", title="3. The model is the running sum:\nF(x) = start + lr x tree 1 + lr x tree 2 + ...")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(out / "o15_gb_running_sum.png"); plt.close(fig)


def learning_rate(out):
    rng = np.random.default_rng(11); n = 400; X = rng.uniform(0, 1, (n, 1)); yb = (rng.random(n) < 0.12 + 0.55 * X[:, 0] ** 2).astype(float)
    Xv = rng.uniform(0, 1, (4000, 1)); yv = (rng.random(4000) < 0.12 + 0.55 * Xv[:, 0] ** 2).astype(float)
    ll = lambda y_, F: float(np.mean(np.log1p(np.exp(-F)) * y_ + np.log1p(np.exp(F)) * (1 - y_)))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.25})
    ax = axes[0]; R = 400; res = {}
    for lr, col in [(0.02, C[0]), (0.1, C[2]), (0.5, C[1])]:
        F = np.full(n, np.log(yb.mean() / (1 - yb.mean()))); Fv = np.full(len(Xv), F[0]); tr, va = [], []
        for _ in range(R):
            r = yb - sig(F); t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5).fit(X, r); leaf, lv = t.apply(X), t.apply(Xv); p = sig(F)
            val = {l: r[leaf == l].sum() / max((p * (1 - p))[leaf == l].sum(), 1e-9) for l in np.unique(leaf)}
            F = F + lr * np.array([val[l] for l in leaf]); Fv = Fv + lr * np.array([val.get(l, 0) for l in lv]); tr.append(ll(yb, F)); va.append(ll(yv, Fv))
        res[lr] = (tr, va); k = int(np.argmin(va)) + 1
        ax.plot(range(1, R + 1), va, color=col, lw=2.2, label=f"learning rate {lr}: best after {k} trees"); ax.plot(range(1, R + 1), tr, color=col, lw=1, ls="--"); ax.scatter([k], [min(va)], color=col, s=40, zorder=4)
    ax.set(xscale="log", xlabel="trees in the sum", ylabel="log loss", title="Small steps need more trees; big steps overfit sooner\n(solid: new people, dashed: training people)"); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax = axes[1]; xx = np.linspace(-4, 4, 200); L = lambda F: np.log1p(np.exp(-F)); ax.plot(xx, L(xx), color="#0b0b0b", lw=2.2, label="log loss of a person who broke")
    for lr, col, mk, sz in [(2.5, C[1], "o", 70), (0.5, C[0], "s", 26)]:
        F = -3.0; pts = [F]
        for k in range(4): F = F + lr * (1 - sig(F)); pts.append(F)
        pts = np.array(pts); ax.scatter(pts[1:], L(pts[1:]), marker=mk, s=sz, facecolor="none" if mk == "o" else col, edgecolor=col, lw=1.6, zorder=4, label=f"after each of four trees, learning rate {lr}")
    ax.scatter([-3.0], [L(-3.0)], color="#0b0b0b", zorder=4); ax.text(-3.1, L(-3.0) + 0.25, "score now", fontsize=8.5, ha="right")
    ax.set(xlabel="the person's score F (log odds of 'broke')", ylabel="loss", title="Each tree moves the score by learning rate x (y - p),\nthe negative gradient: downhill, in steps"); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.savefig(out / "o16_gb_learning_rate.png"); plt.close(fig)


def objective(out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"wspace": 0.28})
    ax = axes[0]; H = np.linspace(0.5, 60, 200); G = 0.3 * H
    for lam, col in [(0, C[1]), (1, C[3]), (10, C[2]), (100, C[0])]: ax.plot(H, G / (H + lam), color=col, lw=2.2, label=f"lambda = {lam}")
    ax.set(xlabel="people in the leaf (sum of p(1 - p), the hessian H)", ylabel="leaf value  w = -G / (H + lambda)", title="Lambda shrinks the value of small leaves\n(every leaf here has the same average residual)"); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]; G_L, H_L, G_R, H_R = 6.0, 20.0, -4.0, 30.0; G_, H_ = G_L + G_R, H_L + H_R
    lams = [0, 1, 10, 100]; gain = [0.5 * (G_L ** 2 / (H_L + l) + G_R ** 2 / (H_R + l) - G_ ** 2 / (H_ + l)) for l in lams]
    ax.bar(range(len(lams)), gain, color=[C[1], C[3], C[2], C[0]], width=0.55)
    for gam, ls in [(0.5, "--"), (1.0, ":")]: ax.axhline(gam, color="#0b0b0b", lw=1.2, ls=ls, label=f"gamma = {gam}: split kept only above this line")
    for i, g in enumerate(gain): ax.text(i, g + 0.02, f"{g:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(lams))); ax.set_xticklabels([f"lambda {l}" for l in lams]); ax.xaxis.grid(False); ax.set_ylim(0, 1.5)
    ax.set(ylabel="gain of the split", title="Gain = 1/2 [G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - G^2/(H+lambda)] - gamma\n(one toy split: G_L = 6, H_L = 20, G_R = -4, H_R = 30)"); ax.title.set_fontsize(10.5); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.savefig(out / "o17_xgb_objective.png"); plt.close(fig)


def early_stop(out):
    t = np.arange(1, 301); tr = 0.69 - 0.11 * np.log1p(t / 8); va = 0.69 - 0.05 * np.log1p(t / 6) + 0.00045 * t + 0.0015 * np.sin(t / 9)
    best = int(np.argmin(va)) + 1; stop = best + 50
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.plot(t, tr, color=C[0], lw=2, label="training part: loss keeps falling"); ax.plot(t[:stop], va[:stop], color=C[1], lw=2.4, label="validation part: checked after every tree"); ax.plot(t[stop:], va[stop:], color=C[1], lw=1.2, ls=":", alpha=0.6)
    ax.axvline(best, color="#0b0b0b", lw=1.2, ls="--"); ax.axvspan(best, stop, color="#e1e0d9", alpha=0.7, lw=0)
    ax.annotate(f"best: tree {best}\n(the model kept)", (best, va[best - 1]), xytext=(best + 70, va[best - 1] - 0.06), arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
    ax.text((best + stop) / 2, ax.get_ylim()[1] - 0.005, "50 more trees,\nno new best:\nstop", ha="center", va="top", fontsize=8.5, color=INK)
    ax.set(xlabel="trees in the sum", ylabel="log loss", title="Early stopping: grow trees until the validation loss stops improving, keep the best"); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.savefig(out / "o18_xgb_early_stopping.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="../site/src/assets/figures"); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    running_sum(out); learning_rate(out); objective(out); early_stop(out); print("o15 to o18 written to", out)
