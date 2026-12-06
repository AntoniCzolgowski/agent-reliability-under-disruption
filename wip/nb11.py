# %%
# notebook 11, XGBoost: who breaks once more, with a price on complicated trees and a stop when the validation people stop improving.
# The same people, 34 features, label and three sets as notebook 10. XGBoost adds a penalty to the loss (one cost per leaf, one on large leaf
# values), so a split has to earn its place, and it watches the validation people to decide how many trees are enough. At the end every
# supervised model of the project is scored on the same test people. Kernel: Python (yjmob), a few minutes on 16 CPU cores
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import xgboost as xgb
ROOT, REPO = Path("/projects/ancz7294/yjmob"), Path("/projects/ancz7294/agent-reliability-under-disruption")
PROC = ROOT / "data/processed"
FIG, SAMPLE, LOGS = REPO / "site/src/assets/figures", REPO / "data/samples", REPO / "logs"
SEED = 20260917
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#c3c2b7",
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": "#0b0b0b", "axes.labelcolor": "#52514e", "xtick.color": "#898781", "ytick.color": "#898781",
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
def save(fig, name): fig.savefig(FIG / f"{name}.png"); plt.show(); plt.close(fig)

def table_png(df, name, title, width=11, mono=(), widths=None):
    fig, ax = plt.subplots(figsize=(width, 0.3 * (len(df) + 1))); fig.subplots_adjust(0, 0, 1, 1); ax.axis("off"); ax.grid(False)
    w = np.asarray(widths if widths is not None else [1.0] * df.shape[1], float); w = w / w.sum()
    tb = ax.table(cellText=df.astype(str).values, colLabels=list(df.columns), cellLoc="left", colLoc="left", colWidths=list(w), bbox=[0, 0, 1, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#e1e0d9"); cell.PAD = 0.08 / (w[c] * width)
        if r == 0: cell.set_facecolor("#e8f0fb"); cell.set_text_props(weight="bold")
        elif df.columns[c] in mono: cell.set_text_props(family="monospace")
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=8); save(fig, name)

from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import log_loss, accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from joblib import Parallel, delayed
wb = pd.read_parquet(PROC / "who_breaks_table.parquet")
sets = pd.read_parquet(PROC / "who_breaks_sets.parquet")["set"].reindex(wb.index)                 # made in notebook 10
X = wb.drop(columns=["broke", "split", "kind"]); y = wb.broke.astype(int)
is_tr, is_va, is_te = (sets == "training").to_numpy(), (sets == "validation").to_numpy(), (sets == "test").to_numpy(); is_dev = is_tr | is_va
assert ((wb.split == "eval").to_numpy() == is_te).all()
Xtr, Xva, Xdev, Xte = X[is_tr], X[is_va], X[is_dev], X[is_te]; ytr, yva, ydev, yte = y[is_tr], y[is_va], y[is_dev], y[is_te]
wtr, wva, wdev = compute_sample_weight("balanced", ytr), compute_sample_weight("balanced", yva), compute_sample_weight("balanced", ydev)
yv = yte.to_numpy(); PI = float(ydev.mean())
for nm, a in [("training", ytr), ("validation", yva), ("test", yte)]: print(f"{nm:<10} {len(a):>6,} people, {a.mean():.1%} broke")
print(f"xgboost {xgb.__version__} | {X.shape[1]} features | overlap training-validation {len(set(Xtr.index) & set(Xva.index))}, development-test {len(set(Xdev.index) & set(Xte.index))}")

# %%
# data prep: XGBoost takes numbers only. Two of the inputs are categories, the kind of mover and the rhythm of the person's daytime place.
# The step that turns them into numbers is redone here from the text labels (one 0/1 column per category) and checked against the stored
# table, then shown for six people. Images of the three sets for the site
kind_txt = wb.kind.astype(str)
place_txt = wb[[c for c in X.columns if c.startswith("daytime place: ")]].idxmax(axis=1).str.replace("daytime place: ", "")
enc = pd.concat([pd.get_dummies(kind_txt, prefix="kind", prefix_sep=": ").astype(int), pd.get_dummies(place_txt, prefix="daytime place", prefix_sep=": ").astype(int)], axis=1)
same = all((enc[c].to_numpy() == X[c].to_numpy()).all() for c in enc.columns)
print(f"one-hot step redone: {enc.shape[1]} columns from 2 categories, identical to the stored columns: {same} | every column numeric: {all(np.issubdtype(t, np.number) for t in X.dtypes)}")
show = wb[is_tr].sample(6, random_state=SEED + 1)
t28 = pd.DataFrame({"uid": show.index, "kind of mover (text)": kind_txt[show.index].to_numpy(), "daytime place (text)": place_txt[show.index].to_numpy()})
for c in ["kind: regular commuters", "kind: homebodies", "kind: weekend movers", "daytime place: peak 12:00", "daytime place: peak 18:00"]:
    t28[c.replace("kind: ", "").replace("daytime place: ", "place ")] = enc.loc[show.index, c].to_numpy()
table_png(t28, "t28_xgb_onehot", "From categories to numbers: each category becomes its own 0/1 column (5 of the 12 shown)", 12.5, widths=[0.06, 0.17, 0.15, 0.13, 0.1, 0.13, 0.13, 0.13])
t29 = pd.DataFrame({"set": ["training", "validation", "test"], "people": [f"{len(a):,}" for a in (ytr, yva, yte)],
                    "who": ["four fifths of the development people", "the other fifth of the development people", "evaluation people"],
                    "broke": [f"{a.mean():.1%}" for a in (ytr, yva, yte)],
                    "used for": ["fitting the trees", "early stopping and choosing the settings", "scoring the fixed model once"]})
table_png(t29, "t29_xgb_sets", "Three sets of people, the same as for gradient boosting, nobody in two of them", 12, widths=[0.1, 0.08, 0.3, 0.07, 0.45])
SHOWC = ["regularity", "commute_km", "cells_per_day", "records_per_day", "night_share", "kind: homebodies", "daytime place: peak 18:00"]
for nm, m_, tag in [("t30_xgb_training_rows", is_tr, "Training set"), ("t31_xgb_test_rows", is_te, "Test set")]:
    s_ = wb[m_].sample(5, random_state=SEED + 2)
    t_ = s_[SHOWC].round(3).rename(columns={"daytime place: peak 18:00": "place: peak 18:00"}); t_.insert(0, "uid", s_.index); t_["broke"] = s_.broke.astype(int).to_numpy()
    table_png(t_, nm, f"{tag}: five of {int(m_.sum()):,} people, 7 of the 34 columns and the label", 11.5, widths=[0.07, 0.1, 0.11, 0.12, 0.13, 0.11, 0.14, 0.15, 0.07])

# %%
# early stopping. One model with moderate settings is given far more trees than it needs. After every tree its loss is measured on the
# validation people (both groups weighted equally, as in training); when 50 trees in a row bring no new best, it stops and keeps the best
# number. The same model without the stop shows what would have happened
SPW = float((ytr == 0).sum() / (ytr == 1).sum())
def fit_xgb(lr, depth, gamma=0.0, lam=1.0, rounds=4000, stop=50, **kw):
    m = xgb.XGBClassifier(n_estimators=rounds, learning_rate=lr, max_depth=depth, gamma=gamma, reg_lambda=lam, scale_pos_weight=SPW, tree_method="hist",
                          eval_metric="logloss", early_stopping_rounds=stop, n_jobs=1, random_state=SEED, **kw)
    return m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], sample_weight_eval_set=[wtr, wva], verbose=False)
m0 = fit_xgb(0.05, 3); ev0 = m0.evals_result()
free = fit_xgb(0.05, 3, rounds=1500, stop=None); evf = free.evals_result()
vl = np.array(evf["validation_1"]["logloss"]); tl = np.array(evf["validation_0"]["logloss"])
print(f"learning rate 0.05, depth 3: stopped after {len(ev0['validation_1']['logloss'])} trees, best at {m0.best_iteration + 1} trees with validation loss {m0.best_score:.4f}")
print(f"without the stop: validation loss {vl[m0.best_iteration]:.4f} at the same point, {vl[-1]:.4f} after 1,500 trees; training loss {tl[m0.best_iteration]:.4f} and {tl[-1]:.4f}")
pv0 = m0.predict_proba(Xva)[:, 1]; pvf = free.predict_proba(Xva)[:, 1]
print(f"validation accuracy (both groups weighted equally): stopped {balanced_accuracy_score(yva, pv0 > 0.5):.4f}, 1,500 trees {balanced_accuracy_score(yva, pvf > 0.5):.4f} | "
      f"AUC {roc_auc_score(yva, pv0):.4f} and {roc_auc_score(yva, pvf):.4f}")
fig, ax = plt.subplots(figsize=(9.5, 4.4)); xx = np.arange(1, len(vl) + 1)
ax.plot(xx, tl, color=C[0], lw=1.8, label="training people"); ax.plot(xx, vl, color=C[1], lw=2.2, label="validation people")
ax.axvline(m0.best_iteration + 1, color="#0b0b0b", lw=1, ls="--"); ax.axvspan(m0.best_iteration + 1, m0.best_iteration + 51, color="#e1e0d9", alpha=0.6, lw=0)
ax.annotate(f"best: {m0.best_iteration + 1} trees\n50 more without a new best, then stop", (m0.best_iteration + 1, vl[m0.best_iteration]), textcoords="offset points", xytext=(14, 26), fontsize=9,
            arrowprops={"arrowstyle": "-", "color": "#52514e", "lw": 0.8})
ax.set(xscale="log", xlabel="trees in the sum", ylabel="log loss", title="Early stopping: the validation people say when to stop"); ax.legend(frameon=False, fontsize=9)
save(fig, "f68_xgb_early_stopping")

# %%
# settings chosen on the validation people, each fit with early stopping. First the size of the steps (learning rate) against the depth of
# the trees; then, at the chosen pair, the two penalties that are XGBoost's own: gamma, the gain a split must bring to be kept (a cost per
# leaf), and lambda, which shrinks the values written in the leaves. Leaves per tree and the size of leaf values show what the penalties do
RATES, DEPTHS = [0.02, 0.05, 0.1, 0.3], [1, 2, 3, 4, 6]
def score(m, **tag):
    pv = m.predict_proba(Xva)[:, 1]; td = m.get_booster()[: m.best_iteration + 1].trees_to_dataframe(); lf = td[td.Feature == "Leaf"]
    return {**tag, "trees": m.best_iteration + 1, "val_loss": log_loss(yva, pv, sample_weight=wva), "val_accuracy": balanced_accuracy_score(yva, pv > 0.5),
            "val_accuracy_plain": accuracy_score(yva, pv > 0.5), "val_auc": roc_auc_score(yva, pv), "leaves_per_tree": len(lf) / (m.best_iteration + 1), "mean_abs_leaf": float(lf.Gain.abs().mean())}
t0 = time.time()
g1 = pd.DataFrame(Parallel(n_jobs=16)(delayed(lambda lr, d: score(fit_xgb(lr, d), lr=lr, depth=d))(lr, d) for lr in RATES for d in DEPTHS))
b1 = g1.loc[g1.val_accuracy.idxmax()]; LR, DEPTH = float(b1.lr), int(b1.depth)              # chosen by validation accuracy (both groups weighted equally)
print(f"{len(g1)} fits in {time.time() - t0:.0f} s"); print(g1.round(4).to_string(index=False))
print(f"chosen: learning rate {LR}, depth {DEPTH} ({int(b1.trees)} trees, validation loss {b1.val_loss:.4f}, accuracy {b1.val_accuracy:.4f}, AUC {b1.val_auc:.4f})")
GAMMAS, LAMBDAS, DEEP = [0, 1, 3, 10, 30, 100], [0, 1, 10, 100, 1000], 6           # the penalties are also tried on deliberately deep trees, where there is something to prune
g2 = pd.DataFrame(Parallel(n_jobs=16)(delayed(lambda d, g, l: score(fit_xgb(LR, d, gamma=g, lam=l), depth=d, gamma=g, lam=l))(d, g, l) for d in sorted({DEPTH, DEEP}) for g in GAMMAS for l in LAMBDAS))
b2 = g2.loc[g2.val_accuracy.idxmax()]; DEPTH0, DEPTH, GAMMA, LAM = DEPTH, int(b2.depth), float(b2.gamma), float(b2.lam)
gd = g2[g2.depth == DEEP]; print(g2.round(4).to_string(index=False))
print(f"chosen: depth {DEPTH}, gamma {GAMMA}, lambda {LAM} ({int(b2.trees)} trees, validation loss {b2.val_loss:.4f}, accuracy {b2.val_accuracy:.4f}, AUC {b2.val_auc:.4f})")
print(f"depth {DEEP} without penalties: validation loss {gd[(gd.gamma == 0) & (gd.lam == 1)].val_loss.iloc[0]:.4f}, {gd[(gd.gamma == 0) & (gd.lam == 1)].leaves_per_tree.iloc[0]:.0f} leaves per tree; "
      f"best penalised depth {DEEP}: gamma {gd.loc[gd.val_loss.idxmin()].gamma}, lambda {gd.loc[gd.val_loss.idxmin()].lam}, loss {gd.val_loss.min():.4f}, {gd.loc[gd.val_loss.idxmin()].leaves_per_tree:.1f} leaves per tree")
print(f"spread of validation accuracy over the first grid {g1.val_accuracy.min():.4f} to {g1.val_accuracy.max():.4f}, over the penalties at depth {DEEP} {gd.val_accuracy.min():.4f} to {gd.val_accuracy.max():.4f}")
def heat(ax, pv, title, fmt, xlab, ylab, extra=None):
    im = ax.imshow(pv.to_numpy(), cmap="Blues", aspect="auto"); ax.grid(False)
    for (r, c_), v in np.ndenumerate(pv.to_numpy()):
        dark = v > pv.to_numpy().min() + 0.6 * (pv.to_numpy().max() - pv.to_numpy().min())
        ax.text(c_, r, fmt(v) + ("" if extra is None else f"\n{int(extra.to_numpy()[r, c_])} trees"), ha="center", va="center", fontsize=8.5, color="#fcfcfb" if dark else "#0b0b0b")
    ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns); ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index); ax.set(xlabel=xlab, ylabel=ylab, title=title)
fig, axes = plt.subplots(1, 3, figsize=(18, 4.9), gridspec_kw={"wspace": 0.32})
heat(axes[0], g1.pivot(index="lr", columns="depth", values="val_accuracy") * 100, "Validation accuracy (%):\nlearning rate against depth", lambda v: f"{v:.1f}", "depth of each tree", "learning rate",
     extra=g1.pivot(index="lr", columns="depth", values="trees"))
heat(axes[1], gd.pivot(index="gamma", columns="lam", values="val_accuracy") * 100, f"Validation accuracy (%): penalties\non depth-{DEEP} trees, learning rate {LR}", lambda v: f"{v:.1f}", "lambda (shrinks leaf values)", "gamma (cost per leaf)",
     extra=gd.pivot(index="gamma", columns="lam", values="trees"))
ax = axes[2]
for j, l in enumerate(LAMBDAS):
    g_ = gd[gd.lam == l]; ax.plot(range(len(GAMMAS)), g_.leaves_per_tree, color=C[j], lw=2, marker="o", ms=4, label=f"lambda {l}")
ax.set_xticks(range(len(GAMMAS))); ax.set_xticklabels(GAMMAS); ax.set(xlabel="gamma (cost per leaf)", ylabel="leaves per tree", title=f"What the penalties do to depth-{DEEP} trees"); ax.legend(frameon=False, fontsize=8.5)
save(fig, "f69_xgb_settings")

# %%
# the fixed model. Two versions are scored once on the test people: the one that was stopped early (training part only, the validation
# fifth told it when to stop) and the same settings and number of trees refitted on all development people, which is the version compared
# with the other models because they also saw all development people
best = fit_xgb(LR, DEPTH, gamma=GAMMA, lam=LAM); NT = best.best_iteration + 1
final = xgb.XGBClassifier(n_estimators=NT, learning_rate=LR, max_depth=DEPTH, gamma=GAMMA, reg_lambda=LAM, scale_pos_weight=float((ydev == 0).sum() / (ydev == 1).sum()),
                          tree_method="hist", n_jobs=8, random_state=SEED).fit(Xdev, ydev)
p_es, p_xgb = best.predict_proba(Xte)[:, 1], final.predict_proba(Xte)[:, 1]
prev = pd.read_parquet(PROC / "part5_gb_test_scores.parquet"); assert (prev.index == Xte.index).all()
trees = pd.read_parquet(PROC / "tree_test_scores.parquet"); fm = pd.read_parquet(PROC / "fm_tabpfn35_test_scores.parquet"); icl = pd.read_parquet(PROC / "fm_tabicl_test_scores.parquet")
met = lambda s, thr: {"accuracy": accuracy_score(yv, s > thr), "balanced accuracy": balanced_accuracy_score(yv, s > thr), "AUC": roc_auc_score(yv, s)}
print(f"{NT} trees | stopped early, training part only:", {k: round(v, 4) for k, v in met(p_es, 0.5).items()}); print("refitted on all development people:", {k: round(v, 4) for k, v in met(p_xgb, 0.5).items()})
rng = np.random.default_rng(SEED); bi = [rng.integers(0, len(yv), len(yv)) for _ in range(1000)]
def paired(a, b): d = np.array([roc_auc_score(yv[i], a[i]) - roc_auc_score(yv[i], b[i]) for i in bi]); return roc_auc_score(yv, a) - roc_auc_score(yv, b), np.percentile(d, 2.5), np.percentile(d, 97.5)
for nm in ["gradient boosting", "AdaBoost, stumps"]: print(f"XGBoost minus {nm}: AUC %+.4f (95%% %+.4f to %+.4f)" % paired(p_xgb, prev[nm].to_numpy()))
CM = {"XGBoost": confusion_matrix(yv, p_xgb > 0.5), "gradient boosting": confusion_matrix(yv, prev["gradient boosting"].to_numpy() > 0)}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
for ax, (nm, s, thr) in zip(axes, [("XGBoost", p_xgb, 0.5), ("gradient boosting", prev["gradient boosting"].to_numpy(), 0.0)]):
    cm = CM[nm]; ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3); ax.grid(False); mm = met(s, thr)
    for (r, c_), v in np.ndenumerate(cm): ax.text(c_, r, f"{v:,}\n{v / cm[r].sum():.0%} of row", ha="center", va="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["held", "broke"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["held", "broke"]); ax.set_xlabel("predicted")
    ax.set_title(f"{nm}\naccuracy {mm['accuracy']:.1%}, balanced {mm['balanced accuracy']:.1%}, AUC {mm['AUC']:.3f}", fontsize=10)
axes[0].set_ylabel("actual"); axes[1].set_yticklabels([])
save(fig, "f70_xgb_confusion")
print("confusion (tn, fp, fn, tp):", {nm: cm.ravel().tolist() for nm, cm in CM.items()})

# %%
# which inputs the model leans on. Gain is the improvement in the penalised loss that the splits on a feature brought, summed over all
# trees and shown as a share. Beside it, the average size of each feature's push on a test person's score (the model's own breakdown of
# every prediction into contributions, one per feature), which also shows the direction for a few inputs
bo = final.get_booster(); names = np.asarray(X.columns)
gain = pd.Series(bo.get_score(importance_type="total_gain")).reindex(names).fillna(0); gain = gain / gain.sum()
splits = pd.Series(bo.get_score(importance_type="weight")).reindex(names).fillna(0)
contrib = bo.predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]; push = pd.Series(np.abs(contrib).mean(axis=0), index=names)
imp = pd.DataFrame({"share of gain": gain, "splits": splits.astype(int), "mean push on the score": push}).sort_values("share of gain", ascending=False)
print(imp.head(14).round(4).to_string()); print(f"features used: {(splits > 0).sum()} of {len(names)} | total splits {int(splits.sum())} in {NT} trees")
top = imp.head(12).iloc[::-1]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.5})
axes[0].barh(range(len(top)), top["share of gain"] * 100, color=C[1]); axes[0].set_yticks(range(len(top))); axes[0].set_yticklabels([f.replace("_", " ") for f in top.index], fontsize=8.5)
axes[0].yaxis.grid(False); axes[0].set(xlabel="share of total gain (%)", title="Feature importance: gain")
t2 = imp.sort_values("mean push on the score", ascending=False).head(12).iloc[::-1]
axes[1].barh(range(len(t2)), t2["mean push on the score"], color=C[0]); axes[1].set_yticks(range(len(t2))); axes[1].set_yticklabels([f.replace("_", " ") for f in t2.index], fontsize=8.5)
axes[1].yaxis.grid(False); axes[1].set(xlabel="average push on a test person's score (log odds)", title="Feature importance: push on scores")
ax = axes[2]; f_ = imp.index[0]; j = list(names).index(f_)
ax.scatter(Xte[f_], contrib[:, j], s=5, color=C[1], alpha=0.35, lw=0); ax.axhline(0, color="#52514e", lw=1)
ax.set(xlabel=f_.replace("_", " "), ylabel="push on the score (log odds, above 0 = towards 'broke')", title=f"How {f_.replace('_', ' ')} moves each test person's score")
save(fig, "f71_xgb_importance")

# %%
# every supervised model of the project on the same test people. The Naive Bayes and logistic regression tabs answered a question about
# days, so both are fitted here to the who-breaks table as well, with their settings chosen on the validation people. The tree, the
# committee and gradient boosting come from notebooks 04, 09 and 10. Two pretrained models and regularity alone are kept as reference rows
import warnings; warnings.filterwarnings("ignore", message="Bins whose width")          # a few features pile up at one value, so some bins merge
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
cont = [c for c in X.columns if X[c].nunique() > 2]; binary = [c for c in X.columns if c not in cont]
def binned(n):
    kb = KBinsDiscretizer(n_bins=n, encode="ordinal", strategy="quantile", subsample=None).fit(Xtr[cont])
    f = lambda D: np.hstack([kb.transform(D[cont]).astype(int), D[binary].to_numpy().astype(int)]); return kb, f
rows_nb = []
for n in [3, 5, 8]:
    kb, f = binned(n)
    for a in [0.1, 1, 10, 100]:
        m = CategoricalNB(alpha=a, class_prior=[0.5, 0.5], min_categories=n).fit(f(Xtr), ytr); pv = m.predict_proba(f(Xva))[:, 1]
        rows_nb.append({"bins": n, "alpha": a, "val_loss": log_loss(yva, pv, sample_weight=wva), "val_auc": roc_auc_score(yva, pv), "val_accuracy": balanced_accuracy_score(yva, pv > 0.5)})
nbg = pd.DataFrame(rows_nb); bn = nbg.loc[nbg.val_auc.idxmax()]
gnb = GaussianNB(priors=[0.5, 0.5]).fit(Xtr, ytr); pg = gnb.predict_proba(Xva)[:, 1]
print(nbg.round(4).to_string(index=False)); print(f"Gaussian Naive Bayes on the raw columns: validation AUC {roc_auc_score(yva, pg):.4f}, accuracy {balanced_accuracy_score(yva, pg > 0.5):.4f}")
print(f"chosen Naive Bayes: categorical on {int(bn.bins)} bins per feature, smoothing alpha {bn.alpha} (validation AUC {bn.val_auc:.4f})")
kb, f = binned(int(bn.bins)); kb.fit(Xdev[cont]); nb = CategoricalNB(alpha=float(bn.alpha), class_prior=[0.5, 0.5], min_categories=int(bn.bins)).fit(f(Xdev), ydev); p_nb = nb.predict_proba(f(Xte))[:, 1]
rows_lr = []
for c_ in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1, 10]:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=c_, class_weight="balanced", max_iter=3000)).fit(Xtr, ytr); pv = m.predict_proba(Xva)[:, 1]
    rows_lr.append({"C": c_, "val_loss": log_loss(yva, pv, sample_weight=wva), "val_auc": roc_auc_score(yva, pv), "val_accuracy": balanced_accuracy_score(yva, pv > 0.5)})
lrg = pd.DataFrame(rows_lr); bl = lrg.loc[lrg.val_loss.idxmin()]; print(lrg.round(4).to_string(index=False)); print(f"chosen logistic regression: C {bl.C}")
logit = make_pipeline(StandardScaler(), LogisticRegression(C=float(bl.C), class_weight="balanced", max_iter=3000)).fit(Xdev, ydev); p_lr = logit.predict_proba(Xte)[:, 1]
co = pd.Series(logit[-1].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
print("largest logistic weights (per standard deviation):", co.head(6).round(3).to_dict())
ALL = {"Naive Bayes": (p_nb, 0.5, "NaiveBayes"), "Decision tree (tuned)": (trees["tree 2, tuned"].to_numpy(), 0.5, "DecTrees"), "Logistic regression": (p_lr, 0.5, "Regression"),
       "AdaBoost": (prev["AdaBoost, stumps"].to_numpy(), 0.0, "AdaBoost"), "Gradient boosting": (prev["gradient boosting"].to_numpy(), 0.0, "GradientBoosting"), "XGBoost": (p_xgb, 0.5, "XGBoost"),
       "reference: regularity alone": (Xte.regularity.to_numpy(), float(np.quantile(Xdev.regularity, 1 - PI)), ""), "reference: TabICLv2 (pretrained)": (icl.p.to_numpy(), PI, ""), "reference: TabPFN-3.5 (pretrained)": (fm.p.to_numpy(), PI, "")}
k20 = int(0.2 * len(yv)); six = ["Naive Bayes", "Decision tree (tuned)", "Logistic regression", "AdaBoost", "Gradient boosting", "XGBoost"]
top_nm = max(six, key=lambda n: roc_auc_score(yv, ALL[n][0])); rows_a = {}
for nm, (s, thr, tab) in ALL.items():
    d = np.array([roc_auc_score(yv[i], s[i]) for i in bi]); df_ = paired(ALL[top_nm][0], s) if nm != top_nm else (0, 0, 0)
    cm = confusion_matrix(yv, s > thr).ravel()
    rows_a[nm] = {"tab": tab, **met(s, thr), "AUC low": np.percentile(d, 2.5), "AUC high": np.percentile(d, 97.5), "breaks found in the top 20%": yv[np.argsort(-s)[:k20]].sum() / yv.sum(),
                  "best minus this": df_[0], "diff low": df_[1], "diff high": df_[2], "tn": cm[0], "fp": cm[1], "fn": cm[2], "tp": cm[3]}
allt = pd.DataFrame(rows_a).T; print(allt.drop(columns=["tab"]).astype(float).round(4).to_string())
print(f"best of the six by AUC: {top_nm}; by accuracy: {max(six, key=lambda n: rows_a[n]['accuracy'])}; by balanced accuracy: {max(six, key=lambda n: rows_a[n]['balanced accuracy'])}; always 'held' scores {1 - yv.mean():.3f} accuracy")
t32 = pd.DataFrame({"model": list(allt.index), "tab": allt.tab.to_numpy(), "accuracy": [f"{v:.1%}" for v in allt.accuracy], "balanced accuracy": [f"{v:.1%}" for v in allt["balanced accuracy"]],
                    "AUC (95% interval)": [f"{r.AUC:.3f} ({r['AUC low']:.3f} to {r['AUC high']:.3f})" for _, r in allt.iterrows()],
                    "breaks found, top 20%": [f"{v:.1%}" for v in allt["breaks found in the top 20%"]],
                    f"AUC behind {top_nm}": ["" if n == top_nm else f"{r['best minus this']:.3f} ({r['diff low']:+.3f} to {r['diff high']:+.3f})" for n, r in allt.iterrows()]})
table_png(t32, "t32_all_models", f"Every supervised model on the same {len(yv):,} test people (who breaks; 18.9% broke; always 'held' = {1 - yv.mean():.1%} accuracy)", 14.5, widths=[0.24, 0.12, 0.08, 0.12, 0.2, 0.12, 0.2])
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"wspace": 0.5}); order = list(allt.index)[::-1]; yy = np.arange(len(order))
colr = [("#7d838c" if n.startswith("reference") else (C[1] if n == top_nm else C[0])) for n in order]
ax = axes[0]; a_ = allt.loc[order]
ax.hlines(yy, a_["AUC low"].astype(float), a_["AUC high"].astype(float), color=colr, lw=2); ax.scatter(a_.AUC.astype(float), yy, s=46, color=colr, zorder=4); ax.axvline(0.5, color="#52514e", lw=1, ls="--")
ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=9); ax.yaxis.grid(False); ax.set(xlabel="test AUC with 95% interval (0.5 = a coin)", title="Ranking people by risk")
ax = axes[1]
ax.barh(yy + 0.2, a_.accuracy.astype(float) * 100, 0.4, color=colr, label="accuracy"); ax.barh(yy - 0.2, a_["balanced accuracy"].astype(float) * 100, 0.4, color=colr, alpha=0.45, label="balanced accuracy")
ax.axvline((1 - yv.mean()) * 100, color="#52514e", lw=1, ls="--"); ax.text((1 - yv.mean()) * 100 + 0.4, len(order) - 0.6, "always 'held'", fontsize=8.5, color="#52514e")
ax.set_yticks(yy); ax.set_yticklabels(order, fontsize=9); ax.yaxis.grid(False); ax.set(xlabel="test accuracy (%): full bars plain, pale bars with both groups weighted equally", xlim=(45, 85), title="Deciding broke or held")
save(fig, "f72_all_models")

# %%
# one day in, and risk scores for later notebooks. The first emergency day is added as in notebook 09 (seen or not, share of the day away,
# distance from the habit). Then one risk per person for everybody: test people from the final model, development people from five models
# that never saw them (5-fold), shifted back to the real share who broke, so later notebooks can use the risk without leaking the label
from sklearn.model_selection import StratifiedKFold
RP = pd.read_parquet(PROC / "regression_people.parquet").xs("emergency"); d60 = pd.read_parquet(PROC / "person_day_shares.parquet").query("d == 60").set_index("uid")
X1 = X.copy(); X1["day60_seen"] = d60.seen.reindex(X.index).fillna(0).to_numpy(); X1["day60_vs_habit"] = RP.fresh_1.reindex(X.index).fillna(0).to_numpy()
X1["day60_away"] = RP.fresh_share_1.reindex(X.index).fillna(RP.habit.reindex(X.index)).fillna(X.home_share.rsub(1)).to_numpy()
par = dict(n_estimators=NT, learning_rate=LR, max_depth=DEPTH, gamma=GAMMA, reg_lambda=LAM, tree_method="hist", n_jobs=8, random_state=SEED)
one = xgb.XGBClassifier(scale_pos_weight=float((ydev == 0).sum() / (ydev == 1).sum()), **par).fit(X1[is_dev], ydev); p1 = one.predict_proba(X1[is_te])[:, 1]
d1 = paired(p1, p_xgb); print(f"one day in: AUC {roc_auc_score(yv, p1):.4f} against {roc_auc_score(yv, p_xgb):.4f} from ordinary days alone, gain {d1[0]:+.4f} (95% {d1[1]:+.3f} to {d1[2]:+.3f}); AdaBoost one day in was 0.716")
print("one day in:", {k: round(v, 4) for k, v in met(p1, 0.5).items()}, "| breaks found in the top 20%:", round(float(yv[np.argsort(-p1)[:k20]].sum() / yv.sum()), 3), "against", round(float(yv[np.argsort(-p_xgb)[:k20]].sum() / yv.sum()), 3))
fifths = ["least regular", "2nd", "3rd", "4th", "most regular"]; fifth_te = pd.qcut(Xte.regularity, 5, labels=fifths)
auc_f = pd.DataFrame({nm: {f_: roc_auc_score(yv[(fifth_te == f_).to_numpy()], s[(fifth_te == f_).to_numpy()]) for f_ in fifths}
                      for nm, s in [("AdaBoost", prev["AdaBoost, stumps"].to_numpy()), ("gradient boosting", prev["gradient boosting"].to_numpy()), ("XGBoost", p_xgb), ("XGBoost, one day in", p1)]})
print("AUC within regularity fifths:"); print(auc_f.round(3).to_string())
shift = lambda p: p * PI / (p * PI + (1 - p) * (1 - PI))
oof = np.zeros(is_dev.sum()); oof1 = np.zeros(is_dev.sum())
for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xdev, ydev):
    spw = float((ydev.iloc[a] == 0).sum() / (ydev.iloc[a] == 1).sum())
    oof[b] = xgb.XGBClassifier(scale_pos_weight=spw, **par).fit(Xdev.iloc[a], ydev.iloc[a]).predict_proba(Xdev.iloc[b])[:, 1]
    oof1[b] = xgb.XGBClassifier(scale_pos_weight=spw, **par).fit(X1[is_dev].iloc[a], ydev.iloc[a]).predict_proba(X1[is_dev].iloc[b])[:, 1]
risk = pd.DataFrame({"set": sets, "broke": y, "risk": np.nan, "risk_one_day_in": np.nan}, index=wb.index)
risk.loc[is_dev, "risk"], risk.loc[is_te, "risk"] = shift(oof), shift(p_xgb); risk.loc[is_dev, "risk_one_day_in"], risk.loc[is_te, "risk_one_day_in"] = shift(oof1), shift(p1)
risk.to_parquet(PROC / "who_breaks_risk.parquet")
print(f"risk for {len(risk):,} people: mean {risk.risk.mean():.3f} against {y.mean():.3f} who broke | development people, scored by models that never saw them: AUC {roc_auc_score(ydev, oof):.4f} (one day in {roc_auc_score(ydev, oof1):.4f})")
dec = pd.qcut(risk.risk[is_te], 10, labels=False); cal = pd.DataFrame({"predicted": risk.risk[is_te].groupby(dec).mean(), "broke": yte.groupby(dec).mean()}); print(cal.round(3).T.to_string())
pd.DataFrame({"y": yv, "XGBoost": p_xgb, "XGBoost, stopped early": p_es, "XGBoost, one day in": p1, "Naive Bayes": p_nb, "Logistic regression": p_lr}, index=Xte.index).to_parquet(PROC / "part5_xgb_test_scores.parquet")

# %%
# outputs: every number of this notebook in one log
log = {"people": {"training": int(is_tr.sum()), "validation": int(is_va.sum()), "development": int(is_dev.sum()), "test": int(is_te.sum()), "features": X.shape[1]},
       "early_stopping_demo": {"learning_rate": 0.05, "depth": 3, "best_trees": int(m0.best_iteration + 1), "stopped_after": len(ev0["validation_1"]["logloss"]), "val_loss_best": round(float(m0.best_score), 4),
                               "val_loss_1500": round(float(vl[-1]), 4), "train_loss_best": round(float(tl[m0.best_iteration]), 4), "train_loss_1500": round(float(tl[-1]), 4),
                               "val_accuracy_stopped": round(float(balanced_accuracy_score(yva, pv0 > 0.5)), 4), "val_accuracy_1500": round(float(balanced_accuracy_score(yva, pvf > 0.5)), 4),
                               "val_auc_stopped": round(float(roc_auc_score(yva, pv0)), 4), "val_auc_1500": round(float(roc_auc_score(yva, pvf)), 4)},
       "grid_rate_depth": g1.round(4).to_dict(orient="records"), "grid_penalties": g2.round(4).to_dict(orient="records"),
       "chosen": {"learning_rate": LR, "depth": DEPTH, "depth_before_penalties": DEPTH0, "gamma": GAMMA, "lambda": LAM, "trees": int(NT), "val_loss": round(float(b2.val_loss), 4), "val_accuracy": round(float(b2.val_accuracy), 4), "val_auc": round(float(b2.val_auc), 4)},
       "test_stopped_early": {k: round(float(v), 4) for k, v in met(p_es, 0.5).items()}, "test_final": {k: round(float(v), 4) for k, v in met(p_xgb, 0.5).items()},
       "xgb_minus": {nm: [round(float(v), 4) for v in paired(p_xgb, prev[nm].to_numpy())] for nm in ["gradient boosting", "AdaBoost, stumps"]},
       "confusion_tn_fp_fn_tp": {nm: cm.ravel().tolist() for nm, cm in CM.items()},
       "importance": imp.round(4).to_dict(), "features_used": int((splits > 0).sum()),
       "naive_bayes": {"grid": nbg.round(4).to_dict(orient="records"), "chosen_bins": int(bn.bins), "chosen_alpha": float(bn.alpha), "gaussian_val_auc": round(float(roc_auc_score(yva, pg)), 4)},
       "logistic": {"grid": lrg.round(4).to_dict(orient="records"), "chosen_C": float(bl.C), "largest_weights": co.head(8).round(4).to_dict()},
       "all_models": allt.drop(columns=["tab"]).astype(float).round(4).to_dict(orient="index"), "best_of_six": top_nm,
       "one_day_in": {**{k: round(float(v), 4) for k, v in met(p1, 0.5).items()}, "gain": [round(float(v), 4) for v in d1], "top20": round(float(yv[np.argsort(-p1)[:k20]].sum() / yv.sum()), 4)},
       "auc_by_fifth": auc_f.round(4).to_dict(), "risk": {"dev_oof_auc": round(float(roc_auc_score(ydev, oof)), 4), "dev_oof_auc_one_day_in": round(float(roc_auc_score(ydev, oof1)), 4), "calibration_test": cal.round(4).to_dict(orient="records")}}
(LOGS / "part5_xgb_log.json").write_text(json.dumps(log, indent=2, default=str))
print(json.dumps(log["chosen"]), log["best_of_six"])
print(sorted(p.name for p in FIG.glob("f6[89]_*.png")) + sorted(p.name for p in FIG.glob("f7[0-2]_*.png")) + sorted(p.name for p in FIG.glob("t[23][0-9]_xgb*.png")) + ["t32_all_models.png"])
