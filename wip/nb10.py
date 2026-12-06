# %%
# notebook 10, gradient boosting: who breaks, learned as a running sum of small trees. Kernel: Python (yjmob)
# The same people, features and label as the trees of notebook 04 and the committee of notebook 09 (34 features from days 0-44; broke = the
# habit model stopped describing the person in the emergency). Each new tree is fitted to what the sum so far still gets wrong. One fifth of
# the development people is set aside as a validation set for choosing the settings; the evaluation people are scored once, at the end.
# The last part asks the regression question of notebook 08 again with boosted trees. It reads only saved tables, a few minutes on 16 cores
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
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

from sklearn.model_selection import train_test_split
wb = pd.read_parquet(PROC / "who_breaks_table.parquet")
trees = pd.read_parquet(PROC / "tree_test_scores.parquet")                   # the three Part 3 trees on the test people
fm = pd.read_parquet(PROC / "fm_tabpfn35_test_scores.parquet")
X = wb.drop(columns=["broke", "split", "kind"]); y = wb.broke.astype(int)
is_dev, is_te = (wb.split == "dev").to_numpy(), (wb.split == "eval").to_numpy()
tr_ids, va_ids = train_test_split(wb.index[is_dev], test_size=0.2, stratify=y[is_dev], random_state=SEED)
sets = pd.Series("test", index=wb.index, name="set"); sets[tr_ids] = "training"; sets[va_ids] = "validation"
sets.to_frame().to_parquet(PROC / "who_breaks_sets.parquet")                 # notebook 11 uses the same three sets
Xtr, Xva, Xdev, Xte = X.loc[tr_ids], X.loc[va_ids], X[is_dev], X[is_te]
ytr, yva, ydev, yte = y.loc[tr_ids], y.loc[va_ids], y[is_dev], y[is_te]
for nm, a in [("training", ytr), ("validation", yva), ("test", yte)]: print(f"{nm:<10} {len(a):>6,} people, {a.mean():.1%} broke")
print(f"{X.shape[1]} features | overlap training-validation {len(set(tr_ids) & set(va_ids))}, development-test {len(set(Xdev.index) & set(Xte.index))} | "
      f"test people in the order of the saved tree scores: {bool((trees.index == Xte.index).all())}")

# %%
# data prep: gradient boosting in scikit-learn needs numbers in every column. Twenty-two columns are measurements already; the two
# categories (kind of mover, rhythm of the daytime place) are six 0/1 columns each, made in notebook 04. Images for the site
ONEHOT = [c for c in X.columns if c.startswith("kind: ") or c.startswith("daytime place: ")]
groups = [("how far and how widely the person moves", ["rg_km", "cells_per_day", "entropy", "moving_share", "step_km", "extent_km"]),
          ("where the day is spent", ["home_share", "top2_share", "n_anchors", "morning_away", "midday_away", "evening_away", "night_share", "weekend_away_ratio"]),
          ("how regular the weeks are", ["regularity", "habit_surprise_30_44"]),
          ("how the phone records", ["records_per_day", "days_share", "span_h"]),
          ("home and daytime place", ["commute_km", "home_places_log", "daytime_places_log"]),
          ("kind of mover (category)", [c for c in ONEHOT if c.startswith("kind: ")]),
          ("rhythm of the daytime place (category)", [c for c in ONEHOT if c.startswith("daytime place: ")])]
assert sorted(sum([g for _, g in groups], [])) == sorted(X.columns)
t24 = pd.DataFrame({"what the columns describe": [g for g, _ in groups], "columns": [len(c) for _, c in groups],
                    "names": [", ".join(c) if "category" not in g else "six 0/1 columns, one per " + ("kind" if "kind" in g else "rhythm") for g, c in groups],
                    "handling": ["used as measured" if "category" not in g else "one-hot: 1 in the person's own column, 0 in the other five" for g, _ in groups]})
table_png(t24, "t24_gb_columns", "The 34 columns given to the model, all from days 0-44", 13.5, widths=[0.23, 0.06, 0.47, 0.24])
t25 = pd.DataFrame({"set": ["training", "validation", "test"], "people": [f"{len(a):,}" for a in (ytr, yva, yte)],
                    "who": ["four fifths of the development people", "the other fifth of the development people", "evaluation people"],
                    "broke": [f"{a.mean():.1%}" for a in (ytr, yva, yte)],
                    "used for": ["fitting the trees", "choosing the learning rate, the depth and the number of trees", "scoring the fixed model once"]})
table_png(t25, "t25_gb_sets", "Three sets of people, nobody in two of them", 12, widths=[0.1, 0.08, 0.3, 0.07, 0.45])
SHOWC = ["regularity", "commute_km", "home_share", "cells_per_day", "records_per_day", "kind: regular commuters", "daytime place: peak 12:00"]
for nm, ids, tag in [("t26_gb_training_rows", tr_ids, "Training set"), ("t27_gb_test_rows", Xte.index, "Test set")]:
    s_ = wb.loc[ids].sample(5, random_state=SEED)
    t_ = s_[SHOWC].round(3).rename(columns={"kind: regular commuters": "kind: commuters", "daytime place: peak 12:00": "place: peak 12:00"})
    t_.insert(0, "uid", s_.index); t_["broke"] = s_.broke.astype(int).to_numpy()
    table_png(t_, nm, f"{tag}: five of {len(ids):,} people, 7 of the 34 columns and the label", 11.5, widths=[0.07, 0.1, 0.11, 0.1, 0.12, 0.14, 0.14, 0.15, 0.07])
print(t24.to_string(index=False)); print(t25.to_string(index=False))

# %%
# learning rate and depth chosen on the validation people. 'broke' is one in five, so rows are weighted to count the two groups equally,
# as for the trees and the committee. Every fit grows 1,500 trees and is read back tree by tree: the loss on the validation people and on
# the training people after each one, so the point where more trees stop helping shows
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import log_loss, accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from joblib import Parallel, delayed
TREES, RATES, DEPTHS = 1500, [0.02, 0.05, 0.1, 0.3], [1, 2, 3, 5]
wtr, wva, wdev = compute_sample_weight("balanced", ytr), compute_sample_weight("balanced", yva), compute_sample_weight("balanced", ydev)
STEPS = set(np.unique(np.r_[np.arange(1, 50), np.geomspace(50, TREES, 70).astype(int)]))
sig = lambda d: 1 / (1 + np.exp(-d))
def curve(lr, depth):
    m = GradientBoostingClassifier(n_estimators=TREES, learning_rate=lr, max_depth=depth, random_state=SEED).fit(Xtr, ytr, sample_weight=wtr)
    out = []
    for r, (dv, dt_) in enumerate(zip(m.staged_decision_function(Xva), m.staged_decision_function(Xtr)), 1):
        if r in STEPS:
            pv, pt = sig(dv[:, 0]), sig(dt_[:, 0])
            out.append((lr, depth, r, log_loss(yva, pv, sample_weight=wva), log_loss(ytr, pt, sample_weight=wtr),
                        1 - balanced_accuracy_score(yva, pv > 0.5), 1 - accuracy_score(yva, pv > 0.5), roc_auc_score(yva, pv)))
    return out
t0 = time.time()
cur = pd.DataFrame([r for o in Parallel(n_jobs=16)(delayed(curve)(lr, d) for lr in RATES for d in DEPTHS) for r in o],
                   columns=["lr", "depth", "trees", "val_loss", "train_loss", "val_error", "val_error_plain", "val_auc"])
print(f"{len(RATES) * len(DEPTHS)} fits of {TREES} trees in {time.time() - t0:.0f} s")
# the choice is made on validation error (both groups weighted equally), smoothed over 11 neighbouring numbers of trees so that one lucky
# tree count does not decide; validation loss is kept beside it as the smoother view of the same curves
cur["val_error_smooth"] = cur.groupby(["lr", "depth"]).val_error.transform(lambda s: s.rolling(11, center=True, min_periods=1).mean())
best_each = cur.loc[cur.groupby(["lr", "depth"]).val_error_smooth.idxmin()]
print(best_each.round(4).to_string(index=False))
bst = cur.loc[cur.val_error_smooth.idxmin()]; LR, DEPTH, NT = float(bst.lr), int(bst.depth), int(bst.trees)
print(f"chosen: learning rate {LR}, depth {DEPTH}, {NT} trees | validation error {bst.val_error:.4f} (smoothed {bst.val_error_smooth:.4f}, equal weight to both groups), loss {bst.val_loss:.4f}, AUC {bst.val_auc:.4f}")
lb = cur.loc[cur.val_loss.idxmin()]; print(f"for comparison, the lowest validation loss: learning rate {lb.lr}, depth {int(lb.depth)}, {int(lb.trees)} trees, loss {lb.val_loss:.4f}, error {lb.val_error:.4f}")
print("validation loss at the last tree against its lowest point, by learning rate at the chosen depth:",
      {lr: (round(float(g.val_loss.min()), 4), round(float(g.val_loss.iloc[-1]), 4)) for lr, g in cur[cur.depth == DEPTH].groupby("lr")})

fig, axes = plt.subplots(1, 3, figsize=(17, 4.7), gridspec_kw={"wspace": 0.3})
for j, lr in enumerate(RATES):
    g_ = cur[(cur.lr == lr) & (cur.depth == DEPTH)]
    axes[0].plot(g_.trees, g_.val_loss, color=C[j], lw=2, label=f"learning rate {lr}"); axes[0].plot(g_.trees, g_.train_loss, color=C[j], lw=1, ls="--")
    axes[2].plot(g_.trees, g_.val_error * 100, color=C[j], lw=0.8, alpha=0.35); axes[2].plot(g_.trees, g_.val_error_smooth * 100, color=C[j], lw=2, label=f"learning rate {lr}")
for j, d in enumerate(DEPTHS):
    g_ = cur[(cur.lr == LR) & (cur.depth == d)]
    axes[1].plot(g_.trees, g_.val_loss, color=C[j + 4], lw=2, label=f"depth {d}"); axes[1].plot(g_.trees, g_.train_loss, color=C[j + 4], lw=1, ls="--")
for ax, t in zip(axes, [f"Four learning rates, depth {DEPTH}\n(solid: validation, dashed: training)",
                        f"Four depths, learning rate {LR}\n(solid: validation, dashed: training)", f"Validation error, depth {DEPTH}\n(faint: each tree count, bold: smoothed over 11)"]):
    ax.set(xscale="log", xlabel="trees in the sum", title=t); ax.title.set_fontsize(10.5)
axes[0].set_ylabel("log loss"); axes[1].set_ylabel("log loss"); axes[2].set_ylabel("validation error (%), both groups weighted equally")
lo = cur.val_loss.min(); axes[0].set_ylim(lo - 0.08, 0.72); axes[1].set_ylim(lo - 0.08, 0.72)
for ax in axes[:2]: ax.scatter([NT], [bst.val_loss], s=55, color="#0b0b0b", zorder=5)
axes[0].annotate(f"chosen: {NT} trees", (NT, bst.val_loss), textcoords="offset points", xytext=(8, -16), fontsize=8.5)
axes[2].scatter([NT], [bst.val_error_smooth * 100], s=55, color="#0b0b0b", zorder=5); axes[2].annotate(f"chosen: {NT} trees", (NT, bst.val_error_smooth * 100), textcoords="offset points", xytext=(8, -16), fontsize=8.5)
axes[0].legend(frameon=False, fontsize=8.5, loc="lower left"); axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
save(fig, "f64_gb_trees_added")

# %%
# the sum by hand, to see what each tree is fitted to. Start from the log odds of the weighted share who broke; after every round take
# y minus the current probability for each person (the negative gradient of the log loss), fit a small tree to those numbers, give each
# leaf one value and add a fraction of it. The same settings in scikit-learn should give the same ranking of the test people
def boost_by_hand(X_, y_, w, rounds, lr, depth):
    p0 = np.average(y_, weights=w); F = np.full(len(y_), np.log(p0 / (1 - p0))); made = []; left = []
    for r in range(rounds):
        p = sig(F); res = y_ - p
        left.append((r, np.average(np.abs(res), weights=w), np.average(-(y_ * np.log(p) + (1 - y_) * np.log(1 - p)), weights=w)))
        t = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(X_, res, sample_weight=w)
        leaf = t.apply(X_); val = np.zeros(t.tree_.node_count)
        for l in np.unique(leaf):
            m = leaf == l; val[l] = (w[m] * res[m]).sum() / (w[m] * p[m] * (1 - p[m])).sum()
        F = F + lr * val[leaf]; made.append((t, val))
    return np.log(p0 / (1 - p0)), made, pd.DataFrame(left, columns=["round", "mean_abs_residual", "loss"])
HAND = min(NT, 300)
t0 = time.time(); f0, made, left = boost_by_hand(Xtr.to_numpy(), ytr.to_numpy(), wtr, HAND, LR, DEPTH)
d_hand = f0 + sum(LR * val[t.apply(Xte.to_numpy())] for t, val in made)
ref = GradientBoostingClassifier(n_estimators=HAND, learning_rate=LR, max_depth=DEPTH, random_state=SEED).fit(Xtr, ytr, sample_weight=wtr)
d_ref = ref.decision_function(Xte)
print(f"{HAND} rounds by hand in {time.time() - t0:.0f} s | test AUC {roc_auc_score(yte, d_hand):.4f} against scikit-learn's {roc_auc_score(yte, d_ref):.4f}, "
      f"correlation of the two scores {np.corrcoef(d_hand, d_ref)[0, 1]:.6f}, largest difference {np.abs(d_hand - d_ref).max():.4f}")
print(left.iloc[sorted({i for i in [0, 1, 2, 4, 9, 24, 49, 99] if i < HAND} | {HAND - 1})].round(4).to_string(index=False))
names = np.asarray(X.columns)
first = pd.DataFrame([{"round": r + 1, "first question": names[t.tree_.feature[0]], "threshold": round(float(t.tree_.threshold[0]), 3),
                       "leaf values": ", ".join(f"{v:+.2f}" for v in val[t.tree_.children_left == -1])} for r, (t, val) in enumerate(made[:6])])
print(first.to_string(index=False))
top5 = np.argsort(-d_hand)[: len(d_hand) // 20]; one = Xte.index[[i for i in top5 if yte.iloc[i] == 1][-1]]; x1 = Xte.loc[[one]].to_numpy()      # someone who broke, at the edge of the top 5%
path = f0 + np.cumsum([LR * val[t.apply(x1)[0]] for t, val in made])
print(f"one test person (uid {one}, broke {int(yte.loc[one])}): score {f0:+.3f} before any tree, {path[0]:+.3f} after 1, {path[min(9, HAND - 1)]:+.3f} after {min(10, HAND)}, {path[-1]:+.3f} after {HAND}")
pd.DataFrame({"round": np.arange(1, HAND + 1), "score": path}).to_csv(SAMPLE / "gb_one_person_sum.csv", index=False)

# %%
# the chosen settings are fixed, the model is refitted on all development people and scored once on the test people, beside the committee
# of notebook 09 (refitted here with its logged settings so both score the same people) and the Part 3 trees. AUC differences get 95%
# intervals from 1,000 bootstrap samples of test people, paired
ada_log = json.loads((LOGS / "part4_adaboost_log.json").read_text())["chosen"]
gb = GradientBoostingClassifier(n_estimators=NT, learning_rate=LR, max_depth=DEPTH, random_state=SEED).fit(Xdev, ydev, sample_weight=wdev)
gb_tr = GradientBoostingClassifier(n_estimators=NT, learning_rate=LR, max_depth=DEPTH, random_state=SEED).fit(Xtr, ytr, sample_weight=wtr)
ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1, random_state=SEED), n_estimators=ada_log["rounds"], learning_rate=ada_log["learning_rate"],
                         random_state=SEED).fit(Xdev, ydev, sample_weight=wdev)
s_gb, s_ada = gb.decision_function(Xte), ada.decision_function(Xte)
yv = yte.to_numpy(); assert (fm.y.to_numpy() == yv).all()
print(f"AdaBoost refitted: test AUC {roc_auc_score(yv, s_ada):.4f}, accuracy {accuracy_score(yv, s_ada > 0):.4f} (notebook 09: 0.645, 0.645)")
print(f"gradient boosting fitted on the training part only: test AUC {roc_auc_score(yv, gb_tr.decision_function(Xte)):.4f}")
SC = {"gradient boosting": s_gb, "AdaBoost, stumps": s_ada, "tree 1, depth 2": trees["tree 1, depth 2"].to_numpy(), "tree 2, tuned": trees["tree 2, tuned"].to_numpy(),
      "tree 3, grown fully": trees["tree 3, grown fully"].to_numpy(), "TabPFN-3.5 (Part 3 check)": fm.p.to_numpy()}
THR = {"gradient boosting": 0.0, "AdaBoost, stumps": 0.0, "TabPFN-3.5 (Part 3 check)": ydev.mean()}            # the trees decide at 0.5 with balanced classes
rng = np.random.default_rng(SEED); bi = [rng.integers(0, len(yv), len(yv)) for _ in range(1000)]
rows_t = {}
for nm, s in SC.items():
    pr = s > THR.get(nm, 0.5)
    d = np.array([roc_auc_score(yv[b], s_gb[b]) - roc_auc_score(yv[b], s[b]) for b in bi]) if nm != "gradient boosting" else None
    rows_t[nm] = {"accuracy": accuracy_score(yv, pr), "balanced accuracy": balanced_accuracy_score(yv, pr), "AUC": roc_auc_score(yv, s),
                  "gradient boosting minus this, AUC": np.nan if d is None else roc_auc_score(yv, s_gb) - roc_auc_score(yv, s),
                  "95% interval": "" if d is None else f"{np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}"}
ttab = pd.DataFrame(rows_t).T; print(ttab.to_string()); print(f"always 'held': accuracy {1 - yv.mean():.3f}")
CM = {nm: confusion_matrix(yv, SC[nm] > THR.get(nm, 0.5)) for nm in ["gradient boosting", "AdaBoost, stumps"]}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
for ax, nm in zip(axes, CM):
    cm = CM[nm]; ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3); ax.grid(False)
    for (r, c_), v in np.ndenumerate(cm): ax.text(c_, r, f"{v:,}\n{v / cm[r].sum():.0%} of row", ha="center", va="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["held", "broke"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["held", "broke"]); ax.set_xlabel("predicted")
    ax.set_title(f"{nm}\naccuracy {rows_t[nm]['accuracy']:.1%}, balanced {rows_t[nm]['balanced accuracy']:.1%}, AUC {rows_t[nm]['AUC']:.3f}", fontsize=10)
axes[0].set_ylabel("actual"); axes[1].set_yticklabels([])
save(fig, "f65_gb_confusion")
print("confusion (tn, fp, fn, tp):", {nm: cm.ravel().tolist() for nm, cm in CM.items()})
k20 = int(0.2 * len(yv)); print("checking the 20% highest-risk test people finds:", {nm: round(float(yv[np.argsort(-SC[nm])[:k20]].sum() / yv.sum()), 3) for nm in ["gradient boosting", "AdaBoost, stumps"]})
fifths = ["least regular", "2nd", "3rd", "4th", "most regular"]; fifth_te = pd.qcut(Xte.regularity, 5, labels=fifths)
auc_f = pd.DataFrame({nm: {f_: roc_auc_score(yv[(fifth_te == f_).to_numpy()], SC[nm][(fifth_te == f_).to_numpy()]) for f_ in fifths} for nm in ["gradient boosting", "AdaBoost, stumps"]})
print("AUC within regularity fifths:"); print(auc_f.round(3).to_string())
pd.DataFrame({"y": yv, "gradient boosting": s_gb, "AdaBoost, stumps": s_ada}, index=Xte.index).to_parquet(PROC / "part5_gb_test_scores.parquet")

# %%
# what the sum has learned. Its scores were fitted with both groups weighted equally, so they are shifted back to the real share who broke
# (19%) and checked against the test people by tenths. Then the shape of the risk along the two inputs every model has leaned on,
# regularity and commute: the average predicted risk when everyone is given the same value of that input (partial dependence)
from sklearn.inspection import partial_dependence
PI = float(ydev.mean())
def risk(d): p = sig(d); return p * PI / (p * PI + (1 - p) * (1 - PI))
r_te = risk(s_gb); dec = pd.qcut(r_te, 10, labels=False)
cal = pd.DataFrame({"predicted": pd.Series(r_te).groupby(dec).mean(), "broke": pd.Series(yv).groupby(dec).mean(), "people": pd.Series(yv).groupby(dec).size()})
print("predicted risk against the share who broke, test people by tenths of predicted risk:"); print(cal.round(3).to_string())
imp = pd.Series(gb.feature_importances_, index=names).sort_values(ascending=False)
vote = pd.Series(ada.estimator_weights_[:len(ada.estimators_)], index=[names[e.tree_.feature[0]] for e in ada.estimators_]).groupby(level=0).sum(); vote = vote / vote.sum()
cmpf = pd.DataFrame({"gradient boosting, importance": imp, "AdaBoost, share of the vote": vote}).fillna(0)
print(cmpf.sort_values("gradient boosting, importance", ascending=False).head(12).round(3).to_string()); print(f"features used: {(imp > 0).sum()} of {len(imp)}")
sub = Xdev.sample(4000, random_state=SEED)
KM = [0, 0.5, 0.71, 1, 1.41, 2, 3, 5, 8, 12, 20, 35]                        # commute is measured between square centres, so it moves in steps
def pd1(f):
    r = partial_dependence(gb, sub, [f], kind="individual", grid_resolution=40, percentiles=(0.02, 0.98), response_method="decision_function",
                           custom_values={"commute_km": KM} if f == "commute_km" else None)
    return r["grid_values"][0], risk(r["individual"][0]).mean(axis=0)
PD = {f: pd1(f) for f in ["regularity", "commute_km", "home_share", "cells_per_day"]}
r2 = partial_dependence(gb, sub, ["regularity", "commute_km"], kind="individual", grid_resolution=24, percentiles=(0.02, 0.98), response_method="decision_function",
                        custom_values={"commute_km": KM})
gx, gy = r2["grid_values"]; Z = risk(r2["individual"][0]).mean(axis=0)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.28})
for ax, f, lab in zip(axes[:2], ["regularity", "commute_km"], ["regularity of the ordinary weeks (0 to 1)", "distance from home to the daytime place (km)"]):
    g, v = PD[f]; ax.plot(g, v * 100, color=C[1], lw=2.4, label="predicted risk, everyone given this value")
    q = pd.qcut(Xte[f], 10, duplicates="drop"); a = pd.DataFrame({"x": Xte[f].to_numpy(), "y": yv}).groupby(q.to_numpy(), observed=True).agg(x=("x", "median"), y=("y", "mean"))
    ax.scatter(a.x, a.y * 100, s=28, color="#52514e", zorder=4, label="share who broke, test people by tenths")
    ax.axhline(PI * 100, color="#898781", lw=1, ls="--"); ax.set(xlabel=lab, ylabel="broke (%)", title=f"Risk along {f.replace('_km', '')}"); ax.legend(frameon=False, fontsize=8.5)
    if f == "commute_km": ax.set_xscale("symlog", linthresh=0.5); ax.set_xticks([0, 0.5, 1, 2, 5, 10, 35]); ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "35"])
im = axes[2].pcolormesh(gx, np.arange(len(gy)), Z.T * 100, cmap="OrRd", shading="nearest"); axes[2].grid(False)
axes[2].set_yticks(np.arange(len(gy))); axes[2].set_yticklabels([f"{v:g}" for v in gy], fontsize=8)
axes[2].set(xlabel="regularity", ylabel="commute (km)", title="Risk by regularity and commute together"); fig.colorbar(im, ax=axes[2], label="predicted risk (%)")
save(fig, "f66_gb_shape_of_risk")
print("risk along regularity:", {round(float(a), 2): round(float(b), 3) for a, b in zip(PD["regularity"][0][::6], PD["regularity"][1][::6])})
print("risk along commute (km):", {float(a): round(float(b), 3) for a, b in zip(*PD["commute_km"])})
print(f"corners of the two-way surface: irregular and no commute {Z[0, 0]:.3f}, irregular and long commute {Z[0, -1]:.3f}, regular and no commute {Z[-1, 0]:.3f}, regular and long commute {Z[-1, -1]:.3f}")

# %%
# the second use: how far a routine bends, asked again with boosted trees. Notebook 08 predicted the share of the second emergency week
# spent away from home from the habit, the first emergency days and a few traits, with a straight-line model. Here the same inputs go to
# a sum of regression trees, where each tree is fitted to the plain residuals (actual minus predicted so far). If the right update were
# far from a straight line, for example trusting the fresh days of regular people more, the trees would find it and the error would fall
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
E = pd.read_parquet(PROC / "regression_people.parquet").xs("emergency")
TRAITS = ["regularity", "commute_km", "rg_km", "records_per_day"] + [c for c in E.columns if c.startswith("kind: ")]
e_tr, e_va, e_dev, e_te = E.index.isin(tr_ids), E.index.isin(va_ids), (E.split == "dev").to_numpy(), (E.split == "eval").to_numpy()
print(f"regression people: training {e_tr.sum():,}, validation {e_va.sum():,}, test {e_te.sum():,}")
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)) * 100)
cols3 = ["habit", "fresh_3"] + TRAITS
def reg_curve(lr, depth):
    m = GradientBoostingRegressor(n_estimators=800, learning_rate=lr, max_depth=depth, random_state=SEED).fit(E.loc[e_tr, cols3], E.week[e_tr])
    return [(lr, depth, r, rmse(E.week[e_va], p)) for r, p in enumerate(m.staged_predict(E.loc[e_va, cols3]), 1) if r % 10 == 0 or r < 10]
rc = pd.DataFrame([r for o in Parallel(n_jobs=12)(delayed(reg_curve)(lr, d) for lr in [0.02, 0.05, 0.1] for d in [1, 2, 3, 4]) for r in o], columns=["lr", "depth", "trees", "val_rmse"])
rb = rc.loc[rc.val_rmse.idxmin()]; RLR, RD, RN = float(rb.lr), int(rb.depth), int(rb.trees)
lin_va = rmse(E.week[e_va], make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(E.loc[e_tr, cols3], E.week[e_tr]).predict(E.loc[e_va, cols3]))
print(rc.loc[rc.groupby(["lr", "depth"]).val_rmse.idxmin()].round(3).to_string(index=False))
print(f"chosen for the regression: learning rate {RLR}, depth {RD}, {RN} trees, validation RMSE {rb.val_rmse:.3f} points (the straight-line model on the same people: {lin_va:.3f})")
def by_days(k):
    ck = ["habit", f"fresh_{k}"] + TRAITS; cx = ck + [f"fresh_share_{k}", f"seen_days_{k}"]
    lin = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(E.loc[e_dev, ck], E.week[e_dev])
    two = LinearRegression().fit(E.loc[e_dev, ["habit", f"fresh_{k}"]], E.week[e_dev])
    g1 = GradientBoostingRegressor(n_estimators=RN, learning_rate=RLR, max_depth=RD, random_state=SEED).fit(E.loc[e_dev, ck], E.week[e_dev])
    g2 = GradientBoostingRegressor(n_estimators=RN, learning_rate=RLR, max_depth=RD, random_state=SEED).fit(E.loc[e_dev, cx].fillna(-1), E.week[e_dev])
    med = E.loc[e_dev, cx].median(); lin2 = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(E.loc[e_dev, cx].fillna(med), E.week[e_dev])
    row = {"fresh days": k, "habit alone": rmse(E.week[e_te], E.habit[e_te]), "straight line, habit and fresh days": rmse(E.week[e_te], two.predict(E.loc[e_te, ["habit", f"fresh_{k}"]])),
           "straight line with traits": rmse(E.week[e_te], lin.predict(E.loc[e_te, ck])), "boosted trees, same inputs": rmse(E.week[e_te], g1.predict(E.loc[e_te, ck])),
           "straight line, plus days seen": rmse(E.week[e_te], lin2.predict(E.loc[e_te, cx].fillna(med))), "boosted trees, plus days seen": rmse(E.week[e_te], g2.predict(E.loc[e_te, cx].fillna(-1)))}
    return row, g1, lin
fits = Parallel(n_jobs=5)(delayed(by_days)(k) for k in [1, 2, 3, 5, 7]); rows_k = [f[0] for f in fits]
g3, lin3 = fits[2][1], fits[2][2]; p_lin3, p_gb3 = lin3.predict(E.loc[e_te, cols3]), g3.predict(E.loc[e_te, cols3])
rk = pd.DataFrame(rows_k).set_index("fresh days"); print("test RMSE in points of the day, by number of fresh emergency days:"); print(rk.round(2).to_string())
db = np.array([rmse(E.week[e_te].to_numpy()[b], p_gb3[b]) - rmse(E.week[e_te].to_numpy()[b], p_lin3[b]) for b in [rng.integers(0, e_te.sum(), e_te.sum()) for _ in range(1000)]])
print(f"after three days, boosted trees minus the straight line: {rk.loc[3, 'boosted trees, same inputs'] - rk.loc[3, 'straight line with traits']:+.3f} points (95% {np.percentile(db, 2.5):+.3f} to {np.percentile(db, 97.5):+.3f})")
subE = E.loc[e_dev, cols3].sample(4000, random_state=SEED); grid = np.linspace(-0.35, 0.35, 29)
def slope_for(mask):
    S_ = subE[mask.to_numpy()]; out = []
    for v in grid: T_ = S_.copy(); T_["fresh_3"] = v; out.append(g3.predict(T_).mean())
    return np.array(out)
reg5 = pd.qcut(subE.regularity, 5, labels=fifths)
curves = {f_: slope_for(reg5 == f_) for f_ in [fifths[0], fifths[2], fifths[4]]}
slopes = {f_: float(np.polyfit(grid[(grid > -0.2) & (grid < 0.2)], c_[(grid > -0.2) & (grid < 0.2)], 1)[0]) for f_, c_ in curves.items()}
print("weight the boosted model puts on the first three days (slope between -0.2 and +0.2), by regularity:", {k_: round(v, 3) for k_, v in slopes.items()},
      "| straight line:", round(float(lin3.named_steps['ridge'].coef_[1] / lin3.named_steps['standardscaler'].scale_[1]), 3))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"wspace": 0.24})
ax = axes[0]; ks = rk.index.to_numpy()
ax.plot(ks, rk["habit alone"], color="#898781", lw=1.6, ls="--", label="habit alone, never updated")
ax.plot(ks, rk["straight line with traits"], color=C[0], lw=2.2, marker="o", label="straight line (notebook 08)")
ax.plot(ks, rk["boosted trees, same inputs"], color=C[1], lw=2.2, marker="o", label="boosted trees, same inputs")
ax.plot(ks, rk["straight line, plus days seen"], color=C[0], lw=1.4, ls=":", marker="o", ms=3, label="straight line, plus how many of those days were seen")
ax.plot(ks, rk["boosted trees, plus days seen"], color=C[1], lw=1.4, ls=":", marker="o", ms=3, label="boosted trees, plus how many of those days were seen")
ax.set(xlabel="fresh emergency days the agent has seen", ylabel="test RMSE (points of the day)", title="Each update rule on the second emergency week"); ax.set_xticks(ks); ax.legend(frameon=False, fontsize=8.5)
ax = axes[1]
for (f_, c_), col in zip(curves.items(), [C[4], C[6], C[2]]): ax.plot(grid * 100, c_ * 100, color=col, lw=2.2, label=f"{f_} fifth (slope {slopes[f_]:.2f})")
ax.set(xlabel="first three days minus the habit (points of the day away from home)", ylabel="predicted share of days 67-74 away (%)", title="What the boosted trees do with the first days"); ax.legend(frameon=False, fontsize=8.5)
save(fig, "f67_gb_repair")

# %%
# outputs: every number of this notebook in one log (the people and features are the published who_breaks_sample.csv of Part 3)
log = {"people": {"training": len(Xtr), "validation": len(Xva), "development": len(Xdev), "test": len(Xte), "features": X.shape[1],
                  "broke": {"training": round(float(ytr.mean()), 4), "validation": round(float(yva.mean()), 4), "test": round(float(yte.mean()), 4)}},
       "chosen": {"rule": "lowest validation error, smoothed over 11 tree counts", "learning_rate": LR, "depth": DEPTH, "trees": NT, "val_loss": round(float(bst.val_loss), 4), "val_error": round(float(bst.val_error), 4), "val_error_smooth": round(float(bst.val_error_smooth), 4),
                  "lowest_loss": {"learning_rate": float(lb.lr), "depth": int(lb.depth), "trees": int(lb.trees), "val_loss": round(float(lb.val_loss), 4), "val_error": round(float(lb.val_error), 4)},
                  "val_error_plain": round(float(bst.val_error_plain), 4), "val_auc": round(float(bst.val_auc), 4)},
       "best_per_setting": best_each.round(4).to_dict(orient="records"),
       "val_loss_last_tree": {f"{lr}/{d}": round(float(g.val_loss.iloc[-1]), 4) for (lr, d), g in cur.groupby(["lr", "depth"])},
       "by_hand": {"rounds": HAND, "auc": round(float(roc_auc_score(yte, d_hand)), 4), "sklearn_auc": round(float(roc_auc_score(yte, d_ref)), 4),
                   "correlation": round(float(np.corrcoef(d_hand, d_ref)[0, 1]), 6), "left": left.iloc[sorted({i for i in [0, 1, 2, 4, 9, 24, 49, 99] if i < HAND} | {HAND - 1})].round(4).to_dict(orient="records"),
                   "first_trees": first.to_dict(orient="records"), "one_person": {"uid": int(one), "broke": int(yte.loc[one]), "start": round(float(f0), 4), "after_1": round(float(path[0]), 4), "after_10": round(float(path[min(9, HAND - 1)]), 4), "after_all": round(float(path[-1]), 4)}},
       "test": ttab.to_dict(), "training_part_only_auc": round(float(roc_auc_score(yv, gb_tr.decision_function(Xte))), 4),
       "confusion_tn_fp_fn_tp": {nm: cm.ravel().tolist() for nm, cm in CM.items()}, "auc_by_fifth": auc_f.round(4).to_dict(),
       "top20": {nm: round(float(yv[np.argsort(-SC[nm])[:k20]].sum() / yv.sum()), 4) for nm in ["gradient boosting", "AdaBoost, stumps"]},
       "calibration": cal.round(4).to_dict(orient="records"), "importance": imp.round(4).to_dict(), "adaboost_vote": vote.round(4).to_dict(),
       "risk_along": {f: {"grid": np.round(g, 3).tolist(), "risk": np.round(v, 4).tolist()} for f, (g, v) in PD.items()},
       "risk_corners": {"irregular_no_commute": round(float(Z[0, 0]), 4), "irregular_long": round(float(Z[0, -1]), 4), "regular_no_commute": round(float(Z[-1, 0]), 4), "regular_long": round(float(Z[-1, -1]), 4)},
       "repair": {"chosen": {"learning_rate": RLR, "depth": RD, "trees": RN, "val_rmse": round(float(rb.val_rmse), 3), "linear_val_rmse": round(lin_va, 3)},
                  "test_rmse_by_days": rk.round(3).to_dict(), "boosted_minus_linear_3": [round(float(rk.loc[3, 'boosted trees, same inputs'] - rk.loc[3, 'straight line with traits']), 3), round(float(np.percentile(db, 2.5)), 3), round(float(np.percentile(db, 97.5)), 3)],
                  "slope_by_regularity": {k_: round(v, 4) for k_, v in slopes.items()}}}
(LOGS / "part5_gb_log.json").write_text(json.dumps(log, indent=2, default=str))
print(json.dumps(log["chosen"]), json.dumps(log["repair"]["chosen"]))
print(sorted(p.name for p in FIG.glob("f6[4-7]_*.png")) + sorted(p.name for p in FIG.glob("t2[4-7]_*.png")))
