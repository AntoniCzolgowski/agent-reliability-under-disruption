# %%
# notebook 14, agents forecast the places. Everything so far says where and how the city changed; a simulator has to say it before it
# happens. A ladder of forecasters, from plain habit to agents that replay their own days, Part 5's boosted trees and two pretrained
# foundation models, forecasts the daily visits of the 1,000 busiest cells for the emergency fortnight from the 60 ordinary days, and
# the same ladder forecasts an ordinary fortnight (days 45-59 from days 0-44) as the yardstick. Then each forecaster is told the first
# 1, 3 or 5 days of the fortnight and corrects itself. Kernel: Python (yjmob-gpu), about 10 minutes on one RTX PRO 6000
import os, json, time
from pathlib import Path
ROOT = Path("/projects/ancz7294/yjmob")
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".cache/huggingface")); os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(ROOT.parent / ".cache/tabpfn"))
os.environ["TABPFN_NO_BROWSER"] = "1"; os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"
cached = Path.home() / ".cache/tabpfn/auth_token"
if not os.environ.get("TABPFN_TOKEN") and cached.is_file(): os.environ["TABPFN_TOKEN"] = cached.read_text().strip()
import numpy as np, pandas as pd, matplotlib.pyplot as plt
try: import torch; DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError: DEVICE = "cpu"
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
REPO = Path("/projects/ancz7294/agent-reliability-under-disruption"); PROC = ROOT / "data/processed"; FIG, SAMPLE, LOGS = REPO / "site/src/assets/figures", REPO / "data/samples", REPO / "logs"
SEED = 20260917; rng = np.random.default_rng(SEED)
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

days = pd.read_parquet(PROC / "day_table.parquet").set_index("d").sort_index(); TYPE = np.where(days.holiday_like, 3, np.where(days.phase == 6, 1, np.where(days.phase == 0, 2, 0))); TY = 27
geo = pd.read_parquet(PROC / "cell_geo.parquet"); geo["c"] = (geo.x - 1) * 200 + geo.y - 1; geo = geo.set_index("c").sort_index()
hz = pd.read_parquet(PROC / "hot_zones.parquet").set_index("c")
an = pd.read_parquet(PROC / "yjmob_analysis.parquet", columns=["uid", "d", "t", "x", "y"]); an["c"] = (an.x.astype("int32") - 1) * 200 + an.y.astype("int32") - 1
pa = pd.read_parquet(PROC / "person_anchors.parquet"); NU = int(an.uid.max()) + 1; hx, hy = np.full(NU, -9), np.full(NU, -9); hx[pa.index], hy[pa.index] = pa.home // 256 - 1, pa.home % 256 - 1
def visits(a):                                                                # the visit of notebook 13: two half hours or more in a cell, outside the 3 by 3 cells around home
    v = a.groupby(["uid", "d", "c"], sort=False).t.size().rename("n").reset_index(); v = v[v.n >= 2]
    return v[np.maximum(np.abs(v.c // 200 - hx[v.uid]), np.abs(v.c % 200 - hy[v.uid])) > 1]
Vo = visits(an); M = np.zeros((40000, 75)); np.add.at(M, (Vo.c.to_numpy(), Vo.d.to_numpy()), 1)
ORD = np.array([d for d in range(60) if d != TY]); CELLS = np.argsort(-M[:, ORD].mean(1))[:1000]; Y = M[CELLS]
HOTB = [c for c in hz.index[hz.hot & (hz.expected >= 150)] if c in set(CELLS)]
print(f"{len(Vo):,} visits | the 1,000 busiest cells hold {Y[:, ORD].sum() / M[:, ORD].sum():.1%} of ordinary visits, {Y[:, ORD].mean(1).min():.1f} to {Y[:, ORD].mean(1).max():.0f} visits a day | busy hot cells among them: {len(HOTB)} | device {DEVICE}")
TESTS = {"ordinary fortnight": (44, np.arange(45, 60)), "emergency fortnight": (59, np.arange(60, 75))}
SCORE_DAYS = {k: v[1][5:] for k, v in TESTS.items()}                          # days 6-15 of each fortnight: every forecaster, told up to 5 days or none, is scored on the same 10 days
def score(P, test, rows=slice(None)):
    d = SCORE_DAYS[test]; A, F = Y[rows][:, d], P[rows][:, d - TESTS[test][1][0]]; return {"error (WAPE)": float(np.abs(F - A).sum() / A.sum()), "bias": float(F.sum() / A.sum() - 1),
            "log error": float(np.abs(np.log1p(F) - np.log1p(A)).mean())}

# %%
# rung 1, habit. A cell's visits on a kind of day (workday, Saturday, Sunday, weekday holiday) are the mean over the history, all of it or
# the last four weeks. Rung 2, agents: every person replays one of their own past days of the same kind, drawn at random, and the visits are
# counted from the replayed paths, once and as the mean of 20 runs. The agents' paths of three emergency days are kept for the map
def habit(origin, target, recent=None):
    hist = np.array([d for d in range(origin + 1) if d != TY and (recent is None or d > origin - recent)]); P = np.zeros((len(CELLS), len(target)))
    for j, d in enumerate(target):
        same = hist[TYPE[hist] == TYPE[d]]; same = same if len(same) else np.array([e for e in range(origin + 1) if e != TY and TYPE[e] == TYPE[d]]); P[:, j] = Y[:, same].mean(1)
    return P
PRED = {t: {} for t in TESTS}
for t, (o, tg) in TESTS.items(): PRED[t]["habit, all past days"] = habit(o, tg); PRED[t]["habit, last four weeks"] = habit(o, tg, 28)
pos = -np.ones(40000, int); pos[CELLS] = np.arange(len(CELLS))
pdays = an.groupby(["uid", "d"]).size().reset_index()[["uid", "d"]]
def agents(origin, target, runs=20, keep_days=()):
    # every person seen in the history replays one past day of the same kind, drawn at random from all such days of the history; on a drawn day
    # when the person left no record, the agent makes no visits, so agents are absent as often as the people were
    hdays = np.array([d for d in range(origin + 1) if d != TY]); people = np.sort(pdays[pdays.d <= origin].uid.unique())
    vi = Vo[(Vo.d <= origin) & (pos[Vo.c.to_numpy()] >= 0)]; key = vi.uid.to_numpy().astype(np.int64) * 75 + vi.d.to_numpy(); order = np.argsort(key, kind="stable"); key, cc = key[order], pos[vi.c.to_numpy()][order]
    P = np.zeros((runs, len(CELLS), len(target))); g = np.random.default_rng(SEED); kept = []
    for r in range(runs):
        for j, d in enumerate(target):
            dk = hdays[TYPE[hdays] == TYPE[d]]; pick = dk[(g.random(len(people)) * len(dk)).astype(int)]
            want = people.astype(np.int64) * 75 + pick; lo, hi = np.searchsorted(key, want, "left"), np.searchsorted(key, want, "right"); cnt = hi - lo
            idx = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt); P[r, :, j] = np.bincount(cc[idx], minlength=len(CELLS))
            if r == 0 and d in keep_days: kept.append(pd.DataFrame({"uid": people, "d": d, "source_day": pick}))
    return P, (pd.concat(kept) if kept else None)
t0 = time.time()
for t, (o, tg) in TESTS.items():
    P, kept = agents(o, tg, keep_days=(60, 65, 66) if t == "emergency fortnight" else ())
    PRED[t]["agents replaying their own days, one run"] = P[0]; PRED[t]["agents replaying their own days, mean of 20 runs"] = P.mean(0)
    if kept is not None: KEPT = kept
print(f"agents: {time.time() - t0:.0f} s for 2 x 20 runs of 15 days")
# the kept agent days become paths: each agent's half hours on the replayed day, beside the real people's own paths on the same emergency day
sample = rng.choice(an.uid.unique(), 4000, replace=False)
src_ = KEPT[KEPT.uid.isin(sample)]; ag = an.merge(src_.rename(columns={"d": "sim_day", "source_day": "d"}), on=["uid", "d"]); ag = ag.assign(layer="agent", d=ag.sim_day)[["layer", "uid", "d", "t", "x", "y"]]
real = an[an.uid.isin(sample) & an.d.isin([60, 65, 66])].assign(layer="real")[["layer", "uid", "d", "t", "x", "y"]]
paths = pd.concat([real, ag]); paths.to_parquet(PROC / "map_paths_emergency.parquet", index=False)
print(f"map paths: {paths.uid.nunique():,} people, {len(paths):,} half hours, real and agent layers for days 60, 65 and 66")

# %%
# rung 3, Part 5's boosted trees as one model for all cells. Training rows are made by standing at an earlier day of the history and
# forecasting 1 to 15 days ahead from what was known then; the trees learn how a cell's next days relate to its habit, its recent level
# and the kind of day. Gradient boosting (scikit-learn) and XGBoost get the same rows and settings tuned on the last training origin
def rows(origin, target, known):
    H_ = Y[:, [d for d in range(origin + 1) if d != TY]]; out = []
    allm = {k: habit(origin, [d for d in range(75) if TYPE[d] == k][:1])[:, 0] for k in range(4)}; rec = {k: habit(origin, [d for d in range(75) if TYPE[d] == k][:1], 28)[:, 0] for k in range(4)}
    last7 = Y[:, origin - 6:origin + 1].mean(1); lvl = H_.mean(1)
    for h, d in enumerate(target, 1):
        f = pd.DataFrame({"h": h, "kind": TYPE[d], "habit": np.log1p(allm[TYPE[d]]), "recent habit": np.log1p(rec[TYPE[d]]), "last 7 days": np.log1p(last7), "level": np.log1p(lvl),
                          "workday habit": np.log1p(allm[0]), "Sunday habit": np.log1p(allm[2]), "cell": np.arange(len(CELLS))})
        f["y"] = np.log1p(Y[:, d]) if known else np.nan; out.append(f)
    return pd.concat(out, ignore_index=True)
FEATS = ["h", "kind", "habit", "recent habit", "last 7 days", "level", "workday habit", "Sunday habit"]
def train_rows(last_origin):                                                  # origins every two days, targets inside the history and never on day 27
    R_ = []
    for o in range(27, last_origin - 1, 2):
        tg = np.array([d for d in range(o + 1, min(o + 16, last_origin + 1))]); r_ = rows(o, tg, True); r_["target_day"] = np.repeat(tg, len(CELLS)); R_.append(r_[r_.target_day != TY])
    return pd.concat(R_, ignore_index=True)
GB = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=SEED); XG = dict(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.9, reg_lambda=1.0, n_jobs=16, random_state=SEED)
t0 = time.time(); TREES = {}
for t, (o, tg) in TESTS.items():
    tr = train_rows(o); te = rows(o, tg, False)
    gbm = GradientBoostingRegressor(**GB).fit(tr[FEATS], tr.y); xgm = XGBRegressor(**XG).fit(tr[FEATS], tr.y)
    PRED[t]["gradient boosting"] = np.expm1(gbm.predict(te[FEATS])).clip(0).reshape(len(tg), len(CELLS)).T; PRED[t]["XGBoost"] = np.expm1(xgm.predict(te[FEATS])).clip(0).reshape(len(tg), len(CELLS)).T
    TREES[t] = {"training rows": len(tr), "gb importance": dict(zip(FEATS, np.round(gbm.feature_importances_, 3)))}
print(f"boosted trees: {time.time() - t0:.0f} s |", {t: v["training rows"] for t, v in TREES.items()}, "| what gradient boosting uses:", TREES["emergency fortnight"]["gb importance"])

# %%
# rung 4, pretrained models. Chronos-2 (Amazon, 2025) reads each cell's daily series and forecasts it zero-shot, once alone and once told
# the kind of each coming day; TabPFN-3.5 (Prior Labs, 2026) reads up to 10,000 of the boosted trees' training rows as examples and
# predicts the rest, with no training of its own
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
TS = pd.date_range("2000-01-01", periods=75, freq="D")                       # only an index: the forecasters are told the kind of day separately
long = pd.DataFrame({"id": np.repeat(np.arange(len(CELLS)), 75), "timestamp": np.tile(TS, len(CELLS)), "visits": Y.ravel(), "kind": np.tile(TYPE, len(CELLS)).astype(float)})
for k, nm in enumerate(["workday", "saturday", "sunday", "holiday"]): long[nm] = (long.kind == k).astype(float)
COV = ["workday", "saturday", "sunday", "holiday"]
def chronos(origin, target, told=0, cov=True):                               # told: how many days of the target window the model has seen
    last = origin + told; ctx = long[long.timestamp <= TS[last]][["id", "timestamp", "visits"] + (COV if cov else [])]; n = target[-1] - last
    fut = long[(long.timestamp > TS[last]) & (long.timestamp <= TS[target[-1]])][["id", "timestamp"] + COV] if cov else None
    pr = pipe.predict_df(ctx, future_df=fut, id_column="id", timestamp_column="timestamp", target="visits", prediction_length=n, quantile_levels=[0.5], batch_size=512)
    col = "0.5" if "0.5" in pr.columns else ("predictions" if "predictions" in pr.columns else 0.5)
    P = np.full((len(CELLS), len(target)), np.nan); P[:, told:] = pr.pivot(index="id", columns="timestamp", values=col).sort_index().to_numpy().clip(0); return P
t0 = time.time()
for t, (o, tg) in TESTS.items(): PRED[t]["Chronos-2, series alone"] = chronos(o, tg, cov=False); PRED[t]["Chronos-2, told the kind of day"] = chronos(o, tg)
print(f"Chronos-2: {time.time() - t0:.0f} s")
try:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    t0 = time.time()
    for t, (o, tg) in TESTS.items():
        tr = train_rows(o).sample(10000, random_state=SEED); te = rows(o, tg, False)
        pfn = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, device=DEVICE, n_estimators=8, random_state=SEED, ignore_pretraining_limits=True).fit(tr[FEATS], tr.y)
        PRED[t]["TabPFN-3.5"] = np.expm1(np.concatenate([pfn.predict(te[FEATS].iloc[i:i + 5000]) for i in range(0, len(te), 5000)])).clip(0).reshape(len(tg), len(CELLS)).T
    print(f"TabPFN-3.5: {time.time() - t0:.0f} s")
except Exception as e: print(f"TabPFN-3.5 skipped: {type(e).__name__}: {str(e)[:600]}")

# %%
# the ladder on the two fortnights, scored on days 6-15 of each, with nothing told
LAD = pd.DataFrame({(t, m): score(P, t) for t in TESTS for m, P in PRED[t].items()}).T
lad = LAD["error (WAPE)"].unstack(0)[list(TESTS)]; lad["emergency minus ordinary"] = lad["emergency fortnight"] - lad["ordinary fortnight"]
lad["bias, emergency"] = LAD["bias"].unstack(0)["emergency fortnight"]; lad["error, busy hot cells"] = [score(PRED["emergency fortnight"][m], "emergency fortnight", [list(CELLS).index(c) for c in HOTB])["error (WAPE)"] for m in lad.index]
lad = lad.sort_values("ordinary fortnight"); print(lad.round(3).to_string())
best_o, best_e = lad["ordinary fortnight"].idxmin(), lad["emergency fortnight"].idxmin(); print(f"best on the ordinary fortnight: {best_o}; on the emergency fortnight: {best_e}")

# %%
# repair. Each forecaster is told the first k days of the fortnight. Habit, agents and the trees are corrected by a ratio of what was seen to
# what they had forecast for those days: one ratio for the whole city, or one per cell pulled toward the city's by a prior worth kappa
# visits (kappa chosen on the ordinary fortnight). Chronos-2 simply reads the k days as more history
def repaired(P, test, k, kappa=None):
    tg = TESTS[test][1]; A, F = Y[:, tg[:k]].sum(1), P[:, :k].sum(1); city = A.sum() / F.sum()
    r = np.full(len(CELLS), city) if kappa is None else (A + kappa * city) / (F + kappa); return P * r[:, None]
KAPPAS = [5, 10, 20, 40, 80, 160, 320]; base_models = [m for m in PRED["ordinary fortnight"] if not m.startswith("Chronos")]
kap = {m: min(KAPPAS, key=lambda kp: np.mean([score(repaired(PRED["ordinary fortnight"][m], "ordinary fortnight", k, kp), "ordinary fortnight")["error (WAPE)"] for k in (1, 3, 5)])) for m in base_models}
REP = []
for t in TESTS:
    for k in (0, 1, 3, 5):
        for m in base_models:
            P = PRED[t][m]
            REP.append({"test": t, "told": k, "forecaster": m, "correction": "none", **score(P, t)}) if k == 0 else None
            if k > 0:
                REP.append({"test": t, "told": k, "forecaster": m, "correction": "city ratio", **score(repaired(P, t, k), t)})
                REP.append({"test": t, "told": k, "forecaster": m, "correction": f"cell ratio", **score(repaired(P, t, k, kap[m]), t)})
        for cov, nm in [(True, "Chronos-2, told the kind of day"), (False, "Chronos-2, series alone")]:
            P = PRED[t][nm] if k == 0 else chronos(TESTS[t][0], TESTS[t][1], k, cov); REP.append({"test": t, "told": k, "forecaster": nm, "correction": "none" if k == 0 else "reads the days", **score(P, t)})
REP = pd.DataFrame(REP); print("cell-ratio prior chosen on the ordinary fortnight (visits):", kap)
best_rep = REP.loc[REP.groupby(["test", "told"])["error (WAPE)"].idxmin()][["test", "told", "forecaster", "correction", "error (WAPE)", "bias"]]; print(best_rep.round(3).to_string(index=False))
piv = REP[REP.correction.isin(["none", "cell ratio", "reads the days"])].pivot_table(index=["forecaster"], columns=["test", "told"], values="error (WAPE)").round(3); print(piv.to_string())
# the hot cells: once a forecaster has seen 3 days, does it know which cells changed?
def own_change(P, test, k):
    tg = TESTS[test][1]; d = SCORE_DAYS[test]; F, A = P[:, d - tg[0]].sum(1), Y[:, d].sum(1); h = habit(TESTS[test][0], tg)[:, d - tg[0]].sum(1); return np.log((F + 2) / (h + 2)), np.log((A + 2) / (h + 2))
HOTC = {}
for m in ["habit, last four weeks", "gradient boosting", "XGBoost"]:
    for k in (0, 3, 5):
        f_, a_ = own_change(repaired(PRED["emergency fortnight"][m], "emergency fortnight", k, kap[m]) if k else PRED["emergency fortnight"][m], "emergency fortnight", k); HOTC[(m, k)] = float(np.corrcoef(f_, a_)[0, 1]) if np.std(f_) > 0 else 0.0
for k in (0, 3, 5):
    P = PRED["emergency fortnight"]["Chronos-2, told the kind of day"] if k == 0 else chronos(59, TESTS["emergency fortnight"][1], k); f_, a_ = own_change(np.nan_to_num(P), "emergency fortnight", k); HOTC[("Chronos-2, told the kind of day", k)] = float(np.corrcoef(f_, a_)[0, 1])
print("correlation of each cell's forecast change with its real change over days 6-15 (busy cells):", {f"{m}, told {k}": round(v, 3) for (m, k), v in HOTC.items()})

# %%
# figures and a table: the ladder with nothing told, the repair curves, and the busy hot cells day by day
CORE = ["habit, all past days", "agents replaying their own days, mean of 20 runs", "gradient boosting", "XGBoost", "TabPFN-3.5", "Chronos-2, series alone", "Chronos-2, told the kind of day"]
CORE = [m for m in CORE if m in PRED["emergency fortnight"]]; COLS = dict(zip(CORE, ["#7d838c", C[2], C[1], C[7], C[4], C[6], C[0]]))
fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), gridspec_kw={"width_ratios": [1.15, 1, 1.1], "wspace": 0.32})
ax = axes[0]; yy = np.arange(len(CORE))[::-1]
ax.barh(yy + 0.2, [lad.loc[m, "ordinary fortnight"] * 100 for m in CORE], 0.38, color="#c3c2b7", label="ordinary fortnight (days 45-59)")
ax.barh(yy - 0.2, [lad.loc[m, "emergency fortnight"] * 100 for m in CORE], 0.38, color=[COLS[m] for m in CORE], label="emergency fortnight (days 60-74)")
for y_, m in zip(yy, CORE): ax.text(lad.loc[m, "emergency fortnight"] * 100 + 0.6, y_ - 0.2, f"{lad.loc[m, 'emergency fortnight']:.0%} (bias {lad.loc[m, 'bias, emergency']:+.0%})", va="center", fontsize=8, color="#52514e")
ax.set_yticks(yy); ax.set_yticklabels([m.replace("agents replaying their own days, mean of 20 runs", "agents replaying own days (20 runs)") for m in CORE], fontsize=9); ax.yaxis.grid(False)
ax.set(xlabel="error: absolute misses over real visits, days 6-15 of the fortnight (%)", xlim=(0, max(lad.loc[CORE, "emergency fortnight"]) * 100 + 14)); ax.legend(frameon=False, fontsize=8.5, loc="upper right"); ax.set_title("Nothing told: every forecaster misses the emergency", fontsize=11)
ax = axes[1]; SHOW = [("habit, all past days", "cell ratio"), ("agents replaying their own days, mean of 20 runs", "cell ratio"), ("XGBoost", "cell ratio"), ("Chronos-2, told the kind of day", "reads the days")]
for m, corr in SHOW:
    if m not in COLS: continue
    for t, ls in [("emergency fortnight", "-"), ("ordinary fortnight", ":")]:
        r_ = REP[(REP.test == t) & (REP.forecaster == m) & REP.correction.isin(["none", corr])].sort_values("told"); ax.plot(r_.told, r_["error (WAPE)"] * 100, ls, color=COLS[m], marker="o", ms=4, lw=2 if ls == "-" else 1.3, label=f"{m.split(',')[0]}" if t == "emergency fortnight" else None)
ax.set_xticks([0, 1, 3, 5]); ax.set(xlabel="days of the fortnight already seen", ylabel="error on days 6-15 (%)"); ax.legend(frameon=False, fontsize=8.5); ax.set_title("Told a few days, they recover\n(solid: emergency, dotted: ordinary fortnight)", fontsize=11)
ax = axes[2]; ih = [list(CELLS).index(c) for c in HOTB]; tg = TESTS["emergency fortnight"][1]
ax.plot(tg, Y[ih][:, tg].sum(0), color="#0b0b0b", lw=2.6, label="real visits")
for m in ["habit, all past days", "XGBoost", "Chronos-2, told the kind of day"]:
    if m in PRED["emergency fortnight"]: ax.plot(tg, PRED["emergency fortnight"][m][ih].sum(0), color=COLS[m], lw=1.6, label=m)
ax.plot(tg[3:], repaired(PRED["emergency fortnight"]["habit, all past days"], "emergency fortnight", 3, kap["habit, all past days"])[ih][:, 3:].sum(0), color="#7d838c", ls="--", lw=1.8, label="habit, corrected after 3 days")
ax.axvspan(59.5, 62.5, color="#e8f0fb", lw=0)
ax.set_xticks(tg); ax.set_xticklabels([f"{d}\n{'MTWTFSS'[(d - 60) % 7]}" for d in tg], fontsize=7.5); ax.set(ylabel="visits a day"); lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + (hi_ - lo_) * 0.35); ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2); ax.set_title(f"The {len(HOTB)} busy hot cells, day by day\n(shaded: the 3 days the corrected habit has seen)", fontsize=11)
save(fig, "f79_forecast_ladder")
best3 = lambda m, t: REP[(REP.test == t) & (REP.forecaster == m) & (REP.told == 3)]["error (WAPE)"].min()
T34 = pd.DataFrame({"forecaster": CORE, "ordinary fortnight": [f"{lad.loc[m, 'ordinary fortnight']:.1%}" for m in CORE], "emergency fortnight": [f"{lad.loc[m, 'emergency fortnight']:.1%}" for m in CORE],
                    "emergency, after 3 days seen": [f"{best3(m, 'emergency fortnight'):.1%}" for m in CORE], "bias, emergency": [f"{lad.loc[m, 'bias, emergency']:+.1%}" for m in CORE], "busy hot cells": [f"{lad.loc[m, 'error, busy hot cells']:.1%}" for m in CORE]})
table_png(T34, "t34_forecast_ladder", "Daily visits of the 1,000 busiest cells, days 6-15 of each fortnight: error (absolute misses over real visits) of each forecaster", 14, widths=[0.34, 0.13, 0.14, 0.17, 0.11, 0.11])

# %%
# outputs: forecasts of the emergency fortnight for the map, a sample, and every number of this notebook in one log
FC = pd.DataFrame({"c": np.repeat(CELLS, 15), "d": np.tile(TESTS["emergency fortnight"][1], len(CELLS)), "real": Y[:, 60:75].ravel(), **{m: PRED["emergency fortnight"][m].ravel().round(2) for m in CORE}})
FC.to_parquet(PROC / "forecasts_emergency.parquet", index=False); FC[FC.c.isin(HOTB)].round(2).to_csv(SAMPLE / "forecasts_busy_hot_cells.csv", index=False)
log = {"cells": int(len(CELLS)), "share_of_visits": round(float(Y[:, ORD].sum() / M[:, ORD].sum()), 4), "busy_hot_cells": [geo.label[c] for c in HOTB], "ladder": lad.round(4).to_dict(orient="index"),
       "repair": REP.round(4).to_dict(orient="records"), "kappa": kap, "best_after_k": best_rep.round(4).to_dict(orient="records"), "hot_cell_change_corr": {f"{m} | told {k}": round(v, 4) for (m, k), v in HOTC.items()}, "trees": TREES,
       "map_paths": {"people": int(paths.uid.nunique()), "days": [60, 65, 66]}}
(LOGS / "part5_forecast_log.json").write_text(json.dumps(log, indent=2, default=str)); print("written", sorted(p.name for p in FIG.glob("f79_*.png")) + ["t34_forecast_ladder.png"])
