# %%
# notebook 13, where the city changed and which places lean on each other. With the grid on the map and the places named (notebook 12), the
# emergency fortnight is read place by place: which cells lost or gained visitors beyond what ordinary weeks do by chance, what kinds of
# places those are, and how that compares with the one day whose cause is known, the typhoon Saturday. Then the places are tied into a
# network by the people they share, and the network is tested against plain distance. Kernel: Python (yjmob), about 6 minutes on 16 cores
import json, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, scipy.sparse as sp
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
ROOT, REPO = Path("/projects/ancz7294/yjmob"), Path("/projects/ancz7294/agent-reliability-under-disruption")
PROC = ROOT / "data/processed"; FIG, SAMPLE, LOGS = REPO / "site/src/assets/figures", REPO / "data/samples", REPO / "logs"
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

days = pd.read_parquet(PROC / "day_table.parquet").set_index("d").sort_index(); G = json.loads((LOGS / "part5_names_log.json").read_text())["grid"]
W_, E_, S_, N_ = G["west"], G["east"], G["south"], G["north"]; CW, CH = G["cell_m"]; EXT = [W_, E_, S_, N_]      # x runs north, y runs east: a [x, y] array is already north-up
geo = pd.read_parquet(PROC / "cell_geo.parquet"); geo["c"] = (geo.x - 1) * 200 + geo.y - 1; geo = geo.set_index("c").sort_index()
named = pd.read_parquet(PROC / "cell_places_named.parquet"); FAMS = [c for c in named.columns if c.startswith("family: ")]; CATS = [c for c in named.columns if not c.startswith("family: ")]
PL = np.zeros((40000, len(CATS))); PL[(named.index.get_level_values(0) - 1) * 200 + named.index.get_level_values(1) - 1] = named[CATS].to_numpy()
FA = np.zeros((40000, len(FAMS))); FA[(named.index.get_level_values(0) - 1) * 200 + named.index.get_level_values(1) - 1] = named[FAMS].to_numpy(); FAMN = [f.replace("family: ", "") for f in FAMS]
an = pd.read_parquet(PROC / "yjmob_analysis.parquet", columns=["uid", "d", "t", "x", "y"]); an["c"] = (an.x.astype("int32") - 1) * 200 + an.y.astype("int32") - 1
# a visit: a person seen in a cell in at least two half hours of a day. Visits within one cell of the person's own home are set aside,
# so what is counted is where people go, not where they live
V = an.groupby(["uid", "d", "c"], sort=False).agg(n=("t", "size"), t0=("t", "min"), t1=("t", "max")).reset_index(); V = V[V.n >= 2].reset_index(drop=True)
pa = pd.read_parquet(PROC / "person_anchors.parquet"); hx, hy = np.full(V.uid.max() + 1, -9), np.full(V.uid.max() + 1, -9); hx[pa.index], hy[pa.index] = pa.home // 256 - 1, pa.home % 256 - 1
V["out"] = np.maximum(np.abs(V.c // 200 - hx[V.uid]), np.abs(V.c % 200 - hy[V.uid])) > 1; Vo = V[V.out]
TYPE = np.where(days.holiday_like, 3, np.where(days.phase == 6, 1, np.where(days.phase == 0, 2, 0))); TNAME = ["workday", "Saturday", "Sunday", "weekday holiday"]; TY = 27
ORD = np.array([d for d in range(60) if d != TY]); EMG = np.arange(60, 75)
M = np.zeros((40000, 75)); np.add.at(M, (Vo.c.to_numpy(), Vo.d.to_numpy()), 1)
pp = V.groupby("d").agg(visits=("out", "size"), out=("out", "sum"), people=("uid", "nunique")); seen = an.groupby("d").uid.nunique(); outp = Vo.groupby("d").uid.nunique()
city = pd.DataFrame({"type": [TNAME[t] for t in TYPE], "people seen": seen, "visits away from home": pp.out, "per person seen": pp.out / seen, "share with a visit away from home": outp / seen})
print(f"{len(V):,} visits of two half hours or more, {len(Vo):,} away from home ({len(Vo) / len(V):.1%}); people with a home cell: {len(pa):,}")
cs = city.assign(block=np.where(city.index >= 60, "emergency", np.where(city.index == TY, "typhoon", "ordinary"))).groupby(["type", "block"])[["per person seen", "share with a visit away from home"]].mean().round(3); print(cs.to_string())

# %%
# hot zones. For every cell, the visits of the emergency fortnight are set against what the same mix of days (10 workdays, 2 Saturdays,
# 2 Sundays, 1 weekday holiday) brings in ordinary weeks, relative to the city as a whole. How far a cell wanders by chance is measured on
# 400 make-believe fortnights drawn from the ordinary days themselves; a cell is hot when its change is beyond that at a false discovery
# rate of 5%. The same test is run on a real ordinary stretch (days 45-59 against days 0-44) to see how many cells it flags there
def expected(Mx, target, base):
    E = np.zeros(len(Mx))
    for t in np.unique(TYPE[target]): E += (TYPE[target] == t).sum() * Mx[:, base[TYPE[base] == t]].mean(1)
    return E
def change(Mx, target, base, a=2.0):                                          # log ratio of a cell's visits to the expected, minus the city's own log ratio
    A, E = Mx[:, target].sum(1), expected(Mx, target, base); return np.log((A + a) / (E + a)) - np.log(A.sum() / E.sum()), A, E
def pseudo(base_pool, like):                                                  # a make-believe target with the same mix of day types as `like`
    return np.concatenate([rng.choice(base_pool[TYPE[base_pool] == t], (TYPE[like] == t).sum(), replace=False) for t in np.unique(TYPE[like])])
def hot_test(Mx, target, pool, R=400, min_e=30):
    L, A, E = change(Mx, target, pool); busy = np.where(E >= min_e)[0]; P = np.zeros((len(busy), R))
    for r in range(R):
        T = pseudo(pool, target); P[:, r] = change(Mx, T, np.setdiff1d(pool, T))[0][busy]
    mu, sd = P.mean(1), P.std(1, ddof=1); z = (L[busy] - mu) / sd; nz = np.sort(np.abs((P - mu[:, None]) / sd[:, None]).ravel())
    p = (1 + len(nz) - np.searchsorted(nz, np.abs(z), side="left")) / (1 + len(nz)); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return pd.DataFrame({"c": busy, "expected": E[busy], "actual": A[busy], "change": L[busy], "noise": sd, "z": z, "p": p, "q": q}).set_index("c"), float(np.log(A.sum() / E.sum()))
t0 = time.time(); H, city_lr = hot_test(M, EMG, ORD); H["hot"] = H.q < 0.05
Hp, city_lr_p = hot_test(M, np.arange(45, 60), np.array([d for d in range(45) if d != TY])); Hp["hot"] = Hp.q < 0.05
print(f"{time.time() - t0:.0f} s | the city as a whole: visits away from home {np.expm1(city_lr):+.1%} in the emergency fortnight; in the ordinary test stretch {np.expm1(city_lr_p):+.1%}")
print(f"cells with at least 30 expected visits: {len(H):,} | hot at q < 0.05: {H.hot.sum():,} ({H.hot.mean():.1%}), lost {int((H.hot & (H.change < 0)).sum()):,}, gained {int((H.hot & (H.change > 0)).sum()):,} | flagged in the ordinary stretch: {Hp.hot.sum():,} of {len(Hp):,} ({Hp.hot.mean():.1%})")
print(f"spread of the change (sd of the log ratio, cells weighted equally): emergency {H.change.std():.3f}, ordinary stretch {Hp.change.std():.3f}, chance alone {H.noise.mean():.3f} | share of the emergency spread that is beyond chance: {1 - (H.noise ** 2).mean() / H.change.var():.1%}")
H = H.join(geo[["x", "y", "lat", "lon", "label", "station", "town"]]); H["places"] = PL[H.index].sum(1).astype(int); H["top places"] = [", ".join(f"{CATS[k]} {int(PL[c, k])}" for k in np.argsort(-PL[c])[:3] if PL[c, k] > 0) for c in H.index]
show = lambda d: d.assign(change=(np.expm1(d.change) * 100).round(0).astype(int).astype(str) + "%", expected=d.expected.round(0).astype(int), actual=d.actual.astype(int), z=d.z.round(1))[["x", "y", "label", "expected", "actual", "change", "z", "top places"]]
big = H[H.hot & (H.expected >= 150)]; print("largest hot losers among busy cells:"); print(show(big.sort_values("change").head(12)).to_string(index=False)); print("largest hot gainers among busy cells:"); print(show(big.sort_values("change", ascending=False).head(12)).to_string(index=False))

# %%
# the typhoon Saturday as a yardstick. The same comparison for day 27 against the other ordinary Saturdays shows what a known, short, city-wide
# shock does to the map. With one target day there are only seven other Saturdays to learn chance from, so the noise is pooled over cells of
# similar size instead of being measured cell by cell
SATS = np.array([d for d in range(60) if TYPE[d] == 1 and d != TY]); Lt, At, Et = change(M, np.array([TY]), SATS); city_lr_t = float(np.log(At.sum() / Et.sum()))
busy_t = np.where(Et >= 8)[0]; Pt = np.stack([change(M, np.array([s]), np.setdiff1d(SATS, [s]))[0][busy_t] for s in SATS], 1)
bins = np.quantile(Et[busy_t], np.linspace(0, 1, 11)); bi = np.clip(np.searchsorted(bins, Et[busy_t], side="right") - 1, 0, 9); sd_bin = np.array([Pt[bi == b].std() for b in range(10)])
Tt = pd.DataFrame({"c": busy_t, "expected": Et[busy_t], "actual": At[busy_t], "change": Lt[busy_t], "z": Lt[busy_t] / sd_bin[bi]}).set_index("c").join(geo[["x", "y", "label"]])
print(f"the city as a whole on the typhoon Saturday: visits away from home {np.expm1(city_lr_t):+.1%} | cells with at least 8 expected visits: {len(Tt):,} | beyond 2 sd of chance: {(np.abs(Tt.z) > 2).mean():.1%} (chance alone would give about 5%) | sd of the change {Tt.change.std():.3f}, of chance {np.sqrt((sd_bin[bi] ** 2).mean()):.3f}")
both = H.join(Tt[["change", "z"]], rsuffix="_typhoon", how="inner"); print(f"cells in both tests: {len(both):,} | correlation of the two changes, cell by cell: {np.corrcoef(both.change, both.change_typhoon)[0, 1]:+.3f} (weighted by size {np.cov(both.change, both.change_typhoon, aweights=both.expected)[0, 1] / np.sqrt(np.cov(both.change, aweights=both.expected) * np.cov(both.change_typhoon, aweights=both.expected)):+.3f})")
# what kinds of places: every visit to a cell is shared out over the cell's named places, which gives visits per category in each period
def by_kind(Mx, target, base, W):
    A, E = Mx[:, target].sum(1), expected(Mx, target, base); S = W / np.maximum(W.sum(1, keepdims=True), 1); return np.log((S * A[:, None]).sum(0) / (S * E[:, None]).sum(0)) - np.log(A.sum() / E.sum()), (S * E[:, None]).sum(0)
def kind_table(W, cols):
    e, ve = by_kind(M, EMG, ORD, W); t, vt = by_kind(M, np.array([TY]), SATS, W); null_e = np.stack([by_kind(M, T, np.setdiff1d(ORD, T), W)[0] for T in [pseudo(ORD, EMG) for _ in range(300)]])
    null_t = np.stack([by_kind(M, np.array([s]), np.setdiff1d(SATS, [s]), W)[0] for s in SATS])
    return pd.DataFrame({"expected visits, fortnight": ve.round(0), "emergency": np.expm1(e), "z": (e - null_e.mean(0)) / null_e.std(0, ddof=1), "typhoon Saturday": np.expm1(t), "z typhoon": t / null_t.std(0, ddof=1)}, index=cols)
KF = kind_table(FA, FAMN); print("change relative to the city, by family of place:"); print(KF.round(3).to_string())
KC = kind_table(PL, CATS); KCb = KC[KC["expected visits, fortnight"] >= 2000]
print("categories that lost most in the emergency fortnight:"); print(KCb.sort_values("emergency").head(10).round(3).to_string()); print("categories that gained most:"); print(KCb.sort_values("emergency", ascending=False).head(10).round(3).to_string())
print("typhoon Saturday, lost most:", KCb.sort_values("typhoon Saturday").head(8)["typhoon Saturday"].round(3).to_dict()); print("typhoon Saturday, gained most:", KCb.sort_values("typhoon Saturday", ascending=False).head(8)["typhoon Saturday"].round(3).to_dict())
print(f"do the two shocks sort the {len(KCb)} larger categories alike? rank correlation {KCb['emergency'].corr(KCb['typhoon Saturday'], method='spearman'):+.3f}")
