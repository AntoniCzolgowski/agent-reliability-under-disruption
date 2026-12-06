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
# 2 Sundays, 1 weekday holiday) brings in ordinary weeks, relative to the city as a whole. Two kinds of chance are measured: how far a cell
# wanders between fortnights (400 make-believe fortnights drawn from the ordinary days) and how much its change hangs on a few particular
# people (200 redraws of the people, each person counted a random Poisson number of times). A cell is hot when its change is beyond both at a
# false discovery rate of 5%. The same test is run on a real ordinary stretch (days 45-59 against days 0-44) to see how many cells it flags there
def expected(Mx, target, base):
    E = np.zeros(len(Mx))
    for t in np.unique(TYPE[target]): E += (TYPE[target] == t).sum() * Mx[:, base[TYPE[base] == t]].mean(1)
    return E
def change(Mx, target, base, a=2.0):                                          # log ratio of a cell's visits to the expected, minus the city's own log ratio
    A, E = Mx[:, target].sum(1), expected(Mx, target, base); return np.log((A + a) / (E + a)) - np.log(A.sum() / E.sum()), A, E
def pseudo(base_pool, like, g=rng):                                           # a make-believe target with the same mix of day types as `like`
    return np.concatenate([g.choice(base_pool[TYPE[base_pool] == t], (TYPE[like] == t).sum(), replace=False) for t in np.unique(TYPE[like])])
from scipy.stats import norm as _norm
FLAT, UID = Vo.c.to_numpy() * 75 + Vo.d.to_numpy(), Vo.uid.to_numpy(); NU = int(UID.max()) + 1
def hot_test(Mx, target, pool, R=400, RP=400, min_e=30):
    g = np.random.default_rng(SEED); L, A, E = change(Mx, target, pool); busy = np.where(E >= min_e)[0]; P = np.zeros((len(busy), R)); Q = np.zeros((len(busy), RP))
    for r in range(R):
        T = pseudo(pool, target, g); P[:, r] = change(Mx, T, np.setdiff1d(pool, T))[0][busy]
    for r in range(RP):
        w = g.poisson(1.0, NU).astype(float); Q[:, r] = change(np.bincount(FLAT, weights=w[UID], minlength=40000 * 75).reshape(40000, 75), target, pool)[0][busy]
    mu, sd_day, sd_ppl = P.mean(1), P.std(1, ddof=1), Q.std(1, ddof=1); sd = np.sqrt(sd_day ** 2 + sd_ppl ** 2); z = (L[busy] - mu) / sd
    p = 2 * _norm.sf(np.abs(z)); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return pd.DataFrame({"c": busy, "expected": E[busy], "actual": A[busy], "change": L[busy], "noise between fortnights": sd_day, "noise from people": sd_ppl, "noise": sd, "z": z, "p": p, "q": q}).set_index("c"), float(np.log(A.sum() / E.sum()))
t0 = time.time(); H, city_lr = hot_test(M, EMG, ORD); H["hot"] = H.q < 0.05
Hp, city_lr_p = hot_test(M, np.arange(45, 60), np.array([d for d in range(45) if d != TY])); Hp["hot"] = Hp.q < 0.05
print(f"{time.time() - t0:.0f} s | the city as a whole: visits away from home {np.expm1(city_lr):+.1%} in the emergency fortnight; in the ordinary test stretch {np.expm1(city_lr_p):+.1%}")
print(f"cells with at least 30 expected visits: {len(H):,} | hot at q < 0.05: {H.hot.sum():,} ({H.hot.mean():.1%}), lost {int((H.hot & (H.change < 0)).sum()):,}, gained {int((H.hot & (H.change > 0)).sum()):,} | flagged in the ordinary stretch: {Hp.hot.sum():,} of {len(Hp):,} ({Hp.hot.mean():.1%})")
print(f"spread of the change (sd of the log ratio, cells weighted equally): emergency {H.change.std():.3f}, ordinary stretch {Hp.change.std():.3f} | typical chance: between fortnights {H['noise between fortnights'].mean():.3f}, from people {H['noise from people'].mean():.3f}, both {np.sqrt((H.noise ** 2).mean()):.3f} | share of the emergency spread beyond both: {1 - (H.noise ** 2).mean() / H.change.var():.1%}")
# a check that needs no model of chance: split the people in two random halves and measure every cell's change in each half separately
halfA = rng.random(NU) < 0.5
def half_mats(v):
    A_, B_ = np.zeros((40000, 75)), np.zeros((40000, 75)); a = halfA[v.uid.to_numpy()]; np.add.at(A_, (v.c.to_numpy()[a], v.d.to_numpy()[a]), 1); np.add.at(B_, (v.c.to_numpy()[~a], v.d.to_numpy()[~a]), 1); return A_, B_
MA, MB = half_mats(Vo); SPLIT = {}
for nm, tg, bs in [("emergency", EMG, ORD), ("ordinary stretch", np.arange(45, 60), np.array([d for d in range(45) if d != TY]))]:
    dA, _, eA = change(MA, tg, bs); dB, _, eB = change(MB, tg, bs)
    for me in [30, 60, 100]:
        ok = (eA >= me) & (eB >= me); SPLIT[f"{nm}, {me}+ expected visits in each half"] = {"cells": int(ok.sum()), "r": round(float(np.corrcoef(dA[ok], dB[ok])[0, 1]), 3)}
print("a cell's change among one half of the people against the other half:", SPLIT)
H = H.join(geo[["x", "y", "lat", "lon", "label", "station", "town"]]); Hp = Hp.join(geo[["x", "y", "label"]]); H["places"] = PL[H.index].sum(1).astype(int); H["top places"] = [", ".join(f"{CATS[k]} {int(PL[c, k])}" for k in np.argsort(-PL[c])[:3] if PL[c, k] > 0) for c in H.index]
show = lambda d: d.assign(change=(np.expm1(d.change) * 100).round(0).astype(int).astype(str) + "%", expected=d.expected.round(0).astype(int), actual=d.actual.astype(int), z=d.z.round(1))[["x", "y", "label", "expected", "actual", "change", "z", "top places"]]
tau2 = max(H.change.var() - (H.noise ** 2).mean(), 0); H["shrunk"] = H.change * tau2 / (tau2 + H.noise ** 2)          # best guess of each cell's own change, pulled toward the city by its chance
print(f"sd of the cells' own changes once chance is taken out: {np.sqrt(tau2):.3f} (a typical cell moved by about {np.expm1(np.sqrt(tau2)):.0%} for reasons of its own)")
HOT = H[H.hot].sort_values("change"); print(f"all {len(HOT)} hot cells:"); print(show(HOT).to_string(index=False))
BUSYHOT = HOT[HOT.expected >= 150]; print(f"of these, {len(BUSYHOT)} have 150 or more expected visits, where a change is seen alike by both halves of the people (split-half r above): {', '.join(BUSYHOT.label)}")
print(f"in the busiest cells (150+ expected visits, {int((H.expected >= 150).sum())} cells) the mean own change is {np.expm1(H.shrunk[H.expected >= 150].mean()):+.1%}; transit-station cells among them {np.expm1(H.shrunk[(H.expected >= 150) & ~H.label.str.startswith('near')].mean()):+.1%}")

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

# %%
# gone or thinned out. A cell can lose visits because its regulars stopped coming at all or because they came less often. Regulars are
# learned on days 0-44 (four or more days with a visit to the cell); how many of them return in the ordinary days 45-59 is the yardstick
# for the emergency days 60-74. The gap between the two blocks is not known, so some regulars may simply have changed jobs or moved
k = Vo[Vo.c.isin(H.index)]; key = k.uid.to_numpy().astype(np.int64) * 40000 + k.c.to_numpy(); per = np.where(k.d < 45, 0, np.where(k.d < 60, 1, 2))
vd = pd.crosstab(key, per).rename(columns={0: "early", 1: "late", 2: "emg"}); vd["c"] = vd.index % 40000; reg = vd[vd.early >= 4]
ret = lambda d: pd.Series({"regulars": len(d), "back in days 45-59": (d.late > 0).mean(), "back in days 60-74": (d.emg > 0).mean(), "days with a visit, 45-59 (those back)": d.late[d.late > 0].mean(), "days with a visit, 60-74 (those back)": d.emg[d.emg > 0].mean()})
grp = np.where(H.hot.reindex(reg.c).to_numpy() & (H.change.reindex(reg.c).to_numpy() < 0), "hot, lost", np.where(H.hot.reindex(reg.c).to_numpy(), "hot, gained", "not hot"))
RET = pd.concat([reg.groupby(grp).apply(ret), ret(reg).to_frame("all cells").T]).round(3); print(RET.to_string())
gone = 1 - RET.loc["all cells", "back in days 60-74"] / RET.loc["all cells", "back in days 45-59"]; thin = RET.loc["all cells", "days with a visit, 60-74 (those back)"] / RET.loc["all cells", "days with a visit, 45-59 (those back)"] - 1
print(f"against the ordinary yardstick: {gone:.1%} fewer regulars came back at all, and those who did came on {thin:+.1%} days")
# how fast regulars drift away in ordinary weeks: regulars of days 0-14 (three or more days with a visit) checked in each later fortnight
per4 = np.select([k.d < 15, k.d < 30, k.d < 45, k.d < 60], [0, 1, 2, 3], 4); vd4 = pd.crosstab(key, per4); r4 = vd4[vd4[0] >= 3]
DRIFT = {lab: round(float((r4[j] > 0).mean()), 4) for j, lab in [(1, "days 15-29"), (2, "days 30-44"), (3, "days 45-59"), (4, "days 60-74")]}; print(f"regulars of days 0-14 ({len(r4):,} person-cell pairs) seen again:", DRIFT)
# where people sleep: the cell with most of a person's records between 20:00 and 07:00 in each fortnight
night = an[(an.t < 14) | (an.t >= 40)]
def home_of(lo, hi, minrec=8):
    s = night[(night.d >= lo) & (night.d <= hi)]; g = s.groupby(["uid", "c"]).size().rename("n").reset_index().sort_values("n", ascending=False); tot = g.groupby("uid").n.sum()
    top = g.drop_duplicates("uid").set_index("uid"); return top.c[(tot.reindex(top.index) >= minrec) & (top.n / tot.reindex(top.index) >= 0.5)]
HM = {k_: home_of(lo, hi) for k_, (lo, hi) in {"0-14": (0, 14), "15-29": (15, 29), "30-44": (30, 44), "45-59": (45, 59), "60-74": (60, 74)}.items()}
def moved(a, b):
    j = pd.concat([HM[a].rename("a"), HM[b].rename("b")], axis=1, join="inner"); dch = np.maximum(abs(j.a // 200 - j.b // 200), abs(j.a % 200 - j.b % 200)); return {"people": len(j), "moved over 2 cells": round(float((dch > 2).mean()), 4), "over 10 cells": round(float((dch > 10).mean()), 4)}
MOVES = {f"{a} to {b}": moved(a, b) for a, b in [("0-14", "15-29"), ("15-29", "30-44"), ("30-44", "45-59"), ("0-14", "45-59"), ("45-59", "60-74"), ("0-14", "60-74")]}
print("people whose night-time cell changed between fortnights:"); print(pd.DataFrame(MOVES).T.to_string())
# does the kind of place or its location say more about the change? boosted trees (Part 5) predict a cell's change from its named places,
# from where it lies, or from both, scored on whole 10 km tiles of the map held out in turn
ev = Vo[Vo.d.isin(ORD) & Vo.c.isin(H.index)]; wk = ev.groupby("c").d.agg(lambda s: np.isin(TYPE[s], [1, 2, 3]).mean()); evn = ev.groupby("c").t0.agg(lambda s: (s >= 34).mean())
X_pl = pd.DataFrame(np.log1p(PL[H.index]), index=H.index, columns=CATS).join(pd.DataFrame(np.log1p(FA[H.index]), index=H.index, columns=FAMS)); X_pl["volume"] = np.log(H.expected); X_pl["weekend share"] = wk; X_pl["evening share"] = evn
X_lo = pd.DataFrame({"lat": H.lat, "lon": H.lon, "km to Nagoya Station": np.hypot((H.x - 135) * CH, (H.y - 77) * CW) / 1000, "km to a station": geo.station_km.reindex(H.index)})
tiles = (H.x // 20 * 10 + H.y // 20).to_numpy(); gb = lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)
def cv_r2(X, y, w):                                                          # cells weighted by how sure their change is
    pred = cross_val_predict(gb(), X, y, groups=tiles, cv=GroupKFold(5), params={"sample_weight": w}); ym = np.average(y, weights=w); return float(1 - (w * (y - pred) ** 2).sum() / (w * (y - ym) ** 2).sum()), pred
yH, wH = H.change.to_numpy(), 1 / H.noise.to_numpy() ** 2; EXPL = {}
for nm, X in [("named places and rhythm of the cell", X_pl), ("location only", X_lo), ("both", X_pl.join(X_lo))]: EXPL[nm], _ = cv_r2(X, yH, wH)
ym_ = np.average(yH, weights=wH); EXPL["ceiling: share of the weighted spread beyond chance"] = float(1 - (wH * H.noise.to_numpy() ** 2).sum() / (wH * (yH - ym_) ** 2).sum())
print("share of the cell-to-cell differences in change that held-out 10 km tiles can be told:", {k_: round(v, 3) for k_, v in EXPL.items()})
imp = pd.Series(gb().fit(X_pl.join(X_lo), yH, sample_weight=wH).feature_importances_, index=list(X_pl.columns) + list(X_lo.columns)).sort_values(ascending=False); print("what the trees use most:", imp.head(12).round(3).to_dict())

# %%
# figures: the hot zones on the map, the centre of Nagoya up close, the typhoon Saturday on the same scale, and the kinds of places
from matplotlib.colors import TwoSlopeNorm
def cellmap(vals, idx):
    A = np.full(40000, np.nan); A[idx] = vals; return A.reshape(200, 200)
bg = np.where(M[:, ORD].sum(1) > 0, 1.0, np.nan).reshape(200, 200); norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
CITY = geo.reset_index().merge(pd.DataFrame({"town": ["Nagoya", "Toyota", "Gifu", "Okazaki", "Yokkaichi", "Ichinomiya", "Kasugai", "Tsu", "Toyohashi", "Suzuka", "Tokoname", "Handa", "Tajimi", "Kuwana", "Anjo"]}), on="town").sort_values("town_km").drop_duplicates("town")
fig, axes = plt.subplots(1, 3, figsize=(20, 7), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.22})
L2 = 0.6; norm = TwoSlopeNorm(vmin=-L2, vcenter=0, vmax=L2); ax = axes[0]
ax.imshow(bg, origin="lower", extent=EXT, cmap="Greys", vmin=0, vmax=6, aspect="auto"); im = ax.imshow(cellmap(H.shrunk.to_numpy() / np.log(2), H.index), origin="lower", extent=EXT, cmap="RdBu", norm=norm, aspect="auto", interpolation="nearest"); ax.grid(False)
for r_ in CITY.itertuples(): ax.annotate(r_.town, (r_.lon, r_.lat), fontsize=7.5, ha="center", va="bottom", color="#0b0b0b", bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none", alpha=0.65))
ax.scatter(HOT.lon, HOT.lat, s=36, facecolor="none", edgecolor="#0b0b0b", lw=0.9); ax.set(xlabel="longitude", ylabel="latitude")
ax.set_title(f"The emergency fortnight: each cell's own change, chance removed\n({len(HOT)} hot cells ringed; city trend of {np.expm1(city_lr):+.0%} taken out)", fontsize=10.5)
ax = axes[1]; x0, x1, y0, y1 = 124, 144, 68, 94; sub_ = H[(H.x >= x0) & (H.x <= x1) & (H.y >= y0) & (H.y <= y1)]
ax.imshow(cellmap(sub_.shrunk.to_numpy() / np.log(2), sub_.index)[x0 - 1:x1, y0 - 1:y1], origin="lower", extent=[y0 - 0.5, y1 + 0.5, x0 - 0.5, x1 + 0.5], cmap="RdBu", norm=norm, aspect=CH / CW, interpolation="nearest"); ax.grid(False)
hs = sub_[sub_.hot]; ax.scatter(hs.y, hs.x, s=190, marker="s", facecolor="none", edgecolor="#0b0b0b", lw=1.2)
for (x_, y_, nm, dx_, dy_) in [(135, 77, "Nagoya Station", -38, 30), (135, 78, "Kokusai Center", 10, 42), (134, 76, "Taiko-dori", -36, -30), (135, 82, "Hisaya-odori", 22, 30), (144, 70, "Owari-Hoshinomiya", 40, -14),
                                 (134, 82, "Sakae", 18, -26), (129, 81, "Kanayama", 26, -18), (138, 90, "Nagoya Dome", 0, 16), (125, 87, "Aratama-bashi", 0, -16)]:
    if x0 <= x_ <= x1 and y0 <= y_ <= y1: ax.annotate(nm, (y_, x_), xytext=(dx_, dy_), textcoords="offset points", fontsize=7.6, ha="center", va="center", color="#0b0b0b", bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none", alpha=0.85), arrowprops=dict(arrowstyle="-", color="#52514e", lw=0.7))
ax.set_xticks(range(70, 95, 5)); ax.set_yticks(range(125, 145, 5))
ax.set(xlabel="y (cells, east)", ylabel="x (cells, north)"); ax.set_title("Central Nagoya up close\n(same colours, hot cells boxed)", fontsize=10.5)
cb = fig.colorbar(im, ax=axes[:2], orientation="horizontal", fraction=0.04, pad=0.11, aspect=50, ticks=[-0.6, -0.3, 0, 0.3, 0.6]); cb.ax.set_xticklabels(["-34%", "-19%", "as the city", "+23%", "+52%"]); cb.set_label("a cell's own change in visits, beyond the city trend and beyond chance")
ax = axes[2]; GRP = {"Centrair airport and Rinku Tokoname": [(72, 64), (72, 63), (77, 66)], "Nagoya Station, Kokusai Center, Hisaya-odori": [(135, 77), (135, 78), (135, 82)], "ports of Kinjo-futo, Takahama, Tokai": [(111, 65), (82, 94), (105, 74)],
                     "Toyotashi Station": [(118, 132)], "Taiko-dori Station": [(134, 76)]}
def daily_ratio(cc):
    s = M[[(x - 1) * 200 + y - 1 for x, y in cc]].sum(0) if cc is not None else M.sum(0); base = np.array([s[ORD[TYPE[ORD] == t]].mean() for t in range(4)]); return s[EMG] / base[TYPE[EMG]]
lab_d = [f"{d}\n{'MTWTFSS'[(d - 60) % 7]}" for d in EMG]
ax.plot(EMG, daily_ratio(None) * 100, color="#0b0b0b", lw=2.2, label="the whole city"); 
for (nm, cc), col in zip(GRP.items(), [C[7], C[1], C[6], C[3], C[0]]): ax.plot(EMG, daily_ratio(cc) * 100, color=col, lw=1.8, marker="o", ms=3, label=nm)
ax.axhline(100, color="#c3c2b7", lw=1); ax.set_xticks(EMG); ax.set_xticklabels(lab_d, fontsize=7.5); ax.set_yscale("log"); ax.set_yticks([25, 50, 75, 100, 150, 200, 250]); ax.set_yticklabels(["25", "50", "75", "100", "150", "200", "250"])
ax.set(xlabel="emergency day (weekday)", ylabel="visits, % of the usual for that kind of day"); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("The busy hot cells stayed changed for the whole fortnight", fontsize=10.5)
save(fig, "f77_hot_zones")
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.05, 1.2, 1], "wspace": 0.3})
ax = axes[0]; bins_ = np.linspace(-6, 6, 61); ax.hist(np.clip(Hp.z, -6, 6), bins_, color="#7d838c", alpha=0.7, label=f"ordinary stretch, days 45-59 ({Hp.hot.sum()} flagged)"); ax.hist(np.clip(H.z, -6, 6), bins_, color=C[1], alpha=0.6, label=f"emergency, days 60-74 ({H.hot.sum()} hot)")
ax.set(xlabel="change of a cell in units of its chance (both kinds; clipped at 6)", ylabel="cells"); ax.set_yscale("log"); ax.legend(frameon=False, fontsize=8.5); ax.set_title("How far cells moved, against chance", fontsize=11)
ax = axes[1]; kf = KF.sort_values("emergency"); yy = np.arange(len(kf)); ax.barh(yy - 0.2, kf["emergency"] * 100, 0.4, color=C[1], label="emergency fortnight"); ax.barh(yy + 0.2, kf["typhoon Saturday"] * 100, 0.4, color=C[7], alpha=0.55, label="typhoon Saturday")
ax.set_yticks(yy); ax.set_yticklabels(kf.index, fontsize=9); ax.axvline(0, color="#52514e", lw=0.8); ax.yaxis.grid(False); ax.set(xlabel="visits against the city as a whole (%)"); ax.legend(frameon=False, fontsize=8.5); ax.set_title("Which families of places lost or gained more than the city", fontsize=11)
ax = axes[2]; ax.scatter(KCb["typhoon Saturday"] * 100, KCb["emergency"] * 100, s=np.sqrt(KCb["expected visits, fortnight"]) / 2.2, color=C[0], alpha=0.6, lw=0)
for n_ in list(KCb.sort_values("emergency").index[:5]) + list(KCb.sort_values("emergency").index[-5:]) + list(KCb.sort_values("typhoon Saturday").index[:2]): ax.annotate(n_, (KCb.loc[n_, "typhoon Saturday"] * 100, KCb.loc[n_, "emergency"] * 100), fontsize=7.5, xytext=(3, 3), textcoords="offset points", color="#52514e")
ax.axhline(0, color="#c3c2b7", lw=0.8); ax.axvline(0, color="#c3c2b7", lw=0.8); ax.set(xlabel="typhoon Saturday, against the city (%)", ylabel="emergency fortnight, against the city (%)"); ax.set_title(f"The two shocks sort the categories alike\n(rank correlation {KCb['emergency'].corr(KCb['typhoon Saturday'], method='spearman'):+.2f})", fontsize=11)
save(fig, "f78_kinds_of_change")

# %%
# which places lean on each other. Two cells are tied when the same person visits both on one day: the dependence of cell i on cell j is the
# share of i's visitor-days that also include a visit to j (ordinary days only). The ties are measured, checked for stability between the
# two halves of the ordinary days, and set against distance
cells = H.index.to_numpy(); pos = -np.ones(40000, int); pos[cells] = np.arange(len(cells)); nC = len(cells)
def covisits(v):
    v = v[pos[v.c.to_numpy()] >= 0]; pid = pd.factorize(v.uid.to_numpy().astype(np.int64) * 100 + v.d.to_numpy())[0]
    Pm = sp.csr_matrix((np.ones(len(v), np.float32), (pid, pos[v.c.to_numpy()])), shape=(pid.max() + 1, nC)); Cv = np.asarray((Pm.T @ Pm).todense(), dtype=np.float32); Ni = np.diag(Cv).copy(); np.fill_diagonal(Cv, 0); return Cv, Ni
ordv = Vo[Vo.d.isin(ORD)]; Cv, Ni = covisits(ordv); DEP = Cv / np.maximum(Ni, 1)[:, None]
xs_, ys_ = (cells // 200).astype(np.float32), (cells % 200).astype(np.float32); KM = np.hypot((xs_[:, None] - xs_[None]) * CH, (ys_[:, None] - ys_[None]) * CW) / 1000
C1, N1 = covisits(ordv[ordv.d < 30]); C2, N2 = covisits(ordv[ordv.d >= 30]); m_ = (Cv >= 10); stab = float(np.corrcoef((C1 / np.maximum(N1, 1)[:, None])[m_], (C2 / np.maximum(N2, 1)[:, None])[m_])[0, 1])
tied = Cv > 0; iu = np.triu_indices(nC, 1)
print(f"{nC:,} cells, {int(tied.sum() / 2):,} pairs share at least one visitor-day ({tied.sum() / (nC * (nC - 1)):.1%} of all pairs) | a visitor-day to a cell also includes {DEP.sum(1).mean():.2f} other busy cells on average | ties in the first and second half of the ordinary days agree at r = {stab:.3f} ({int(m_.sum() / 2):,} pairs with 10 or more shared visitor-days)")
kb = [0, 0.75, 1.5, 3, 5, 10, 20, 40, 150]; mass = np.array([DEP[(KM >= a) & (KM < b)].sum() for a, b in zip(kb[:-1], kb[1:])]); npair = np.array([((KM >= a) & (KM < b)).sum() for a, b in zip(kb[:-1], kb[1:])]) ; npair[0] -= nC
DEC = pd.DataFrame({"km": [f"{a}-{b}" for a, b in zip(kb[:-1], kb[1:])], "share of all dependence": mass / mass.sum(), "mean dependence of a pair": mass / npair, "pairs": npair}); print(DEC.round(5).to_string(index=False))
top10 = np.argsort(-DEP, 1)[:, :10]; near10 = np.argsort(KM + np.eye(nC) * 1e9, 1)[:, :10]; ov = np.mean([len(set(a) & set(b)) for a, b in zip(top10, near10)]) / 10
dmed = np.array([np.average(KM[i], weights=DEP[i]) if DEP[i].sum() > 0 else np.nan for i in range(nC)])
print(f"of a cell's ten strongest ties, {ov:.1%} are among its ten nearest busy cells | the dependence-weighted mean distance to a tie is {np.nanmedian(dmed):.1f} km for the median cell | rank correlation of dependence with distance over tied pairs: {pd.Series(DEP[tied]).corr(pd.Series(KM[tied]), method='spearman'):+.3f}")

# %%
# shared visitors against distance. If ties matter, what happened in the emergency to a cell's tied places should tell what happened to the
# cell itself better than what happened next door. To keep one person's change from sitting on both sides, people are split in two
# halves at random: a cell's change is measured in half A and its neighbours' and partners' changes in half B. All scores are on 10 km tiles
# held out in turn, and the whole test is repeated on the ordinary stretch (days 45-59), where there is no shock to pass on
def lag_test(target, base, min_e=12):
    dA, _, eA = change(MA, target, base); dB, _, eB = change(MB, target, base); ok = (eA[cells] >= min_e) & (eB[cells] >= min_e); ix = np.where(ok)[0]; yA, yB = dA[cells][ix], dB[cells][ix]
    D_, K_ = DEP[np.ix_(ix, ix)], KM[np.ix_(ix, ix)]; grp = (cells[ix] // 200 // 20 * 10 + cells[ix] % 200 // 20)
    net = (D_ @ yB) / np.maximum(D_.sum(1), 1e-9); feats = {"shared visitors": net[:, None]}
    for lam in [0.5, 1, 2, 4, 8]:
        Kw = np.exp(-K_ / lam); np.fill_diagonal(Kw, 0); feats[f"distance, {lam} km"] = ((Kw @ yB) / Kw.sum(1))[:, None]
        Kg = Kw * eB[cells][ix][None]; feats[f"distance and size, {lam} km"] = ((Kg @ yB) / Kg.sum(1))[:, None]
    r2 = lambda X: float(1 - ((yA - cross_val_predict(LinearRegression(), X, yA, groups=grp, cv=GroupKFold(5))) ** 2).sum() / ((yA - yA.mean()) ** 2).sum())
    sc_ = {k_: r2(X) for k_, X in feats.items()}; bd = max((k_ for k_ in sc_ if k_.startswith("distance, ")), key=sc_.get); bg_ = max((k_ for k_ in sc_ if k_.startswith("distance and size")), key=sc_.get)
    res = {"cells": int(len(ix)), "the same cell in the other half (ceiling)": float(np.corrcoef(yA, yB)[0, 1] ** 2), "shared visitors": sc_["shared visitors"], "distance (best width)": sc_[bd], "width, km": float(bd.split(", ")[1].split()[0]),
           "distance and size (best width)": sc_[bg_], "width with size, km": float(bg_.split(", ")[1].split()[0]),
           "best distance + shared visitors": r2(np.hstack([feats[bd], feats[bg_], feats["shared visitors"]])), "best distance alone, both forms": r2(np.hstack([feats[bd], feats[bg_]]))}
    rs = lambda a, b: a - LinearRegression().fit(b, a).predict(b); res["shared visitors beyond distance (partial r)"] = float(np.corrcoef(rs(yA, np.hstack([feats[bd], feats[bg_]])), rs(net, np.hstack([feats[bd], feats[bg_]])))[0, 1])
    return res, (ix, yA, yB, D_, K_)
LAG = {}
for me in [30, 50, 80]:
    LAG[f"emergency, {me}+"], keep = lag_test(EMG, ORD, me); LAG[f"ordinary stretch, {me}+"], _ = lag_test(np.arange(45, 60), np.array([d for d in range(45) if d != TY]), me)
    if me == 30: ix, yA, yB, D_, K_ = keep
LAGT = pd.DataFrame(LAG).T; print("share of a cell's change (half A) told by its partners and neighbours (half B), held-out tiles:"); print(LAGT.round(3).to_string())
# the same question pair by pair: among cells equally far apart, do strongly tied pairs move together more than weakly tied ones?
zA, zB = (yA - yA.mean()) / yA.std(), (yB - yB.mean()) / yB.std(); PRD = zA[:, None] * zB[None]; rows_p = []
for a, b in [(0.3, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 40)]:
    m = (K_ >= a) & (K_ < b); dv = D_[m]; pr = PRD[m]; pos_ = dv > 0; cut = np.quantile(dv[pos_], 0.75) if pos_.any() else 0
    rows_p.append({"km apart": f"{a}-{b}", "pairs": int(m.sum()), "no shared visitors": pr[~pos_].mean(), "some": pr[pos_ & (dv < cut)].mean(), "strongest quarter of ties": pr[dv >= cut].mean(), "share of pairs tied": pos_.mean()})
PAIRT = pd.DataFrame(rows_p); print("correlation of a cell's change (half A) with another cell's change (half B), by distance and tie:"); print(PAIRT.round(3).to_string(index=False))
# with all people on both sides, a person who stopped coming to the area lowers both cells of a tied pair; the ordinary stretch shows how much of that is usual
def tied_pairs(target, base, me=30):
    d_, _, e_ = change(M, target, base); ok = np.where(e_[cells] >= me)[0]; z_ = d_[cells][ok]; z_ = (z_ - z_.mean()) / z_.std(); Dd, Kk = DEP[np.ix_(ok, ok)], KM[np.ix_(ok, ok)]; m = (Kk >= 1) & (Kk < 8); dv = Dd[m]; pr = (z_[:, None] * z_[None])[m]
    cut = np.quantile(dv[dv > 0], 0.75); return {"untied": round(float(pr[dv == 0].mean()), 3), "strongest quarter of ties": round(float(pr[dv >= cut].mean()), 3)}
ALLP = {"emergency": tied_pairs(EMG, ORD), "ordinary stretch": tied_pairs(np.arange(45, 60), np.array([d for d in range(45) if d != TY]))}; print("pairs 1-8 km apart, all people on both sides, correlation of the two changes:", ALLP)

# %%
# outputs: the cell table for the map and later notebooks, a sample for the repository, and every number of this notebook in one log
H.assign(change_pct=np.expm1(H.change)).reset_index().to_parquet(PROC / "hot_zones.parquet", index=False)
H.reset_index()[["c", "x", "y", "lat", "lon", "label", "expected", "actual", "change", "z", "q", "hot", "top places"]].sort_values("expected", ascending=False).head(300).round(4).to_csv(SAMPLE / "hot_zones_top300.csv", index=False)
np.save(PROC / "dependency_cells.npy", cells); sp.save_npz(PROC / "dependency_matrix.npz", sp.csr_matrix(np.where(DEP >= 0.01, DEP, 0).astype(np.float32)))
log = {"visits": {"two_half_hours_or_more": int(len(V)), "away_from_home": int(len(Vo)), "by_day_type": {f"{a} / {b}": v for (a, b), v in cs["per person seen"].round(4).to_dict().items()}},
       "hot": {"city_change_emergency": round(float(np.expm1(city_lr)), 4), "city_change_ordinary_stretch": round(float(np.expm1(city_lr_p)), 4), "cells_tested": int(len(H)), "hot": int(H.hot.sum()), "lost": int((H.hot & (H.change < 0)).sum()),
               "gained": int((H.hot & (H.change > 0)).sum()), "ordinary_flagged": int(Hp.hot.sum()), "ordinary_tested": int(len(Hp)), "sd_change": [round(float(H.change.std()), 4), round(float(Hp.change.std()), 4)],
               "noise": {"between_fortnights": round(float(H["noise between fortnights"].mean()), 4), "from_people": round(float(H["noise from people"].mean()), 4)}, "split_half": SPLIT,
               "own_change_sd": round(float(np.sqrt(tau2)), 4), "hot_cells": show(HOT).to_dict(orient="records"), "busy_hot": list(BUSYHOT.label)},
       "typhoon": {"city_change": round(float(np.expm1(city_lr_t)), 4), "cells": int(len(Tt)), "beyond_2sd": round(float((np.abs(Tt.z) > 2).mean()), 4), "cell_corr_with_emergency": round(float(np.corrcoef(both.change, both.change_typhoon)[0, 1]), 4)},
       "kinds": {"families": KF.round(4).to_dict(orient="index"), "categories": KCb.round(4).to_dict(orient="index"), "rank_corr_emergency_typhoon": round(float(KCb["emergency"].corr(KCb["typhoon Saturday"], method="spearman")), 4)},
       "regulars": {"table": RET.to_dict(orient="index"), "fewer_back": round(float(gone), 4), "days_change_of_those_back": round(float(thin), 4), "drift_from_days_0_14": DRIFT, "night_cell_moves": MOVES},
       "explained_by_kind_and_place": {k_: round(v, 4) for k_, v in EXPL.items()}, "tree_importance": imp.head(15).round(4).to_dict(),
       "network": {"cells": int(nC), "tied_pairs": int(tied.sum() / 2), "stability_r": round(stab, 4), "decay": DEC.round(6).to_dict(orient="records"), "top10_overlap_with_nearest10": round(float(ov), 4), "median_weighted_km": round(float(np.nanmedian(dmed)), 2),
                   "spearman_dep_km": round(float(pd.Series(DEP[tied]).corr(pd.Series(KM[tied]), method="spearman")), 4), "lag_tests": LAGT.round(4).to_dict(orient="index"), "pairs_by_distance": PAIRT.round(4).to_dict(orient="records"), "all_people_pairs": ALLP}}
(LOGS / "part5_hot_zones_log.json").write_text(json.dumps(log, indent=2, default=str, ensure_ascii=False)); print("written", sorted(p.name for p in FIG.glob("f7[7-8]_*.png")))
