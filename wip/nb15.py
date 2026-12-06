# %%
# notebook 15, does status protect a place? Sociology has long described status as deference that is given and not returned (Gould
# 2002): a place earns it when people come to it from areas that it does not visit back, and more so when those visitors themselves come from
# places that others seek out. The question asked here, and written down before looking at the answer: on the typhoon Saturday, when going
# out had a real cost, did people still choose high-status places over ordinary ones at the same distance from home? If status protects,
# trips to high-status areas fell less than trips of the same length to other areas; if a storm turns people toward shelter and errands,
# they fell more. The same test is repeated on the emergency fortnight, and two open-weight assistants are asked which named areas carry
# status and which would hold up in a typhoon. Kernel: Python (yjmob), GPU node for the assistants, about 15 minutes
import os, json, time, subprocess
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, scipy.sparse as sp
from scipy.stats import spearmanr
ROOT, REPO = Path("/projects/ancz7294/yjmob"), Path("/projects/ancz7294/agent-reliability-under-disruption")
PROC = ROOT / "data/processed"; FIG, SAMPLE, LOGS = REPO / "site/src/assets/figures", REPO / "data/samples", REPO / "logs"
SEED = 20260917; rng = np.random.default_rng(SEED)
HYPOTHESIS = ("written before the test was run: on the typhoon Saturday, trips to high-status areas fell less than trips of the same length, "
              "from the same home area, to areas of lower status (status protects). The opposite sign would mean the storm pushed people toward ordinary places")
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

print(HYPOTHESIS)
days = pd.read_parquet(PROC / "day_table.parquet").set_index("d").sort_index(); TYPE = np.where(days.holiday_like, 3, np.where(days.phase == 6, 1, np.where(days.phase == 0, 2, 0))); TY = 27
G = json.loads((LOGS / "part5_names_log.json").read_text())["grid"]; CW, CH = G["cell_m"]
geo = pd.read_parquet(PROC / "cell_geo.parquet"); geo["c"] = (geo.x - 1) * 200 + geo.y - 1; geo = geo.set_index("c").sort_index()
named = pd.read_parquet(PROC / "cell_places_named.parquet"); FAMS = [c for c in named.columns if c.startswith("family: ")]
FA = np.zeros((40000, len(FAMS))); FA[(named.index.get_level_values(0) - 1) * 200 + named.index.get_level_values(1) - 1] = named[FAMS].to_numpy(); FAMN = [f.replace("family: ", "") for f in FAMS]
an = pd.read_parquet(PROC / "yjmob_analysis.parquet", columns=["uid", "d", "t", "x", "y"]); an["c"] = (an.x.astype("int32") - 1) * 200 + an.y.astype("int32") - 1
pa = pd.read_parquet(PROC / "person_anchors.parquet"); NU = int(an.uid.max()) + 1
home, work = np.full(NU, -1), np.full(NU, -1); home[pa.index] = (pa.home // 256 - 1) * 200 + pa.home % 256 - 1
wk = pa.day_anchor.notna() & (pa.day_anchor != pa.home); work[pa.index[wk]] = ((pa.day_anchor[wk] // 256 - 1) * 200 + pa.day_anchor[wk] % 256 - 1).astype(int)
# a chosen visit: two half hours or more in a cell that is neither within one cell of the person's home nor within one cell of their daytime place
V = an.groupby(["uid", "d", "c"], sort=False).agg(n=("t", "size"), t0=("t", "min")).reset_index(); V = V[V.n >= 2]
near = lambda a, b: (b >= 0) & (np.maximum(np.abs(a // 200 - b // 200), np.abs(a % 200 - b % 200)) <= 1)
u = V.uid.to_numpy(); V = V[~near(V.c.to_numpy(), home[u]) & ~near(V.c.to_numpy(), work[u]) & (home[u] >= 0)].reset_index(drop=True)
# areas: blocks of 4 by 4 cells (about 1.8 km east-west by 2.2 km north-south), the unit at which status is measured
BLK = lambda c: (c // 200 // 4) * 50 + (c % 200 // 4); V["dest"] = BLK(V.c.to_numpy()); V["orig"] = BLK(home[V.uid.to_numpy()])
V["km"] = np.hypot((V.c // 200 - home[V.uid] // 200) * CH, (V.c % 200 - home[V.uid] % 200) * CW) / 1000
ORD = np.array([d for d in range(60) if d != TY]); SAT = np.array([d for d in ORD if TYPE[d] == 1])
print(f"{len(V):,} chosen visits by {V.uid.nunique():,} people | median trip from home {V.km.median():.1f} km | ordinary Saturdays: {len(SAT)}")

# %%
# the status of an area, from ordinary days only. F[a, b] counts the chosen visitor-days of people living in area a to area b. Status is the
# PageRank of that network (a visit from a sought-after area counts for more) and, as a plainer check, the share of an area's chosen
# exchanges that it receives rather than sends: (visits in minus visits out) over (in plus out)
Vo_ = V[V.d.isin(ORD)]; F = sp.coo_matrix((np.ones(len(Vo_)), (Vo_.orig, Vo_.dest)), shape=(2500, 2500)).tocsr(); F.setdiag(0); F.eliminate_zeros()
def pagerank(Fm, alpha=0.85, it=200):
    out = np.asarray(Fm.sum(1)).ravel(); P_ = sp.diags(np.where(out > 0, 1 / np.maximum(out, 1), 0)) @ Fm; n = Fm.shape[0]; r = np.full(n, 1 / n); dang = out == 0
    for _ in range(it): r = alpha * (P_.T @ r + r[dang].sum() / n) + (1 - alpha) / n
    return r / r.sum()
PR = pagerank(F); IN, OUT = np.asarray(F.sum(0)).ravel(), np.asarray(F.sum(1)).ravel(); NET = (IN - OUT) / np.maximum(IN + OUT, 1)
cent = lambda b: np.hypot((b // 50 * 4 + 1.5 - 134) * CH, (b % 50 * 4 + 1.5 - 76) * CW) / 1000
A = pd.DataFrame({"block": np.arange(2500), "visits in": IN, "visits out": OUT, "pagerank": PR, "net attraction": NET, "km to Nagoya Station": cent(np.arange(2500))})
A["origins"] = np.asarray((F > 0).sum(0)).ravel(); A["mean km travelled"] = Vo_.groupby("dest").km.mean().reindex(A.block).to_numpy()
fam_b = pd.DataFrame(FA).groupby(BLK(np.arange(40000))).sum(); fam_b.columns = FAMN; A = A.join(fam_b, on="block")
cg = geo.reset_index(); cg["block"] = BLK(cg.c.to_numpy()); cg["vis"] = np.bincount(Vo_.c, minlength=40000)[cg.c]
lab = cg.sort_values("vis", ascending=False).drop_duplicates("block").set_index("block"); A["name"] = (lab.station.reindex(A.block).astype(str) + ", " + lab.town.reindex(A.block).astype(str)).to_numpy()
A["lat"], A["lon"] = lab.lat.reindex(A.block).to_numpy(), lab.lon.reindex(A.block).to_numpy()
B = A[(A["visits in"] >= 300) & (A["visits out"] >= 100)].copy(); B["status"] = (np.log(B.pagerank) - np.log(B.pagerank).mean()) / np.log(B.pagerank).std()
print(f"{len(B):,} areas with 300 or more chosen visits in and 100 or more out | status (log PageRank) against: net attraction r = {np.corrcoef(B.status, B['net attraction'])[0, 1]:+.2f}, "
      f"distinct home areas r = {np.corrcoef(B.status, np.log(B.origins))[0, 1]:+.2f}, km travelled r = {np.corrcoef(B.status, B['mean km travelled'])[0, 1]:+.2f}, km to Nagoya Station r = {np.corrcoef(B.status, B['km to Nagoya Station'])[0, 1]:+.2f}")
top = B.sort_values("status", ascending=False); print("highest status:", "; ".join(f"{n} ({s:+.1f})" for n, s in zip(top.name.head(12), top.status.head(12)))); print("lowest status:", "; ".join(f"{n} ({s:+.1f})" for n, s in zip(top.name.tail(6), top.status.tail(6))))
fs = B[FAMN].div(B[FAMN].sum(1).replace(0, 1), axis=0); print("status against the mix of places (r):", {f: round(float(np.corrcoef(B.status, fs[f])[0, 1]), 2) for f in FAMN})

# %%
# the test. For every pair of home area and destination area, trips on the typhoon Saturday are set against the same pair's mean on the
# other seven Saturdays. A Poisson model with one term for each home area (so a home area's own drop, from rain or closed lines, is taken out)
# asks how a trip's survival depends on the destination's status, at the same distance (bands of 1 km up to 10 km, then wider) and with the
# destination's mix of places held fixed. A positive status term means status protected the place. 95% intervals from 200 redraws of home areas
def pair_table(target_days, base_days, scale):
    v = V[V.dest.isin(B.block)]; key = v.orig.to_numpy().astype(np.int64) * 2500 + v.dest.to_numpy()
    t_ = pd.Series(np.isin(v.d, target_days)).groupby(key).sum(); b_ = pd.Series(np.isin(v.d, base_days)).groupby(key).sum() * scale; km = v.groupby(key).km.median()
    P_ = pd.DataFrame({"y": t_, "e": b_, "km": km}); P_ = P_[P_.e > 0].reset_index(names="key"); P_["orig"], P_["dest"] = P_.key // 2500, P_.key % 2500; return P_
KMB = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 200]
def design(P_):                                                               # destination status and size, distance bands, destination mix (home areas are handled in fit)
    Xd = pd.get_dummies(pd.cut(P_.km, KMB, right=False)).astype(float).to_numpy()[:, 1:]; bb = B.set_index("block").loc[P_.dest]
    Xk = fs.set_index(B.block).loc[P_.dest][FAMN[1:]].to_numpy(); Xs = np.c_[bb.status.to_numpy(), np.log(bb["visits in"].to_numpy()) - np.log(B["visits in"]).mean()]
    return np.c_[Xs, Xd, Xk]
def fit(P_, X=None, it=40):
    # Poisson regression of trips on the design, with one free term for each home area, offset by the expected trips. The home-area terms
    # are profiled out exactly (each equals log of the area's trips over its fitted expected trips), which leaves a conditional logit in the
    # few remaining coefficients, solved by Newton steps
    X = design(P_) if X is None else X; g = pd.factorize(P_.orig)[0]; y, e = P_.y.to_numpy(float), P_.e.to_numpy(float); Yg = np.bincount(g, weights=y); keep = Yg[g] > 0
    X, g, y, e = X[keep], pd.factorize(g[keep])[0], y[keep], e[keep]; Yg = np.bincount(g, weights=y); X = X - X.mean(0); b = np.zeros(X.shape[1]); ridge = 1e-6 * np.eye(X.shape[1])
    for _ in range(it):
        eta = X @ b; w = e * np.exp(eta - eta.max()); Sg = np.bincount(g, weights=w); p = w / Sg[g]
        xb = np.stack([np.bincount(g, weights=p * X[:, j]) for j in range(X.shape[1])], 1); r = y - Yg[g] * p; grad = X.T @ r
        Hm = (X * (Yg[g] * p)[:, None]).T @ X - (xb * Yg[:, None]).T @ xb + ridge; step = np.linalg.solve(Hm, grad); b += step
        if np.abs(step).max() < 1e-9: break
    return b
def status_test(target_days, base_days, scale, R=200):
    P_ = pair_table(target_days, base_days, scale); X = design(P_); b0 = fit(P_, X); origs = P_.orig.unique(); g = np.random.default_rng(SEED); boots = []
    by_o = {o: np.where(P_.orig.to_numpy() == o)[0] for o in origs}
    for _ in range(R):
        pick = g.choice(origs, len(origs)); ix = np.concatenate([by_o[o] for o in pick]); Pb = P_.iloc[ix].copy(); Pb["orig"] = np.repeat(np.arange(len(pick)), [len(by_o[o]) for o in pick]); boots.append(fit(Pb, X[ix])[:2])
    boots = np.array(boots); return P_, {"pairs": int(len(P_)), "trips expected": float(P_.e.sum()), "trips seen": int(P_.y.sum()), "status": float(b0[0]), "status 2.5%": float(np.percentile(boots[:, 0], 2.5)), "status 97.5%": float(np.percentile(boots[:, 0], 97.5)),
                                         "size": float(b0[1]), "size 2.5%": float(np.percentile(boots[:, 1], 2.5)), "size 97.5%": float(np.percentile(boots[:, 1], 97.5))}
t0 = time.time(); PT, RES_T = status_test([TY], SAT, 1 / len(SAT)); print(f"{time.time() - t0:.0f} s")
print(f"typhoon Saturday: {RES_T['pairs']:,} home-destination pairs, {RES_T['trips seen']:,} trips against {RES_T['trips expected']:,.0f} expected ({RES_T['trips seen'] / RES_T['trips expected'] - 1:+.1%})")
print(f"   one sd more status: trips {np.expm1(RES_T['status']):+.1%} (95% interval {np.expm1(RES_T['status 2.5%']):+.1%} to {np.expm1(RES_T['status 97.5%']):+.1%}) | size of the area, per doubling of its visits: {np.expm1(RES_T['size'] * np.log(2)):+.1%}")
# placebo: each ordinary Saturday in turn against the other six, the same model. If the test is fair, these should scatter around zero
PLAC = []
for s in SAT:
    P_ = pair_table([s], np.setdiff1d(SAT, [s]), 1 / (len(SAT) - 1)); PLAC.append(float(fit(P_)[0]))
print("the same status term on each ordinary Saturday against the other six:", [round(float(np.expm1(b)), 3) for b in PLAC], f"| sd {np.std(PLAC):.3f}; typhoon {RES_T['status']:+.3f} is {abs(RES_T['status'] - np.mean(PLAC)) / np.std(PLAC, ddof=1):.1f} sd from their mean")
# how the answer depends on distance: the status term fitted separately for short, middle and long trips
BAND = {}
for nm, lo, hi in [("under 3 km", 0, 3), ("3 to 10 km", 3, 10), ("10 km or more", 10, 200)]:
    P_ = PT[(PT.km >= lo) & (PT.km < hi)].reset_index(drop=True); BAND[nm] = {"pairs": int(len(P_)), "status": float(fit(P_)[0]), "trips change": float(P_.y.sum() / P_.e.sum() - 1)}
print("by trip length:", {k: {"trips": f"{v['trips change']:+.1%}", "one sd more status": f"{np.expm1(v['status']):+.1%}"} for k, v in BAND.items()})

# %%
# the emergency fortnight, with the same model: each emergency day against ordinary days of its own kind, the pairs summed over the fortnight.
# The emergency block lies at an unknown distance from the ordinary weeks (notebook 13), so the home areas' own terms carry more weight here
def pair_table_multi(targets):
    parts = []
    for k in range(4):
        tg = [d for d in targets if TYPE[d] == k]
        if not tg: continue
        bs = np.array([d for d in ORD if TYPE[d] == k]); parts.append(pair_table(tg, bs, len(tg) / len(bs)))
    P_ = pd.concat(parts).groupby(["key", "orig", "dest"], as_index=False).agg(y=("y", "sum"), e=("e", "sum"), km=("km", "median")); return P_
PE = pair_table_multi(list(range(60, 75))); XE = design(PE); bE = fit(PE, XE); origsE = PE.orig.unique(); byE = {o: np.where(PE.orig.to_numpy() == o)[0] for o in origsE}; gE = np.random.default_rng(SEED); bootE = []
for _ in range(200):
    pick = gE.choice(origsE, len(origsE)); ix = np.concatenate([byE[o] for o in pick]); Pb = PE.iloc[ix].copy(); Pb["orig"] = np.repeat(np.arange(len(pick)), [len(byE[o]) for o in pick]); bootE.append(fit(Pb, XE[ix])[0])
RES_E = {"pairs": int(len(PE)), "trips expected": float(PE.e.sum()), "trips seen": int(PE.y.sum()), "status": float(bE[0]), "status 2.5%": float(np.percentile(bootE, 2.5)), "status 97.5%": float(np.percentile(bootE, 97.5))}
print(f"emergency fortnight: {RES_E['trips seen']:,} trips against {RES_E['trips expected']:,.0f} expected ({RES_E['trips seen'] / RES_E['trips expected'] - 1:+.1%}) | one sd more status: {np.expm1(RES_E['status']):+.1%} "
      f"({np.expm1(RES_E['status 2.5%']):+.1%} to {np.expm1(RES_E['status 97.5%']):+.1%})")
# who still went to the high-status areas on the typhoon day: the people who did, against the people who usually do on Saturdays
hi_b = set(B.block[B.status >= B.status.quantile(0.9)]); vs = V[V.d.isin(list(SAT) + [TY]) & V.dest.isin(B.block)].copy(); vs["hi"] = vs.dest.isin(hi_b); vs["typhoon"] = vs.d == TY
WHO = vs.groupby("typhoon").agg(trips=("hi", "size"), share_to_top_tenth=("hi", "mean"), median_km=("km", "median"), start_hour=("t0", lambda s: s.mean() / 2)); WHO.index = ["ordinary Saturdays", "typhoon Saturday"]
WHO["trips"] = WHO.trips.astype(float); WHO.loc["ordinary Saturdays", "trips"] /= len(SAT); print(WHO.round(3).to_string())
hi_trip = vs[vs.hi].groupby("typhoon").km.median(); print(f"median trip to a top-tenth area: {hi_trip[False]:.1f} km on ordinary Saturdays, {hi_trip[True]:.1f} km on the typhoon Saturday")

# %%
# what two open-weight assistants believe. Gemma 4 (31B, Google, 2026) and Qwen3.6 (35B with 3B active, Alibaba, 2026), run locally with
# vLLM (code/assistants_rank_places.py, GPU node), were shown the 30 busiest areas by station, city and their most common kinds of places,
# three times in different orders, and asked to rank them by status and to guess each one's change on a typhoon Saturday. Their answers are
# set against the status measured above and against what the typhoon Saturday really did to each area
AS = B.assign(station=lab.station.reindex(B.block).to_numpy(), town=lab.town.reindex(B.block).to_numpy()).sort_values("visits in", ascending=False).drop_duplicates("station").head(30).copy()
AS["id"] = [f"A{i + 1:02d}" for i in range(len(AS))]
named_cells = pd.read_parquet(PROC / "cell_places_named.parquet"); CATS = [c for c in named_cells.columns if not c.startswith("family: ")]
PLc = np.zeros((40000, len(CATS))); PLc[(named_cells.index.get_level_values(0) - 1) * 200 + named_cells.index.get_level_values(1) - 1] = named_cells[CATS].to_numpy(); PLb = pd.DataFrame(PLc).groupby(BLK(np.arange(40000))).sum(); PLb.columns = CATS
AS["places"] = [", ".join(f"{k} {int(v)}" for k, v in PLb.loc[b].sort_values(ascending=False).head(5).items() if v > 0) for b in AS.block]
ADIR = Path("/scratch/alpine/ancz7294/tmp/m5"); (ADIR / "areas.json").write_text(json.dumps(AS[["id", "block", "station", "town", "places"]].to_dict(orient="records"), ensure_ascii=False, indent=1))
sat_v = V[V.d.isin(SAT)].groupby("dest").size() / len(SAT); ty_v = V[V.d == TY].groupby("dest").size(); AS["typhoon change, real"] = (ty_v.reindex(AS.block).fillna(0).to_numpy() / sat_v.reindex(AS.block).to_numpy()) - 1
AS["status rank"] = AS.status.rank(ascending=False)
ASSIST = {}
for nm in ["gemma-4-31b", "qwen3.6-35b-a3b"]:
    f_ = ADIR / f"assistants_{nm}.json"
    if not f_.exists(): print(f"{nm}: no answers yet (run code/assistants_rank_places.py on a GPU node)"); continue
    J = json.loads(f_.read_text()); ranks, chg, ok_runs = [], [], 0
    for r_ in J["runs"]:
        p_ = r_["parsed"] or {}; rk = p_.get("ranking", []); tc = p_.get("typhoon_change", {})
        if sorted(rk) == sorted(AS.id): ranks.append(pd.Series(np.arange(1, len(rk) + 1), index=rk)); ok_runs += 1
        if tc: chg.append(pd.Series({k: float(v) for k, v in tc.items() if k in set(AS.id)}))
    if ranks: AS[f"{nm} rank"] = pd.concat(ranks, axis=1).mean(1).reindex(AS.id).to_numpy()
    if chg: AS[f"{nm} typhoon"] = pd.concat(chg, axis=1).mean(1).reindex(AS.id).to_numpy() / 100
    ASSIST[nm] = {"model": J["model"], "runs": len(J["runs"]), "complete rankings": ok_runs, "seconds": J["seconds"],
                  "rank agreement between orderings": round(float(np.mean([spearmanr(ranks[i].reindex(AS.id), ranks[j].reindex(AS.id))[0] for i in range(len(ranks)) for j in range(i + 1, len(ranks))])), 3) if len(ranks) > 1 else None}
    if ranks: ASSIST[nm]["status rank vs data"] = round(float(spearmanr(AS[f"{nm} rank"], AS["status rank"])[0]), 3)
    if chg: ASSIST[nm].update({"typhoon guess vs real (rank corr)": round(float(spearmanr(AS[f"{nm} typhoon"], AS["typhoon change, real"], nan_policy="omit")[0]), 3), "mean guess": round(float(AS[f"{nm} typhoon"].mean()), 3),
                               "mean absolute miss": round(float((AS[f"{nm} typhoon"] - AS["typhoon change, real"]).abs().mean()), 3)})
DATA_PRED = {"status vs real typhoon change (rank corr)": round(float(spearmanr(AS.status, AS["typhoon change, real"])[0]), 3), "km to Nagoya Station vs real typhoon change": round(float(spearmanr(AS["km to Nagoya Station"], AS["typhoon change, real"])[0]), 3),
             "mean real change": round(float(AS["typhoon change, real"].mean()), 3)}
print(json.dumps(ASSIST, indent=1)); print(DATA_PRED)
cols = ["id", "station", "town", "status", "status rank", "typhoon change, real"] + [c for c in AS.columns if c.endswith(" rank") and c != "status rank"] + [c for c in AS.columns if c.endswith(" typhoon")]
print(AS[cols].round(2).to_string(index=False))

# %%
# figures: the status map and the test, and the assistants against the data
fig, axes = plt.subplots(1, 4, figsize=(22, 5.4), gridspec_kw={"width_ratios": [1.05, 0.8, 0.95, 1], "wspace": 0.34})
ax = axes[0]; bb = B.sort_values("status"); sc_ = ax.scatter(bb.lon, bb.lat, c=bb.status, s=np.sqrt(bb["visits in"]) / 2.5, cmap="viridis", alpha=0.85, lw=0); ax.grid(False)
lab_pts = B.assign(town=lab.town.reindex(B.block).to_numpy()).sort_values("status", ascending=False).drop_duplicates("town").head(7)
for r_, (dx_, dy_) in zip(lab_pts.itertuples(), [(-40, 22), (30, 26), (34, -18), (-34, -20), (30, 10), (-30, 14), (26, -16)]):
    ax.annotate(r_.name.split(",")[0] + ("" if r_.name.split(", ")[-1] == r_.name.split(",")[0] else f", {r_.name.split(', ')[-1]}"), (r_.lon, r_.lat), xytext=(dx_, dy_), textcoords="offset points", fontsize=7.5, ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none", alpha=0.8), arrowprops=dict(arrowstyle="-", color="#52514e", lw=0.6))
fig.colorbar(sc_, ax=ax, fraction=0.046).ax.set_title("status\n(sd)", fontsize=8.5); ax.set(xlabel="longitude", ylabel="latitude"); ax.set_title(f"Status of {len(B):,} areas, from who visits whom\n(size: chosen visits received)", fontsize=10.5)
ax = axes[1]; yy_ = np.arange(len(BAND))[::-1]; vals = [v["trips change"] * 100 for v in BAND.values()]
ax.barh(yy_, vals, color=C[7], alpha=0.8, height=0.55)
for y_, v in zip(yy_, vals): ax.text(v + 2, y_, f"{v:.0f}%", ha="left", va="center", fontsize=10, color="#fcfcfb", fontweight="bold")
ax.set_yticks(yy_); ax.set_yticklabels(list(BAND), fontsize=9); ax.set(xlim=(-100, 0), xlabel="trips against usual Saturdays (%)"); ax.yaxis.grid(False)
ax.set_title("The typhoon Saturday cut\ntrips by distance", fontsize=10.5)
ax = axes[2]; ax.axvline(0, color="#c3c2b7", lw=1)
ax.scatter(np.expm1(PLAC) * 100, np.full(len(PLAC), 2), s=40, color="#7d838c", zorder=3); ax.text(np.expm1(max(PLAC)) * 100 + 2, 2, "each ordinary\nSaturday", va="center", fontsize=8, color="#52514e")
for y_, R_, col, mk, nm in [(1, RES_T, C[7], "o", "typhoon Saturday"), (0, RES_E, C[1], "s", "emergency fortnight")]:
    m_, lo_, hi_ = np.expm1(R_["status"]) * 100, np.expm1(R_["status 2.5%"]) * 100, np.expm1(R_["status 97.5%"]) * 100
    ax.errorbar([m_], [y_], xerr=[[m_ - lo_], [hi_ - m_]], fmt=mk, color=col, capsize=4, ms=7); ax.text(hi_ + 2, y_, nm, va="center", fontsize=8.5, color=col)
ax.set_yticks([]); ax.set_ylim(-0.6, 2.6); ax.set_xlim(-12, 48); ax.set(xlabel="trips per sd more status, same distance and home area (%)")
ax.set_title("Status protected no more than\non an ordinary Saturday (95% intervals)", fontsize=10.5)
ax = axes[3]; ax.axhline(0, color="#c3c2b7", lw=0.8)
for nm, col in [("gemma-4-31b", C[2]), ("qwen3.6-35b-a3b", C[6])]:
    if f"{nm} typhoon" in AS: ax.scatter(AS["typhoon change, real"] * 100, AS[f"{nm} typhoon"] * 100, s=34, color=col, alpha=0.8, label=f"{ASSIST[nm]['model'].split('/')[1]} (rank corr {ASSIST[nm]['typhoon guess vs real (rank corr)']:+.2f})")
lim = [-100, 0]; ax.plot(lim, lim, ls="--", color="#898781", lw=1); ax.set(xlim=lim, ylim=lim, xlabel="real change on the typhoon Saturday (%)", ylabel="the assistant's guess (%)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Two assistants guess each of the\n30 busiest areas' typhoon Saturday", fontsize=10.5)
save(fig, "f80_status_and_typhoon")
T35 = AS[cols].copy(); T35["typhoon change, real"] = (T35["typhoon change, real"] * 100).round(0).astype(int).astype(str) + "%"; T35["status"] = T35.status.round(1); T35["status rank"] = T35["status rank"].astype(int)
for c in T35.columns:
    if c.endswith(" typhoon"): T35[c] = (T35[c] * 100).round(0).astype("Int64").astype(str) + "%"
    if c.endswith(" rank") and c != "status rank": T35[c] = T35[c].round(1)
T35 = T35.rename(columns={"typhoon change, real": "typhoon Saturday, real", "gemma-4-31b rank": "Gemma 4: status rank", "qwen3.6-35b-a3b rank": "Qwen3.6: status rank", "gemma-4-31b typhoon": "Gemma 4: typhoon guess", "qwen3.6-35b-a3b typhoon": "Qwen3.6: typhoon guess"})
table_png(T35.head(30), "t35_assistants_and_status", "The 30 busiest areas: status from the data, the typhoon Saturday, and what two open-weight assistants said (status rank: mean over three orderings)", 19,
          widths=[0.05, 0.14, 0.09, 0.06, 0.08, 0.11, 0.11, 0.11, 0.12, 0.12])

# %%
# outputs: the area table for the map and every number of this notebook in one log
A.to_parquet(PROC / "area_status.parquet", index=False); AS.round(4).to_csv(SAMPLE / "assistants_and_status_areas.csv", index=False)
for nm in ASSIST: (REPO / "data/samples" / f"assistants_{nm}.json").write_text((ADIR / f"assistants_{nm}.json").read_text())
log = {"hypothesis": HYPOTHESIS, "chosen_visits": int(len(V)), "areas": int(len(B)), "status_correlations": {"net attraction": round(float(np.corrcoef(B.status, B["net attraction"])[0, 1]), 3), "origins": round(float(np.corrcoef(B.status, np.log(B.origins))[0, 1]), 3),
       "km to Nagoya Station": round(float(np.corrcoef(B.status, B["km to Nagoya Station"])[0, 1]), 3)}, "top_status": list(zip(top.name.head(15), top.status.head(15).round(2))),
       "typhoon": RES_T, "placebo_saturdays": [round(float(b), 4) for b in PLAC], "bands": BAND, "emergency": RES_E, "who_went": WHO.round(4).to_dict(orient="index"), "hi_trip_km": {"ordinary": float(hi_trip[False]), "typhoon": float(hi_trip[True])},
       "assistants": ASSIST, "data_predictors": DATA_PRED}
(LOGS / "part5_status_log.json").write_text(json.dumps(log, indent=2, default=str, ensure_ascii=False)); print("written", sorted(p.name for p in FIG.glob("f80_*.png")) + ["t35_assistants_and_status.png"])
