# %%
# # Where will this person be next? Next-place models for the Nagoya tab
#
# Notebook 16. The six model families of the course (Naive Bayes, decision tree, logistic regression,
# AdaBoost, gradient boosting, XGBoost) are trained here on a new question: from where a person was last
# seen, which of their own places will they be at in their next record of the same day? Places are personal,
# so one model serves everyone: the home area, the daytime place, three other places the person visits most,
# or somewhere new. Two yardsticks run beside the models: "stays put" (the last place again) and "habit"
# (the place this person is most often at in this hour on this kind of day).
#
# People: the dev people train (habit and places from days 0 to 29, next-place rows from days 30 to 40) and
# validate (rows from days 41 to 44); the eval people, never used to fit anything, are the test (habit and
# places from days 0 to 44 without the typhoon day 27, rows from day 27 and days 45 to 74). The models are
# told the hour, the kind of day (workday, Saturday, Sunday, holiday) and nothing about typhoons or the
# emergency. Settings are chosen by validation accuracy, as on the XGBoost tab.
import numpy as np, pandas as pd, json, time, os, warnings
warnings.filterwarnings("ignore")
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

P = "/projects/ancz7294/yjmob/data/processed"
R = "/projects/ancz7294/agent-reliability-under-disruption"
OUT = f"{R}/site/public/data/nagoya"; os.makedirs(OUT, exist_ok=True)
LOGF = f"{R}/logs/part5_next_place_log.json"
T0 = time.time(); LOG = {}
A = pd.read_parquet(f"{P}/yjmob_analysis.parquet", columns=["uid", "d", "t", "x", "y", "split"])
A["split"] = A["split"].astype(str)
for c in ["d", "t", "x", "y"]: A[c] = A[c].astype(np.int32)
D = pd.read_parquet(f"{P}/day_table.parquet").set_index("d")
def day_kind(d):
    r = D.loc[d]
    if d == 27: return "typhoon"
    if r.holiday_like: return "holiday"
    if r.weekend: return "saturday" if r.phase == 6 else "sunday"
    return "workday"
DK = np.array([day_kind(d) for d in range(75)])
FK = np.where(DK == "typhoon", "saturday", DK)          # what the models are told: the typhoon day is just a Saturday
KINDS = ["workday", "saturday", "sunday", "holiday"]
print(A.shape, pd.Series(DK).value_counts().to_dict(), round(time.time() - T0), "s")

# %%
# ## Each person's own places
# Home = the square seen most between 00:00 and 06:00, daytime place = the square seen most on workdays
# between 10:00 and 16:00 (only if it lies outside the home block), then three more places, each the most
# visited square (seen at least 3 times) outside the blocks already taken. A place is its square and the
# 8 around it (a 3 by 3 block, about 1.4 by 1.7 km), which absorbs the jitter between neighbouring squares.
CL = ["home area", "daytime place", "place 3", "place 4", "place 5", "somewhere new"]
REP = [("hx", "hy"), ("ax", "ay"), ("c1x", "c1y"), ("c2x", "c2y"), ("c3x", "c3y")]

def mode_cell(df):
    n = df.groupby(["uid", "x", "y"]).size().reset_index(name="n")
    return n.sort_values(["uid", "n"]).groupby("uid").tail(1).set_index("uid")[["x", "y"]]

def build_places(H):
    home = mode_cell(H[H.t < 12]); allm = mode_cell(H)
    home = home.reindex(allm.index).fillna(allm)
    day = mode_cell(H[H.t.between(20, 31) & (DK[H.d.to_numpy()] == "workday")])
    pl = pd.DataFrame({"hx": home.x, "hy": home.y}).join(day.rename(columns={"x": "ax", "y": "ay"}))
    near = ((pl.ax - pl.hx).abs() <= 1) & ((pl.ay - pl.hy).abs() <= 1)
    pl.loc[near, ["ax", "ay"]] = np.nan
    cnt = H.groupby(["uid", "x", "y"]).size().reset_index(name="n").join(pl, on="uid")
    def blk(df, cx, cy): return ((df.x - df[cx]).abs() <= 1) & ((df.y - df[cy]).abs() <= 1)
    free = ~blk(cnt, "hx", "hy") & ~blk(cnt, "ax", "ay")
    for k in (1, 2, 3):
        top = cnt[free & (cnt.n >= 3)].sort_values(["uid", "n"]).groupby("uid").tail(1).set_index("uid")
        pl[f"c{k}x"], pl[f"c{k}y"] = top.x, top.y
        cnt = cnt.join(pl[[f"c{k}x", f"c{k}y"]], on="uid")
        free &= ~blk(cnt, f"c{k}x", f"c{k}y")
    return pl.astype(float)

def assign(Rr, pl):
    M = pl.reindex(Rr.uid.to_numpy())
    cls = np.full(len(Rr), 5, np.int8); x, y = Rr.x.to_numpy(), Rr.y.to_numpy()
    for k in range(4, -1, -1):
        cx, cy = M[REP[k][0]].to_numpy(), M[REP[k][1]].to_numpy()
        cls[(np.abs(x - cx) <= 1) & (np.abs(y - cy) <= 1)] = k
    return cls

def build_habit(H, pl):
    """For each person, kind of day group (workday or rest day) and hour: the share of records at each place,
    smoothed with the neighbouring hours and pulled towards the person's own mix for that group."""
    upos = pd.Series(np.arange(len(pl)), index=pl.index)
    cls = assign(H, pl); g = (DK[H.d.to_numpy()] != "workday").astype(int); h = H.t.to_numpy() // 2
    idx = ((upos.reindex(H.uid.to_numpy()).to_numpy() * 2 + g) * 24 + h) * 6 + cls
    C = np.bincount(idx, minlength=len(pl) * 2 * 24 * 6).reshape(len(pl), 2, 24, 6).astype(np.float32)
    Cs = C + 0.5 * np.roll(C, 1, axis=2) + 0.5 * np.roll(C, -1, axis=2)
    G = C.sum(axis=2, keepdims=True); pg = (G + 0.5) / (G.sum(axis=3, keepdims=True) + 3)
    hab = (Cs + 3 * pg) / (Cs.sum(axis=3, keepdims=True) + 3)
    tot = C.sum(axis=(1, 2)); share = tot / np.maximum(tot.sum(1, keepdims=True), 1)
    ncell = H.groupby("uid").apply(lambda s: s.x.astype(np.int64).mul(256).add(s.y).nunique()).reindex(pl.index).fillna(1).to_numpy()
    person = pd.DataFrame({"home_share": share[:, 0], "day_share": share[:, 1], "top5_share": share[:, :5].sum(1), "log_cells": np.log(ncell)}, index=pl.index)
    return hab, upos, person

dev, ev = A[A.split == "dev"], A[A.split == "eval"]
Hd = dev[dev.d <= 29]; He = ev[(ev.d <= 44) & (ev.d != 27)]
pl_d, pl_e = build_places(Hd), build_places(He)
hab_d, up_d, per_d = build_habit(Hd, pl_d); hab_e, up_e, per_e = build_habit(He, pl_e)
print("people dev", len(pl_d), "eval", len(pl_e), "| eval with a daytime place", round(pl_e.ax.notna().mean(), 3), "| with place 3", round(pl_e.c1x.notna().mean(), 3), round(time.time() - T0), "s")

# %%
# ## Next-place rows
# One row per record that has an earlier record on the same day: where the person was last seen, how long
# ago, the hour, the kind of day, the habit for this hour, and a few facts about the person's ordinary weeks.
KMX, KMY = 0.553, 0.456     # km per square north-south (x) and east-west (y)
def km(x1, y1, x2, y2): return np.sqrt(((x1 - x2) * KMX) ** 2 + ((y1 - y2) * KMY) ** 2)

def make_rows(Rr, pl, hab, upos, person):
    Rr = Rr[Rr.uid.isin(pl.index)].sort_values(["uid", "d", "t"]).reset_index(drop=True)
    cls = assign(Rr, pl)
    u, d, t, x, y = (Rr[c].to_numpy() for c in ["uid", "d", "t", "x", "y"])
    has = np.r_[False, (u[1:] == u[:-1]) & (d[1:] == d[:-1])]
    pc, pt, px, py = np.r_[-1, cls[:-1]], np.r_[-1, t[:-1]], np.r_[-1, x[:-1]], np.r_[-1, y[:-1]]
    k = np.where(has)[0]
    fk = FK[d[k]]; g = (fk != "workday").astype(int); up = upos.reindex(u[k]).to_numpy()
    Hc = hab[up, g, t[k] // 2]
    M = pl.reindex(u[k]); ps = person.reindex(u[k])
    F = pd.DataFrame({"t": t[k], "sin": np.sin(2 * np.pi * t[k] / 48), "cos": np.cos(2 * np.pi * t[k] / 48),
                      "gap": np.minimum(t[k] - pt[k], 12)})
    for kk in KINDS: F[f"is_{kk}"] = (fk == kk).astype(int)
    for c in range(6): F[f"last_{c}"] = (pc[k] == c).astype(int)
    for c in range(6): F[f"habit_{c}"] = Hc[:, c]
    F["habit_last"] = Hc[np.arange(len(k)), pc[k]]
    F["km_last_home"] = km(px[k], py[k], M.hx.to_numpy(), M.hy.to_numpy())
    F["km_last_day"] = np.nan_to_num(km(px[k], py[k], M.ax.to_numpy(), M.ay.to_numpy()), nan=-1)
    for c in ["home_share", "day_share", "top5_share", "log_cells"]: F[c] = ps[c].to_numpy()
    meta = pd.DataFrame({"uid": u[k], "d": d[k], "t": t[k], "x": x[k], "y": y[k], "px": px[k], "py": py[k],
                         "y_true": cls[k], "last": pc[k], "habit": Hc.argmax(1), "kind": DK[d[k]]})
    return F, meta

Ftr, Mtr = make_rows(dev[dev.d.between(30, 40)], pl_d, hab_d, up_d, per_d)
Fva, Mva = make_rows(dev[dev.d.between(41, 44)], pl_d, hab_d, up_d, per_d)
Fte, Mte = make_rows(ev[(ev.d >= 45) | (ev.d == 27)], pl_e, hab_e, up_e, per_e)
print("rows train", len(Ftr), "validation", len(Fva), "test", len(Fte), round(time.time() - T0), "s")
print("test share of rows by true place:", pd.Series(Mte.y_true).map(dict(enumerate(CL))).value_counts(normalize=True).round(3).to_dict())

# %%
# ## Training: two settings per family, chosen by validation accuracy
rs = np.random.default_rng(16)
itr = rs.choice(len(Ftr), min(len(Ftr), 1_200_000), replace=False); iva = rs.choice(len(Fva), min(len(Fva), 300_000), replace=False)
Xtr, ytr, Xva, yva = Ftr.iloc[itr], Mtr.y_true.to_numpy()[itr], Fva.iloc[iva], Mva.y_true.to_numpy()[iva]
iab = itr[:300_000]

def nb_codes(F):
    hmax = F[[f"habit_{c}" for c in range(6)]].to_numpy()
    kind = np.argmax(F[[f"is_{k}" for k in KINDS]].to_numpy(), 1); last = np.argmax(F[[f"last_{c}" for c in range(6)]].to_numpy(), 1)
    gapb = np.digitize(F.gap.to_numpy(), [2, 3, 5]); hb = np.digitize(hmax.max(1), [0.4, 0.6, 0.8, 0.9]); lb = np.digitize(F.habit_last.to_numpy(), [0.1, 0.3, 0.5, 0.7])
    return np.c_[F.t.to_numpy() // 2, kind, last, gapb, hmax.argmax(1), hb, lb]

class NBWrap:
    def __init__(self, alpha): self.m = CategoricalNB(alpha=alpha, min_categories=[24, 4, 6, 4, 6, 5, 5])
    def fit(self, X, y): self.m.fit(nb_codes(X), y); return self
    def predict(self, X): return self.m.predict(nb_codes(X))
class LRWrap:
    def __init__(self, C): self.s = StandardScaler(); self.m = LogisticRegression(C=C, max_iter=300, n_jobs=-1)
    def fit(self, X, y): self.m.fit(self.s.fit_transform(X), y); return self
    def predict(self, X): return self.m.predict(self.s.transform(X))
class XGBWrap:
    def __init__(self, depth, eta): self.p = dict(max_depth=depth, learning_rate=eta)
    def fit(self, X, y):
        self.m = xgb.XGBClassifier(n_estimators=600, objective="multi:softprob", tree_method="hist", n_jobs=16, early_stopping_rounds=30,
                                   eval_metric="merror", random_state=16, **self.p)
        self.m.fit(X, y, eval_set=[(Xva, yva)], verbose=False); return self
    def predict(self, X): return self.m.predict(X)

GRID = {
    "Naive Bayes": [("alpha 0.1", lambda: NBWrap(0.1)), ("alpha 10", lambda: NBWrap(10))],
    "Decision tree": [(f"depth {dd}, leaf {lf}", (lambda dd=dd, lf=lf: DecisionTreeClassifier(max_depth=dd, min_samples_leaf=lf, random_state=16))) for dd in (8, 14) for lf in (20, 300)],
    "Logistic regression": [(f"C {c}", (lambda c=c: LRWrap(c))) for c in (0.1, 10)],
    "AdaBoost": [(f"{n} trees of depth 3, rate {lr}", (lambda n=n, lr=lr: AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=n, learning_rate=lr, random_state=16))) for n in (60, 150) for lr in (0.5, 1.0)],
    "Gradient boosting": [(f"rate {lr}, {lv} leaves", (lambda lr=lr, lv=lv: HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=lv, max_iter=150, early_stopping=False, random_state=16))) for lr in (0.1, 0.3) for lv in (15, 63)],
    "XGBoost": [(f"depth {dd}, rate {eta}", (lambda dd=dd, eta=eta: XGBWrap(dd, eta))) for dd in (4, 8) for eta in (0.1, 0.3)],
}
MODELS, TUNE = {}, []
for fam, opts in GRID.items():
    best = None
    for name, make in opts:
        t1 = time.time(); m = make()
        if fam == "AdaBoost": m.fit(Ftr.iloc[iab], Mtr.y_true.to_numpy()[iab])
        else: m.fit(Xtr, ytr)
        acc = float((m.predict(Xva) == yva).mean()); TUNE.append({"family": fam, "setting": name, "validation accuracy": round(acc, 4), "seconds": round(time.time() - t1)})
        print(f"{fam:20s} {name:32s} val acc {acc:.4f}  {time.time() - t1:.0f}s")
        if best is None or acc > best[0]: best = (acc, name, m)
    MODELS[fam] = best[2]; LOG.setdefault("chosen", {})[fam] = {"setting": best[1], "validation accuracy": round(best[0], 4)}
va_last = float((Mva["last"].to_numpy()[iva] == yva).mean()); va_hab = float((Mva.habit.to_numpy()[iva] == yva).mean())
LOG["validation yardsticks"] = {"stays put": round(va_last, 4), "habit": round(va_hab, 4)}
print("validation: stays put", round(va_last, 4), "habit", round(va_hab, 4), round(time.time() - T0), "s")

# %%
# ## Test on the eval people: by kind of day, ordinary weeks against the typhoon and the emergency
PRED = {"Stays put": Mte["last"].to_numpy(), "Habit": Mte["habit"].to_numpy()}
for fam, m in MODELS.items(): PRED[fam] = np.asarray(m.predict(Fte)).astype(int)
pl_rep = {k: (pl_e[REP[k][0]].reindex(Mte.uid.to_numpy()).to_numpy(), pl_e[REP[k][1]].reindex(Mte.uid.to_numpy()).to_numpy()) for k in range(5)}
def point_of(cls):
    px, py = Mte.px.to_numpy().astype(float), Mte.py.to_numpy().astype(float)
    for k in range(5):     # a place the person does not have is drawn like "somewhere new": at the last place seen
        m = (cls == k) & np.isfinite(pl_rep[k][0]); px[m], py[m] = pl_rep[k][0][m], pl_rep[k][1][m]
    return px, py
period = np.where(Mte.d.to_numpy() == 27, "typhoon", np.where(Mte.d.to_numpy() >= 60, "emergency", "ordinary"))
GROUPS = {"ordinary workday": (period == "ordinary") & (Mte.kind.to_numpy() == "workday"),
          "ordinary Saturday": (period == "ordinary") & (Mte.kind.to_numpy() == "saturday"),
          "ordinary Sunday": (period == "ordinary") & (Mte.kind.to_numpy() == "sunday"),
          "national holiday": (period == "ordinary") & (Mte.kind.to_numpy() == "holiday"),
          "typhoon Saturday": period == "typhoon",
          "emergency workday": (period == "emergency") & (Mte.kind.to_numpy() == "workday"),
          "whole emergency": period == "emergency"}
yt = Mte.y_true.to_numpy(); moved = yt != Mte["last"].to_numpy()
rows = []
for name, pr in PRED.items():
    qx, qy = point_of(pr); err = km(qx, qy, Mte.x.to_numpy(), Mte.y.to_numpy()); err[pr == yt] = 0.0   # a right place counts as 0 km, as drawn on the Nagoya tab
    for g, m in GROUPS.items():
        rows.append({"model": name, "day": g, "rows": int(m.sum()), "right place": round(float((pr[m] == yt[m]).mean()), 4),
                     "moves foreseen": round(float((pr[m & moved] == yt[m & moved]).mean()), 4), "km off": round(float(err[m].mean()), 3)})
SC = pd.DataFrame(rows)
print(SC.pivot(index="model", columns="day", values="right place").round(3).to_string())
print(SC.pivot(index="model", columns="day", values="moves foreseen").round(3).to_string())
print(SC.pivot(index="model", columns="day", values="km off").round(2).to_string())
print("share of test rows where the person moved to another place:", {g: round(float(moved[m].mean()), 3) for g, m in GROUPS.items()})
LOG["test"] = SC.to_dict(orient="records"); LOG["tuning"] = TUNE
LOG["moved share"] = {g: round(float(moved[m].mean()), 4) for g, m in GROUPS.items()}

# %%
# ## Export for the Nagoya tab: 200 eval people with an eventful day of each kind
# People and days are picked for how eventful the day is (moves between places, how many places, distance
# travelled, time in the most sought-after areas), never for how well any model did on them, so the replay
# shows lively days without flattering the twins. The honest scores are the test numbers above.
geo = pd.read_parquet(f"{P}/cell_geo.parquet").set_index(["x", "y"])
pn = pd.read_parquet(f"{P}/cell_places_named.parquet")
FAM = [c for c in pn.columns if c.startswith("family: ")]
KIND_OF = pd.read_parquet(f"{P}/person_kinds.parquet")["kind"]
SHOW = {"ordinary workday": [d for d in range(45, 60) if DK[d] == "workday"], "ordinary Saturday": [48, 55], "ordinary Sunday": [49, 56],
        "national holiday": [50], "typhoon Saturday": [27], "emergency workday": [d for d in range(60, 75) if DK[d] == "workday"]}
Mte["i"] = np.arange(len(Mte))
nrec = ev.groupby(["uid", "d"]).size()
ok = {}
for g, days in SHOW.items():
    s_ = nrec[nrec.index.get_level_values(1).isin(days) & (nrec >= 14)]
    ok[g] = s_.reset_index().groupby("uid").d.apply(list)
common = set.intersection(*[set(v.index) for v in ok.values()]) & set(KIND_OF.index)
CENTRE = km(Mte.x.to_numpy(), Mte.y.to_numpy(), 135, 80) <= 6     # within 6 km of the middle of Nagoya (between Nagoya Station and Sakae)
step = km(Mte.px.to_numpy(), Mte.py.to_numpy(), Mte.x.to_numpy(), Mte.y.to_numpy())
gap_h = np.maximum(Fte.gap.to_numpy(), 1) * 0.5
step = np.where(step / gap_h <= 80, step, 0.0)     # jumps faster than 80 km/h are recording artefacts, not trips
uu, dd_ = Mte.uid.to_numpy(), Mte.d.to_numpy(); same = np.r_[False, (uu[1:] == uu[:-1]) & (dd_[1:] == dd_[:-1])]
ppx, ppy = np.r_[-9, Mte.px.to_numpy()[:-1]], np.r_[-9, Mte.py.to_numpy()[:-1]]
rev = same & (Mte.x.to_numpy() == ppx) & (Mte.y.to_numpy() == ppy) & (step > 5)   # A, B, A again with B far away: a device flicking between two masts
ST = pd.DataFrame({"uid": uu, "d": dd_, "move": moved & (step > 2), "cls": yt, "sq": Mte.x.to_numpy() * 256 + Mte.y.to_numpy(), "rev": rev,
                   "km": step,
                   "central": CENTRE, "new": yt == 5, "daytime": yt == 1})
ST = ST[ST.uid.isin(common)].groupby(["uid", "d"]).agg(moves=("move", "sum"), places=("cls", "nunique"), squares=("sq", "nunique"), km=("km", "sum"),
                                                       central=("central", "mean"), new=("new", "mean"), daytime=("daytime", "any"), rev=("rev", "sum"))
fx = pd.Series(Mte.px.to_numpy()).groupby([uu, dd_]).transform("first").to_numpy(); fy = pd.Series(Mte.py.to_numpy()).groupby([uu, dd_]).transform("first").to_numpy()
disp = pd.Series(km(Mte.x.to_numpy(), Mte.y.to_numpy(), fx, fy)).groupby([uu, dd_]).max()
ST["zig"] = ST.km / (2 * disp.reindex(ST.index).to_numpy() + 1)
ST = ST[(ST.rev < 2) & (ST.zig <= 3)]     # days that flick back and forth between far squares (more path than any real round trip) are left out of the replay
ST["score"] = ST.moves + 1.5 * ST.places + ST.km.clip(upper=60) / 5 + 12 * ST.central
best = {}
for g in SHOW:
    sub = ST[ST.index.get_level_values(1).isin(SHOW[g])].reset_index()
    sub = sub[[d in ok[g].get(u, []) for u, d in zip(sub.uid, sub.d)]]
    best[g] = sub.sort_values("score").groupby("uid").tail(1).set_index("uid")
NEAR = set(pl_e.index[km(pl_e.hx, pl_e.hy, 135, 77) < 15])     # homes within 15 km of Nagoya Station (square 135, 77)
pscore = pd.concat([best[g].score for g in SHOW], axis=1).dropna().mean(1)
pscore = pscore + 3 * pscore.index.isin(NEAR)      # a small lean towards people who live in and around Nagoya
pk = KIND_OF.reindex(pscore.index)
pool = set()
for k_ in pk.unique():
    pool |= set(pscore[pk == k_].nlargest(30).index)
pool |= set(pscore.drop(list(pool)).nlargest(200 - len(pool)).index)
pool = sorted(pool)
LOG["export"] = {"eligible people": len(common), "exported": len(pool), "kinds": KIND_OF.reindex(pool).value_counts().to_dict()}
NUM = {u: n + 1 for n, u in enumerate(pool)}
FEAT, used = [], set()
def feature(title, g, cand, key, asc=False, need="central"):
    c = best[g].loc[[u for u in cand if u in best[g].index and u not in used]]
    c = c[c.central > 0] if need == "central" else c[c.index.isin(NEAR)]     # featured days pass through the centre, or stay near it
    if len(c) == 0: return
    u = c.sort_values(key, ascending=asc).index[0]; r = c.loc[u]; used.add(u)
    FEAT.append({"n": NUM[u], "day": g, "title": title,
                 "note": f"A {ONE[KIND_OF[u]]}: {int(r.moves)} moves, seen in {int(r.squares)} squares, about {r.km:.0f} km in the day."})
ONE = {"far roamers": "far roamer", "mid-range movers": "mid-range mover", "regular commuters": "regular commuter",
       "local regulars": "local regular", "weekend movers": "weekend mover", "homebodies": "homebody"}
P_ = pd.Index(pool); KP = KIND_OF.reindex(P_)
feature("A commuter's ordinary workday", "ordinary workday", [u for u in P_[KP == "regular commuters"] if best["ordinary workday"].daytime.get(u, False)], "score")
feature("Into the centre on a Saturday", "ordinary Saturday", [u for u in P_ if best["ordinary Saturday"].moves.get(u, 0) >= 4 and u not in NEAR], "central")
feature("Out and about in the typhoon", "typhoon Saturday", list(P_), "km")
feature("Staying close to home in the typhoon", "typhoon Saturday", [u for u in P_ if best["typhoon Saturday"].moves.get(u, 0) >= 2], "km", asc=True, need="near")
feature("A far roamer in the emergency", "emergency workday", list(P_[KP == "far roamers"]), "km")
feature("An emergency workday off the usual map", "emergency workday", [u for u in P_ if best["emergency workday"].moves.get(u, 0) >= 5], "new")
feature("A busy national holiday", "national holiday", list(P_), "score")
feature("A Sunday close to home", "ordinary Sunday", [u for u in P_[KP.isin(["local regulars", "homebodies"])] if best["ordinary Sunday"].km.get(u, 99) < 15], "places", need="near")
feature("A commuter in the emergency", "emergency workday", [u for u in P_[KP == "regular commuters"] if best["emergency workday"].daytime.get(u, False)], "score")
feature("A weekend mover's Sunday out", "ordinary Sunday", list(P_[KP == "weekend movers"]), "km")
print(json.dumps(FEAT, indent=1))
evi = ev.set_index(["uid", "d"]).sort_index()
Mi = Mte.set_index(["uid", "d", "t"]).i
cells = set(); people = []
for n, u in enumerate(pool):
    r0 = rs.integers(-1, 2, 2); hx, hy = np.clip(pl_e.loc[u, "hx"] + r0[0], 1, 200), np.clip(pl_e.loc[u, "hy"] + r0[1], 1, 200)   # the home area is drawn off its true square
    rep = [None if np.isnan(pl_e.loc[u, a]) else [int(pl_e.loc[u, a]), int(pl_e.loc[u, b])] for a, b in REP]
    rep[0] = [int(hx), int(hy)]
    days = {}
    for g in SHOW:
        d = int(best[g].loc[u, "d"]); rec = evi.loc[(u, d)].sort_values("t")
        cl = assign(rec.reset_index().assign(uid=u), pl_e)
        recs = []
        for (t, x, y), c in zip(rec[["t", "x", "y"]].itertuples(index=False), cl):
            i = Mi.get((u, d, t)); x, y = (int(hx), int(hy)) if c == 0 else (int(x), int(y))
            cells.add((x, y)); recs.append([int(t), x, y, int(c)] + ([int(PRED[m][i]) for m in PRED] if i is not None else []))
        days[g] = {"d": d, "date": None if d >= 60 else str((pd.Timestamp("2019-09-15") + pd.Timedelta(days=d)).date()), "r": recs}
    for p in rep:
        if p: cells.add(tuple(p))
    people.append({"n": NUM[u], "kind": str(KIND_OF[u]), "places": rep, "days": days})
cell_info = {}
for (x, y) in cells:
    gi = geo.loc[(x, y)]; f = pn.loc[(x, y), FAM] if (x, y) in pn.index else None
    top = None if f is None or f.sum() == 0 else f.idxmax().replace("family: ", "")
    cell_info[f"{x}_{y}"] = [round(float(gi.lon), 4), round(float(gi.lat), 4), str(gi.station), str(gi.town), top]
summary = {g: {m: {k: SC[(SC.model == m) & (SC.day == g)][k].iloc[0] for k in ["right place", "moves foreseen", "km off", "rows"]} for m in PRED} for g in GROUPS}
json.dump({"models": list(PRED), "places": CL, "people": people, "featured": FEAT, "cells": cell_info, "summary": summary,
           "chosen": LOG["chosen"], "moved": LOG["moved share"]}, open(f"{OUT}/people.json", "w"), separators=(",", ":"), default=lambda o: o.item())
print("people.json", round(os.path.getsize(f"{OUT}/people.json") / 1e6, 2), "MB,", len(pool), "people,", len(cell_info), "squares", round(time.time() - T0), "s")

# %%
# ## Export for the Nagoya tab: the city, square by square and area by area
# People per hour in each square (distinct people seen in the hour, all 25,000 people, mean over the days of each kind).
CUR = {"ordinary workday": SHOW["ordinary workday"], "emergency workday": SHOW["emergency workday"], "ordinary Saturday": [48, 55], "typhoon Saturday": [27]}
alld = sorted({d for v in CUR.values() for d in v})
B = A[A.d.isin(alld)][["uid", "d", "t", "x", "y"]].copy(); B["h"] = B.t // 2; B["c"] = (B.x - 1) * 200 + B.y - 1
n = B.groupby(["d", "c", "h"]).uid.nunique().reset_index(name="n")
dk = {d: g for g, v in CUR.items() for d in v}; n["g"] = n.d.map(dk)
cur = n.groupby(["g", "c", "h"]).n.sum().reset_index(); cur["n"] = cur.n / cur.g.map({g: len(v) for g, v in CUR.items()})
W = cur.pivot_table(index="c", columns=["g", "h"], values="n", fill_value=0)
W = W.reindex(columns=pd.MultiIndex.from_product([list(CUR), range(24)]), fill_value=0)
busy = W[list(CUR)[0]].sum(1).sort_values(ascending=False)
keep = set(busy.index[:3500]) | {(x - 1) * 200 + y - 1 for (x, y) in cells}
keep = [c for c in W.index if c in keep]
g2 = geo.reset_index(); g2["c"] = (g2.x - 1) * 200 + g2.y - 1; g2 = g2.set_index("c")
pnc = pn.copy(); pnc.index = [(x - 1) * 200 + y - 1 for x, y in pnc.index]
sq = {}
for c in keep:
    f = pnc.loc[c, FAM].astype(int).tolist() if c in pnc.index else [0] * len(FAM)
    sq[str(c)] = {"s": str(g2.loc[c, "station"]), "w": str(g2.loc[c, "town"]), "f": f,
                  "h": [[round(float(v), 1) for v in W.loc[c, g].to_numpy()] for g in CUR]}
BLK = lambda c: (c // 200 // 4) * 50 + (c % 200 // 4)
st = pd.read_parquet(f"{P}/area_status.parquet")
cb = W.groupby(BLK(W.index.to_numpy())).sum()
st = st[st.block.isin(cb.index) & (st["visits in"] >= 200)]
z = (np.log(st.pagerank) - np.log(st.pagerank).mean()) / np.log(st.pagerank).std()
areas = {}
for (_, r), zz in zip(st.iterrows(), z):
    b = int(r.block)
    areas[str(b)] = {"n": str(r["name"]), "st": round(float(zz), 2), "f": [int(r[c.replace("family: ", "")]) for c in FAM],
                     "h": [[round(float(v), 1) for v in cb.loc[b, g].to_numpy()] for g in CUR]}
json.dump({"families": [c.replace("family: ", "") for c in FAM], "curves": list(CUR), "squares": sq, "areas": areas},
          open(f"{OUT}/city.json", "w"), separators=(",", ":"), ensure_ascii=False, default=lambda o: o.item())
print("city.json", round(os.path.getsize(f"{OUT}/city.json") / 1e6, 2), "MB,", len(sq), "squares,", len(areas), "areas", round(time.time() - T0), "s")
json.dump(LOG, open(LOGF, "w"), indent=1, default=lambda o: o.item())
print("done in", round((time.time() - T0) / 60, 1), "min")
