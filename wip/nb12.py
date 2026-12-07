# %%
# notebook 12, the city gets its names. Three things the data never stated outright are checked here against outside sources: which
# calendar days the 75 numbered days are, what the 85 kinds of places are called, and where on a real map the 200 by 200 grid lies.
# The dataset names its place categories in a small file of its own; the dates and the city have been worked out in two published papers,
# and the cells below test both against the Japanese holiday calendar and OpenStreetMap. Kernel: Python (yjmob), about 5 minutes
import sys, json, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT, REPO = Path("/projects/ancz7294/yjmob"), Path("/projects/ancz7294/agent-reliability-under-disruption")
PROC, RAW = ROOT / "data/processed", ROOT / "data/raw"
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

days = pd.read_parquet(PROC / "day_table.parquet").set_index("d").sort_index()
an = pd.read_parquet(PROC / "yjmob_analysis.parquet", columns=["uid", "d", "t", "x", "y"])
print(f"{len(an):,} records, {an.uid.nunique():,} people, days {an.d.min()}-{an.d.max()}, x {an.x.min()}-{an.x.max()}, y {an.y.min()}-{an.y.max()}")
print("weekend-like days:", days.index[days.weekend].tolist()); print("holiday-like days:", days.index[days.holiday_like].tolist())

# %%
# the calendar. Notebook 02 typed every day from the data alone: weekend-like, or a weekday that runs like a rest day. If days 0-59 are a
# real stretch of the calendar, exactly one start date should put every Saturday, Sunday and weekday public holiday of Japan on those
# days and none anywhere else. Every start date from 2015 to 2022 is tried
import holidays
JP = holidays.Japan(years=range(2015, 2024), language="en_US")
obs_rest = set(days.index[(days.weekend | days.holiday_like) & (days.index < 60)]); obs_hol = set(days.index[days.holiday_like & (days.index < 60)])
def rest_days(start, n=60):
    D = [start + dt.timedelta(i) for i in range(n)]
    return {i for i, x in enumerate(D) if x.weekday() >= 5 or x in JP}, {i for i, x in enumerate(D) if x.weekday() < 5 and x in JP}
fits = []
for k in range((dt.date(2022, 12, 31) - dt.date(2015, 1, 1)).days):
    s = dt.date(2015, 1, 1) + dt.timedelta(k); r, h = rest_days(s)
    fits.append((s, len(r ^ obs_rest), h == obs_hol))
fits = pd.DataFrame(fits, columns=["start", "days_that_disagree", "holidays_match"]).sort_values("days_that_disagree")
print(f"start dates tried: {len(fits):,} | with every rest day in place: {(fits.days_that_disagree == 0).sum()} | next best disagrees on {fits.days_that_disagree.iloc[1]} days")
D0 = fits.start.iloc[0]; date_of = lambda d: D0 + dt.timedelta(int(d)); print("day 0 =", D0, D0.strftime("%A"), "| day 59 =", date_of(59))
cal = pd.DataFrame([{"day": d, "date": date_of(d).strftime("%a %d %b %Y"), "public holiday": JP.get(date_of(d)), "coverage": round(float(days.coverage[d]), 3)} for d in sorted(obs_hol)])
print(cal.to_string(index=False))
sat = [d for d in range(60) if date_of(d).weekday() == 5]; ty = 27
print(f"day {ty} = {date_of(ty).strftime('%A %d %B %Y')}: coverage {days.coverage[ty]:.3f}, the other Saturdays {days.coverage[[d for d in sat if d != ty]].mean():.3f} "
      f"(lowest of them {days.coverage[[d for d in sat if d != ty]].min():.3f}); lowest day of all 75: {int(days.coverage.idxmin())}")
# the emergency block: its week is shifted, so it was cut from another stretch of time. Which Mondays could day 60 be?
em_rest = sorted(days.index[(days.weekend | days.holiday_like) & (days.index >= 60)]); em_hol = sorted(days.index[days.holiday_like & (days.index >= 60)])
print("emergency block, rest-like days:", em_rest, "| weekday that runs like a rest day:", em_hol)
cands = []
for k in range((dt.date(2022, 12, 1) - dt.date(2015, 1, 1)).days):
    s = dt.date(2015, 1, 1) + dt.timedelta(k); D = [s + dt.timedelta(i) for i in range(15)]
    r = {60 + i for i, x in enumerate(D) if x.weekday() >= 5 or x in JP}
    if r == set(em_rest): cands.append({"day 60": s.strftime("%a %d %b %Y"), "day 67": JP.get(D[7]), "follows day 59 directly": s == date_of(60)})
cands = pd.DataFrame(cands); print(f"{len(cands)} fortnights from 2015 to 2022 have their rest days where the emergency block has them:"); print(cands.to_string(index=False))

# %%
# the typhoon day inside the ordinary weeks. Day 27 is Saturday 12 October 2019, when Typhoon Hagibis crossed central Japan and trains in
# the region were stopped by plan. How the day ran, half hour by half hour, against the other ordinary Saturdays, and who was still seen
slot = an[an.d < 60].groupby(["d", "t"]).size().unstack(fill_value=0)
oth = [d for d in sat if d != ty]; prof_ty, prof_ot = slot.loc[ty], slot.loc[oth].mean()
ratio = prof_ty / prof_ot
per = an[an.d.isin(sat)].groupby(["d", "uid"]).agg(n=("t", "size"), cells=("x", lambda s: 0)).reset_index()
cells = an[an.d.isin(sat)].drop_duplicates(["d", "uid", "x", "y"]).groupby(["d", "uid"]).size().rename("cells").reset_index()
per = per.drop(columns="cells").merge(cells, on=["d", "uid"])
summ = per.groupby("d").agg(people=("uid", "size"), records=("n", "mean"), cells=("cells", "mean"), one_cell=("cells", lambda s: (s == 1).mean()))
print(summ.round(3).to_string())
print(f"day {ty} against the other Saturdays: people seen {summ.people[ty] / summ.people[oth].mean():.3f}, records per person seen {summ.records[ty] / summ.records[oth].mean():.3f}, "
      f"squares per person seen {summ.cells[ty] / summ.cells[oth].mean():.3f}, people who stayed in one square {summ.one_cell[ty]:.3f} against {summ.one_cell[oth].mean():.3f}")
print("records by part of the day, typhoon Saturday as a share of the usual Saturday:", {f"{a:02d}-{b:02d}h": round(float(prof_ty[2 * a:2 * b].sum() / prof_ot[2 * a:2 * b].sum()), 3) for a, b in [(0, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 24)]})
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.2})
ax = axes[0]; x = np.arange(75); cov = days.coverage.to_numpy() * 100
ax.plot(x, cov, color="#c3c2b7", lw=1.2, zorder=1); wk = days.weekend.to_numpy(); hl = days.holiday_like.to_numpy()
ax.scatter(x[~wk & ~hl], cov[~wk & ~hl], s=14, color="#7d838c", zorder=2, label="workday"); ax.scatter(x[wk], cov[wk], s=20, color=C[0], zorder=3, label="Saturday or Sunday")
ax.scatter(x[hl], cov[hl], s=34, facecolor="#fcfcfb", edgecolor=C[1], lw=1.6, zorder=4, label="weekday public holiday")
ROW = [cov.min() - 2.6, cov.min() - 5.4]                                     # holiday labels in two rows below the data, each joined to its day by a thin line
for k, d in enumerate(sorted(obs_hol)):
    ax.annotate(f"{date_of(d).strftime('%d %b')}\n{JP.get(date_of(d)).replace(' Day', '').replace(' (observed)', '')}", (d, cov[d]), xytext=(d + [2.0, 4.5, 0, 0, 0][k], ROW[k % 2]), textcoords="data", ha="center", va="top", fontsize=7.5, color="#52514e",
                arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=0.7, shrinkA=0, shrinkB=3))
ax.scatter([ty], [cov[ty]], s=60, color=C[7], zorder=5); ax.annotate("12 Oct 2019\nTyphoon Hagibis", (ty, cov[ty]), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, color=C[7])
ax.axvspan(59.5, 74.5, color="#f6e3da", alpha=0.6, lw=0); ax.text(67, cov.max() + 0.6, "emergency block\n(dates not known)", ha="center", fontsize=8.5, color="#52514e")
ax.set(xlabel=f"day (day 0 = {D0.strftime('%a %d %b %Y')})", ylabel="share of people's half hours with a record (%)", title="The 60 ordinary days fall on one stretch of the 2019 calendar"); ax.set_ylim(cov.min() - 8.6, cov.max() + 4.2); ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
ax = axes[1]; hh = np.arange(48) / 2
ax.plot(hh, prof_ot, color="#7d838c", lw=2, label=f"the other {len(oth)} ordinary Saturdays (mean)"); ax.plot(hh, prof_ty, color=C[7], lw=2.4, label="Saturday 12 October, the typhoon")
ax.set(xlabel="hour of the day", ylabel="records in the half hour", title="The typhoon Saturday, half hour by half hour"); ax.set_xticks(range(0, 25, 3)); ax.legend(frameon=False, fontsize=8.5)
save(fig, "f73_calendar_and_typhoon")

# %%
# the names of the places. The dataset's own file lists 85 category names, in the order of the category numbers used in the table of places
# per cell. Totals per category, ten broader families for later use, and a check of Part 2: the cells were grouped there by the hour they are
# busiest, and those rhythms were read as offices, shops, nightlife or homes with the help of another city. Do the named places agree?
names = [l.strip() for l in open(RAW / "POI_datacategories.csv", encoding="utf-8-sig").read().splitlines() if l.strip()]
poi = pd.read_csv(RAW / "cell_POIcat.csv.gz"); print(f"{len(names)} names | category numbers in the table {poi.POIcategory.min()}-{poi.POIcategory.max()} | {poi.groupby(['x', 'y']).ngroups:,} cells with at least one place, {poi.POI_count.sum():,} places")
wide = poi.pivot_table(index=["x", "y"], columns="POIcategory", values="POI_count", aggfunc="sum", fill_value=0).reindex(columns=range(1, 86), fill_value=0); wide.columns = names
FAM = {"eating out": ["Food", "Japanese restaurant", "Western restaurant", "Eat all you can restaurant", "Chinese restaurant", "Indian restaurant", "Ramen restaurant", "Curry restaurant", "BBQ restaurant", "Hot pot restaurant", "Diner", "Creative cuisine", "Organic cuisine", "Pizza", "Café", "Tea Salon", "Bakery", "Sweets", "Fast Food", "Theme Park Restaurant", "Amusement Restaurant", "Other Restaurants"],
       "drinking and nightlife": ["Bar", "Wine Bar", "Pub", "Disco", "Beer Garden", "Karaoke"],
       "shopping": ["Shopping", "Glasses", "Electronics Store", "DIY Store", "Recycle Shop", "Interior Shop", "Sports Store", "Clothes Store", "Online Grocery Store", "Home Appliances", "Retail Store", "Building Material", "Gardening"],
       "everyday errands": ["Drug Store", "Convenience Store", "Grocery Store", "Post Office", "Laundry", "Bank", "Hair Salon"],
       "health and care": ["Hospital", "Pharmacy", "Chiropractic", "Elderly Care Home", "Vet"],
       "schools": ["School", "Cram School", "Kindergarten", "Driving School"],
       "offices and industry": ["Real Estate", "Lawyer Office", "Recruitment Office", "Accountant Office", "IT Office", "Publisher Office", "Heavy Industry", "Utility Copany", "Port", "Research Facility"],
       "leisure": ["Entertainment", "Cruising", "Sports Recreation", "Game Arcade", "Swimming Pool", "Park", "Casino", "Fishing", "Hot Spring"],
       "travel": ["Hotel", "Transit Station", "Parking Area"],
       "civic and ceremony": ["Wedding Ceremony", "Cemetary", "City Hall", "Community Center", "Church", "NPO"]}
fam_of = {n: f for f, ns in FAM.items() for n in ns}; assert sorted(fam_of) == sorted(names), set(names) ^ set(fam_of)
pd.DataFrame({"category": range(1, 86), "name": names, "family": [fam_of[n] for n in names]}).to_csv(REPO / "code/poi_category_groups.csv", index=False)
tot = pd.DataFrame({"places": wide.sum(), "cells with one": (wide > 0).sum(), "family": pd.Series(fam_of)}).sort_values("places", ascending=False)
print(tot.head(15).to_string()); print("fewest:", tot.places.tail(6).to_dict())
fam = pd.DataFrame({f: wide[ns].sum(axis=1) for f, ns in FAM.items()}); print("places by family:", fam.sum().sort_values(ascending=False).to_dict())
wide.join(fam.add_prefix("family: ")).to_parquet(PROC / "cell_places_named.parquet")
pt = pd.read_parquet(PROC / "place_types.parquet"); rt = pt.rhythm_type.astype(str); print("cells by rhythm type:", rt.value_counts().to_dict())
J = wide.reindex(pt.index, fill_value=0); base = J.sum() / J.sum().sum()
lift = pd.DataFrame({r: (J[(rt == r).to_numpy()].sum() / J[(rt == r).to_numpy()].sum().sum()) / base for r in sorted(rt.unique())})
ok = J.sum() >= 300
for r in lift.columns: print(f"cells busiest at {r}: most over-represented", {k: round(float(v), 2) for k, v in lift.loc[ok, r].sort_values(ascending=False).head(6).items()}, "| least", {k: round(float(v), 2) for k, v in lift.loc[ok, r].sort_values().head(3).items()})
Jf = fam.reindex(pt.index, fill_value=0); basef = Jf.sum() / Jf.sum().sum()
liftf = pd.DataFrame({r: (Jf[(rt == r).to_numpy()].sum() / Jf[(rt == r).to_numpy()].sum().sum()) / basef for r in sorted(rt.unique())}).loc[list(FAM)]
print(liftf.round(2).to_string())
fig, ax = plt.subplots(figsize=(9.5, 4.8)); im = ax.imshow(np.log2(liftf.to_numpy()), cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto"); ax.grid(False)
for (r, c_), v in np.ndenumerate(liftf.to_numpy()): ax.text(c_, r, f"{v:.2f}", ha="center", va="center", fontsize=9, color="#fcfcfb" if abs(np.log2(v)) > 0.8 else "#0b0b0b")
ax.set_xticks(range(liftf.shape[1])); ax.set_xticklabels(["too quiet\nfor a rhythm" if c_ == "None" else f"busiest at\n{c_.replace('peak ', '')}" for c_ in liftf.columns], fontsize=8.5); ax.set_yticks(range(len(liftf))); ax.set_yticklabels(liftf.index, fontsize=9)
ax.set_title("Named places in the cells of each Part 2 rhythm type, against their share in all cells\n(1.00 = as common as everywhere, 2.00 = twice as common)", fontsize=10.5); fig.colorbar(im, ax=ax, label="log2 of the ratio")
save(fig, "f74_rhythms_against_names")

# %%
# the map. The dataset describes its cells as 500 m squares and names no city; two papers place it around Nagoya. OpenStreetMap places in a
# wide box around Nagoya (code/osm_extract.py) are counted on candidate grids and correlated, cell by cell, with the dataset's own count of
# places. First the cell size is left free in both directions and every one of the 8 ways to flip and turn the grid is slid over every
# shift of up to 130 cells; the best size is then refined in degrees and the corner of the grid is located
from scipy.signal import fftconvolve
osm = pd.read_parquet(PROC / "osm_points.parquet"); osm["tag"] = osm.key + "=" + osm.value
POIK = osm[osm.key.isin(["amenity", "shop", "tourism", "leisure", "office", "healthcare", "craft"]) & ~osm.value.isin(["parking", "bench", "vending_machine", "parking_space", "bicycle_parking", "post_box", "toilets", "picnic_table", "information", "artwork", "pitch"])]
B = np.zeros((200, 200)); g = poi.groupby(["x", "y"]).POI_count.sum(); B[g.index.get_level_values(0) - 1, g.index.get_level_values(1) - 1] = g.to_numpy(); B = np.log1p(B)
TR = {"x east, y north": lambda a: a.T, "x east, y south": lambda a: a.T[::-1], "x west, y north": lambda a: a.T[:, ::-1], "x west, y south": lambda a: a.T[::-1, ::-1],
      "x north, y east": lambda a: a, "x north, y west": lambda a: a[:, ::-1], "x south, y east": lambda a: a[::-1], "x south, y west": lambda a: a[::-1, ::-1]}   # result is [row = north index, column = east index]
BACK = {"x east, y north": lambda M: M.T, "x east, y south": lambda M: M[::-1].T, "x west, y north": lambda M: M[:, ::-1].T, "x west, y south": lambda M: M[::-1, ::-1].T,
        "x north, y east": lambda M: M, "x north, y west": lambda M: M[:, ::-1], "x south, y east": lambda M: M[::-1], "x south, y west": lambda M: M[::-1, ::-1]}   # [north, east] back to [x - 1, y - 1]
LONC, LATC = 136.971202, 35.055019                                           # the centre published in arXiv 2506.05611, used only to place the search window
KX, KY, PAD = np.cos(np.radians(LATC)) * 111320, 110574, 130
def count_grid(pts, lon0, lat0, dlon, dlat, pad=0):
    i = np.floor((pts.lon.to_numpy() - lon0) / dlon).astype(int) + pad; j = np.floor((pts.lat.to_numpy() - lat0) / dlat).astype(int) + pad; m = 200 + 2 * pad
    ok = (i >= 0) & (i < m) & (j >= 0) & (j < m); M = np.zeros((m, m)); np.add.at(M, (j[ok], i[ok]), 1); return M
def scan(A, Bt):                                                              # Pearson r of the 200 by 200 grid with every window of A
    A = np.log1p(A); b = Bt - Bt.mean(); bn = np.sqrt((b ** 2).sum())
    S1 = np.pad(A, ((1, 0), (1, 0))).cumsum(0).cumsum(1); S2 = np.pad(A ** 2, ((1, 0), (1, 0))).cumsum(0).cumsum(1); win = lambda S: S[200:, 200:] - S[:-200, 200:] - S[200:, :-200] + S[:-200, :-200]
    return fftconvolve(A, b[::-1, ::-1], mode="valid") / (np.sqrt(np.maximum(win(S2) - win(S1) ** 2 / 40000, 1e-9)) * bn)
rows_s = []; t0 = time.time(); SIZES = list(range(430, 600, 10))
for ew in SIZES:
    for ns in SIZES:
        A = count_grid(POIK, LONC - 100 * ew / KX, LATC - 100 * ns / KY, ew / KX, ns / KY, pad=PAD)
        for nm, f in TR.items():
            r = scan(A, f(B)); j, i = np.unravel_index(r.argmax(), r.shape); r2 = r.copy(); r2[max(0, j - 3):j + 4, max(0, i - 3):i + 4] = -1
            rows_s.append({"east-west m": ew, "north-south m": ns, "orientation": nm, "best r": r[j, i], "next best elsewhere": r2.max(), "north shift": j - PAD, "east shift": i - PAD})
sc = pd.DataFrame(rows_s).sort_values("best r", ascending=False); NPLACE = len(sc) * (2 * PAD + 1) ** 2
print(f"{len(SIZES) ** 2} cell sizes x 8 orientations x {(2 * PAD + 1) ** 2:,} shifts = {NPLACE:,} placements in {time.time() - t0:.0f} s"); print(sc.head(6).round(4).to_string(index=False))
best = sc.iloc[0]; ORI = best.orientation; at = lambda ew, ns: sc[(sc["east-west m"] == ew) & (sc["north-south m"] == ns)].iloc[0]
print("best fit by orientation, any size:", sc.groupby("orientation")["best r"].max().sort_values(ascending=False).round(3).to_dict())
print(f"500 m squares, as the dataset describes them: r = {at(500, 500)['best r']:.3f} ({at(500, 500).orientation}) | the standard Japanese half mesh, about 570 by 460 m here: r = {at(570, 460)['best r']:.3f} | free size: r = {best['best r']:.3f} at {best['east-west m']} m east-west by {best['north-south m']} m north-south")
print(f"that size in degrees: {best['east-west m'] / KX:.5f} of longitude by {best['north-south m'] / KY:.5f} of latitude")
lonc, latc = round(LONC + best["east shift"] * best["east-west m"] / KX, 2), round(LATC + best["north shift"] * best["north-south m"] / KY, 2); Bt = TR[ORI](B)
DG = [0.0048, 0.0049, 0.00495, 0.005, 0.00505, 0.0051, 0.0052]; deg = []; SURF = {}
for dlon in DG:
    for dlat in DG:
        r = scan(count_grid(POIK, lonc - 100 * dlon, latc - 100 * dlat, dlon, dlat, pad=25), Bt); j, i = np.unravel_index(r.argmax(), r.shape); r2 = r.copy(); r2[max(0, j - 2):j + 3, max(0, i - 2):i + 3] = -1; SURF[(dlon, dlat)] = r
        deg.append({"cell, degrees of longitude": dlon, "cell, degrees of latitude": dlat, "best r": r[j, i], "next best elsewhere": r2.max(), "north shift": j - 25, "east shift": i - 25})
deg = pd.DataFrame(deg).sort_values("best r", ascending=False); print(deg.head(5).round(4).to_string(index=False))
d_ = deg.iloc[0]; DLON, DLAT = float(d_["cell, degrees of longitude"]), float(d_["cell, degrees of latitude"])
W_, S_ = round(lonc - 100 * DLON + d_["east shift"] * DLON, 6), round(latc - 100 * DLAT + d_["north shift"] * DLAT, 6); E_, N_ = round(W_ + 200 * DLON, 6), round(S_ + 200 * DLAT, 6)
fit = lambda lon0, lat0, pts=POIK, f=None: float(np.corrcoef(np.log1p(count_grid(pts, lon0, lat0, DLON, DLAT)).ravel(), (Bt if f is None else f(B)).ravel())[0, 1])
SH = [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1]; sub = pd.DataFrame([[fit(W_ + a * DLON, S_ + b * DLAT) for a in SH] for b in SH], index=SH, columns=SH)
print("fit when the corner is moved by parts of a cell (rows: north, columns: east):"); print(sub.round(3).to_string())
ori8 = {nm: round(fit(W_, S_, f=f), 3) for nm, f in TR.items()}; print("the 8 orientations on the final grid:", ori8)
CW, CH = DLON * np.cos(np.radians((S_ + N_) / 2)) * 111320, DLAT * 110574
print(f"the grid: cells of {DLON} by {DLAT} degrees, {ORI} | longitude {W_} to {E_}, latitude {S_} to {N_} | r = {fit(W_, S_):.4f}")
print(f"a cell is {CW:.0f} m east-west by {CH:.0f} m north-south, not 500 by 500: {CW / 500 - 1:+.1%} and {CH / 500 - 1:+.1%}; the grid spans {200 * CW / 1000:.1f} km by {200 * CH / 1000:.1f} km")
anch = pd.read_parquet(PROC / "who_breaks_table.parquet")
print("who_breaks_table columns with km:", [c for c in anch.columns if "km" in c])

# %%
# the same grid, checked name by name. A dictionary written down before looking pairs dataset categories with OpenStreetMap tags (Transit
# Station with railway stations and bus stops, Church with places of worship, and so on). If the names are in the right order and the grid is
# in the right place, each category should follow its own tag across the 40,000 cells more closely than it follows any other common tag.
# Every kind of place is denser in the centre, so the comparison is made after the overall density of places is taken out of both sides
osm_in = osm[(osm.lon >= W_) & (osm.lon < E_) & (osm.lat >= S_) & (osm.lat < N_)]; back = BACK[ORI]
cellmat = lambda pts: back(count_grid(pts, W_, S_, DLON, DLAT))               # [x - 1, y - 1]
PAIRS = {"Transit Station": ["highway=bus_stop", "railway=station", "railway=halt"], "Convenience Store": ["shop=convenience"], "Park": ["leisure=park"], "School": ["amenity=school"], "Kindergarten": ["amenity=kindergarten", "amenity=childcare"],
         "Hotel": ["tourism=hotel", "tourism=motel", "tourism=guest_house"], "Post Office": ["amenity=post_office"], "Bank": ["amenity=bank"], "Hospital": ["amenity=hospital", "amenity=clinic", "amenity=doctors", "healthcare=hospital", "healthcare=clinic", "healthcare=doctor"],
         "Pharmacy": ["amenity=pharmacy", "healthcare=pharmacy"], "Hair Salon": ["shop=hairdresser", "shop=beauty"], "Café": ["amenity=cafe"], "Bar": ["amenity=bar", "amenity=pub"], "Japanese restaurant": ["amenity=restaurant"], "Fast Food": ["amenity=fast_food"],
         "Grocery Store": ["shop=supermarket"], "Drug Store": ["shop=chemist"], "Clothes Store": ["shop=clothes"], "Electronics Store": ["shop=electronics"], "Bakery": ["shop=bakery"], "Laundry": ["shop=laundry", "shop=dry_cleaning"],
         "Parking Area": ["amenity=parking"], "Church": ["amenity=place_of_worship"], "Cemetary": ["amenity=grave_yard", "landuse=cemetery"], "Heavy Industry": ["landuse=industrial", "man_made=works"], "Community Center": ["amenity=community_centre"],
         "City Hall": ["amenity=townhall"], "Real Estate": ["office=estate_agent"], "Driving School": ["amenity=driving_school"], "Vet": ["amenity=veterinary"], "Swimming Pool": ["leisure=swimming_pool"], "Fishing": ["leisure=fishing"],
         "Hot Spring": ["amenity=public_bath"], "Karaoke": ["amenity=karaoke_box"], "Game Arcade": ["leisure=amusement_arcade"], "Casino": ["leisure=adult_gaming_centre", "amenity=gambling", "amenity=casino"]}
Yall = np.zeros((85, 200, 200)); xi, yi = wide.index.get_level_values(0) - 1, wide.index.get_level_values(1) - 1
for k, n in enumerate(names): Yall[k, xi, yi] = wide[n].to_numpy()
Lg = lambda M: np.log1p(M.reshape(len(M), -1)); std = lambda Z: (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
dens = np.c_[np.ones(40000), np.log1p(Yall.sum(0)).ravel(), np.log1p(cellmat(POIK)).ravel()]; PINV = np.linalg.pinv(dens)
zs = lambda M: std(Lg(M)); zr = lambda M: std(Lg(M) - (Lg(M) @ PINV.T) @ dens.T)                       # plain, and with overall density taken out
tags = osm_in.tag.value_counts(); tags = tags[tags >= 150]; T = np.stack([cellmat(osm_in[osm_in.tag == t]) for t in tags.index])
CM = pd.DataFrame(zs(Yall) @ zs(T).T / 40000, index=names, columns=tags.index); CP = pd.DataFrame(zr(Yall) @ zr(T).T / 40000, index=names, columns=tags.index)
print(f"{len(osm_in):,} map points inside the grid, {len(tags)} tags with at least 150 points")
own = []; OWNM = {}
for n, tl in PAIRS.items():
    pts = osm_in[osm_in.tag.isin(tl)]; k = names.index(n)
    if len(pts) < 50: print(f"   {n}: only {len(pts)} map points, left out"); continue
    OWNM[n] = cellmat(pts)[None]; r = float(zs(Yall[[k]]) @ zs(OWNM[n]).T / 40000); rp = float(zr(Yall[[k]]) @ zr(OWNM[n]).T / 40000); others = CP.loc[n].drop(labels=[t for t in tl if t in CP.columns])
    own.append({"dataset category": n, "places in the dataset": int(Yall[k].sum()), "points on the map": len(pts), "map tags": ", ".join(tl[:2]) + (" ..." if len(tl) > 2 else ""), "r": r, "r beyond density": rp,
                "rank among all tags": int((others > rp).sum()) + 1, "closest other tag": others.idxmax(), "r with that tag": float(others.max())})
own = pd.DataFrame(own).set_index("dataset category"); print(own.drop(columns="map tags").round(3).to_string())
n1, n3 = int((own["rank among all tags"] == 1).sum()), int((own["rank among all tags"] <= 3).sum()); print(f"beyond density, its own tags are the best match for {n1} of {len(own)} categories and among the best three for {n3}")
rng = np.random.default_rng(SEED); ZO = np.vstack([zr(Yall[[names.index(n)]]) for n in own.index]); ZM = np.vstack([zr(OWNM[n]) for n in own.index]); R_own = ZO @ ZM.T / 40000
perm = [float(R_own[np.arange(len(own)), rng.permutation(len(own))].mean()) for _ in range(1000)]
print(f"mean r beyond density of a category with its own tags {np.diag(R_own).mean():.3f}; with the tags of a randomly drawn category {np.mean(perm):.3f} (highest of 1,000 shuffles {np.max(perm):.3f})")
print(f"each category against the {len(own)} tag sets of the dictionary: its own is the closest for {int((R_own.argmax(1) == np.arange(len(own))).sum())}")
top2 = lambda n: CP.loc[n].nlargest(2)
dic = pd.DataFrame({"category": range(1, 86), "name": names, "family": [fam_of[n] for n in names], "places": Yall.sum((1, 2)).astype(int), "closest map tag beyond density": [top2(n).index[0] for n in names], "r": [round(float(top2(n).iloc[0]), 3) for n in names],
                    "second": [top2(n).index[1] for n in names], "r second": [round(float(top2(n).iloc[1]), 3) for n in names], "plain r with the closest": [round(float(CM.loc[n, top2(n).index[0]]), 3) for n in names]})
dic.to_csv(SAMPLE / "poi_names_against_map.csv", index=False); print(dic[dic.places >= 2000].sort_values("places", ascending=False).drop(columns=["category", "family"]).to_string(index=False))

# %%
# figures of the fit: the dataset and the map side by side on the fitted grid, the fit by cell size and by shift, and the name check
act = np.zeros((200, 200)); ga = an[an.d < 60].groupby(["x", "y"]).size(); act[ga.index.get_level_values(0) - 1, ga.index.get_level_values(1) - 1] = ga.to_numpy(); ext = [W_, E_, S_, N_]
fig, axes = plt.subplots(1, 4, figsize=(21.5, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.12, 1.12], "wspace": 0.42})
axes[0].imshow(np.log1p(TR[ORI](act)), origin="lower", cmap="Blues", extent=ext, aspect="auto"); axes[0].set_title("The dataset on the fitted grid\n(records per cell, ordinary days)", fontsize=10.5)
axes[1].imshow(np.log1p(count_grid(POIK, W_, S_, DLON, DLAT)), origin="lower", cmap="Oranges", extent=ext, aspect="auto"); axes[1].set_title("OpenStreetMap in the same box\n(places per cell; dots: railway stations)", fontsize=10.5)
st = osm_in[osm_in.tag.isin(["railway=station", "railway=halt"])]; axes[1].scatter(st.lon, st.lat, s=1.5, color="#0b0b0b", alpha=0.45)
big = osm_in[(osm_in.tag == "place=city") & osm_in.name_en.notna()].assign(pop=lambda d: pd.to_numeric(d.population, errors="coerce")).sort_values("pop", ascending=False).head(10); print("largest cities in the box:", dict(zip(big.name_en, big["pop"].astype(int))))
for ax in axes[:2]:
    ax.grid(False); ax.set(xlabel="longitude", ylabel="latitude", xlim=(W_, E_), ylim=(S_, N_))
    for r_ in big.itertuples(): ax.annotate(r_.name_en, (r_.lon, r_.lat), fontsize=7.5, color="#0b0b0b", ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none", alpha=0.7))
ax = axes[2]; hm = sc[sc.orientation == ORI].pivot(index="north-south m", columns="east-west m", values="best r").sort_index(ascending=True)
im = ax.imshow(hm.to_numpy(), origin="lower", cmap="viridis", extent=[SIZES[0] - 5, SIZES[-1] + 5, SIZES[0] - 5, SIZES[-1] + 5]); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.046).ax.set_title("r", fontsize=9)
for (x_, y_, lab, dx_, dy_) in [(500, 500, "500 m squares\n(as described)", 8, 14), (570, 460, "half mesh", -4, -14), (CW, CH, f"0.005 degrees\n({CW:.0f} by {CH:.0f} m)", -8, 16)]:
    ax.scatter([x_], [y_], s=46, facecolor="none", edgecolor="#fcfcfb", lw=1.6); ax.annotate(lab, (x_, y_), textcoords="offset points", xytext=(dx_, dy_), ha="center", fontsize=8, color="#fcfcfb")
ax.set(xlabel="cell size east-west (m)", ylabel="cell size north-south (m)"); ax.set_title("Fit by cell size (best over all shifts):\nthe cells are not square", fontsize=10.5)
ax = axes[3]; rS = SURF[(DLON, DLAT)]; im = ax.imshow(rS, origin="lower", cmap="viridis", extent=[-25.5, 25.5, -25.5, 25.5]); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.046).ax.set_title("r", fontsize=9)
ax.set(xlabel="grid moved east (cells)", ylabel="grid moved north (cells)"); ax.set_title(f"Fit by position: one sharp peak (r = {d_['best r']:.2f},\nnext best elsewhere {d_['next best elsewhere']:.2f})", fontsize=10.5)
save(fig, "f75_grid_on_the_map")
fig, ax = plt.subplots(figsize=(10.5, 0.27 * len(own) + 1.2)); o_ = own.sort_values("r beyond density"); yy = np.arange(len(o_))
ax.barh(yy, o_["r beyond density"], color=[C[0] if r == 1 else (C[3] if r <= 3 else "#c3c2b7") for r in o_["rank among all tags"]], height=0.72); ax.set_yticks(yy); ax.set_yticklabels([f"{n}  ({t})" for n, t in zip(o_.index, o_["map tags"])], fontsize=8); ax.yaxis.grid(False)
for y_, (r_, k_, t_) in enumerate(zip(o_["r beyond density"], o_["rank among all tags"], o_["closest other tag"])):
    if k_ > 1: ax.text(max(r_, 0) + 0.008, y_, f"closer to {t_}", va="center", fontsize=7.5, color="#52514e")
ax.set(xlabel=f"correlation over the 40,000 cells, overall density of places taken out\n(blue: its own tags are its best match among {len(tags)} tags, yellow: among the best three)", xlim=(min(0, o_["r beyond density"].min() - 0.02), max(0.75, o_["r beyond density"].max() + 0.2)))
ax.set_title("Each named category of the dataset against the map tags it should follow", fontsize=11); save(fig, "f76_names_on_the_map")

# %%
# names for the cells. Every cell gets the coordinates of its centre, the nearest railway station and the nearest named town centre, so
# later notebooks and the map can speak of real places. Then the busiest cells of an ordinary workday noon, by name, and what the true
# cell size does to a distance measured so far as if cells were 500 m squares
from scipy.spatial import cKDTree
jj, ii = np.meshgrid(np.arange(200), np.arange(200), indexing="ij"); lonN, latN = W_ + (ii + 0.5) * DLON, S_ + (jj + 0.5) * DLAT                   # [north index, east index]
xs, ys = np.meshgrid(np.arange(1, 201), np.arange(1, 201), indexing="ij"); geo = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "lon": back(lonN).ravel().round(5), "lat": back(latN).ravel().round(5)})
kx, ky = np.cos(np.radians((S_ + N_) / 2)) * 111.32, 110.574; P = np.c_[geo.lon * kx, geo.lat * ky]
def nearest(pts, tag):
    pts = pts[pts.name.notna() | pts.name_en.notna()].reset_index(drop=True); d, k = cKDTree(np.c_[pts.lon * kx, pts.lat * ky]).query(P)
    geo[tag] = pts.name_en.fillna(pts.name).to_numpy()[k]; geo[tag + "_local"] = pts.name.to_numpy()[k]; geo[tag + "_km"] = d.round(2)
nearest(osm[osm.tag.isin(["railway=station", "railway=halt"])], "station"); nearest(osm[osm.tag.isin(["place=city", "place=town", "place=village"])], "town")
geo["label"] = np.where(geo.station_km <= 0.6, geo.station + " Station", "near " + geo.station + " Station (" + geo.station_km.round(1).astype(str) + " km)") + ", " + geo.town
geo.to_parquet(PROC / "cell_geo.parquet", index=False); geo.sample(400, random_state=SEED).sort_values(["x", "y"]).to_csv(SAMPLE / "cell_geo_sample.csv", index=False)
print(f"cells within 600 m of a station: {(geo.station_km <= 0.6).sum():,} | stations: {geo.station.nunique():,} | towns: {geo.town.nunique()} | cells by town, largest:", geo.town.value_counts().head(8).to_dict())
wd = days.index[days.workday & (days.index < 60)]; noon = an[an.d.isin(wd) & an.t.between(24, 27)].drop_duplicates(["d", "uid", "x", "y"]).groupby(["x", "y"]).size().div(len(wd)).rename("people at noon")
busy = noon.sort_values(ascending=False).head(15).reset_index().merge(geo[["x", "y", "label", "lat", "lon"]], on=["x", "y"]); has = lambda r: (r.x, r.y) in wide.index
busy["places"] = [int(wide.loc[(r.x, r.y)].sum()) if has(r) else 0 for r in busy.itertuples()]
busy["most common named places"] = [", ".join(f"{k} {int(v)}" for k, v in wide.loc[(r.x, r.y)].sort_values(ascending=False).head(4).items()) if has(r) else "" for r in busy.itertuples()]
t33 = busy.assign(**{"people at noon": busy["people at noon"].round(0).astype(int), "where": busy.label, "lat, lon": busy.lat.round(4).astype(str) + ", " + busy.lon.round(4).astype(str)})[["x", "y", "where", "lat, lon", "people at noon", "places", "most common named places"]]
print(t33.to_string(index=False))
table_png(t33, "t33_busiest_blocks", "The fifteen busiest cells at noon on an ordinary workday, with their real names (people = distinct people of the dataset seen 12:00-14:00, mean per workday)", 18, widths=[0.035, 0.035, 0.27, 0.12, 0.07, 0.05, 0.42])
pa = pd.read_parquet(PROC / "person_anchors.parquet").dropna(); dx, dy = (pa.home // 256 - pa.day_anchor // 256).to_numpy(), (pa.home % 256 - pa.day_anchor % 256).to_numpy(); mv = (dx != 0) | (dy != 0)
used, true = np.hypot(dx, dy)[mv] * 0.5, np.hypot(dx * CH, dy * CW)[mv] / 1000; ratio = true / used
from scipy.stats import spearmanr
DIST = {"people with a commute": int(mv.sum()), "median_ratio": round(float(np.median(ratio)), 4), "p5": round(float(np.quantile(ratio, 0.05)), 4), "p95": round(float(np.quantile(ratio, 0.95)), 4), "min": round(float(ratio.min()), 4), "max": round(float(ratio.max()), 4),
        "pearson": round(float(np.corrcoef(used, true)[0, 1]), 5), "spearman": round(float(spearmanr(used, true)[0]), 5), "median_km_used": round(float(np.median(used)), 2), "median_km_true": round(float(np.median(true)), 2)}
print("home to daytime place, distance on the true cell size against the 500 m squares used in Parts 1 to 5:", DIST)

# %%
# outputs: every number of this notebook in one log
log = {"calendar": {"day_0": str(D0), "start_dates_tried": int(len(fits)), "exact_fits": int((fits.days_that_disagree == 0).sum()), "next_best_disagrees_on": int(fits.days_that_disagree.iloc[1]),
                    "holidays": cal.to_dict(orient="records"), "typhoon_day": {"day": ty, "date": str(date_of(ty)), "coverage": round(float(days.coverage[ty]), 4), "other_saturdays": round(float(days.coverage[oth].mean()), 4),
                    "people_seen_ratio": round(float(summ.people[ty] / summ.people[oth].mean()), 4), "records_per_person_ratio": round(float(summ.records[ty] / summ.records[oth].mean()), 4),
                    "cells_per_person_ratio": round(float(summ.cells[ty] / summ.cells[oth].mean()), 4), "one_cell": [round(float(summ.one_cell[ty]), 4), round(float(summ.one_cell[oth].mean()), 4)],
                    "by_part_of_day": {f"{a:02d}-{b:02d}h": round(float(prof_ty[2 * a:2 * b].sum() / prof_ot[2 * a:2 * b].sum()), 4) for a, b in [(0, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 24)]}},
                    "emergency_block": {"rest_like_days": [int(d) for d in em_rest], "holiday_like": [int(d) for d in em_hol], "coverage_days_60_73_over_46_59": round(float(days.coverage.loc[60:73].mean() / days.coverage.loc[46:59].mean()), 4),
                                        "candidate_fortnights": cands.to_dict(orient="records")}},
       "places": {"categories": len(names), "cells_with_places": int(len(wide)), "places": int(poi.POI_count.sum()), "top": tot.head(15).places.astype(int).to_dict(), "by_family": fam.sum().astype(int).to_dict(),
                  "rhythm_lift_by_family": liftf.round(3).to_dict(), "rhythm_top_categories": {r: lift.loc[ok, r].sort_values(ascending=False).head(6).round(3).to_dict() for r in lift.columns}},
       "grid": {"cell_degrees": [DLON, DLAT], "orientation": ORI, "west": W_, "east": E_, "south": S_, "north": N_, "r": round(fit(W_, S_), 4), "next_best_elsewhere": round(float(d_["next best elsewhere"]), 4),
                "cell_m": [round(float(CW), 1), round(float(CH), 1)], "span_km": [round(200 * CW / 1000, 1), round(200 * CH / 1000, 1)], "placements_tried": int(NPLACE),
                "r_500m_squares": round(float(at(500, 500)["best r"]), 4), "r_half_mesh": round(float(at(570, 460)["best r"]), 4), "r_free_size": round(float(best["best r"]), 4), "free_size_m": [int(best["east-west m"]), int(best["north-south m"])],
                "by_orientation_free": sc.groupby("orientation")["best r"].max().round(4).to_dict(), "by_orientation_final": ori8, "sub_cell_shifts": sub.round(4).to_dict(), "map_points_in_grid": int(len(osm_in)),
                "largest_cities": dict(zip(big.name_en, big["pop"].astype(int).tolist()))},
       "name_check": {"own": own.round(4).to_dict(orient="index"), "own_is_best": n1, "own_in_best_three": n3, "n": int(len(own)), "tags_compared": int(len(tags)), "mean_own_r": round(float(np.diag(R_own).mean()), 4),
                      "mean_shuffled_r": round(float(np.mean(perm)), 4), "max_shuffled_r": round(float(np.max(perm)), 4), "own_closest_within_dictionary": int((R_own.argmax(1) == np.arange(len(own))).sum()),
                      "all_categories": dic.set_index("name").drop(columns=["category"]).to_dict(orient="index")},
       "cells": {"within_600m_of_a_station": int((geo.station_km <= 0.6).sum()), "stations": int(geo.station.nunique()), "towns": int(geo.town.nunique()), "busiest": t33.to_dict(orient="records")}, "distance_check": DIST}
(LOGS / "part5_names_log.json").write_text(json.dumps(log, indent=2, default=str, ensure_ascii=False))
print(json.dumps(log["grid"], default=str)[:700]); print(sorted(p.name for p in FIG.glob("f7[3-6]_*.png")) + ["t33_busiest_blocks.png"])
