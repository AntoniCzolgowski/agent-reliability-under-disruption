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
for d in sorted(obs_hol): ax.annotate(f"{date_of(d).strftime('%d %b')}\n{JP.get(date_of(d)).replace(' Day', '').replace('Respect for the Aged', 'Aged').replace(' (observed)', '')[:18]}", (d, cov[d]), textcoords="offset points", xytext=(0, -30), ha="center", fontsize=7, color="#52514e")
ax.scatter([ty], [cov[ty]], s=60, color=C[7], zorder=5); ax.annotate("12 Oct 2019\nTyphoon Hagibis", (ty, cov[ty]), textcoords="offset points", xytext=(10, -4), fontsize=8.5, color=C[7])
ax.axvspan(59.5, 74.5, color="#f6e3da", alpha=0.6, lw=0); ax.text(67, cov.max() + 0.6, "emergency block\n(dates not known)", ha="center", fontsize=8.5, color="#52514e")
ax.set(xlabel=f"day (day 0 = {D0.strftime('%a %d %b %Y')})", ylabel="share of people's half hours with a record (%)", title="The 60 ordinary days fall on one stretch of the 2019 calendar"); ax.legend(frameon=False, fontsize=8.5, loc="lower left"); ax.set_ylim(cov.min() - 5, cov.max() + 2.5)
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
ax.set_xticks(range(liftf.shape[1])); ax.set_xticklabels([f"busiest at\n{c_}" for c_ in liftf.columns], fontsize=8.5); ax.set_yticks(range(len(liftf))); ax.set_yticklabels(liftf.index, fontsize=9)
ax.set_title("Named places in each rhythm type of cell, against their share in all cells\n(1.00 = as common as everywhere, 2.00 = twice as common)", fontsize=10.5); fig.colorbar(im, ax=ax, label="log2 of the ratio")
save(fig, "f74_rhythms_against_names")

# %%
# the map. OpenStreetMap places inside a wide box around Nagoya (extracted by code/osm_extract.py) are counted on two candidate grids: the
# standard Japanese half mesh (cells of 22.5 seconds of longitude by 15 seconds of latitude, close to 500 m) and plain 500 m squares. For
# each grid, each of the 8 ways to flip and turn the dataset's grid, and every shift of up to 120 cells, the dataset's count of places per
# cell is correlated with the count from the map. If the grid really lies there, one placement should stand far above all others
from numpy.lib.stride_tricks import sliding_window_view
osm = pd.read_parquet(PROC / "osm_points.parquet")
POIK = osm[osm.key.isin(["amenity", "shop", "tourism", "leisure", "office", "healthcare", "craft"]) & ~osm.value.isin(["parking", "bench", "vending_machine", "parking_space", "bicycle_parking", "post_box", "toilets", "picnic_table", "information", "artwork", "pitch"])]
B = np.zeros((200, 200)); g = poi.groupby(["x", "y"]).POI_count.sum(); B[g.index.get_level_values(0) - 1, g.index.get_level_values(1) - 1] = g.to_numpy(); B = np.log1p(B)
TR = {"x east, y north": lambda a: a.T, "x east, y south": lambda a: a.T[::-1], "x west, y north": lambda a: a.T[:, ::-1], "x west, y south": lambda a: a.T[::-1, ::-1],
      "x north, y east": lambda a: a, "x north, y west": lambda a: a[:, ::-1], "x south, y east": lambda a: a[::-1], "x south, y west": lambda a: a[::-1, ::-1]}   # result is [row = north index, column = east index]
LONC, LATC, PAD = 136.971202, 35.055019, 120                                 # the published centre, used only to place the search window
def raster(pts, grid, off=(0.0, 0.0)):
    if grid == "half mesh": i = np.floor(pts.lon / (22.5 / 3600)).astype(int); j = np.floor(pts.lat / (15 / 3600)).astype(int); ic, jc = int(LONC // (22.5 / 3600)), int(LATC // (15 / 3600))
    else:
        i = np.floor((pts.lon - LONC) * np.cos(np.radians(LATC)) * 111320 / 500 + off[0]).astype(int); j = np.floor((pts.lat - LATC) * 110574 / 500 + off[1]).astype(int); ic, jc = 0, 0
    n = 200 + 2 * PAD; A = np.zeros((n, n)); ii, jj = i - (ic - 100 - PAD), j - (jc - 100 - PAD); ok = (ii >= 0) & (ii < n) & (jj >= 0) & (jj < n)
    np.add.at(A, (jj[ok], ii[ok]), 1); return A, (ic - 100 - PAD, jc - 100 - PAD)
def scan(A, Bt):
    A = np.log1p(A); b = Bt - Bt.mean(); bn = np.sqrt((b ** 2).sum()); out = np.zeros((2 * PAD + 1, 2 * PAD + 1))
    S1 = np.pad(A, ((1, 0), (1, 0))).cumsum(0).cumsum(1); S2 = np.pad(A ** 2, ((1, 0), (1, 0))).cumsum(0).cumsum(1); win = lambda S: S[200:, 200:] - S[:-200, 200:] - S[200:, :-200] + S[:-200, :-200]
    var = win(S2) - win(S1) ** 2 / 40000
    from scipy.signal import fftconvolve
    num = fftconvolve(A, b[::-1, ::-1], mode="valid"); return num / (np.sqrt(np.maximum(var, 1e-9)) * bn)
rows_s = []; t0 = time.time(); SURF = {}
for grid, offs in [("half mesh", [(0.0, 0.0)]), ("500 m squares", [(a, b) for a in (0, 0.25, 0.5, 0.75) for b in (0, 0.25, 0.5, 0.75)])]:
    for off in offs:
        A, org = raster(POIK, grid, off)
        for nm, f in TR.items():
            r = scan(A, f(B)); j, i = np.unravel_index(r.argmax(), r.shape); r2 = r.copy(); r2[max(0, j - 3):j + 4, max(0, i - 3):i + 4] = -1
            rows_s.append({"grid": grid, "sub-cell shift": off, "orientation": nm, "best r": r[j, i], "next best elsewhere": r2.max(), "row shift": j, "column shift": i, "origin": org}); SURF[(grid, off, nm)] = r
sc = pd.DataFrame(rows_s).sort_values("best r", ascending=False); print(f"{len(sc)} grids and orientations, {len(sc) * (2 * PAD + 1) ** 2:,} placements in {time.time() - t0:.0f} s")
print(sc.drop(columns="origin").head(8).round(4).to_string(index=False)); print("best per grid:", sc.groupby("grid")["best r"].max().round(4).to_dict())
top = sc.iloc[0]; GRID, ORI, OFF = top.grid, top.orientation, top["sub-cell shift"]; I0, J0 = top.origin[0] + int(top["column shift"]), top.origin[1] + int(top["row shift"])
if GRID == "half mesh":
    W_, S_ = I0 * 22.5 / 3600, J0 * 15 / 3600; E_, N_ = W_ + 200 * 22.5 / 3600, S_ + 200 * 15 / 3600; DLON, DLAT = 22.5 / 3600, 15 / 3600
else:
    DLON, DLAT = 500 / (np.cos(np.radians(LATC)) * 111320), 500 / 110574; W_, S_ = LONC + (I0 - OFF[0]) * DLON, LATC + (J0 - OFF[1]) * DLAT; E_, N_ = W_ + 200 * DLON, S_ + 200 * DLAT
print(f"chosen: {GRID}, {ORI} | the grid covers longitude {W_:.5f} to {E_:.5f}, latitude {S_:.5f} to {N_:.5f} | centre {(S_ + N_) / 2:.5f}, {(W_ + E_) / 2:.5f} (published centre {LATC}, {LONC})")
print(f"cell size at this latitude: {DLON * np.cos(np.radians((S_ + N_) / 2)) * 111320:.0f} m east-west by {DLAT * 110574:.0f} m north-south | on mesh lines: west edge {W_ / (22.5 / 3600):.3f}, south edge {S_ / (15 / 3600):.3f} mesh units")

# %%
# the same placement, checked category by category. If the names are in the right order and the grid is in the right place, the dataset's
# Transit Station cells should be where the map has railway stations, its Convenience Store cells where the map has convenience stores,
# and each named category should match its own map tag better than it matches any other. Places per cell on both sides, correlated
def to_cell(pts):
    i = np.floor((pts.lon.to_numpy() - W_) / DLON).astype(int); j = np.floor((pts.lat.to_numpy() - S_) / DLAT).astype(int); ok = (i >= 0) & (i < 200) & (j >= 0) & (j < 200)
    M = np.zeros((200, 200)); np.add.at(M, (j[ok], i[ok]), 1); return M
inv = {"x east, y north": lambda M: M.T, "x east, y south": lambda M: M[::-1].T, "x west, y north": lambda M: M[:, ::-1].T, "x west, y south": lambda M: M[::-1, ::-1].T,
       "x north, y east": lambda M: M, "x north, y west": lambda M: M[:, ::-1], "x south, y east": lambda M: M[::-1], "x south, y west": lambda M: M[::-1, ::-1]}[ORI]      # back to [x - 1, y - 1]
sel = lambda k, v: osm[(osm.key == k) & osm.value.isin(v if isinstance(v, list) else [v])]
PAIRS = {"Transit Station": sel("railway", ["station", "halt"]), "Convenience Store": sel("shop", "convenience"), "Park": sel("leisure", "park"), "School": sel("amenity", "school"),
         "Kindergarten": sel("amenity", ["kindergarten", "childcare"]), "Hotel": sel("tourism", ["hotel", "motel", "guest_house"]), "Post Office": sel("amenity", "post_office"), "Bank": sel("amenity", "bank"),
         "Hospital": pd.concat([sel("amenity", ["hospital", "clinic", "doctors"]), sel("healthcare", ["hospital", "clinic", "doctor"])]), "Pharmacy": pd.concat([sel("amenity", "pharmacy"), sel("healthcare", "pharmacy")]),
         "Hair Salon": sel("shop", ["hairdresser", "beauty"]), "Café": sel("amenity", "cafe"), "Pub": sel("amenity", ["pub", "bar", "izakaya"]), "Fast Food": sel("amenity", "fast_food"),
         "Grocery Store": sel("shop", "supermarket"), "Drug Store": sel("shop", ["chemist", "drugstore"]), "Clothes Store": sel("shop", "clothes"), "Parking Area": sel("amenity", "parking"),
         "Church": sel("amenity", "place_of_worship"), "Cemetary": pd.concat([sel("amenity", "grave_yard"), sel("landuse", "cemetery")]), "Heavy Industry": pd.concat([sel("landuse", "industrial"), sel("man_made", "works")]),
         "Community Center": sel("amenity", "community_centre"), "City Hall": sel("amenity", "townhall"), "Real Estate": sel("office", "estate_agent")}
Y = {n: np.zeros((200, 200)) for n in PAIRS}
for n in PAIRS: w_ = wide[n]; Y[n][w_.index.get_level_values(0) - 1, w_.index.get_level_values(1) - 1] = w_.to_numpy()
Mx = {n: inv(to_cell(p)) for n, p in PAIRS.items()}
cr = lambda a, b: float(np.corrcoef(np.log1p(a).ravel(), np.log1p(b).ravel())[0, 1])
cm = pd.DataFrame({m: {n: cr(Y[n], Mx[m]) for n in PAIRS} for m in PAIRS}); cm.index.name = "dataset category"
own = pd.DataFrame({"places in the dataset": {n: int(Y[n].sum()) for n in PAIRS}, "points on the map": {n: len(p) for n, p in PAIRS.items()}, "r with its own tag": np.diag(cm), "best matching tag": cm.idxmax(axis=1), "rank of its own tag": [int((cm.loc[n] > cm.loc[n, n]).sum()) + 1 for n in PAIRS]})
print(own.round(3).to_string()); print(f"own tag is the best match for {(own['rank of its own tag'] == 1).sum()} of {len(own)} categories, in the top three for {(own['rank of its own tag'] <= 3).sum()}")
rng = np.random.default_rng(SEED); perm = [float(np.mean([cr(Y[n], Mx[m]) for n, m in zip(PAIRS, rng.permutation(list(PAIRS)))])) for _ in range(200)]
print(f"mean r of a category with its own tag {np.diag(cm).mean():.3f}; with a randomly assigned tag {np.mean(perm):.3f} (highest of 200 shuffles {np.max(perm):.3f})")
rS = SURF[(GRID, OFF, ORI)]; jb, ib = int(top["row shift"]), int(top["column shift"])
fig, axes = plt.subplots(1, 4, figsize=(19, 4.7), gridspec_kw={"width_ratios": [1, 1, 1.05, 1.25], "wspace": 0.3})
act = np.zeros((200, 200)); ga = an[an.d < 60].groupby(["x", "y"]).size(); act[ga.index.get_level_values(0) - 1, ga.index.get_level_values(1) - 1] = ga.to_numpy()
north_up = TR[ORI]; ext = [W_, E_, S_, N_]
axes[0].imshow(np.log1p(north_up(act)), origin="lower", cmap="Blues", extent=ext, aspect="auto"); axes[0].set_title("The dataset: records per cell,\nturned the way the fit says", fontsize=10.5)
allm = to_cell(POIK); axes[1].imshow(np.log1p(allm), origin="lower", cmap="Oranges", extent=ext, aspect="auto"); axes[1].set_title("OpenStreetMap: places per cell\nin the same box", fontsize=10.5)
st = PAIRS["Transit Station"]; axes[1].scatter(st.lon, st.lat, s=2, color="#0b0b0b", alpha=0.5); axes[1].set_xlim(W_, E_); axes[1].set_ylim(S_, N_)
for ax in axes[:2]: ax.grid(False); ax.set(xlabel="longitude", ylabel="latitude")
ax = axes[2]; w = 25; cut = rS[max(0, jb - w):jb + w + 1, max(0, ib - w):ib + w + 1]; im = ax.imshow(cut, origin="lower", cmap="viridis", extent=[-w, w, -w, w]); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.046)
ax.set(xlabel="shift east (cells)", ylabel="shift north (cells)"); ax.set_title(f"Fit of every nearby placement\n(peak r = {top['best r']:.2f}, next best elsewhere {top['next best elsewhere']:.2f})", fontsize=10.5)
ax = axes[3]; o_ = own.sort_values("r with its own tag"); yy = np.arange(len(o_))
ax.barh(yy, o_["r with its own tag"], color=[C[0] if r == 1 else "#c3c2b7" for r in o_["rank of its own tag"]]); ax.set_yticks(yy); ax.set_yticklabels(o_.index, fontsize=8); ax.yaxis.grid(False)
ax.set(xlabel="correlation over the 40,000 cells"); ax.set_title("Each named category against its own map tag\n(blue: its own tag is its best match)", fontsize=10.5)
save(fig, "f75_grid_on_the_map")

# %%
# names for the cells. Every cell gets the coordinates of its centre, the nearest railway station and the city or town it lies in (nearest
# named centre), so later notebooks and the map can speak of real places. Then the busiest blocks of an ordinary workday noon, by name
xs, ys = np.meshgrid(np.arange(1, 201), np.arange(1, 201), indexing="ij"); idx = np.zeros((200, 200, 2))
jj, ii = np.meshgrid(np.arange(200), np.arange(200), indexing="ij"); lonN, latN = W_ + (ii + 0.5) * DLON, S_ + (jj + 0.5) * DLAT           # [north index, east index]
geo = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel(), "lon": inv(lonN).ravel(), "lat": inv(latN).ravel()})
from scipy.spatial import cKDTree
kx = np.cos(np.radians((S_ + N_) / 2)) * 111.32; ky = 110.574; P = np.c_[geo.lon * kx, geo.lat * ky]
def nearest(pts, tag):
    pts = pts.dropna(subset=["name"]).reset_index(drop=True); d, k = cKDTree(np.c_[pts.lon * kx, pts.lat * ky]).query(P)
    geo[tag], geo[tag + "_en"], geo[tag + "_km"] = pts.name.to_numpy()[k], pts.name_en.to_numpy()[k], d
nearest(sel("railway", ["station", "halt"]), "station"); nearest(sel("place", ["city", "town", "village"]), "town"); nearest(sel("place", ["suburb", "quarter", "neighbourhood"]), "quarter")
geo["label"] = np.where(geo.station_km <= 0.6, geo.station_en.fillna(geo.station) + " Station", "near " + geo.station_en.fillna(geo.station) + " (" + geo.station_km.round(1).astype(str) + " km), " + geo.town_en.fillna(geo.town))
geo.to_parquet(PROC / "cell_geo.parquet", index=False)
print(f"cells within 600 m of a station: {(geo.station_km <= 0.6).sum():,} | stations with an English name: {sel('railway', ['station', 'halt']).name_en.notna().mean():.0%} | towns: {geo.town_en.fillna(geo.town).nunique()}")
wd = days.index[days.workday & (days.index < 60)]; noon = an[an.d.isin(wd) & an.t.between(24, 27)].drop_duplicates(["d", "uid", "x", "y"]).groupby(["x", "y"]).size().div(len(wd)).rename("people at noon")
home = pd.read_parquet(PROC / "person_anchors.parquet")
busy = noon.sort_values(ascending=False).head(15).reset_index().merge(geo[["x", "y", "label", "lat", "lon"]], on=["x", "y"])
wn = wide.join(fam.add_prefix("family: "))
busy["places"] = [int(wn.loc[(r.x, r.y), names].sum()) if (r.x, r.y) in wn.index else 0 for r in busy.itertuples()]
busy["most common named places"] = [", ".join(f"{k} {int(v)}" for k, v in wn.loc[(r.x, r.y), names].sort_values(ascending=False).head(4).items()) if (r.x, r.y) in wn.index else "" for r in busy.itertuples()]
t33 = busy.assign(**{"people at noon": busy["people at noon"].round(0).astype(int), "where": busy.label, "lat, lon": busy.lat.round(4).astype(str) + ", " + busy.lon.round(4).astype(str)})[["x", "y", "where", "lat, lon", "people at noon", "places", "most common named places"]]
print(t33.to_string(index=False))
table_png(t33, "t33_busiest_blocks", "The fifteen busiest cells at noon on an ordinary workday, with their real names (people = distinct people of the dataset seen 12:00-14:00)", 17, widths=[0.04, 0.04, 0.22, 0.13, 0.08, 0.06, 0.43])

# %%
# outputs: every number of this notebook in one log
log = {"calendar": {"day_0": str(D0), "start_dates_tried": int(len(fits)), "exact_fits": int((fits.days_that_disagree == 0).sum()), "next_best_disagrees_on": int(fits.days_that_disagree.iloc[1]),
                    "holidays": cal.to_dict(orient="records"), "typhoon_day": {"day": ty, "date": str(date_of(ty)), "coverage": round(float(days.coverage[ty]), 4), "other_saturdays": round(float(days.coverage[oth].mean()), 4),
                    "people_seen_ratio": round(float(summ.people[ty] / summ.people[oth].mean()), 4), "records_per_person_ratio": round(float(summ.records[ty] / summ.records[oth].mean()), 4),
                    "cells_per_person_ratio": round(float(summ.cells[ty] / summ.cells[oth].mean()), 4), "one_cell": [round(float(summ.one_cell[ty]), 4), round(float(summ.one_cell[oth].mean()), 4)],
                    "by_part_of_day": {f"{a:02d}-{b:02d}h": round(float(prof_ty[2 * a:2 * b].sum() / prof_ot[2 * a:2 * b].sum()), 4) for a, b in [(0, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 24)]}},
                    "emergency_block": {"rest_like_days": [int(d) for d in em_rest], "holiday_like": [int(d) for d in em_hol], "candidate_fortnights": cands.to_dict(orient="records")}},
       "places": {"categories": len(names), "cells_with_places": int(len(wide)), "places": int(poi.POI_count.sum()), "top": tot.head(15).places.astype(int).to_dict(), "by_family": fam.sum().astype(int).to_dict(),
                  "rhythm_lift_by_family": liftf.round(3).to_dict(), "rhythm_top_categories": {r: lift.loc[ok, r].sort_values(ascending=False).head(6).round(3).to_dict() for r in lift.columns}},
       "grid": {"chosen": GRID, "orientation": ORI, "west": round(float(W_), 6), "east": round(float(E_), 6), "south": round(float(S_), 6), "north": round(float(N_), 6), "best_r": round(float(top["best r"]), 4),
                "next_best_elsewhere": round(float(top["next best elsewhere"]), 4), "best_per_grid": sc.groupby("grid")["best r"].max().round(4).to_dict(), "placements_tried": int(len(sc) * (2 * PAD + 1) ** 2),
                "top8": sc.drop(columns="origin").head(8).round(4).astype(str).to_dict(orient="records")},
       "category_check": {"own": own.round(4).to_dict(orient="index"), "own_is_best": int((own["rank of its own tag"] == 1).sum()), "n": int(len(own)), "mean_own_r": round(float(np.diag(cm).mean()), 4), "mean_shuffled_r": round(float(np.mean(perm)), 4)},
       "busiest": t33.to_dict(orient="records")}
(LOGS / "part5_names_log.json").write_text(json.dumps(log, indent=2, default=str))
print(json.dumps(log["grid"])[:600]); print(sorted(p.name for p in FIG.glob("f7[3-5]_*.png")) + ["t33_busiest_blocks.png"])
