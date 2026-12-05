# named places from OpenStreetMap inside the box around Nagoya: one row per tagged node or way (ways as the mean of their nodes)
import sys, time, osmium, pandas as pd
W, S, E, N = 136.2, 34.5, 137.8, 35.6
KEYS = ["amenity", "shop", "tourism", "leisure", "office", "craft", "healthcare", "railway", "place", "landuse", "man_made", "aeroway"]
KEEP = {"railway": {"station", "halt", "tram_stop"}, "place": {"city", "town", "village", "suburb", "quarter", "neighbourhood"},
        "landuse": {"industrial", "cemetery", "retail", "commercial"}, "man_made": {"works", "pier"}, "aeroway": {"aerodrome", "terminal"}}
rows = []; t0 = time.time()
for path in sys.argv[2:]:
    fp = osmium.FileProcessor(path).with_locations().with_filter(osmium.filter.KeyFilter(*KEYS))
    for o in fp:
        if o.is_node():
            if not o.location.valid(): continue
            lon, lat = o.location.lon, o.location.lat
        elif o.is_way():
            pts = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if not pts: continue
            lon, lat = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        else: continue
        if not (W <= lon <= E and S <= lat <= N): continue
        for k in KEYS:
            v = o.tags.get(k)
            if v is None or (k in KEEP and v not in KEEP[k]): continue
            rows.append((k, v, lat, lon, o.tags.get("name"), o.tags.get("name:en"), "n" if o.is_node() else "w", o.tags.get("population")))
    print(path, len(rows), f"{time.time() - t0:.0f} s", flush=True)
for path in sys.argv[2:]:                                                     # bus stops, nodes only (the highway key is otherwise every road)
    for o in osmium.FileProcessor(path, osmium.osm.NODE).with_filter(osmium.filter.TagFilter(("highway", "bus_stop"))):
        lon, lat = o.location.lon, o.location.lat
        if W <= lon <= E and S <= lat <= N: rows.append(("highway", "bus_stop", lat, lon, o.tags.get("name"), o.tags.get("name:en"), "n", None))
    print(path, "bus stops", len(rows), f"{time.time() - t0:.0f} s", flush=True)
df = pd.DataFrame(rows, columns=["key", "value", "lat", "lon", "name", "name_en", "kind", "population"])
df.to_parquet(sys.argv[1]); print(df.key.value_counts().to_string()); print("done", len(df), flush=True)
