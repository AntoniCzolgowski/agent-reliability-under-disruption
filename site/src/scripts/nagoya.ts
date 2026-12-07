// @ts-nocheck
// The Nagoya tab: one real person from YJMob100K replayed on the real city, with the guess of one model (the digital twin)
// drawn next to them. MapLibre GL JS and the OpenFreeMap tiles are loaded at run time, so the site needs no extra package.
// Grid: square (x, y), x runs north and y runs east, 1..200; centre lon = 136.5 + (y - 0.5) * 0.005, lat = 34.5 + (x - 0.5) * 0.005.
// Data: public/data/nagoya/people.json and city.json (schema in notebooks/16_where_next.ipynb).

const MAPLIBRE = "https://cdn.jsdelivr.net/npm/maplibre-gl@5.24.1/dist/maplibre-gl";
const TILES = "https://tiles.openfreemap.org/planet";
const GLYPHS = "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf";
const SAT_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const SAT_CREDIT = "Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community";
const CREDIT = "YJMob100K (Yabe et al., 2024, CC BY 4.0)";

const INK = "#14161a", MUTED = "#5b616b", RULE = "#d9dad6", PAPER = "#fcfcfa", COBALT = "#1f4fd8", VERMILION = "#e8412a", TEAL = "#0e9c8a", TEAL_TEXT = "#0b7a6c";
const KIND_COLOUR = { "far roamers": "#2a78d6", "mid-range movers": "#4a3aa7", "regular commuters": "#1baf7a", "local regulars": "#eda100", "weekend movers": "#e87ba4", "homebodies": "#eb6834" };
const KIND_ONE = { "far roamers": "far roamer", "mid-range movers": "mid-range mover", "regular commuters": "regular commuter", "local regulars": "local regular", "weekend movers": "weekend mover", "homebodies": "homebody" };
const DAY_KEYS = ["ordinary workday", "ordinary Saturday", "ordinary Sunday", "national holiday", "typhoon Saturday", "emergency workday"];
const DAY_PHRASE = { "ordinary workday": "an ordinary workday", "ordinary Saturday": "an ordinary Saturday", "ordinary Sunday": "an ordinary Sunday", "national holiday": "a national holiday", "typhoon Saturday": "the typhoon Saturday", "emergency workday": "an emergency workday" };
const DAY_MANY = { "ordinary workday": "on ordinary workdays", "ordinary Saturday": "on ordinary Saturdays", "ordinary Sunday": "on ordinary Sundays", "national holiday": "on national holidays", "typhoon Saturday": "on the typhoon Saturday", "emergency workday": "on emergency workdays" };
const TEST_PEOPLE = "7,500";
const DISRUPTED = { "typhoon Saturday": ["ordinary Saturday", "typhoon"], "emergency workday": ["ordinary workday", "emergency"] };
const HOME_VIEW = { center: [136.905, 35.150], zoom: 10.35, pitch: 40, bearing: -14 };
const NO_PAD = { top: 0, bottom: 0, left: 0, right: 0 };

const root = document.getElementById("nagoya");
if (root) boot(root);

function boot(root) {
  const $ = (id) => root.querySelector("#" + id);
  const stage = $("ngy-stage"), cover = $("ngy-cover"), coverText = $("ngy-cover-text"), loadBtn = $("ngy-load");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let started = false;
  const start = () => { if (started) return; started = true; loadBtn.hidden = true; coverText.textContent = "Loading the city."; run(root, $, reduced).catch((err) => {
    console.error(err); cover.hidden = false; loadBtn.hidden = false; loadBtn.textContent = "Try again"; started = false;
    coverText.textContent = "The map could not load. Check the connection, then try again.";
  }); };
  loadBtn.addEventListener("click", start);
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); start(); } }, { rootMargin: "200px" });
    io.observe(stage);
  }
}

// ---------- small helpers ----------
const lonOf = (y) => 136.5 + (y - 0.5) * 0.005, latOf = (x) => 34.5 + (x - 0.5) * 0.005;
const blockOf = (x, y) => Math.floor((x - 1) / 4) * 50 + Math.floor((y - 1) / 4);
const cellOf = (x, y) => (x - 1) * 200 + (y - 1);
function sqRing(x, y) { const lo = lonOf(y), la = latOf(x), h = 0.0025; return [[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]; }
function blockRing(b) { const w = 136.5 + 4 * (b % 50) * 0.005, s = 34.5 + 4 * Math.floor(b / 50) * 0.005; return [[w, s], [w + 0.02, s], [w + 0.02, s + 0.02], [w, s + 0.02], [w, s]]; }
function km(a, b) { const kx = 111.32 * Math.cos(((a[1] + b[1]) / 2) * Math.PI / 180), dx = (a[0] - b[0]) * kx, dy = (a[1] - b[1]) * 110.57; return Math.hypot(dx, dy); }
function bearingTo(a, b) { const kx = Math.cos(((a[1] + b[1]) / 2) * Math.PI / 180); return (Math.atan2((b[0] - a[0]) * kx, b[1] - a[1]) * 180 / Math.PI + 360) % 360; }
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const smooth = (s) => { s = clamp(s, 0, 1); return s * s * (3 - 2 * s); };
const lerp = (a, b, s) => [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s];
const clock = (T) => { const m = Math.min(24 * 60, Math.max(0, Math.round(T * 30))); return String(Math.floor(m / 60)).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); };
const pct = (v) => (100 * v).toFixed(1) + "%";
const fmtKm = (v) => (v < 10 ? v.toFixed(1) : String(Math.round(v)));
const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"], MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
function longDate(iso) { const [y, m, d] = iso.split("-").map(Number); const dt = new Date(Date.UTC(y, m - 1, d)); return `${WEEKDAYS[dt.getUTCDay()]} ${d} ${MONTHS[m - 1]} ${y}`; }
function dayLine(key, date, short) {
  if (!date) return key === "emergency workday" ? (short ? "Emergency fortnight, date not known" : "Emergency workday, emergency fortnight, date not known") : cap(key) + ", date not known";
  if (key === "typhoon Saturday") return longDate(date) + ", Typhoon Hagibis";
  return short ? longDate(date) : longDate(date) + ", " + key;
}
function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.async = true; s.crossOrigin = "anonymous"; s.onload = res; s.onerror = () => rej(new Error("script " + src)); document.head.appendChild(s); }); }
function loadCss(href) { return new Promise((res) => { const l = document.createElement("link"); l.rel = "stylesheet"; l.href = href; l.crossOrigin = "anonymous"; l.onload = res; l.onerror = res; document.head.appendChild(l); }); }
const fc = (features) => ({ type: "FeatureCollection", features });
const poly = (ring, properties = {}) => ({ type: "Feature", properties, geometry: { type: "Polygon", coordinates: [ring] } });
const line = (coords, properties = {}) => ({ type: "Feature", properties, geometry: { type: "LineString", coordinates: coords } });
const point = (c, properties = {}) => ({ type: "Feature", properties, geometry: { type: "Point", coordinates: c } });
function circleRing(c, radiusKm, n = 48) { const kx = 111.32 * Math.cos(c[1] * Math.PI / 180), out = []; for (let i = 0; i <= n; i++) { const a = (i / n) * 2 * Math.PI; out.push([c[0] + (radiusKm * Math.cos(a)) / kx, c[1] + (radiusKm * Math.sin(a)) / 110.57]); } return out; }

// ---------- the base map: OpenFreeMap vector tiles drawn in the site's paper and greys ----------
function baseStyle() {
  const name = ["coalesce", ["get", "name_en"], ["get", "name:latin"], ["get", "name"]];
  const isLine = ["match", ["geometry-type"], ["LineString", "MultiLineString"], true, false];
  const road = (id, classes, colour, w13, w18, minzoom) => ({ id, type: "line", source: "omt", "source-layer": "transportation", minzoom,
    filter: ["all", isLine, ["match", ["get", "class"], classes, true, false], ["!=", ["get", "brunnel"], "tunnel"]],
    layout: { "line-cap": "round", "line-join": "round" },
    paint: { "line-color": colour, "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 8, w13 * 0.25, 13, w13, 18, w18] } });
  const label = (id, layer, filter, size, colour, minzoom, extra = {}) => ({ id, type: "symbol", source: "omt", "source-layer": layer, minzoom, filter,
    layout: { "text-field": name, "text-font": ["Noto Sans Regular"], "text-size": size, "text-max-width": 8, "text-padding": 6, ...extra },
    paint: { "text-color": colour, "text-halo-color": "rgba(252,252,250,0.9)", "text-halo-width": 1.4 } });
  return {
    version: 8, glyphs: GLYPHS,
    sources: { omt: { type: "vector", url: TILES }, sat: { type: "raster", tiles: [SAT_TILES], tileSize: 256, maxzoom: 19, attribution: SAT_CREDIT } },
    light: { anchor: "viewport", color: "#ffffff", intensity: 0.55, position: [1.4, 210, 38] },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": PAPER } },
      { id: "sat", type: "raster", source: "sat", layout: { visibility: "none" }, paint: { "raster-fade-duration": 150, "raster-saturation": -0.15 } },
      { id: "wood", type: "fill", source: "omt", "source-layer": "landcover", filter: ["match", ["get", "class"], ["wood", "grass"], true, false], paint: { "fill-color": "#f1f3ec", "fill-opacity": 0.8 } },
      { id: "park", type: "fill", source: "omt", "source-layer": "park", paint: { "fill-color": "#eef1e8" } },
      { id: "water", type: "fill", source: "omt", "source-layer": "water", filter: ["!=", ["get", "brunnel"], "tunnel"], paint: { "fill-color": "#dfe6ea" } },
      { id: "waterway", type: "line", source: "omt", "source-layer": "waterway", minzoom: 10, paint: { "line-color": "#dfe6ea", "line-width": ["interpolate", ["linear"], ["zoom"], 10, 0.6, 15, 3] } },
      { id: "aeroway", type: "line", source: "omt", "source-layer": "aeroway", minzoom: 10, filter: ["match", ["get", "class"], ["runway", "taxiway"], true, false], paint: { "line-color": "#e3e3de", "line-width": ["interpolate", ["exponential", 1.5], ["zoom"], 10, 1, 16, 30] } },
      { id: "building-flat", type: "fill", source: "omt", "source-layer": "building", minzoom: 12, maxzoom: 14.2, paint: { "fill-color": "#eceae4", "fill-opacity": ["interpolate", ["linear"], ["zoom"], 12, 0, 13, 0.9, 14.2, 0] } },
      road("road-minor", ["minor", "service"], "#e4e4df", 0.7, 9, 12.3),
      road("road-mid", ["secondary", "tertiary"], "#d9d9d3", 1.3, 13, 9.5),
      road("road-major", ["primary", "trunk"], "#cdcdc6", 1.8, 16, 8),
      road("road-motorway", ["motorway"], "#c0c1bb", 2.2, 18, 6),
      { id: "rail", type: "line", source: "omt", "source-layer": "transportation", minzoom: 9, filter: ["all", isLine, ["match", ["get", "class"], ["rail", "transit"], true, false], ["!=", ["get", "brunnel"], "tunnel"]],
        paint: { "line-color": "#bfc0bb", "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.5, 15, 1.2], "line-dasharray": [5, 3] } },
      { id: "extent", type: "line", source: "n-extent", paint: { "line-color": "#aeb0ab", "line-width": 1, "line-dasharray": [4, 4] } },
      { id: "n-busy", type: "fill", source: "n-busy", paint: { "fill-color": INK, "fill-opacity": ["interpolate", ["linear"], ["zoom"], 10.5, ["*", ["get", "v"], 0.36], 13.5, ["*", ["get", "v"], 0.1]], "fill-antialias": false } },
      { id: "n-grid", type: "line", source: "n-grid", minzoom: 11.5, paint: { "line-color": INK, "line-width": ["case", ["==", ["get", "b"], 1], 1, 0.5], "line-opacity": ["interpolate", ["linear"], ["zoom"], 11.5, 0, 13, ["case", ["==", ["get", "b"], 1], 0.15, 0.08]] } },
      { id: "building-3d", type: "fill-extrusion", source: "omt", "source-layer": "building", minzoom: 13, filter: ["!=", ["get", "hide_3d"], true],
        paint: { "fill-extrusion-color": ["interpolate", ["linear"], ["coalesce", ["get", "render_height"], 5], 0, "#f0eee8", 12, "#e7e4db", 40, "#d7d2c6", 120, "#c3bdaf", 220, "#b5ae9e"],
          "fill-extrusion-height": ["coalesce", ["get", "render_height"], 5], "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], 0],
          "fill-extrusion-opacity": ["interpolate", ["linear"], ["zoom"], 13, 0, 13.6, 0.96], "fill-extrusion-vertical-gradient": true } },
      { id: "n-home", type: "fill", source: "n-home", paint: { "fill-color": INK, "fill-opacity": 0.06 } },
      { id: "n-home-line", type: "line", source: "n-home", paint: { "line-color": INK, "line-width": 1.2, "line-opacity": 0.7, "line-dasharray": [3, 3] } },
      { id: "n-trail", type: "fill", source: "n-trail", paint: { "fill-color": COBALT, "fill-opacity": ["case", ["==", ["get", "now"], 1], 0.42, 0.24] } },
      { id: "n-trail-line", type: "line", source: "n-trail", paint: { "line-color": COBALT, "line-width": ["case", ["==", ["get", "now"], 1], 2, 1], "line-opacity": 0.9 } },
      { id: "n-places-box", type: "line", source: "n-places", filter: ["==", ["geometry-type"], "Polygon"], paint: { "line-color": INK, "line-width": 1, "line-dasharray": [2, 2], "line-opacity": 0.8 } },
      { id: "n-dim", type: "fill", source: "n-dim", paint: { "fill-color": PAPER, "fill-opacity": 0.66 } },
      { id: "n-sel", type: "line", source: "n-sel", paint: { "line-color": INK, "line-width": 2 } },
      { id: "n-hover", type: "line", source: "n-hover", paint: { "line-color": INK, "line-width": 1, "line-opacity": 0.75 } },
      { id: "n-twinpath-case", type: "line", source: "n-twinpath", layout: { "line-join": "round", "line-cap": "butt", visibility: "none" }, paint: { "line-color": "#ffffff", "line-width": 5.5, "line-offset": 4, "line-opacity": 0.9 } },
      { id: "n-twinpath", type: "line", source: "n-twinpath", layout: { "line-join": "round", "line-cap": "butt" }, paint: { "line-color": TEAL, "line-width": 2.5, "line-dasharray": [2.2, 1.4], "line-offset": 4 } },
      { id: "n-path-case", type: "line", source: "n-path", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#ffffff", "line-width": 6.5, "line-opacity": 0.9 } },
      { id: "n-path", type: "line", source: "n-path", layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": COBALT, "line-width": 3.5 } },
      { id: "n-link", type: "line", source: "n-link", paint: { "line-color": TEAL, "line-width": 1.6, "line-dasharray": [1.5, 2] } },
      { id: "station-dot", type: "circle", source: "omt", "source-layer": "poi", minzoom: 12.2, filter: ["all", ["==", ["get", "class"], "railway"], ["match", ["get", "subclass"], ["station", "halt", "subway"], true, false]],
        paint: { "circle-radius": 2.2, "circle-color": PAPER, "circle-stroke-color": "#9a9da1", "circle-stroke-width": 1 } },
      label("station-label", "poi", ["all", ["==", ["get", "class"], "railway"], ["match", ["get", "subclass"], ["station", "halt", "subway"], true, false]], 10.5, "#7d828a", 12.8, { "text-offset": [0, 0.7], "text-anchor": "top", "text-padding": 14 }),
      label("place-suburb", "place", ["match", ["get", "class"], ["suburb", "quarter"], true, false], 11, "#8a8e95", 11.5, { "text-padding": 24 }),
      label("place-town", "place", ["match", ["get", "class"], ["town", "village"], true, false], ["interpolate", ["linear"], ["zoom"], 8, 10, 13, 12.5], "#6e737c", 9, { "text-padding": 10 }),
      label("place-city", "place", ["==", ["get", "class"], "city"], ["interpolate", ["linear"], ["zoom"], 6, 11.5, 12, 15], "#4a4f58", 4),
      { id: "n-places-label", type: "symbol", source: "n-places", filter: ["==", ["geometry-type"], "Point"],
        layout: { "text-field": ["get", "name"], "text-font": ["Noto Sans Bold"], "text-size": 12, "text-offset": [0, 0.35], "text-anchor": "top", "text-allow-overlap": false, "symbol-sort-key": ["get", "k"] },
        paint: { "text-color": INK, "text-halo-color": "rgba(255,255,255,0.95)", "text-halo-width": 1.6 } },
    ],
  };
}

// ---------- everything else happens once the libraries and the people are here ----------
async function run(root, $, reduced) {
  const base = root.dataset.base;
  const [, , people] = await Promise.all([loadCss(MAPLIBRE + ".css"), loadScript(MAPLIBRE + ".js"), fetch(base + "people.json").then((r) => { if (!r.ok) throw new Error("people.json " + r.status); return r.json(); })]);
  const maplibregl = window.maplibregl;
  if (!maplibregl) throw new Error("maplibre missing");
  const MODELS = people.models, PLACES = people.places, PEOPLE = people.people, CELLS = people.cells, SUMMARY = people.summary || {}, CHOSEN = people.chosen || {}, MOVED = people.moved || {};
  // the people offered in the list: the featured ones, each with the day they were picked for
  let FEATURED = (people.featured || []).filter((f, k, all) => DAY_KEYS.includes(f.day) && PEOPLE.some((p) => p.n === f.n) && all.findIndex((g) => g.n === f.n) === k);
  if (!FEATURED.length) FEATURED = PEOPLE.slice(0, 10).map((p) => ({ n: p.n, day: DAY_KEYS[0] }));
  let CITY = null;

  // ----- elements -----
  const stage = $("ngy-stage"), view = $("ngy-map"), cover = $("ngy-cover"), hud = $("ngy-hud");
  const clockEl = $("ngy-clock"), dateEl = $("ngy-date"), scoreEl = $("ngy-score"), ticksEl = $("ngy-ticks"), barClock = $("ngy-bar-clock");
  const playBtn = $("ngy-play"), playText = $("ngy-play-text"), scrub = $("ngy-scrub"), skipBtn = $("ngy-skip"), homeBtn = $("ngy-home"), fullBtn = $("ngy-full");
  const whoEl = $("ngy-who");
  const personSel = $("ngy-person"), daySel = $("ngy-day"), modelSel = $("ngy-model"), speedSel = $("ngy-speed");
  const panel = $("ngy-panel"), panelName = $("ngy-panel-name"), panelSub = $("ngy-panel-sub"), panelBody = $("ngy-panel-body"), panelClose = $("ngy-panel-close");
  const endEl = $("ngy-end"), endTitle = $("ngy-end-title"), endSub = $("ngy-end-sub"), endScore = $("ngy-end-score"), endSq = $("ngy-end-sq"), endAll = $("ngy-end-all"), saveBtn = $("ngy-save"), endClose = $("ngy-end-close");
  const explainEl = $("ngy-explain"), keyReal = $("ngy-key-real");
  const miniEl = $("ngy-mini"), miniMapEl = $("ngy-mini-map"), miniRead = $("ngy-mini-read");
  personSel.innerHTML = FEATURED.map((f) => `<option value="${f.n}">Person ${f.n}</option>`).join("");
  // the twins: the six course models, then the two simple rules
  const simple = MODELS.map((m, i) => [m, i]).filter(([m]) => m === "Stays put" || m === "Habit"), course = MODELS.map((m, i) => [m, i]).filter(([m]) => m !== "Stays put" && m !== "Habit");
  const opts = (list) => list.map(([m, i]) => `<option value="${i}">${esc(m)}</option>`).join("");
  modelSel.innerHTML = `<optgroup label="Course models">${opts(course)}</optgroup>` + (simple.length ? `<optgroup label="Simple rules">${opts(simple)}</optgroup>` : "");

  // ----- state -----
  const S = { pi: 0, day: DAY_KEYS[0], mi: MODELS.length - 1, speed: 1, sat: true };
  let R = null;                      // the current run: one person, one day, one model
  let T = 0, U = 0;                  // time of day in half hours, and seconds of playing time
  let playing = false, wantPlay = false, phase = "idle";     // idle | flying | chase | end
  let idx = -2, flyToken = 0, idle = !reduced;
  let inspect = null, prevView = null, inspectDrift = false;
  const cam = { lon: 0, lat: 0, zoom: 12, bearing: 0, pitch: 0, target: 0 };

  // read a rehearsed pick from the address bar: ?person=37&day=typhoon-saturday&model=xgboost
  const q = new URLSearchParams(location.search);
  const asked = FEATURED.find((f) => String(f.n) === q.get("person")), firstPick = asked || FEATURED[0];
  S.pi = PEOPLE.findIndex((p) => p.n === firstPick.n); S.day = firstPick.day;
  if (asked && q.get("day")) { const d = DAY_KEYS.find((k) => slug(k) === q.get("day")); if (d) S.day = d; }
  if (q.get("base") === "map") S.sat = false;
  if (q.get("model")) { const i = MODELS.findIndex((m) => slug(m) === q.get("model")); if (i >= 0) S.mi = i; }

  // ----- the map -----
  const emptyFc = fc([]);
  const gridLines = [];
  for (let i = 0; i <= 200; i++) { const v = i * 0.005, b = i % 4 === 0 ? 1 : 0; gridLines.push(line([[136.5 + v, 34.5], [136.5 + v, 35.5]], { b }), line([[136.5, 34.5 + v], [137.5, 34.5 + v]], { b })); }
  const store = {};                 // the last data given to each source, so the small map can start from it
  function fullStyle() {
    const style = baseStyle();
    style.sources["n-extent"] = { type: "geojson", data: fc([line([[136.5, 34.5], [137.5, 34.5], [137.5, 35.5], [136.5, 35.5], [136.5, 34.5]])]) };
    style.sources["n-grid"] = { type: "geojson", data: fc(gridLines) };
    for (const id of ["n-busy", "n-home", "n-trail", "n-places", "n-dim", "n-sel", "n-hover", "n-twinpath", "n-path", "n-link"]) style.sources[id] = { type: "geojson", data: store[id] || emptyFc };
    return style;
  }
  const style = fullStyle();
  if (maplibregl.setWorkerCount) { try { maplibregl.setWorkerCount(clamp((navigator.hardwareConcurrency || 4) - 2, 2, 6)); } catch (e) { /* keep the default */ } }
  const map = new maplibregl.Map({
    container: $("ngy-map"), style, ...HOME_VIEW, minZoom: 8.2, maxZoom: 17, maxPitch: 68,
    maxBounds: [[135.6, 33.9], [138.4, 36.1]], attributionControl: false, cooperativeGestures: true, fadeDuration: 150,
    canvasContextAttributes: { preserveDrawingBuffer: true, antialias: true }, preserveDrawingBuffer: true, antialias: true,
    pixelRatio: Math.min(window.devicePixelRatio || 1, 1.5), maxTileCacheSize: 700,
    locale: { "CooperativeGesturesHandler.WindowsHelpText": "Hold Ctrl and scroll to zoom the map", "CooperativeGesturesHandler.MacHelpText": "Hold Cmd and scroll to zoom the map", "CooperativeGesturesHandler.MobileHelpText": "Use two fingers to move the map" },
  });
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
  map.addControl(new maplibregl.AttributionControl({ compact: matchMedia("(max-width: 48rem)").matches, customAttribution: CREDIT }), "bottom-right");
  { const at = root.querySelector(".maplibregl-ctrl-attrib.maplibregl-compact"); if (at) at.classList.remove("maplibregl-compact-show"); }       // on phones the credit starts folded, one tap opens it
  await new Promise((res, rej) => { map.once("load", res); map.once("error", (e) => { if (!map.loaded() && e && e.error && /style|webgl/i.test(String(e.error.message))) rej(e.error); }); });
  const src = (id) => map.getSource(id);
  let mini = null, miniReady = false;
  // data that both maps draw: the main one now, the small one as soon as it exists
  function put(id, data) { store[id] = data; src(id).setData(data); if (miniReady) mini.getSource(id).setData(data); }
  // lines lie on the ground, so a tilted camera sees them thinner: widen the paths while the map is pitched
  let wideLines = null;
  function fitLines() {
    const wide = map.getPitch() > 30; if (wide === wideLines) return; wideLines = wide;
    map.setPaintProperty("n-path", "line-width", wide ? 6 : 3.5); map.setPaintProperty("n-path-case", "line-width", wide ? 10 : 6.5);
    map.setPaintProperty("n-twinpath", "line-width", wide ? 4 : 2.5); map.setPaintProperty("n-link", "line-width", wide ? 3 : 1.6);
    map.setPaintProperty("n-trail-line", "line-width", ["case", ["==", ["get", "now"], 1], wide ? 3 : 2, wide ? 1.6 : 1]);
    map.setPaintProperty("n-twinpath-case", "line-width", wide ? 8 : 5.5);
  }
  map.on("pitch", fitLines); fitLines();
  // the two base maps: satellite imagery (Esri World Imagery) under white labels, or the calm grey map; every data mark is restyled to read on either
  const GREY_ONLY = ["wood", "park", "water", "waterway", "aeroway", "building-flat", "road-minor", "road-mid", "road-major", "road-motorway", "rail"];
  const LABELS = ["station-label", "place-suburb", "place-town", "place-city"], LABEL_INK = { "station-label": "#7d828a", "place-suburb": "#8a8e95", "place-town": "#6e737c", "place-city": "#4a4f58" };
  function applyBase(m, small) {
    const sat = S.sat, vis = (id, on) => m.setLayoutProperty(id, "visibility", on ? "visible" : "none"), paint = (id, prop, v) => m.setPaintProperty(id, prop, v);
    vis("sat", sat); for (const id of GREY_ONLY) vis(id, !sat);
    vis("n-busy", !sat && !small); vis("n-twinpath-case", sat);
    for (const id of LABELS) { paint(id, "text-color", sat ? "#ffffff" : LABEL_INK[id]); paint(id, "text-halo-color", sat ? "rgba(20,22,26,0.8)" : "rgba(252,252,250,0.9)"); }
    paint("n-places-label", "text-color", sat ? "#ffffff" : INK); paint("n-places-label", "text-halo-color", sat ? "rgba(20,22,26,0.9)" : "rgba(255,255,255,0.95)");
    for (const id of ["n-places-box", "n-home-line", "n-sel", "n-hover", "n-grid", "extent"]) paint(id, "line-color", sat ? "#ffffff" : id === "extent" ? "#aeb0ab" : INK);
    paint("n-places-box", "line-width", sat ? 1.6 : 1); paint("n-home-line", "line-width", sat ? 1.8 : 1.2); paint("n-home-line", "line-opacity", sat ? 0.95 : 0.7);
    paint("n-home", "fill-color", sat ? "#ffffff" : INK); paint("n-home", "fill-opacity", sat ? 0.16 : 0.06);
    paint("n-trail", "fill-opacity", ["case", ["==", ["get", "now"], 1], sat ? 0.6 : 0.42, sat ? 0.42 : 0.24]);
    paint("n-trail-line", "line-color", sat ? "#ffffff" : R ? R.colour : COBALT);
    paint("n-link", "line-color", sat ? "#7fe3d4" : TEAL); paint("n-dim", "fill-color", sat ? INK : PAPER); paint("n-dim", "fill-opacity", sat ? 0.55 : 0.66);
    paint("building-3d", "fill-extrusion-color", sat ? "#e9e7e1" : ["interpolate", ["linear"], ["coalesce", ["get", "render_height"], 5], 0, "#f0eee8", 12, "#e7e4db", 40, "#d7d2c6", 120, "#c3bdaf", 220, "#b5ae9e"]);
    // over imagery the roofs are already in the picture, so only the taller buildings stand up, and they stay see-through
    m.setFilter("building-3d", sat ? ["all", ["!=", ["get", "hide_3d"], true], [">=", ["coalesce", ["get", "render_height"], 0], 18]] : ["!=", ["get", "hide_3d"], true]);
    paint("building-3d", "fill-extrusion-opacity", ["interpolate", ["linear"], ["zoom"], 13, 0, 13.6, sat ? 0.62 : 0.96]);
  }
  applyBase(map, false);

  // the two dots are DOM markers, placed at every rendered frame, so they never trail the camera
  function dot(cls) { const el = document.createElement("div"); el.className = "ngy-dot " + cls; el.innerHTML = '<span class="core"></span>' + (cls === "twin" ? '<span class="pip"></span>' : "") + '<span class="tag"></span>'; return el; }
  const twinEl = dot("twin"), personEl = dot("person");
  const twinMk = new maplibregl.Marker({ element: twinEl, subpixelPositioning: true }).setLngLat(HOME_VIEW.center).addTo(map);
  const personMk = new maplibregl.Marker({ element: personEl, subpixelPositioning: true }).setLngLat(HOME_VIEW.center).addTo(map);
  const personTag = personEl.querySelector(".tag"), twinTag = twinEl.querySelector(".tag");
  twinTag.textContent = "somewhere new";
  let tagTimer = 0;

  // ----- one run: the records of one person on one day, with one model's guesses placed on the map -----
  function buildRun() {
    const P = PEOPLE[S.pi], D = P.days[S.day] || { r: [], date: null }, rows = D.r || [];
    const here = (x, y) => [lonOf(y), latOf(x)];
    const recs = rows.map((r, i) => ({ t: r[0], x: r[1], y: r[2], cls: r[3], pos: here(r[1], r[2]), preds: r.length > 4 ? r.slice(4) : null, i }));
    // a place is its square and the eight squares around it, so a right guess is drawn on the person's own square;
    // a wrong guess sits on the centre of the place it named, and "somewhere new" (or a place this person does not have) on the last real position
    const placeOf = (k, i) => (k < 5 && k === recs[i].cls ? recs[i].pos : k < 5 && P.places[k] ? here(P.places[k][0], P.places[k][1]) : recs[i - 1].pos);
    // every model's guess for every record: where it is drawn, whether it is right, how far it is from the person
    const scoreOf = (mi) => { let right = 0, n = 0, dist = 0; const marks = []; for (let i = 1; i < recs.length; i++) { const r = recs[i]; if (!r.preds) continue; const p = r.preds[mi], ok = p === r.cls; n++; if (ok) right++; dist += km(placeOf(p, i), r.pos); marks.push(ok); } return { right, n, km: n ? dist / n : 0, marks }; };
    recs.forEach((r, i) => {
      if (i === 0 || !r.preds) { r.pred = null; r.twin = i === 0 ? r.pos : recs[i - 1].twin; r.ok = null; r.off = 0; return; }
      r.pred = r.preds[S.mi]; r.twin = placeOf(r.pred, i); r.ok = r.pred === r.cls; r.off = km(r.twin, r.pos); r.isNew = r.pred === 5 || (r.pred < 5 && !P.places[r.pred]);
    });
    // moves, and a playing clock that runs fast while the person stays and slows down while they travel
    const DWELL = 2.4, QUIET = 7, ORBIT = reduced ? 0 : 7;
    const moves = [], knots = [[0, 0]];
    let curT = 0, curU = 0;
    const last = recs.length ? recs[recs.length - 1].t : 0, first = recs.length ? recs[0].t : 0;
    let tripSum = 0;
    for (let i = 0; i + 1 < recs.length; i++) { const a = recs[i], b = recs[i + 1]; if (a.x === b.x && a.y === b.y) continue; const d = km(a.pos, b.pos); tripSum += d < 0.8 ? 1.4 : clamp(1.9 + 0.2 * d, 2.2, 7); }
    const tripScale = Math.min(1, 36 / Math.max(1, tripSum));
    const dwell = (to) => { if (to <= curT) return; let du = 0; const a = Math.min(to, Math.max(curT, first)), b = Math.min(to, Math.max(a, last));
      du += (a - curT) / QUIET + (b - a) / DWELL + (to - b) / QUIET; if (curT === 0 && knots.length === 1) du = Math.max(du, ORBIT); curU += du; curT = to; knots.push([curT, curU]); };
    for (let i = 0; i + 1 < recs.length; i++) {
      const a = recs[i], b = recs[i + 1]; if (a.x === b.x && a.y === b.y) continue;
      const w = Math.min(b.t - a.t, 1), ta = b.t - w, d = km(a.pos, b.pos);
      dwell(ta); if (knots.length === 1 && ORBIT) { curU = ORBIT; knots.push([curT, curU]); }
      const dur = Math.max(0.9, (d < 0.8 ? 1.4 : clamp(1.9 + 0.2 * d, 2.2, 7)) * tripScale);
      const mv = { i, ta, tb: b.t, d, bearing: bearingTo(a.pos, b.pos), ua: curU, ub: curU + dur };
      curU += dur; curT = b.t; knots.push([curT, curU]); moves.push(mv);
    }
    dwell(48); if (curT < 48) { curT = 48; knots.push([48, curU]); }
    if (knots[knots.length - 1][0] < 48) knots.push([48, curU + 0.01]);
    const home = P.places[0] ? here(P.places[0][0], P.places[0][1]) : (recs[0] ? recs[0].pos : HOME_VIEW.center);
    const scores = MODELS.map((_, mi) => scoreOf(mi));
    return { P, D, recs, moves, knots, total: curU, home, scores, tone: S.day in DISRUPTED ? "emergency" : "ordinary", colour: S.day in DISRUPTED ? VERMILION : COBALT };
  }
  function warpT(u) { const k = R.knots; if (u <= 0) return 0; for (let j = 1; j < k.length; j++) if (u <= k[j][1]) { const a = k[j - 1], b = k[j], s = b[1] > a[1] ? (u - a[1]) / (b[1] - a[1]) : 1; return a[0] + (b[0] - a[0]) * s; } return 48; }
  function warpU(t) { const k = R.knots; if (t <= 0) return 0; for (let j = 1; j < k.length; j++) if (t <= k[j][0]) { const a = k[j - 1], b = k[j], s = b[0] > a[0] ? (t - a[0]) / (b[0] - a[0]) : 1; return a[1] + (b[1] - a[1]) * s; } return R.total; }
  function indexAt(t) { const r = R.recs; let i = -1; while (i + 1 < r.length && r[i + 1].t <= t + 1e-9) i++; return i; }
  // where a track is at time t: it rests on the last sighting and travels during the last half hour before the next one
  function along(t, key) {
    const r = R.recs; if (!r.length) return R.home; const i = indexAt(t);
    if (i < 0) return r[0][key]; if (i >= r.length - 1) return r[r.length - 1][key];
    const a = r[i], b = r[i + 1]; if (reduced) return a[key];
    const w = Math.min(b.t - a.t, 1), ta = b.t - w; if (t <= ta) return a[key];
    return lerp(a[key], b[key], smooth((t - ta) / w));
  }

  // ----- drawing what depends on the record reached so far -----
  function setTone() {
    root.dataset.tone = R.tone;
    for (const [id, prop] of [["n-trail", "fill-color"], ["n-trail-line", "line-color"], ["n-path", "line-color"]]) { const v = id === "n-trail-line" && S.sat ? "#ffffff" : R.colour; map.setPaintProperty(id, prop, v); if (miniReady) mini.setPaintProperty(id, prop, v); }
  }
  function drawPlaces() {
    const P = R.P, f = [];
    P.places.forEach((p, k) => { if (!p || k === 0) return; const lo = lonOf(p[1]), la = latOf(p[0]), h = 0.0075;
      f.push(poly([[lo - h, la - h], [lo + h, la - h], [lo + h, la + h], [lo - h, la + h], [lo - h, la - h]]), point([lo, la - h], { name: PLACES[k], k })); });
    f.push(point([R.home[0], R.home[1] - 0.0068], { name: PLACES[0], k: 0 }));
    put("n-places", fc(f));
    put("n-home", fc([poly(circleRing(R.home, 0.75))]));
  }
  function nameOf(x, y) { const c = CELLS[x + "_" + y]; const a = CITY && CITY.areas[blockOf(x, y)]; if (a && a.n) return a.n; if (c) return c[3] && c[3] !== c[2] ? `${c[2]}, ${c[3]}` : c[2]; return ""; }
  function drawReached(i, announce) {
    const r = R.recs, seen = new Set(), f = [];
    for (let j = 0; j <= i && j < r.length; j++) { const a = r[j]; if (a.cls === 0) continue; const k = a.x + "_" + a.y; if (seen.has(k)) continue; seen.add(k); f.push(poly(sqRing(a.x, a.y), { k, now: 0 })); }
    if (i >= 0 && r[i] && r[i].cls !== 0) { const k = r[i].x + "_" + r[i].y; const cur = f.find((g) => g.properties.k === k); if (cur) cur.properties.now = 1; }
    put("n-trail", fc(f));
    const tw = []; for (let j = 0; j <= i && j < r.length; j++) { const c = r[j].twin; if (!tw.length || tw[tw.length - 1][0] !== c[0] || tw[tw.length - 1][1] !== c[1]) tw.push(c); }
    put("n-twinpath", tw.length > 1 ? fc([line(tw)]) : emptyFc);
    // the score so far
    let right = 0, n = 0, dist = 0;
    for (let j = 1; j <= i && j < r.length; j++) { if (r[j].ok === null) continue; n++; if (r[j].ok) right++; dist += r[j].off; }
    scoreEl.innerHTML = !r.length ? "This person was not recorded on this day" : n ? `<b>${esc(MODELS[S.mi])}</b> twin right ${right} of ${n} half hours, ${fmtKm(dist / n)} km off on average` : `<b>${esc(MODELS[S.mi])}</b> twin has not guessed yet`;
    const marks = ticksEl.children; let m = 0;
    for (let j = 1; j < r.length; j++) { if (r[j].ok === null) continue; const el = marks[m++]; if (!el) break; el.className = j <= i ? (r[j].ok ? "r" : "w") + (j === i ? " now" : "") : ""; }
    const cur = i >= 0 ? r[i] : null;
    miniRead.textContent = !cur || cur.ok === null ? "Twin has not guessed yet" : cur.off < 0.005 ? "Twin is on the person's place" : `Twin is ${cur.off < 1 ? Math.round(cur.off * 100) * 10 + " m" : fmtKm(cur.off) + " km"} from the person`;
    const isNew = !!(cur && cur.isNew);
    twinEl.classList.toggle("new", isNew); twinTag.classList.toggle("on", isNew);
    if (announce && cur) {
      if (cur.ok === false) { for (const el of [twinEl, hud]) { el.classList.remove("miss"); void el.offsetWidth; el.classList.add("miss"); } }
      const before = i > 0 ? r[i - 1] : null;
      if (cur.cls !== 0 && (!before || before.cls === 0 || blockOf(before.x, before.y) !== blockOf(cur.x, cur.y))) {
        const c = CELLS[cur.x + "_" + cur.y], fam = c && c[4], nm = nameOf(cur.x, cur.y);
        if (nm) { personTag.textContent = fam ? `${nm}: mostly ${fam}` : nm; personTag.classList.add("on"); clearTimeout(tagTimer); tagTimer = setTimeout(() => personTag.classList.remove("on"), 4200); }
      } else if (cur.cls === 0 && before && before.cls !== 0) { personTag.textContent = "back in the home area"; personTag.classList.add("on"); clearTimeout(tagTimer); tagTimer = setTimeout(() => personTag.classList.remove("on"), 3000); }
    }
  }
  let lastPathKey = "", lastLinkKey = "", nowP = HOME_VIEW.center, nowTw = HOME_VIEW.center;
  function drawMoving() {
    // the twin runs a quarter of a second behind the person; the tip of the path runs a frame or two ahead, because the map draws it a little late
    const p = along(T, "pos"), tw = along(playing ? warpT(Math.max(0, U - 0.28)) : T, "twin"), tip = playing && !reduced ? along(warpT(U + 0.035 * S.speed), "pos") : p;
    personMk.setLngLat(p);
    const apart = km(p, tw) > 0.03;
    twinMk.setLngLat(tw);
    twinEl.hidden = !R.recs.length || behindCamera(tw, map); personEl.hidden = !R.recs.length;
    nowP = p; nowTw = tw;
    twinEl.querySelector(".pip").style.visibility = apart ? "visible" : "hidden";
    const key = idx + ":" + p[0].toFixed(6) + "," + p[1].toFixed(6);
    if (key !== lastPathKey) { lastPathKey = key; const c = []; for (let j = 0; j <= idx && j < R.recs.length; j++) c.push(R.recs[j].pos); c.push(tip); put("n-path", c.length > 1 ? fc([line(c)]) : emptyFc); }
    const lk = apart && idx >= 1 ? p[0].toFixed(6) + p[1].toFixed(6) + tw[0].toFixed(6) + tw[1].toFixed(6) : "";
    if (lk !== lastLinkKey) { lastLinkKey = lk; put("n-link", lk ? fc([line([tw, p])]) : emptyFc); }
    return p;
  }
  // a marker behind a tilted camera would be projected back onto the screen, so the twin hides there (its line still points to it)
  function behindCamera(c, m) {
    const pitch = m.getPitch(); if (pitch < 35) return false;
    const ctr = m.getCenter(), b = m.getBearing() * Math.PI / 180, h = m.getCanvas().clientHeight;
    const mpp = 156543.03392 * Math.cos(ctr.lat * Math.PI / 180) / Math.pow(2, m.getZoom()) / 2;       // metres per CSS pixel (512 px tiles)
    const back = 1.5 * h * Math.sin(pitch * Math.PI / 180) * mpp / 1000 * 0.92;
    const kx = 111.32 * Math.cos(ctr.lat * Math.PI / 180), dx = (c[0] - ctr.lng) * kx, dy = (c[1] - ctr.lat) * 110.57;
    return dx * Math.sin(b) + dy * Math.cos(b) < -back;
  }
  function setTime(t, announce) {
    T = clamp(t, 0, 48);
    const i = indexAt(T);
    if (i !== idx) { const forward = announce && i === idx + 1; idx = i; drawReached(i, forward); }
    clockEl.textContent = barClock.textContent = clock(T); scrub.value = String(T);
  }
  function refreshRun(keepTime) {
    R = buildRun(); setTone(); drawPlaces();
    const n = R.recs.filter((r, i) => i > 0 && r.preds).length;
    ticksEl.innerHTML = "<i></i>".repeat(n);
    dateEl.textContent = dayLine(S.day, R.D.date, true);
    const one = KIND_ONE[R.P.kind] || R.P.kind;
    whoEl.innerHTML = `<span class="sw" style="background:${KIND_COLOUR[R.P.kind] || MUTED}"></span>` + esc(`${/^[aeiou]/.test(one) ? "An" : "A"} ${one}, ${R.D.date ? dayLine(S.day, R.D.date, true) : "emergency fortnight, date not known"}`);
    keyReal.textContent = R.tone === "emergency" ? "the person, where they were really seen (red on the typhoon and emergency days)" : "the person, where they were really seen";
    personSel.value = String(R.P.n); daySel.value = S.day; modelSel.value = String(S.mi);
    personTag.classList.remove("on");
    idx = -2; lastPathKey = lastLinkKey = "";
    if (!keepTime) { T = 0; U = 0; } else U = warpU(T);
    setTime(T, false); drawMoving(); explain(); fillEnd();
    if (!keepTime) prefetch();
    const u = new URL(location.href); u.searchParams.set("person", String(R.P.n)); u.searchParams.set("day", slug(S.day)); u.searchParams.set("model", slug(MODELS[S.mi])); u.searchParams.set("base", S.sat ? "satellite" : "map");
    history.replaceState(null, "", u);
  }

  // ----- the chase camera -----
  const padChase = () => ({ top: Math.round(view.clientHeight * 0.2), bottom: 0, left: 0, right: 0 });
  const DWELL_ZOOM = 15, zoomFor = (d) => clamp(DWELL_ZOOM - 0.72 * Math.log2(Math.max(d, 0.8) / 0.8), 10.8, DWELL_ZOOM);
  const orbit = (u) => (reduced || u >= 7 ? 0 : 360 * smooth(u / 7));
  function chaseTargets(u) {
    let mv = null; for (const m of R.moves) { if (m.ub > u) { if (m.ua - u < 0.9) mv = m; break; } }
    return { mv, zoom: mv && u < mv.ub - 0.3 * (mv.ub - mv.ua) ? zoomFor(mv.d) : DWELL_ZOOM };
  }
  function follow(dt, p) {
    const k = (tau) => 1 - Math.exp(-dt / tau), tg = chaseTargets(U);
    if (tg.mv && tg.mv.d >= 1.1) cam.target = tg.mv.bearing; else if (!tg.mv) cam.target += 3.5 * dt;
    cam.lon += (p[0] - cam.lon) * k(0.2); cam.lat += (p[1] - cam.lat) * k(0.2);
    const diff = ((cam.target - cam.bearing + 540) % 360) - 180;
    cam.bearing += clamp(diff * k(0.85), -110 * dt, 110 * dt);
    cam.zoom += (tg.zoom - cam.zoom) * k(0.75);
    cam.pitch += ((U < 7 ? 58 : 63) - cam.pitch) * k(0.9);
    map.jumpTo({ center: [cam.lon, cam.lat], zoom: cam.zoom, bearing: cam.bearing + orbit(U), pitch: cam.pitch, padding: padChase() });
  }
  function takeCamera() { const c = map.getCenter(); cam.lon = c.lng; cam.lat = c.lat; cam.zoom = map.getZoom(); cam.pitch = map.getPitch(); cam.bearing = map.getBearing() - orbit(U); cam.target = cam.bearing; }
  // the main camera either follows the person or stays on the whole region while the day plays on
  let followCam = true, camHold = -1;
  function setFollow(on) { followCam = on; homeBtn.textContent = on ? "Show the whole region" : "Follow the person"; }
  function hold(opts, then) { camHold = flyToken + 1; fly(opts, () => { camHold = -1; if (then) then(); }); }
  function fly(opts, then) {
    const token = ++flyToken;
    if (reduced) { map.jumpTo(opts); if (then) then(); return; }
    map.once("moveend", () => { if (token === flyToken && then) then(); });
    map.flyTo({ essential: true, curve: 1.3, ...opts });
  }

  // ----- playing -----
  function setPlayUi() {
    playBtn.classList.toggle("is-playing", wantPlay);
    playText.textContent = wantPlay ? "Pause" : T >= 48 ? "Play again" : T > 0 ? "Play on" : "Play the day";
  }
  function play() {
    if (!R.recs.length) return;
    idle = false; closePanel(false); hideEnd();
    if (T >= 48) { T = 0; U = 0; idx = -2; setTime(0, false); }
    wantPlay = true; setPlayUi();
    const p = along(T, "pos"), tg = chaseTargets(U);
    if (reduced) { phase = "chase"; playing = true; if (followCam) map.jumpTo({ center: p, zoom: 13.4, pitch: 45, bearing: 0, padding: NO_PAD }); return; }
    const c = map.getCenter(), near = phase === "chase" && km([c.lng, c.lat], p) < 1.5 && Math.abs(map.getZoom() - tg.zoom) < 1.2;
    const go = () => { if (!wantPlay) return; takeCamera(); phase = "chase"; playing = true; last = performance.now(); };
    if (!followCam) { phase = "chase"; playing = true; last = performance.now(); return; }
    if (near) { go(); return; }
    phase = "flying";
    const far = km([c.lng, c.lat], p) > 6 || Math.abs(map.getZoom() - tg.zoom) > 2;
    fly({ center: p, zoom: tg.zoom, pitch: U < 7 ? 58 : 63, bearing: map.getBearing() + (far ? 25 : 0), padding: padChase(), duration: far ? 2600 : 1400 }, go);
  }
  function pause() { wantPlay = false; playing = false; flyToken++; if (phase === "flying") { map.stop(); phase = "chase"; } setPlayUi(); }
  function finish() {
    playing = false; wantPlay = false; setTime(48, false); U = R.total; drawMoving(); setPlayUi();
    showEnd(true);
  }
  function pathBounds() {
    const b = new maplibregl.LngLatBounds();
    for (const r of R.recs) { b.extend(r.pos); b.extend(r.twin); }
    for (const c of circleRing(R.home, 0.9, 8)) b.extend(c);
    return b;
  }
  function showEnd(move) {
    phase = "end"; fillEnd(); personTag.classList.remove("on");
    if (endEl.hidden) { endEl.hidden = false; root.classList.add("has-end"); map.resize(); }
    if (!move) return;
    const narrow = view.clientWidth < 620, pad = narrow ? { top: 40, left: 30, right: 30, bottom: 40 } : { top: 64, left: 80, right: 80, bottom: 64 };
    map.setPadding(NO_PAD);
    const c = map.cameraForBounds(pathBounds(), { padding: pad, pitch: 0, bearing: 0, maxZoom: 14.2 });
    if (c) fly({ center: c.center, zoom: Math.min(c.zoom, 14.2), pitch: 0, bearing: 0, padding: NO_PAD, duration: 2800 });
  }
  function hideEnd() { if (!endEl.hidden) { endEl.hidden = true; root.classList.remove("has-end"); map.resize(); } if (phase === "end") phase = "idle"; }

  // ----- the frame loop -----
  let last = performance.now(), visible = true;
  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min((now - last) / 1000, 0.07); last = now;
    if (!visible || !R) return;
    if (playing && phase === "chase") {
      U += dt * S.speed; setTime(warpT(U), true);
      const p = drawMoving();
      if (reduced) { if (idx >= 0 && followCam) map.jumpTo({ center: R.recs[Math.min(idx, R.recs.length - 1)].pos }); }
      else { if (followCam && camHold !== flyToken) follow(dt, p); if (map.redraw) map.redraw(); }
      if (playing && U >= R.total) finish();
    } else if (phase === "flying") drawMoving();
    else if (inspect && inspectDrift && !reduced && !map.isMoving()) map.jumpTo({ bearing: map.getBearing() + 2.2 * dt });
    else if (idle && phase === "idle" && !inspect && !map.isMoving()) map.jumpTo({ bearing: map.getBearing() + 1.1 * dt });
    tickMini(dt);
  }

  // ----- the twin's view: a small second camera that follows the twin's guess the way the main one follows the person -----
  const cam2 = { lon: 0, lat: 0, zoom: 14.6, bearing: 0, pitch: 60, target: 0, last: null, set: false };
  let twin2 = null, person2 = null;
  function makeMini() {
    mini = new maplibregl.Map({ container: miniMapEl, style: fullStyle(), center: nowTw, zoom: 14.6, pitch: 60, bearing: map.getBearing(), interactive: false, attributionControl: false,
      pixelRatio: 1, fadeDuration: 0, maxPitch: 68, maxTileCacheSize: 300, canvasContextAttributes: { antialias: false } });
    const t = dot("twin"), q = dot("person");
    twin2 = new maplibregl.Marker({ element: t, subpixelPositioning: true }).setLngLat(nowTw).addTo(mini);
    person2 = new maplibregl.Marker({ element: q, subpixelPositioning: true }).setLngLat(nowP).addTo(mini);
    mini.once("load", () => {
      miniReady = true; applyBase(mini, true); mini.setLayoutProperty("n-link", "visibility", "none");
      for (const id in store) mini.getSource(id).setData(store[id]);
      setTone();
      mini.setPaintProperty("n-path", "line-width", 5); mini.setPaintProperty("n-twinpath-case", "line-width", 6.5); mini.setPaintProperty("n-path-case", "line-width", 8); mini.setPaintProperty("n-twinpath", "line-width", 3.5);
    });
  }
  function tickMini(dt) {
    const show = (phase === "chase" || phase === "flying") && !inspect && R.recs.length > 0 && (wantPlay || T > 0);
    if (show === miniEl.hidden) { miniEl.hidden = !show; root.classList.toggle("has-mini", show); if (show) { if (!mini) makeMini(); else mini.resize(); cam2.set = false; } }
    if (!show || !mini) return;
    const tw = nowTw, k = (tau) => 1 - Math.exp(-dt / tau);
    if (!cam2.set || !playing || reduced) {
      if (cam2.set && cam2.lon === tw[0] && cam2.lat === tw[1]) return;
      cam2.lon = tw[0]; cam2.lat = tw[1]; cam2.zoom = 14.6; cam2.last = tw; cam2.set = true; if (!cam2.target) cam2.target = cam2.bearing = map.getBearing();
    } else {
      const step = km(cam2.last, tw), speed = step / Math.max(dt, 0.001);                      // km a second on the playing clock
      if (step > 0.004) cam2.target = bearingTo(cam2.last, tw); else cam2.target += 3.5 * dt;
      cam2.last = tw;
      cam2.lon += (tw[0] - cam2.lon) * k(0.2); cam2.lat += (tw[1] - cam2.lat) * k(0.2);
      const diff = ((cam2.target - cam2.bearing + 540) % 360) - 180;
      cam2.bearing += clamp(diff * k(0.85), -110 * dt, 110 * dt);
      cam2.zoom += ((speed > 0.15 ? clamp(14.6 - 0.8 * Math.log2(1 + speed * 2.2), 11, 14.6) : 14.6) - cam2.zoom) * k(0.75);
    }
    mini.jumpTo({ center: [cam2.lon, cam2.lat], zoom: cam2.zoom, bearing: cam2.bearing, pitch: cam2.pitch });
    twin2.setLngLat(tw); person2.setLngLat(nowP);
    person2.getElement().hidden = behindCamera(nowP, mini);
    twin2.getElement().classList.toggle("new", twinEl.classList.contains("new"));
  }

  // ----- warm the tiles of the chosen day while the reader is still choosing, so the buildings are there when the camera arrives -----
  const pf = { ctl: null, done: new Set(), queued: 0, fetched: 0, failed: 0, bytes: 0, busy: false, off: q.get("prefetch") === "0" };
  const tileOf = (c, z) => { const n = 2 ** z, lat = c[1] * Math.PI / 180; return [Math.floor((c[0] + 180) / 360 * n), Math.floor((1 - Math.log(Math.tan(lat) + 1 / Math.cos(lat)) / Math.PI) / 2 * n)]; };
  function prefetch() {
    if (pf.off || !R.recs.length) return;
    if (pf.ctl) pf.ctl.abort();
    const ctl = pf.ctl = new AbortController(), list = [], seen = new Set();
    const add = (c, z, rad) => {
      const [x, y] = tileOf(c, z % 100), near = [];
      for (let dx = -rad; dx <= rad; dx++) for (let dy = -rad; dy <= rad; dy++) near.push([dx * dx + dy * dy, `${z}/${x + dx}/${y + dy}`]);
      near.sort((a, b) => a[0] - b[0]);
      for (const [, key] of near) if (!seen.has(key) && !pf.done.has(key)) { seen.add(key); list.push(key); }
    };
    // the tiles of the vector source stop at zoom 14; the tilted chase camera draws 14 near the person and 13 and 12 further out
    // the imagery comes in 256 px tiles, one zoom deeper than the map's own zoom: 16 under the person, 15 and 14 further out
    const sat = S.sat, around = (c) => { add(c, 14, 2); if (sat) { add(c, 116, 3); add(c, 115, 3); } add(c, 13, 2); if (sat) add(c, 114, 2); add(c, 12, 1); if (sat) add(c, 113, 2); };
    const r = R.recs; around(r[0].pos);
    for (let i = 1; i < r.length; i++) {
      const a = r[i - 1], b = r[i], d = km(a.pos, b.pos);
      if (d > 0.3) { const z = clamp(Math.floor(zoomFor(d)), 10, 14), n = Math.max(1, Math.ceil(d / 1.5)); for (let j = 1; j < n; j++) { const c = lerp(a.pos, b.pos, j / n); add(c, z, 2); if (z > 10) add(c, z - 1, 1); if (z < 14) add(c, z + 1, 1); if (sat) { add(c, 101 + z, 3); add(c, 100 + z, 2); } } }
      around(b.pos);
    }
    R.P.places.forEach((pl) => { if (pl) around([lonOf(pl[1]), latOf(pl[0])]); });
    for (const z of [11, 10]) for (const a of r) add(a.pos, z, 1);
    if (list.length > 3000) list.length = 3000;
    pf.queued = list.length; pf.fetched = 0; pf.failed = 0; pf.busy = list.length > 0; pf.t0 = performance.now();
    const source = map.getSource("omt"), tpl = source && source.tiles && source.tiles[0] ? Promise.resolve(source.tiles[0]) : fetch(TILES, { signal: ctl.signal }).then((x) => x.json()).then((j) => j.tiles[0]);
    let next = 0, running = 0;
    const worker = async (template, slot) => {
      running++;
      while (next < list.length && !ctl.signal.aborted) {
        if (wantPlay && slot > 1) { await new Promise((res) => setTimeout(res, 400)); continue; }       // while the day plays, the map's own requests go first
        const key = list[next++], [z, x, y] = key.split("/");
        try {
          const res = await fetch((+z > 100 ? SAT_TILES : template).replace("{z}", String(+z % 100)).replace("{x}", x).replace("{y}", y), { signal: ctl.signal, priority: "low" });
          if (res.ok) { pf.bytes += (await res.arrayBuffer()).byteLength; pf.done.add(key); pf.fetched++; } else pf.failed++;
        } catch (e) { if (ctl.signal.aborted) break; pf.failed++; }
      }
      if (--running === 0 && pf.ctl === ctl) { pf.busy = false; pf.ms = performance.now() - pf.t0; }
    };
    tpl.then((template) => { for (let slot = 0; slot < 6; slot++) worker(template, slot); }).catch(() => { pf.busy = false; });
  }
  new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; if (!visible && wantPlay) pause(); }, { threshold: 0.05 }).observe(stage);

  // ----- areas and squares: click, fly in, describe -----
  function setHover(ring) { src("n-hover").setData(ring ? fc([line(ring)]) : emptyFc); }
  let hoverKey = "";
  const pick = (ll) => { const y = Math.floor((ll.lng - 136.5) / 0.005) + 1, x = Math.floor((ll.lat - 34.5) / 0.005) + 1; return x >= 1 && x <= 200 && y >= 1 && y <= 200 ? { x, y } : null; };
  const bySquare = () => map.getZoom() >= 12.6;
  map.on("mousemove", (e) => {
    if (playing || phase === "flying") { if (hoverKey) { hoverKey = ""; setHover(null); } return; }
    const c = pick(e.lngLat), key = !c ? "" : bySquare() ? "s" + cellOf(c.x, c.y) : "b" + blockOf(c.x, c.y);
    map.getCanvas().style.cursor = c ? "pointer" : "";
    if (key === hoverKey) return; hoverKey = key;
    setHover(!c ? null : bySquare() ? sqRing(c.x, c.y) : blockRing(blockOf(c.x, c.y)));
  });
  map.on("mouseout", () => { hoverKey = ""; setHover(null); });
  map.on("click", (e) => { const c = pick(e.lngLat); if (!c) return; if (wantPlay) pause(); idle = false; if (bySquare()) select("square", cellOf(c.x, c.y)); else select("area", blockOf(c.x, c.y)); });

  function select(type, id) {
    const first = !inspect;
    if (first) { const c = map.getCenter(); prevView = { center: [c.lng, c.lat], zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing(), padding: NO_PAD }; }
    inspect = { type, id }; inspectDrift = false;
    const ring = type === "area" ? blockRing(id) : sqRing(Math.floor(id / 200) + 1, (id % 200) + 1);
    const world = [[130, 30], [144, 30], [144, 40], [130, 40], [130, 30]];
    src("n-dim").setData(fc([{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [world, ring.slice().reverse()] } }]));
    src("n-sel").setData(fc([line(ring)])); setHover(null); hoverKey = "";
    const centre = [(ring[0][0] + ring[2][0]) / 2, (ring[0][1] + ring[2][1]) / 2];
    panel.hidden = false; root.classList.add("has-panel"); fillPanel();
    const wide = view.clientWidth >= 760, padding = wide ? { top: 0, bottom: 0, left: 0, right: panel.offsetWidth } : { top: 0, left: 0, right: 0, bottom: Math.round(view.clientHeight * 0.6) };
    fly({ center: centre, zoom: type === "area" ? 14.1 : 15.5, pitch: 58, bearing: map.getBearing() + (first ? 28 : 12), padding, duration: 2200 }, () => { inspectDrift = true; });
  }
  function closePanel(back) {
    if (!inspect) return;
    inspect = null; inspectDrift = false; panel.hidden = true; root.classList.remove("has-panel");
    src("n-dim").setData(emptyFc); src("n-sel").setData(emptyFc);
    if (back && prevView) fly({ ...prevView, duration: 1700 });
    prevView = null;
  }
  panelClose.addEventListener("click", () => closePanel(true));
  for (const ev of ["dragstart", "zoomstart", "rotatestart", "pitchstart"]) map.on(ev, (e) => { if (e.originalEvent) { inspectDrift = false; idle = false; if (wantPlay && followCam) pause(); } });

  function hourChart(title, h, a, b, nameA, nameB, top) {
    const W = 300, H = 104, L = 4, Rr = 4, Tt = 8, B = 18, x = (i) => L + (i / 23) * (W - L - Rr), y = (v) => Tt + (1 - v / top) * (H - Tt - B);
    const path = (arr) => arr.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" ");
    const ticks = [0, 6, 12, 18, 23].map((i) => `<text x="${x(i)}" y="${H - 4}" text-anchor="${i === 0 ? "start" : i === 23 ? "end" : "middle"}">${String(i).padStart(2, "0")}:00</text>`).join("");
    return `<div class="ngy-chart" data-a="${esc(nameA)}" data-b="${esc(nameB)}" data-va="${h[a].join(",")}" data-vb="${h[b].join(",")}">
      <p class="ngy-chart-title">${esc(title)}</p>
      <div class="ngy-chart-key"><span><i style="background:${COBALT}"></i>${esc(nameA)}</span><span><i style="background:${VERMILION}"></i>${esc(nameB)}</span></div>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}: people seen in each hour, ${esc(nameA)} against ${esc(nameB)}.">
        <line x1="${L}" x2="${W - Rr}" y1="${y(0)}" y2="${y(0)}" stroke="${RULE}"/><line x1="${L}" x2="${W - Rr}" y1="${y(top)}" y2="${y(top)}" stroke="${RULE}" stroke-dasharray="2 3"/>
        <text x="${L}" y="${y(top) - 2}" font-family="Chivo Mono, monospace" font-size="9" fill="${MUTED}">${top >= 10 ? Math.round(top) : top.toFixed(1)} people</text>
        <g font-family="Chivo Mono, monospace" font-size="9" fill="${MUTED}">${ticks}</g>
        <path d="${path(h[a])}" fill="none" stroke="${COBALT}" stroke-width="2" stroke-linejoin="round"/><path d="${path(h[b])}" fill="none" stroke="${VERMILION}" stroke-width="2" stroke-linejoin="round"/>
        <line class="cross" y1="${Tt}" y2="${H - B}" stroke="${INK}" stroke-width="1" visibility="hidden"/>
        <rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/>
      </svg>
      <div class="read">Point at the chart to read an hour.</div></div>`;
  }
  function fillPanel() {
    if (!inspect) return;
    const { type, id } = inspect, x = Math.floor(id / 200) + 1, y = (id % 200) + 1, block = type === "area" ? id : blockOf(x, y);
    if (!CITY) { panelName.textContent = type === "area" ? "2 km area" : "500 m square"; panelSub.textContent = ""; panelBody.innerHTML = "<p>Loading the statistics of the city.</p>"; return; }
    const d = type === "area" ? CITY.areas[block] : CITY.squares[id], area = CITY.areas[block], c = type === "square" ? CELLS[x + "_" + y] : null;
    const nm = type === "area" ? (d && d.n) : d ? (d.w && d.w !== d.s ? `${d.s}, ${d.w}` : d.s) : c ? `${c[2]}, ${c[3]}` : "";
    panelName.textContent = nm || (type === "area" ? "An area with few records" : "A square with few records");
    panelSub.innerHTML = type === "area" ? "An area of 2 km by 2 km, sixteen squares, named after its main station."
      : "One square of 500 m by 500 m" + (area ? `, in the area <button type="button" class="ngy-linkbtn" data-area="${block}">${esc(area.n)}</button>.` : ".");
    if (!d) { panelBody.innerHTML = `<p>${type === "area" ? "No square of this area is" : "This square is not"} among the busiest 3,500 of the region, so there are no statistics for it.</p>`; return; }
    let html = "";
    if (type === "area" && typeof d.st === "number") html += `<h4>Status</h4><div class="ngy-status"><span class="big">${d.st > 0 ? "+" : d.st < 0 ? "−" : ""}${Math.abs(d.st).toFixed(1)}</span><span class="gloss">${d.st > 0.05 ? "Above" : d.st < -0.05 ? "Below" : "At"} the average area. The score rises when people come here from other sought-after areas.</span></div>`;
    const fam = CITY.families.map((n, i) => [n, d.f[i] || 0]).sort((p, q) => q[1] - p[1]), fmax = Math.max(1, ...fam.map((f) => f[1])), ftot = fam.reduce((s, f) => s + f[1], 0);
    html += `<h4>Kinds of places</h4>` + (ftot ? `<ul class="ngy-fams">${fam.map(([n, v]) => `<li class="${v ? "" : "zero"}"><span>${esc(n)}</span><span><span class="bar" style="display:block;width:${(100 * v / fmax).toFixed(1)}%"></span></span><span class="v">${fmtInt(v)}</span></li>`).join("")}</ul>` : "<p>No named places are listed here.</p>");
    const ix = (n) => CITY.curves.indexOf(n), top = Math.max(0.5, ...d.h.flat()) * 1.08;
    html += `<h4>People by hour</h4><p style="color:${MUTED}">People seen here in each hour, on average, out of the 25,000 in the data.</p>`
      + hourChart("Workdays", d.h, ix("ordinary workday"), ix("emergency workday"), "ordinary", "emergency", top)
      + hourChart("Saturdays", d.h, ix("ordinary Saturday"), ix("typhoon Saturday"), "ordinary", "typhoon", top);
    panelBody.innerHTML = html;
    panelBody.querySelectorAll(".ngy-chart").forEach((el) => {
      const svg = el.querySelector("svg"), cross = el.querySelector(".cross"), read = el.querySelector(".read"), va = el.dataset.va.split(",").map(Number), vb = el.dataset.vb.split(",").map(Number);
      const at = (e) => { const r = svg.getBoundingClientRect(), i = clamp(Math.round(((e.clientX - r.left) / r.width * 300 - 4) / 292 * 23), 0, 23), xx = 4 + (i / 23) * 292;
        cross.setAttribute("x1", xx); cross.setAttribute("x2", xx); cross.setAttribute("visibility", "visible");
        read.textContent = `${String(i).padStart(2, "0")}:00  ${el.dataset.a} ${va[i].toFixed(1)}, ${el.dataset.b} ${vb[i].toFixed(1)}`; };
      svg.addEventListener("pointermove", at); svg.addEventListener("pointerdown", at);
      svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); read.textContent = "Point at the chart to read an hour."; });
    });
  }
  panel.addEventListener("click", (e) => { const b = e.target.closest("[data-area]"); if (b) select("area", +b.dataset.area); });

  // ----- the end card -----
  function allLine() {
    const g = SUMMARY[S.day] && SUMMARY[S.day][MODELS[S.mi]];
    return g && typeof g["right place"] === "number" ? [`Across the ${TEST_PEOPLE} test people ${DAY_MANY[S.day]}, this twin names the right place `, `${Math.round(100 * g["right place"])}%`, " of the time."] : null;
  }
  function fillEnd() {
    const sc = R.scores[S.mi], all = allLine();
    endTitle.textContent = `Person ${R.P.n}, ${KIND_ONE[R.P.kind] || R.P.kind}`;
    endSub.textContent = dayLine(S.day, R.D.date);
    endScore.innerHTML = `<b>${esc(MODELS[S.mi])} twin</b>` + (sc.n ? `right ${sc.right} of ${sc.n} half hours, ${fmtKm(sc.km)} km off on average` : "no guesses on this day");
    endSq.innerHTML = sc.marks.map((ok) => `<i class="${ok ? "r" : "w"}"></i>`).join("");
    endAll.innerHTML = all ? `${all[0]}<span class="num">${all[1]}</span>${all[2]}` : "";
  }
  async function savePng() {
    saveBtn.disabled = true; const label = saveBtn.textContent; saveBtn.textContent = "Drawing the picture";
    try {
      if (document.fonts) await Promise.all(['500 30px Chivo', '400 20px Chivo', '400 20px "Chivo Mono"'].map((f) => document.fonts.load(f)));
      if (!map.loaded() || map.isMoving()) await new Promise((res) => { const t = setTimeout(res, 4000); map.once("idle", () => { clearTimeout(t); res(); }); });
      map.triggerRepaint(); await new Promise((res) => map.once("render", res));
      const W = 1920, H = 1080, res = R.scores[S.mi], all = allLine(), stripH = 250, mapH = H - stripH;
      const cv = document.createElement("canvas"); cv.width = W; cv.height = H; const g = cv.getContext("2d");
      g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
      // the map above the caption strip, cropped to fill
      const mc = map.getCanvas(), ratio = mc.width / mc.clientWidth, visH = mc.height;
      const sc = Math.max(W / mc.width, mapH / visH), sw = W / sc, sh = mapH / sc, sx = (mc.width - sw) / 2, sy = Math.max(0, (visH - sh) / 2);
      g.drawImage(mc, sx, sy, sw, sh, 0, 0, W, mapH);
      const toCard = (c) => { const p = map.project(c); return [(p.x * ratio - sx) * sc, (p.y * ratio - sy) * sc]; };
      if (R.recs.length) {
        const lastR = R.recs[R.recs.length - 1], a = toCard(lastR.twin), b = toCard(lastR.pos);
        g.lineWidth = 5; g.strokeStyle = TEAL; g.beginPath(); g.arc(a[0], a[1], 17, 0, 2 * Math.PI); g.stroke();
        g.fillStyle = R.colour; g.strokeStyle = "#fff"; g.lineWidth = 4; g.beginPath(); g.arc(b[0], b[1], 11, 0, 2 * Math.PI); g.fill(); g.stroke();
      }
      g.fillStyle = "#fff"; g.fillRect(0, mapH, W, stripH); g.fillStyle = INK; g.fillRect(0, mapH, W, 2);
      g.textBaseline = "alphabetic";
      const x0 = 56, y0 = mapH + 66;
      g.fillStyle = INK; g.font = "500 38px Chivo, Arial, sans-serif"; g.fillText(`Person ${R.P.n}, ${KIND_ONE[R.P.kind] || R.P.kind}`, x0, y0);
      g.fillStyle = MUTED; let fs = 24; do { g.font = `400 ${fs}px Chivo, Arial, sans-serif`; fs--; } while (g.measureText(dayLine(S.day, R.D.date)).width > 600 && fs > 15);
      g.fillText(dayLine(S.day, R.D.date), x0, y0 + 40);
      // key
      const ky = y0 + 92; g.strokeStyle = R.colour; g.lineWidth = 5; g.beginPath(); g.moveTo(x0, ky - 7); g.lineTo(x0 + 44, ky - 7); g.stroke();
      g.fillStyle = INK; g.font = "400 21px Chivo, Arial, sans-serif"; g.fillText("where the person really was", x0 + 58, ky);
      g.strokeStyle = TEAL; g.lineWidth = 4; g.setLineDash([10, 6]); g.beginPath(); g.moveTo(x0, ky + 27); g.lineTo(x0 + 44, ky + 27); g.stroke(); g.setLineDash([]);
      g.fillText("where the twin put them", x0 + 58, ky + 34);
      // the twin's own result: the score, one square for each guess, and how the same twin does across everyone
      const cx = 760, name = MODELS[S.mi] + " twin";
      g.fillStyle = TEAL_TEXT; g.font = "500 34px Chivo, Arial, sans-serif"; g.fillText(name, cx, y0 - 4);
      const nw = g.measureText(name).width;
      g.fillStyle = INK; g.font = '400 27px "Chivo Mono", monospace';
      g.fillText(res.n ? `right ${res.right} of ${res.n} half hours, ${fmtKm(res.km)} km off on average` : "no guesses on this day", cx + nw + 26, y0 - 4);
      const step = Math.min(30, Math.floor((W - 56 - cx) / Math.max(1, res.marks.length))), gap = Math.max(3, Math.round(step * 0.22)), sq = step - gap, qy = y0 + 22, lw = 2; let qx = cx;
      res.marks.forEach((ok) => { g.strokeStyle = TEAL; g.lineWidth = lw; g.strokeRect(qx + lw / 2, qy + lw / 2, sq - lw, sq - lw); if (ok) { g.fillStyle = TEAL; g.fillRect(qx, qy, sq, sq); } qx += step; });
      g.fillStyle = MUTED; g.font = "400 19px Chivo, Arial, sans-serif";
      g.fillText("One square for each half hour the twin guessed, filled where it named the right place.", cx, qy + sq + 34);
      if (all) { g.fillStyle = INK; g.font = "400 22px Chivo, Arial, sans-serif"; g.fillText(all.join(""), cx, qy + sq + 74); }
      g.fillStyle = MUTED; g.font = "400 17px Chivo, Arial, sans-serif";
      const credit = `Agent reliability under disruption, Antoni Czolgowski. Data: ${CREDIT}. Map: OpenFreeMap, OpenMapTiles, OpenStreetMap contributors.` + (S.sat ? " Imagery: Esri, Maxar, Earthstar Geographics, and the GIS User Community." : "");
      let cs = 17; do { g.font = `400 ${cs}px Chivo, Arial, sans-serif`; cs--; } while (g.measureText(credit).width > W - 2 * x0 && cs > 10);
      g.fillText(credit, x0, H - 22);
      const blob = await new Promise((res) => cv.toBlob(res, "image/png"));
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `nagoya-person-${R.P.n}-${slug(S.day)}-${slug(MODELS[S.mi])}.png`;
      document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      root.dataset.saved = a.download;
    } finally { saveBtn.disabled = false; saveBtn.textContent = label; }
  }
  saveBtn.addEventListener("click", savePng);
  endClose.addEventListener("click", hideEnd);

  // ----- the explanation under the stage: how this family decides, and what the numbers say on this kind of day -----
  const HOW = {
    "Stays put": "Stays put is a simple rule, not a trained model. This twin assumes the person stays where they were last seen.",
    "Habit": "Habit is a simple rule, not a trained model. This twin goes where this person usually is at this hour on this kind of day, whatever happened earlier in the day.",
    "Naive Bayes": "Naive Bayes treats the hour, the kind of day, the last place and the person's usual places at this hour as separate clues, and multiplies what each one says as if they had nothing to do with each other.",
    "Decision tree": "A decision tree asks a chain of yes or no questions about the hour, the kind of day, the last place and the person's usual places, always in the same order, and answers with the place most common at the end of that path.",
    "Logistic regression": "Logistic regression gives every clue one fixed weight, adds the weights up for each possible place and picks the place with the highest total.",
    "AdaBoost": "AdaBoost is a committee of small trees built one after another, each paying more attention to the half hours the earlier ones got wrong.",
    "Gradient boosting": "Gradient boosting adds trees step by step, each one fitted to the error that the trees before it still leave.",
    "XGBoost": "XGBoost is gradient boosting with penalties on complicated trees, and it stops adding trees once a validation set no longer improves.",
  };
  function explain() {
    const m = MODELS[S.mi], g = SUMMARY[S.day] || {}, me = g[m], num = (v) => `<span class="num">${v}</span>`;
    let html = `<p>${HOW[m] || ""}</p>`;
    if (me && typeof me["right place"] === "number") {
      const a = me["right place"];
      html += `<p>Across the ${TEST_PEOPLE} test people, on ${DAY_PHRASE[S.day]} this twin names the right place in ${num(pct(a))} of the half hours a person is seen.`;
      if (typeof MOVED[S.day] === "number" && typeof me["moves foreseen"] === "number") {
        const mf = me["moves foreseen"];
        html += ` The hard part is a move: people had changed place since the last record in ${num(pct(MOVED[S.day]))} of those half hours, and the twin foresaw ${mf > 0 ? num(pct(mf)) + " of those moves" : "none of those moves"}.`;
      }
      if (typeof me["km off"] === "number") html += ` On average its guess lands ${num(fmtKm(me["km off"]))} km from the person.`;
      const dis = DISRUPTED[S.day];
      if (dis && SUMMARY[dis[0]] && SUMMARY[dis[0]][m]) {
        const o = SUMMARY[dis[0]][m]["right place"], word = a - o > 0.005 ? "more often" : o - a > 0.005 ? "less often" : "about as often";
        html += ` The twins learned from ordinary days and are told nothing about the ${dis[1]}. On this day the twin is right ${word} than on ${DAY_PHRASE[dis[0]]} (${num(pct(a))} against ${num(pct(o))}).`;
      }
      html += "</p>";
    }
    const sc = R.scores[S.mi], one = KIND_ONE[R.P.kind] || R.P.kind;
    let mine = `Person ${num(R.P.n)} is ${/^[aeiou]/.test(one) ? "an" : "a"} ${esc(one)}. `;
    if (sc.n) {
      const share = sc.right / sc.n;
      mine += `On this day the twin named the right place ${num(sc.right)} of ${num(sc.n)} times`;
      if (me && typeof me["right place"] === "number") mine += `, ${share - me["right place"] > 0.03 ? "more often than" : me["right place"] - share > 0.03 ? "less often than" : "close to"} its share across everyone`;
      mine += `, and its dot was ${num(fmtKm(sc.km))} km from the person on average.`;
    } else mine += "This day has too few records to score the twin.";
    html += `<p>${mine}</p>`;
    const ch = CHOSEN[m], bits = [];
    if (ch) bits.push(`Setting chosen on the validation set: ${esc(ch.setting)}` + (typeof ch["validation accuracy"] === "number" ? ` (validation accuracy ${pct(ch["validation accuracy"])})` : "") + ".");
    if (me && me.rows) bits.push(`The share across everyone comes from ${fmtInt(me.rows)} half hours of people never used in training.`);
    if (bits.length) html += `<p class="detail">${bits.join(" ")}</p>`;
    explainEl.innerHTML = html;
  }

  // ----- controls -----
  function choosePerson(i) {
    if (i < 0 || i >= PEOPLE.length) return;
    pause(); closePanel(false); hideEnd(); S.pi = i; phase = "idle"; idle = false; setFollow(true); refreshRun(false);
    const p = R.recs.length ? R.recs[0].pos : R.home;
    fly({ center: p, zoom: 12.4, pitch: 48, bearing: -18, padding: NO_PAD, duration: 2000 });
  }
  personSel.addEventListener("change", () => {
    const f = FEATURED.find((g) => String(g.n) === personSel.value), i = f ? PEOPLE.findIndex((p) => p.n === f.n) : -1; if (i < 0) return;
    S.day = f.day; choosePerson(i);
  });
  daySel.addEventListener("change", () => {
    if (daySel.value === S.day) return; const was = phase; pause(); closePanel(false); hideEnd(); S.day = daySel.value; phase = "idle"; idle = false; setFollow(true); refreshRun(false);
    const p = R.recs.length ? R.recs[0].pos : R.home, c = map.getCenter(); if (km([c.lng, c.lat], p) > 3 || map.getZoom() < 11.5) fly({ center: p, zoom: 12.4, pitch: 48, bearing: -18, padding: NO_PAD, duration: 1600 });
  });
  modelSel.addEventListener("change", () => { if (+modelSel.value === S.mi) return; S.mi = +modelSel.value; idle = false; refreshRun(true); });
  speedSel.addEventListener("change", () => { S.speed = +speedSel.value || 1; });
  playBtn.addEventListener("click", () => (wantPlay ? pause() : play()));
  scrub.addEventListener("input", () => {
    if (wantPlay) pause(); idle = false;
    const t = +scrub.value; if (phase === "end" && t < 48) hideEnd();
    U = warpU(t); setTime(t, false); const p = drawMoving(); setPlayUi();
    if (phase === "chase" && !inspect && followCam) map.jumpTo({ center: p });
    if (t >= 48 && phase !== "end") showEnd(true);
  });
  skipBtn.addEventListener("click", () => { pause(); closePanel(false); idle = false; U = R.total; setTime(48, false); drawMoving(); setPlayUi(); showEnd(true); });
  homeBtn.addEventListener("click", () => {
    closePanel(false); idle = false; if (phase === "end") hideEnd(); if (phase === "flying") { phase = "chase"; playing = wantPlay; last = performance.now(); }
    if (followCam) { setFollow(false); hold({ ...regionView(), padding: NO_PAD, duration: 2200 }); return; }
    setFollow(true); const p = along(T, "pos");
    if (phase === "chase") hold({ center: p, zoom: chaseTargets(U).zoom, pitch: 63, bearing: map.getBearing(), padding: padChase(), duration: reduced ? 0 : 1800 }, takeCamera);
    else hold({ center: p, zoom: 12.4, pitch: 48, bearing: -18, padding: NO_PAD, duration: 1800 });
  });
  const baseBtns = Array.from(root.querySelectorAll("#ngy-base button"));
  function setBase(sat, first) {
    S.sat = sat; root.dataset.base = sat ? "satellite" : "map"; baseBtns.forEach((b) => b.setAttribute("aria-pressed", String((b.dataset.base === "satellite") === sat)));
    if (first) return;
    applyBase(map, false); if (miniReady) applyBase(mini, true); setTone(); prefetch();
    const u = new URL(location.href); u.searchParams.set("base", sat ? "satellite" : "map"); history.replaceState(null, "", u);
  }
  baseBtns.forEach((b) => b.addEventListener("click", () => setBase(b.dataset.base === "satellite")));
  setBase(S.sat, true); $("ngy-base").hidden = false;
  if (!document.fullscreenEnabled) fullBtn.hidden = true;
  fullBtn.addEventListener("click", () => { if (document.fullscreenElement) document.exitFullscreen(); else root.requestFullscreen().catch(() => {}); });
  document.addEventListener("fullscreenchange", () => {
    const on = document.fullscreenElement === root; fullBtn.textContent = on ? "Leave full screen" : "Full screen";
    if (map.cooperativeGestures) { if (on) map.cooperativeGestures.disable(); else map.cooperativeGestures.enable(); }     // in full screen there is no page to scroll
    setTimeout(() => map.resize(), 60);
  });
  for (const ev of ["pointerdown", "wheel", "keydown"]) stage.addEventListener(ev, () => { idle = false; }, { passive: true });

  // ----- go -----
  refreshRun(false); setPlayUi();
  hud.hidden = false; cover.hidden = true;
  function regionView() {
    const b = new maplibregl.LngLatBounds([136.82, 35.09], [136.99, 35.24]);
    for (const r of R.recs) b.extend(r.pos); b.extend(R.home);
    map.setPadding(NO_PAD);
    const c = map.cameraForBounds(b, { padding: 50, pitch: HOME_VIEW.pitch, bearing: HOME_VIEW.bearing, maxZoom: HOME_VIEW.zoom });
    return c ? { center: c.center, zoom: Math.min(c.zoom, HOME_VIEW.zoom), pitch: HOME_VIEW.pitch, bearing: HOME_VIEW.bearing } : HOME_VIEW;
  }
  map.jumpTo(regionView());
  root.querySelectorAll("button:disabled, input:disabled, select:disabled").forEach((el) => { el.disabled = false; });
  homeBtn.hidden = false;
  requestAnimationFrame(frame);
  root.dataset.ready = "1";
  window.__ngy = { map, pf, get mini() { return mini; }, state: S, get run() { return R; }, get T() { return T; }, play, pause, select, closePanel, choosePerson, setTime: (t) => { U = warpU(t); setTime(t, false); drawMoving(); } };

  // the statistics of squares and areas arrive after the people, so the first replay never waits for them
  fetch(base + "city.json").then((r) => r.json()).then((city) => {
    CITY = city;
    const f = [], ci = Math.max(0, city.curves.indexOf("ordinary workday")); let top = 0; const vals = {};
    for (const c in city.squares) { const h = city.squares[c].h[ci]; let s = 0; for (const v of h) s += v; vals[c] = s / h.length; if (vals[c] > top) top = vals[c]; }
    for (const c in vals) { const x = Math.floor(+c / 200) + 1, y = (+c % 200) + 1; f.push(poly(sqRing(x, y), { v: Math.round(1000 * Math.sqrt(vals[c] / (top || 1))) / 1000 })); }
    put("n-busy", fc(f));
    if (inspect) fillPanel();
  }).catch((err) => console.error(err));
}
