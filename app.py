# @title **Sentinel-2 Crop Phenology Tracker (Streamlit)**
import base64
import hmac
import io
import tempfile
import threading
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import folium
import geopandas as gpd
import leafmap.foliumap as leafmap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyogrio
import rasterio
import shapely
import streamlit as st
from plotly.subplots import make_subplots
from pyproj import Transformer
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from rasterio.windows import bounds as window_bounds
from scipy.optimize import curve_fit
from scipy.special import expit
from shapely import wkt
from shapely.geometry import Point, mapping
from shapely.ops import transform as shp_transform
from streamlit_folium import st_folium

# Configuration
APP_TITLE = "Sentinel-2 Crop Phenology Tracker"
USE_AUTH = True  # False skips the login page and Streamlit secrets check
LOGIN_BG_FILE = Path(__file__).parent / "assets" / "login_bg.jpg"  # optional background image
STAC_URL = "https://earth-search.aws.element84.com/v1"
STAC_COLLECTION = "sentinel-2-c1-l2a"
STAC_PAGE_SIZE = 100
STAC_CHUNK_DAYS = 90  # date range split for parallel catalogue queries
STAC_WORKERS = 8
TITILER_URL = "https://titiler.xyz"
GOOGLE_BASEMAPS = {"Google Maps": "m", "Google Satellite": "s", "Google Hybrid": "y"}
DEFAULT_BASEMAP = "Google Satellite"
DEFAULT_CENTER = (11.1271, 78.6569)  # Tamil Nadu
DEFAULT_ZOOM = 7
POINT_ZOOM = 16
FIT_MAX_ZOOM = 17
FIT_TILE_FACTOR = 2.5
MAP_MAX_ZOOM = 21
MAP_HEIGHT = 640
LOCATION_MODES = ["Click on map", "Enter coordinates", "Upload file"]
DEFAULT_LOOKBACK_DAYS = 365
DEFAULT_MAX_CLOUD = 80
SCL_KEEP_CLASSES = (4, 5, 6, 7)  # vegetation, not vegetated, water, unclassified
SPECTRAL_BANDS = ("blue", "green", "red", "nir", "swir16")
READ_BANDS = SPECTRAL_BANDS + ("scl",)
REQUIRED_ASSETS = READ_BANDS + ("visual",)
DEFAULT_SCALE = 0.0001  # used only if raster:bands metadata is missing
DEFAULT_OFFSET = -0.1   # Collection 1 DNs carry the +1000 BOA offset
MAX_UPLOAD_FEATURES = 25
MAX_POLYGON_AREA_KM2 = 5.0
MAX_SCENES = 300
MIN_VALID_FRACTION = 0.3  # polygon: minimum share of clear pixels per date
MAX_WORKERS = 4
FEATURE_PICK_TOL_DEG = 0.0005  # map click distance tolerance for point features
ALLOWED_GEOM_TYPES = ["Point", "Polygon", "MultiPolygon"]
ROW_NUMBER_LABEL = "(row number)"
BUFFER_M = 10  # fixed inward buffer for polygons (metres)

# Safety limits
MAX_UPLOAD_MB = 20               # uploaded vector file size
MAX_UNZIPPED_MB = 100            # total uncompressed size of a zipped shapefile
MAX_ZIP_MEMBERS = 50             # files inside a zipped shapefile
LONG_RANGE_WARN_DAYS = 548       # warn above ~18 months (phenology handles at most two cycles)
STAC_TIMEOUT_S = 30              # per catalogue request
GDAL_TIMEOUT_S = 30              # per image read request
GDAL_CONNECT_TIMEOUT_S = 10
EXTRACT_TIMEOUT_S = 600          # whole extraction run; unfinished scenes count as failed
INDEX_CACHE_MAX_ENTRIES = 20000  # shared across users; least recently used entries dropped first

# Indices and display
INDEX_NAMES = ["NDVI", "NDWI", "LSWI", "EVI", "GCVI"]
BOUNDED_INDICES = ["NDVI", "NDWI", "LSWI", "EVI"]  # shared -1 to 1 panel; GCVI gets its own panel
DEFAULT_DISPLAY = ["NDVI"]
EVENT_LINE_NAMES = ["SoS (threshold)", "SoS (fit)", "PoS (threshold)", "PoS (fit)",
                    "EoS (threshold)", "EoS (fit)", "Last water before green-up", "Season split"]
EVENT_LINE_COLS = 4  # checkboxes per row above the chart
INDEX_COLORS = {"NDVI": "#2ca02c", "NDWI": "#17becf", "LSWI": "#3498db", "EVI": "#9467bd", "GCVI": "#8c564b"}
INDEX_Y_RANGE = (-1.0, 1.0)
EVI_G, EVI_C1, EVI_C2, EVI_L = 2.5, 6.0, 7.5, 1.0

# Phenology defaults (threshold fractions of NDVI amplitude)
DEFAULT_SOS_FRACTION = 0.2
DEFAULT_EOS_FRACTION = 0.2
MIN_AMPLITUDE = 0.1            # NDVI rise below this is not treated as a crop cycle
SECOND_PEAK_FRACTION = 0.5     # second peak amplitude vs main peak for a double crop
MIN_PEAK_SEPARATION_DAYS = 60  # minimum distance between two crop peaks
MIN_DIP_OBS = 2                # consecutive low observations needed between two peaks
DIP_LOW_FRACTION = 0.25        # "low" = within this share of the smaller peak amplitude above the trough
CROP_TYPE_LABELS = {0: "No crop cycle detected", 1: "Single crop", 2: "Double crop"}

# Field-level checks, applied before phenology (starting values, tune with ground truth)
WATER_BODY_FRACTION = 0.8      # open water on at least this share of clear dates
BARE_NDVI_MAX = 0.3            # highest NDVI below this: non-vegetated / fallow
PERENNIAL_NDVI_P10 = 0.5       # 10th percentile NDVI at or above this: perennial vegetation
PERENNIAL_PERCENTILE = 10
LABEL_NO_OBS = "No clear observations"
LABEL_WATER_BODY = "Water body"
LABEL_FALLOW = "Non-vegetated / fallow"
LABEL_PERENNIAL = "Perennial / evergreen vegetation"

# Water signal per observation
WATER_NDWI_MIN = 0.0           # open water when NDWI > this
WATER_NDVI_MAX = 0.0           # or when NDVI is negative
WATER_LSWI_MARGIN = 0.05       # flooded / wet field when LSWI + margin >= NDVI
WATER_LOOKBACK_DAYS = 60       # water observations searched before SoS

# Fixed reliability rules
RELIABLE_WINDOW_DAYS = 12      # Sentinel-2 cloud-free cadence sufficient for SoS
MAX_WINDOW_DAYS = 30           # wider windows / gaps are not reliable
MIN_CLEAR_OBS = 5
MIN_FIT_OBS = 8                # double-logistic has 6 parameters
FLAG_RELIABLE, FLAG_UNCERTAIN, FLAG_NOT_RELIABLE = "Reliable", "Uncertain", "Not reliable"
FLAG_COLORS = {FLAG_RELIABLE: "#1e8449", FLAG_UNCERTAIN: "#d68910", FLAG_NOT_RELIABLE: "#c0392b"}

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "AWS_NO_SIGN_REQUEST": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": str(GDAL_TIMEOUT_S),
    "GDAL_HTTP_CONNECTTIMEOUT": str(GDAL_CONNECT_TIMEOUT_S),
    "VSI_CACHE": "TRUE",
}
MAIN_CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 0.5rem; padding-left: 1.2rem; padding-right: 1.2rem; max-width: 100%;}
.app-title {text-align: center; font-size: 1.45rem; font-weight: 700; color: #1f3b57; margin: 0 0 0.5rem 0;}
.season-head {font-size: 1.05rem; font-weight: 700; color: #1f3b57; margin: 0.4rem 0 0.2rem 0;}
.crop-type {font-size: 1.1rem; font-weight: 700; color: #1f3b57; margin: 0 0 0.3rem 0;}
</style>
"""


# Session and authentication
def init_state():
    defaults = {
        "authenticated": False, "aoi": None, "results": None,
        "last_click": None, "last_obj_click": None, "feature_sig": None, "pending_feature": None,
        "view_center": DEFAULT_CENTER, "view_zoom": DEFAULT_ZOOM,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def login_css():
    overlay = "linear-gradient(rgba(5, 20, 35, 0.50), rgba(5, 20, 35, 0.50))"
    if LOGIN_BG_FILE.exists():
        b64 = base64.b64encode(LOGIN_BG_FILE.read_bytes()).decode()
        background = f'{overlay}, url("data:image/jpeg;base64,{b64}")'
    else:
        background = f"{overlay}, linear-gradient(135deg, #0b3d2e 0%, #14532d 35%, #0e7490 70%, #1e3a8a 100%)"
    st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{background: {background}; background-size: cover; background-position: center;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stForm"] {{background: rgba(255, 255, 255, 0.94); border-radius: 14px; padding: 1.6rem 1.8rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35); border: none;}}
.login-title {{text-align: center; color: #ffffff; font-size: 2.1rem; font-weight: 800; margin-top: 12vh;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.6);}}
.login-sub {{text-align: center; color: #e0f2fe; font-size: 1.05rem; margin-bottom: 1.4rem;
    text-shadow: 0 1px 6px rgba(0, 0, 0, 0.6);}}
</style>
""", unsafe_allow_html=True)


def login_gate():
    if not USE_AUTH or st.session_state.authenticated:
        return
    try:
        users = {str(name): str(pw) for name, pw in st.secrets["auth"]["users"].items()}
    except Exception:
        st.error("Login is not configured. Add [auth.users] username = password entries to Streamlit secrets.")
        st.stop()

    login_css()
    st.markdown(f"<div class='login-title'>{APP_TITLE}</div>", unsafe_allow_html=True)
    st.markdown("<div class='login-sub'>Crop calendar from Sentinel-2 time series</div>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1, 1])
    with mid, st.form("login_form"):
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")
    if submitted:
        ok_user = user in users
        ok_pass = hmac.compare_digest(pwd.encode(), users.get(user, "").encode())
        if ok_user and ok_pass:
            st.session_state.authenticated = True
            st.rerun()
        mid.error("Invalid username or password.")
    st.stop()


def logout():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def clear_selection():
    st.session_state.aoi = None
    st.session_state.results = None
    st.session_state.feature_sig = None
    st.session_state.pending_feature = None
    st.session_state.feature_idx = None


def fit_zoom(geom):
    minx, miny, maxx, maxy = geom.bounds
    span = max(maxx - minx, maxy - miny, 1e-6)
    return int(np.clip(np.floor(np.log2(360 * FIT_TILE_FACTOR / span)), 3, FIT_MAX_ZOOM))


def set_aoi(geom, label, move_view=True):
    st.session_state.aoi = {"wkt": wkt.dumps(geom, rounding_precision=6), "label": label}
    if move_view:
        centroid = geom.centroid
        st.session_state.view_center = (centroid.y, centroid.x)
        st.session_state.view_zoom = POINT_ZOOM if geom.geom_type == "Point" else fit_zoom(geom)


# Vector upload
@st.cache_data(show_spinner=False)
def list_gpkg_layers(file_bytes):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.gpkg"
        path.write_bytes(file_bytes)
        return [str(row[0]) for row in pyogrio.list_layers(path)]


@st.cache_data(show_spinner=False)
def load_vector(file_bytes, file_name, layer):
    suffix = Path(file_name).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                members = zf.infolist()
                if len(members) > MAX_ZIP_MEMBERS:
                    raise ValueError(f"Zip has {len(members)} files (limit {MAX_ZIP_MEMBERS}).")
                if sum(m.file_size for m in members) > MAX_UNZIPPED_MB * 1024 ** 2:
                    raise ValueError(f"Zip expands beyond {MAX_UNZIPPED_MB} MB.")
                zf.extractall(tmp_dir)
            shp_files = sorted(tmp_dir.rglob("*.shp"))
            if not shp_files:
                raise ValueError("No .shp file found inside the zip.")
            path = shp_files[0]
        else:
            path = tmp_dir / f"upload{suffix}"
            path.write_bytes(file_bytes)
        total = int(pyogrio.read_info(path, layer=layer).get("features", -1))
        gdf = gpd.read_file(path, layer=layer, rows=MAX_UPLOAD_FEATURES)

    if gdf.crs is None:
        raise ValueError("Layer has no CRS defined.")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(4326)
    gdf = gdf.set_geometry(gdf.geometry.make_valid())
    gdf = gdf[gdf.geom_type.isin(ALLOWED_GEOM_TYPES)].reset_index(drop=True)
    return gdf, total


def feature_label(gdf, idx, label_col):
    if label_col == ROW_NUMBER_LABEL:
        return f"Feature {idx + 1}"
    return f"{idx + 1}: {gdf.iloc[idx][label_col]}"


def area_km2(geom):
    if geom.geom_type == "Point":
        return 0.0
    series = gpd.GeoSeries([geom], crs="EPSG:4326")
    return float(series.to_crs(series.estimate_utm_crs()).area.iloc[0] / 1e6)


def collapses_after_buffer(geom):
    series = gpd.GeoSeries([geom], crs="EPSG:4326")
    return bool(series.to_crs(series.estimate_utm_crs()).buffer(-BUFFER_M).is_empty.iloc[0])


def find_feature(gdf, lat, lng):
    dists = shapely.distance(np.asarray(gdf.geometry), Point(lng, lat))
    idx = int(np.argmin(dists))
    return idx if dists[idx] <= FEATURE_PICK_TOL_DEG else None


# STAC search
def https_href(href):
    if href.startswith("s3://"):
        bucket, key = href[5:].split("/", 1)
        return f"https://{bucket}.s3.us-west-2.amazonaws.com/{key}"
    return href


def band_scale_offset(asset):
    band = (asset.get("raster:bands") or [{}])[0]
    return float(band.get("scale", DEFAULT_SCALE)), float(band.get("offset", DEFAULT_OFFSET))


def scene_record(item):
    props, assets = item["properties"], item["assets"]
    if not all(key in assets for key in REQUIRED_ASSETS):
        return None
    dt = props.get("datetime") or ""
    platform = str(props.get("platform", "")).lower()
    sat = next((f"S2{s.upper()}" for s in ("a", "b", "c") if f"2{s}" in platform), "S2")
    tile = props.get("s2:mgrs_tile") or str(props.get("grid:code", "")).replace("MGRS-", "") or "Unknown"
    cloud = props.get("eo:cloud_cover")
    cloud_val = float(cloud) if cloud is not None else np.nan
    cloud_str = "N/A" if cloud is None else f"{cloud_val:.1f}%"
    record = {
        "id": item["id"],
        "datetime": dt,
        "date": dt[:10],
        "label": f"{dt[:10]} ({dt[11:16]}) | {sat} {tile} | Cloud: {cloud_str}",
        "cloud": cloud_val,
        "scl": https_href(assets["scl"]["href"]),
        "tile_url": (f"{TITILER_URL}/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}"
                     f"?url={quote(https_href(assets['visual']['href']), safe='')}"),
    }
    for band in SPECTRAL_BANDS:
        record[band] = https_href(assets[band]["href"])
        record[f"{band}_scale"], record[f"{band}_offset"] = band_scale_offset(assets[band])
    return record


def date_chunks(start, end, days):
    chunks, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        chunks.append((cur.isoformat(), stop.isoformat()))
        cur = stop + timedelta(days=1)
    return chunks


def search_chunk(geom_json, start, end, max_cloud):
    search = Client.open(STAC_URL, timeout=STAC_TIMEOUT_S).search(
        collections=[STAC_COLLECTION],
        intersects=geom_json,
        datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",
        query={"eo:cloud_cover": {"lte": max_cloud}},
        limit=STAC_PAGE_SIZE,
        max_items=MAX_SCENES,
    )
    return list(search.items_as_dicts())


@st.cache_data(show_spinner=False, ttl=3600)
def search_scenes(geom_wkt, start, end, max_cloud):
    geom_json = mapping(wkt.loads(geom_wkt))
    chunks = date_chunks(date.fromisoformat(start), date.fromisoformat(end), STAC_CHUNK_DAYS)
    with ThreadPoolExecutor(max_workers=min(len(chunks), STAC_WORKERS)) as pool:
        chunk_items = list(pool.map(lambda c: search_chunk(geom_json, c[0], c[1], max_cloud), chunks))
    items = list({item["id"]: item for chunk in chunk_items for item in chunk}.values())
    records = [rec for rec in map(scene_record, items) if rec is not None]
    if not records:
        return pd.DataFrame(), len(items), False
    # One scene per date (overlapping MGRS tiles): keep the least cloudy
    scenes = (pd.DataFrame(records)
              .sort_values(["date", "cloud"])
              .drop_duplicates("date", keep="first")
              .sort_values("datetime")
              .reset_index(drop=True))
    capped = len(scenes) > MAX_SCENES
    return scenes.tail(MAX_SCENES).reset_index(drop=True), len(items), capped


# Index extraction from COGs
def masked_mean(num, den, ok):
    ok = ok & (den > 0)
    return float(np.mean(num[ok] / den[ok])) if ok.any() else np.nan


def read_scene_indices(scene, geom_wkt, keep_classes):
    empty = dict.fromkeys(INDEX_NAMES, np.nan)
    geom = wkt.loads(geom_wkt)
    with rasterio.Env(**GDAL_ENV), ExitStack() as stack:
        ds = {band: stack.enter_context(rasterio.open(scene[band])) for band in READ_BANDS}
        ref = ds["red"]
        to_utm = Transformer.from_crs("EPSG:4326", ref.crs.to_wkt(), always_xy=True)
        geom_utm = shp_transform(to_utm.transform, geom)
        if geom_utm.geom_type != "Point":
            geom_utm = geom_utm.buffer(-BUFFER_M)
            if geom_utm.is_empty:
                return empty
        minx, miny, maxx, maxy = geom_utm.bounds
        row0, col0 = ref.index(minx, maxy)
        row1, col1 = ref.index(maxx, miny)
        row0, col0 = max(row0, 0), max(col0, 0)
        row1, col1 = min(row1, ref.height - 1), min(col1, ref.width - 1)
        if row1 < row0 or col1 < col0:
            return empty

        win = Window(col0, row0, col1 - col0 + 1, row1 - row0 + 1)
        shape = (int(win.height), int(win.width))
        if geom_utm.geom_type == "Point":
            inside = np.ones(shape, dtype=bool)
        else:
            inside = geometry_mask([mapping(geom_utm)], out_shape=shape,
                                   transform=ref.window_transform(win), invert=True)
            if not inside.any():
                return empty

        # All bands resampled onto the 10 m red window grid
        win_bounds = window_bounds(win, ref.transform)
        dn = {band: src.read(1, window=from_bounds(*win_bounds, transform=src.transform),
                             out_shape=shape, resampling=Resampling.nearest)
              for band, src in ds.items()}

    refl = {band: dn[band].astype("float64") * scene[f"{band}_scale"] + scene[f"{band}_offset"]
            for band in SPECTRAL_BANDS}
    blue, green, red, nir, swir = (refl[b] for b in SPECTRAL_BANDS)
    clear = inside & np.isin(dn["scl"], keep_classes) & (dn["red"] > 0) & (dn["nir"] > 0)
    ndvi_ok = clear & (nir + red > 0)
    n_inside = int(inside.sum())
    if ndvi_ok.sum() == 0 or ndvi_ok.sum() / n_inside < MIN_VALID_FRACTION:
        return empty
    return {
        "NDVI": masked_mean(nir - red, nir + red, clear),
        "NDWI": masked_mean(green - nir, green + nir, clear & (dn["green"] > 0)),
        "LSWI": masked_mean(nir - swir, nir + swir, clear & (dn["swir16"] > 0)),
        "EVI": masked_mean(EVI_G * (nir - red), nir + EVI_C1 * red - EVI_C2 * blue + EVI_L,
                           clear & (dn["blue"] > 0)),
        "GCVI": masked_mean(nir, green, clear & (dn["green"] > 0)) - 1.0,
    }


# Shared index cache (all sessions), least recently used entries dropped first
@st.cache_resource(show_spinner=False)
def index_cache_store():
    return {"lock": threading.Lock(), "data": OrderedDict()}


def cache_get(keys):
    store = index_cache_store()
    hits = {}
    with store["lock"]:
        for key in keys:
            if key in store["data"]:
                store["data"].move_to_end(key)
                hits[key] = store["data"][key]
    return hits


def cache_put(key, value):
    store = index_cache_store()
    with store["lock"]:
        store["data"][key] = value
        store["data"].move_to_end(key)
        while len(store["data"]) > INDEX_CACHE_MAX_ENTRIES:
            store["data"].popitem(last=False)


def extract_series(scenes, geom_wkt, keep_classes):
    empty = dict.fromkeys(INDEX_NAMES, np.nan)
    keys = [(scene_id, geom_wkt, keep_classes, BUFFER_M) for scene_id in scenes["id"]]
    values = cache_get(keys)
    missing = [i for i, key in enumerate(keys) if key not in values]
    failures = 0
    if missing:
        bar = st.progress(0.0, text="Extracting from Sentinel-2...")
        pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        futures = {pool.submit(read_scene_indices, scenes.iloc[i].to_dict(), geom_wkt, keep_classes): i
                   for i in missing}
        done = 0
        try:
            for fut in as_completed(futures, timeout=EXTRACT_TIMEOUT_S):
                done += 1
                i = futures[fut]
                try:
                    values[keys[i]] = fut.result()
                    cache_put(keys[i], values[keys[i]])
                except Exception:
                    failures += 1  # not cached, retried on next run
                bar.progress(done / len(missing), text=f"Extracting indices... {done}/{len(missing)} scenes")
        except FuturesTimeout:
            failures += len(missing) - done  # unfinished scenes, retried on next run
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            bar.empty()
    table = pd.DataFrame([values.get(key, empty) for key in keys], index=scenes.index, columns=INDEX_NAMES)
    return scenes.join(table), failures


# Reliability rules
def window_flag(window):
    if window is None or not np.isfinite(window):
        return FLAG_NOT_RELIABLE
    if window <= RELIABLE_WINDOW_DAYS:
        return FLAG_RELIABLE
    if window <= MAX_WINDOW_DAYS:
        return FLAG_UNCERTAIN
    return FLAG_NOT_RELIABLE


def worst_flag(*flags):
    order = [FLAG_RELIABLE, FLAG_UNCERTAIN, FLAG_NOT_RELIABLE]
    return max(flags, key=order.index)


def bracket_window(t_obs, x):
    before, after = t_obs[t_obs <= x], t_obs[t_obs >= x]
    if before.size == 0 or after.size == 0:
        return None
    return float(after.min() - before.max())


def season_qc(t_obs, seg_start, seg_end):
    n_obs = len(t_obs)
    if n_obs == 0:
        return {"n_obs": 0, "max_gap": None, "start_gap": None, "end_gap": None, "status": "Cloud covered"}
    max_gap = float(np.diff(t_obs).max()) if n_obs > 1 else None
    unreliable = n_obs < MIN_CLEAR_OBS or max_gap is None or max_gap > MAX_WINDOW_DAYS
    return {"n_obs": n_obs, "max_gap": max_gap, "start_gap": float(t_obs[0] - seg_start),
            "end_gap": float(seg_end - t_obs[-1]), "status": "Unreliable" if unreliable else "Valid"}


# Field-level classification (before phenology)
def classify_field(v_obs, open_obs):
    if len(v_obs) == 0:
        return LABEL_NO_OBS
    if open_obs.mean() >= WATER_BODY_FRACTION:
        return LABEL_WATER_BODY
    if v_obs.max() < BARE_NDVI_MAX:
        return LABEL_FALLOW
    if np.percentile(v_obs, PERENNIAL_PERCENTILE) >= PERENNIAL_NDVI_P10:
        return LABEL_PERENNIAL
    return None


# Season split (single or double crop)
def dip_run_length(v_obs, k, low_thr):
    left = k
    while left > 0 and v_obs[left - 1] <= low_thr:
        left -= 1
    right = k
    while right < len(v_obs) - 1 and v_obs[right + 1] <= low_thr:
        right += 1
    return right - left + 1


def detect_split(t_obs, v_obs):
    if len(v_obs) < 3:
        return None
    ip = int(np.argmax(v_obs))
    main_amp = v_obs[ip] - v_obs.min()
    for j in np.argsort(-v_obs):
        if abs(t_obs[j] - t_obs[ip]) < MIN_PEAK_SEPARATION_DAYS:
            continue
        lo, hi = sorted((ip, int(j)))
        k = lo + int(np.argmin(v_obs[lo:hi + 1]))
        if k in (lo, hi):
            continue
        if v_obs[j] - v_obs[k] < SECOND_PEAK_FRACTION * main_amp:
            continue
        # A real gap between crops needs several low observations, not one bad scene
        low_thr = v_obs[k] + DIP_LOW_FRACTION * (min(v_obs[ip], v_obs[j]) - v_obs[k])
        if dip_run_length(v_obs, k, low_thr) >= MIN_DIP_OBS:
            return float(t_obs[k])
    return None


# Method 1: amplitude threshold on linearly interpolated clear observations
def threshold_metrics(t_obs, v_obs, f_sos, f_eos):
    if len(v_obs) < 3:
        return {"note": f"Not enough clear observations ({len(v_obs)})."}
    ip = int(np.argmax(v_obs))
    peak = float(v_obs[ip])
    base_l, base_r = float(v_obs[:ip + 1].min()), float(v_obs[ip:].min())
    amp_l, amp_r = peak - base_l, peak - base_r
    if max(amp_l, amp_r) < MIN_AMPLITUDE:
        return {"note": "No crop cycle detected (NDVI rise below minimum amplitude)."}

    gap_l = t_obs[ip] - t_obs[ip - 1] if ip > 0 else None
    gap_r = t_obs[ip + 1] - t_obs[ip] if ip < len(t_obs) - 1 else None
    pos_window = None if gap_l is None or gap_r is None else float(max(gap_l, gap_r))
    out = {"pos": (float(t_obs[ip]), pos_window), "peak": peak, "sos": None, "eos": None,
           "thr_sos": None, "thr_eos": None}

    if amp_l >= MIN_AMPLITUDE:
        thr = base_l + f_sos * amp_l
        out["thr_sos"] = thr
        for k in range(ip - 1, -1, -1):
            if v_obs[k] < thr:
                frac = (thr - v_obs[k]) / (v_obs[k + 1] - v_obs[k])
                out["sos"] = (float(t_obs[k] + frac * (t_obs[k + 1] - t_obs[k])), float(t_obs[k + 1] - t_obs[k]))
                break
    if amp_r >= MIN_AMPLITUDE:
        thr = base_r + f_eos * amp_r
        out["thr_eos"] = thr
        for k in range(ip + 1, len(v_obs)):
            if v_obs[k] < thr:
                frac = (v_obs[k - 1] - thr) / (v_obs[k - 1] - v_obs[k])
                out["eos"] = (float(t_obs[k - 1] + frac * (t_obs[k] - t_obs[k - 1])), float(t_obs[k] - t_obs[k - 1]))
                break
    return out


# Method 2: double-logistic fit (Beck form)
def double_logistic(t, vmin, vmax, s_mid, s_rate, e_mid, e_rate):
    return vmin + (vmax - vmin) * (expit(s_rate * (t - s_mid)) + expit(-e_rate * (t - e_mid)) - 1)


def curve_crossings(days, curve, f_sos, f_eos):
    tp = int(np.argmax(curve))
    peak = float(curve[tp])
    base_l, base_r = float(curve[:tp + 1].min()), float(curve[tp:].min())
    sos = eos = None
    if peak - base_l >= MIN_AMPLITUDE:
        thr = base_l + f_sos * (peak - base_l)
        below = np.where(curve[:tp] < thr)[0]
        if below.size:
            k = below[-1]
            sos = float(days[k] + (thr - curve[k]) / (curve[k + 1] - curve[k]) * (days[k + 1] - days[k]))
    if peak - base_r >= MIN_AMPLITUDE:
        thr = base_r + f_eos * (peak - base_r)
        below = np.where(curve[tp + 1:] < thr)[0]
        if below.size:
            k = tp + 1 + below[0]
            eos = float(days[k - 1] + (curve[k - 1] - thr) / (curve[k - 1] - curve[k]) * (days[k] - days[k - 1]))
    return float(days[tp]), sos, eos


def fit_metrics(t_obs, v_obs, seg_start, seg_end, f_sos, f_eos):
    if len(v_obs) < MIN_FIT_OBS:
        return {"note": f"Fit not possible: {len(v_obs)} clear observations (needs {MIN_FIT_OBS})."}
    ip = int(np.argmax(v_obs))
    lower = [-0.3, 0.2, seg_start - 30, 0.01, seg_start - 30, 0.01]
    upper = [0.6, 1.0, seg_end + 30, 1.0, seg_end + 30, 1.0]
    p0 = [float(np.clip(v_obs.min(), -0.29, 0.59)), float(np.clip(v_obs[ip], 0.21, 0.99)),
          float(np.clip(t_obs[ip] - 30, lower[2] + 1, upper[2] - 1)), 0.1,
          float(np.clip(t_obs[ip] + 30, lower[4] + 1, upper[4] - 1)), 0.1]
    try:
        params, _ = curve_fit(double_logistic, t_obs, v_obs, p0=p0, bounds=(lower, upper), maxfev=20000)
    except Exception:
        return {"note": "Fit did not converge."}
    if params[2] >= params[4] or params[1] <= params[0]:
        return {"note": "Fit rejected (no valid rise and fall)."}

    fitted = double_logistic(t_obs, *params)
    ss_res = float(np.sum((v_obs - fitted) ** 2))
    ss_tot = float(np.sum((v_obs - v_obs.mean()) ** 2))
    days = np.arange(seg_start, seg_end + 1, 1.0)
    curve = double_logistic(days, *params)
    pos_t, sos_t, eos_t = curve_crossings(days, curve, f_sos, f_eos)
    return {
        "pos": (pos_t, bracket_window(t_obs, pos_t)),
        "sos": None if sos_t is None else (sos_t, bracket_window(t_obs, sos_t)),
        "eos": None if eos_t is None else (eos_t, bracket_window(t_obs, eos_t)),
        "peak": float(curve.max()),
        "rmse": float(np.sqrt(ss_res / len(v_obs))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "curve": (days, curve),
    }


# Water signal per observation
def open_water_mask(v_obs, ndwi_obs):
    return (np.isfinite(ndwi_obs) & (ndwi_obs > WATER_NDWI_MIN)) | (v_obs < WATER_NDVI_MAX)


def flooded_mask(v_obs, l_obs, open_obs):
    return np.isfinite(l_obs) & (l_obs + WATER_LSWI_MARGIN >= v_obs) & ~open_obs


def water_event(t_obs, w_obs, ref_t):
    if ref_t is None:
        return None
    in_window = w_obs & (t_obs <= ref_t) & (t_obs >= ref_t - WATER_LOOKBACK_DAYS)
    if not in_window.any():
        return None
    idx = int(np.where(in_window)[0][-1])
    window = float(t_obs[idx + 1] - t_obs[idx]) if idx < len(t_obs) - 1 else None
    return float(t_obs[idx]), window


def analyse_segment(t_all, v_all, w_all, seg_start, seg_end, f_sos, f_eos):
    sel = (t_all >= seg_start) & (t_all <= seg_end)
    t_obs, v_obs, w_obs = t_all[sel], v_all[sel], w_all[sel]
    result = {"start": seg_start, "end": seg_end, "qc": season_qc(t_obs, seg_start, seg_end),
              "n_water": int(w_obs.sum())}
    if result["qc"]["n_obs"] == 0:
        return result
    result["threshold"] = threshold_metrics(t_obs, v_obs, f_sos, f_eos)
    result["fit"] = fit_metrics(t_obs, v_obs, seg_start, seg_end, f_sos, f_eos)
    thr = result["threshold"]
    ref = thr["sos"][0] if thr.get("sos") else (thr["pos"][0] if thr.get("pos") else None)
    result["water"] = water_event(t_obs, w_obs, ref)
    return result


def run_phenology(series, start_date, end_date, f_sos, f_eos):
    obs = series.dropna(subset=["NDVI"])
    start_ts = pd.Timestamp(start_date)
    t_all = (pd.to_datetime(obs["date"]) - start_ts).dt.days.to_numpy(dtype=float)
    v_all = obs["NDVI"].to_numpy(dtype=float)
    open_all = open_water_mask(v_all, obs["NDWI"].to_numpy(dtype=float))
    flood_all = flooded_mask(v_all, obs["LSWI"].to_numpy(dtype=float), open_all)
    t_end = float((pd.Timestamp(end_date) - start_ts).days)
    base = {"open_mask": open_all, "flood_mask": flood_all, "segments": [], "split": None, "n_cycles": 0}

    field_label = classify_field(v_all, open_all)
    if field_label is not None:
        return {**base, "field_type": field_label, "is_crop": False}

    split_t = detect_split(t_all, v_all)
    bounds = [(0.0, t_end)] if split_t is None else [(0.0, split_t), (split_t, t_end)]
    segments = [analyse_segment(t_all, v_all, open_all | flood_all, s, e, f_sos, f_eos) for s, e in bounds]
    n_cycles = sum("pos" in seg.get("threshold", {}) for seg in segments)
    return {**base, "segments": segments, "split": split_t, "n_cycles": n_cycles,
            "field_type": CROP_TYPE_LABELS[n_cycles], "is_crop": n_cycles > 0}


def run_analysis(aoi, start, end, max_cloud, f_sos, f_eos, run_sig):
    base = {"sig": run_sig, "label": aoi["label"], "start": start, "end": end,
            "scenes": pd.DataFrame(), "series": pd.DataFrame(), "small_field": False}
    geom = wkt.loads(aoi["wkt"])
    if geom.geom_type != "Point" and collapses_after_buffer(geom):
        st.session_state.results = {**base, "small_field": True}
        return
    try:
        with st.spinner("Searching Sentinel-2 catalogue..."):
            scenes, n_found, capped = search_scenes(aoi["wkt"], start, end, max_cloud)
    except Exception as exc:
        st.error(f"STAC search failed: {exc}")
        return
    if scenes.empty:
        st.session_state.results = {**base, "n_found": n_found, "capped": capped, "failures": 0}
        return
    series, failures = extract_series(scenes, aoi["wkt"], SCL_KEEP_CLASSES)
    pheno = run_phenology(series, start, end, f_sos, f_eos)
    st.session_state.results = {**base, "scenes": scenes, "series": series, "n_found": n_found,
                                "capped": capped, "failures": failures, "pheno": pheno}
    st.session_state.scene_idx = len(scenes)  # latest scene


# Map
def build_map(aoi_geom, features, scene_row):
    # Static base map: identical on every rerun, so the chosen basemap is kept
    m = leafmap.Map(center=list(DEFAULT_CENTER), zoom=DEFAULT_ZOOM,
                    tiles=None, max_zoom=MAP_MAX_ZOOM, draw_control=False, measure_control=False)
    for name, code in GOOGLE_BASEMAPS.items():
        folium.TileLayer(tiles=f"https://mt1.google.com/vt/lyrs={code}&x={{x}}&y={{y}}&z={{z}}", attr="Google",
                         name=name, show=(name == DEFAULT_BASEMAP),
                         max_native_zoom=20, max_zoom=MAP_MAX_ZOOM).add_to(m)

    # Dynamic layers, updated in place by st_folium without remounting the map
    groups = []
    if scene_row is not None:
        fg_scene = folium.FeatureGroup(name="Sentinel-2 scene")
        folium.TileLayer(tiles=scene_row["tile_url"], attr="Sentinel-2",
                         max_native_zoom=15, max_zoom=MAP_MAX_ZOOM).add_to(fg_scene)
        groups.append(fg_scene)
    if features is not None and not features.empty:
        fg_feat = folium.FeatureGroup(name="Uploaded features")
        folium.GeoJson(features.to_json(),
                       tooltip=folium.GeoJsonTooltip(fields=["_label"], labels=False),
                       style_function=lambda _: {"color": "#ffcc00", "weight": 1.5, "fillOpacity": 0.05}).add_to(fg_feat)
        groups.append(fg_feat)
    if aoi_geom is not None:
        fg_aoi = folium.FeatureGroup(name="Selected area")
        if aoi_geom.geom_type == "Point":
            folium.Marker([aoi_geom.y, aoi_geom.x], icon=folium.Icon(color="red")).add_to(fg_aoi)
        else:
            folium.GeoJson(mapping(aoi_geom),
                           style_function=lambda _: {"color": "#ff0000", "weight": 2.5, "fillOpacity": 0}).add_to(fg_aoi)
        groups.append(fg_aoi)
    return m, groups, folium.LayerControl(collapsed=True)


def step_scene(delta, n_scenes):
    st.session_state.scene_idx = min(max(1, st.session_state.scene_idx + delta), n_scenes)


def coord_key(obj):
    return (round(obj["lat"], 6), round(obj["lng"], 6)) if obj else None


# Chart and result tables
def to_date(start_ts, t):
    return start_ts + pd.Timedelta(days=float(t))


def fmt_date(start_ts, t):
    return to_date(start_ts, t).strftime("%d-%m-%Y")


def vline_trace(start_ts, t_values, name, color, dash, y_range, show_legend):
    xs, ys = [], []
    for t in t_values:
        d = to_date(start_ts, t)
        xs += [d, d, None]
        ys += [y_range[0], y_range[1], None]
    return go.Scatter(x=xs, y=ys, mode="lines", name=name, legendgroup=name, showlegend=show_legend,
                      line=dict(color=color, width=1.6, dash=dash), hoverinfo="skip")


def chart_panels(obs, display):
    panels = []
    bounded = [name for name in INDEX_NAMES if name in display and name in BOUNDED_INDICES]
    if bounded:
        panels.append(("Index value", bounded, INDEX_Y_RANGE))
    if "GCVI" in display:
        g_min, g_max = obs["GCVI"].min(), obs["GCVI"].max()
        lo = min(0.0, float(g_min)) if np.isfinite(g_min) else 0.0
        hi = max(1.0, float(g_max) * 1.1) if np.isfinite(g_max) else 1.0
        panels.append(("GCVI", ["GCVI"], (lo, hi)))
    return panels


def phenology_figure(results, display, lines_on):
    start_ts = pd.Timestamp(results["start"])
    pheno = results["pheno"]
    obs = results["series"].dropna(subset=["NDVI"])
    obs_dates = pd.to_datetime(obs["date"])
    panels = chart_panels(obs, display)

    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.06)
    for row, (y_title, names, y_range) in enumerate(panels, start=1):
        for name in names:
            fig.add_trace(go.Scatter(
                x=obs_dates, y=obs[name], mode="lines+markers", name=name,
                marker=dict(size=6, color=INDEX_COLORS[name]), line=dict(color=INDEX_COLORS[name], width=1.5),
                text="<b>" + obs["label"] + f"</b><br>{name}: " + obs[name].round(3).astype(str),
                hoverinfo="text"), row=row, col=1)
        fig.update_yaxes(title_text=y_title, range=list(y_range), showgrid=True, row=row, col=1)

    # Water observations marked on the first index of the top panel
    top_index = panels[0][1][0]
    water_marks = (
        (pheno["open_mask"], f"Open water (NDWI > {WATER_NDWI_MIN} or NDVI < {WATER_NDVI_MAX})", "#0b3d91"),
        (pheno["flood_mask"], f"Flooded / wet (LSWI + {WATER_LSWI_MARGIN} >= NDVI)", "#1f77b4"),
    )
    for mask, name, color in water_marks:
        if mask.any():
            fig.add_trace(go.Scatter(
                x=obs_dates[mask], y=obs[top_index][mask], mode="markers", name=name,
                marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color=color, width=2)),
                hoverinfo="skip"), row=1, col=1)

    thr_lines = {"sos": [], "pos": [], "eos": []}
    fit_lines = {"sos": [], "pos": [], "eos": []}
    water_lines = []
    for seg in pheno["segments"]:
        thr, fit = seg.get("threshold", {}), seg.get("fit", {})
        for key in thr_lines:
            if thr.get(key):
                thr_lines[key].append(thr[key][0])
            if fit.get(key):
                fit_lines[key].append(fit[key][0])
        if fit.get("curve") and "NDVI" in display:
            days, curve = fit["curve"]
            fig.add_trace(go.Scatter(x=[to_date(start_ts, d) for d in days], y=curve, mode="lines",
                                     name="NDVI double-logistic fit", legendgroup="fit",
                                     showlegend=not any(t.name == "NDVI double-logistic fit" for t in fig.data),
                                     line=dict(color="#e67e22", width=2.2), hoverinfo="skip"), row=1, col=1)
        if seg.get("water"):
            water_lines.append(seg["water"][0])

    colors = {"sos": "#8e44ad", "pos": "#c0392b", "eos": "#7f8c8d"}
    event_lines = []
    for key, label in (("sos", "SoS"), ("pos", "PoS"), ("eos", "EoS")):
        event_lines.append((thr_lines[key], f"{label} (threshold)", colors[key], "solid"))
        event_lines.append((fit_lines[key], f"{label} (fit)", colors[key], "dash"))
    event_lines.append((water_lines, "Last water before green-up", "#1f4e79", "dot"))
    if pheno["split"] is not None:
        event_lines.append(([pheno["split"]], "Season split", "#000000", "dashdot"))
    for row, (_, _, y_range) in enumerate(panels, start=1):
        for t_values, name, color, dash in event_lines:
            if t_values and name in lines_on:
                fig.add_trace(vline_trace(start_ts, t_values, name, color, dash, y_range, row == 1), row=row, col=1)

    fig.update_xaxes(showgrid=True, range=[start_ts, pd.Timestamp(results["end"])])
    fig.update_xaxes(title_text="Date", row=len(panels), col=1)
    fig.update_layout(
        title=f"<b>Sentinel-2 Index Profile</b><br><sub>{results['label']}</sub>",
        hovermode="closest", plot_bgcolor="#f8f9fa", height=MAP_HEIGHT,
        margin=dict(l=50, r=20, t=70, b=40),
        legend=dict(orientation="h", yanchor="top", y=-0.12, font=dict(size=10)),
    )
    return fig


def metric_rows(method, start_ts):
    rows = []
    for key, label in (("sos", "SoS"), ("pos", "PoS"), ("eos", "EoS")):
        value = method.get(key)
        if value is None:
            rows.append([label, "Not detected", "", FLAG_NOT_RELIABLE])
        else:
            window = value[1]
            rows.append([label, fmt_date(start_ts, value[0]), "" if window is None else f"{window:.0f}",
                         window_flag(window)])
    sos, eos = method.get("sos"), method.get("eos")
    if sos and eos:
        lgp_window = None if sos[1] is None or eos[1] is None else sos[1] + eos[1]
        rows.append(["LGP", f"{eos[0] - sos[0]:.0f} days", "" if lgp_window is None else f"{lgp_window:.0f}",
                     worst_flag(window_flag(sos[1]), window_flag(eos[1]))])
    else:
        rows.append(["LGP", "Not available", "", FLAG_NOT_RELIABLE])
    return pd.DataFrame(rows, columns=["Metric", "Date / Value", "Window (days)", "Flag"])


def show_table(df):
    df = df.drop(columns=["Window (days)"])
    styled = df.style.map(lambda v: f"color: {FLAG_COLORS[v]}; font-weight: 600;" if v in FLAG_COLORS else "",
                          subset=["Flag"])
    st.dataframe(styled, hide_index=True)


def show_water(seg, start_ts):
    st.markdown("**Water signal**")
    event = seg.get("water")
    if event is None:
        st.info(f"Water observed on {seg['n_water']} date(s), none within "
                f"{WATER_LOOKBACK_DAYS} days before green-up.")
        return
    flag = window_flag(event[1])
    st.markdown(f"Last water date before green-up: **{fmt_date(start_ts, event[0])}**<br>"
                f"Water dates in season: {seg['n_water']}<br>"
                f"Flag: <b style='color:{FLAG_COLORS[flag]}'>{flag}</b>", unsafe_allow_html=True)


def show_field_summary(pheno):
    color = "#1e8449" if pheno["is_crop"] else "#1f3b57"
    st.markdown(f"<div class='crop-type'>Detected: <span style='color:{color}'>{pheno['field_type']}</span></div>",
                unsafe_allow_html=True)


def show_segment(seg, idx, n_segments, start_ts):
    title = "Season" if n_segments == 1 else f"Season {idx + 1}"
    st.markdown(f"<div class='season-head'>{title}: {fmt_date(start_ts, seg['start'])} to "
                f"{fmt_date(start_ts, seg['end'])}</div>", unsafe_allow_html=True)
    qc = seg["qc"]
    gap_txt = "N/A" if qc["max_gap"] is None else f"{qc['max_gap']:.0f} days"
    edge_txt = ("" if qc["start_gap"] is None else
                f" | Gap at start: {qc['start_gap']:.0f} d | Gap at end: {qc['end_gap']:.0f} d")
    status_color = {"Valid": "#1e8449", "Unreliable": "#d68910", "Cloud covered": "#c0392b"}[qc["status"]]
    st.markdown(f"Cloud gap check: <b style='color:{status_color}'>{qc['status']}</b> | "
                f"Clear observations: {qc['n_obs']} | Longest gap: {gap_txt}{edge_txt}", unsafe_allow_html=True)
    if qc["n_obs"] == 0:
        st.error("No clear observations in this season. Phenology cannot be derived.")
        return

    # Water column only when water was observed in this season
    has_water = seg["n_water"] > 0
    cols = st.columns([5, 5, 3]) if has_water else st.columns(2)
    with cols[0]:
        st.markdown("**Method 1: Amplitude threshold (NDVI)**")
        thr = seg["threshold"]
        if "note" in thr:
            st.info(thr["note"])
        else:
            show_table(metric_rows(thr, start_ts))
    with cols[1]:
        st.markdown("**Method 2: Double-logistic fit (NDVI)**")
        fit = seg["fit"]
        if "note" in fit:
            st.info(fit["note"])
        else:
            show_table(metric_rows(fit, start_ts))
            st.caption(f"Fit quality: RMSE {fit['rmse']:.3f} | R² {fit['r2']:.2f}")
    if has_water:
        with cols[2]:
            show_water(seg, start_ts)


# Main workflow
st.set_page_config(page_title=APP_TITLE, layout="wide")
init_state()
login_gate()
st.markdown(MAIN_CSS, unsafe_allow_html=True)

today = date.today()
gdf = None
label_col = ROW_NUMBER_LABEL
with st.sidebar:
    if USE_AUTH:
        st.button("Log out", on_click=logout)
    st.subheader("Location")
    mode = st.selectbox("Location method", LOCATION_MODES, key="loc_mode")

    if mode == "Click on map":
        st.caption("Click anywhere on the map to place a point.")

    elif mode == "Enter coordinates":
        lat_in = st.number_input("Latitude", -90.0, 90.0, DEFAULT_CENTER[0], format="%.6f")
        lon_in = st.number_input("Longitude", -180.0, 180.0, DEFAULT_CENTER[1], format="%.6f")
        if st.button("Set location"):
            set_aoi(Point(lon_in, lat_in), f"Point {lat_in:.5f}, {lon_in:.5f}")

    else:
        uploaded = st.file_uploader("GeoJSON, GPKG or zipped SHP", type=["geojson", "json", "gpkg", "zip"])
        if uploaded is not None and uploaded.size > MAX_UPLOAD_MB * 1024 ** 2:
            st.error(f"File is larger than the {MAX_UPLOAD_MB} MB limit.")
        elif uploaded is not None:
            file_bytes = uploaded.getvalue()
            layer, total = None, 0
            try:
                if uploaded.name.lower().endswith(".gpkg"):
                    layers = list_gpkg_layers(file_bytes)
                    layer = st.selectbox("Layer", layers) if len(layers) > 1 else layers[0]
                gdf, total = load_vector(file_bytes, uploaded.name, layer)
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
                gdf = None

            if gdf is not None and gdf.empty:
                st.error("No point or polygon features found.")
                gdf = None
            if gdf is not None:
                if total > MAX_UPLOAD_FEATURES:
                    st.warning(f"File has {total} features. Only the first {MAX_UPLOAD_FEATURES} are loaded.")
                attr_cols = [col for col in gdf.columns if col != gdf.geometry.name]
                label_col = st.selectbox("Label field", [ROW_NUMBER_LABEL] + attr_cols)
                options = [None] + list(range(len(gdf)))
                if st.session_state.pending_feature is not None:
                    st.session_state.feature_idx = st.session_state.pending_feature
                    st.session_state.pending_feature = None
                if st.session_state.get("feature_idx") not in options:
                    st.session_state.feature_idx = None
                feature_idx = st.selectbox(
                    "Feature (or click it on the map)", options, key="feature_idx",
                    format_func=lambda i: "Select a feature" if i is None else feature_label(gdf, i, label_col),
                )
                if feature_idx is not None:
                    geom = gdf.geometry.iloc[feature_idx]
                    feat_area = area_km2(geom)
                    sig = (uploaded.name, len(file_bytes), layer, feature_idx)
                    if feat_area > MAX_POLYGON_AREA_KM2:
                        st.error(f"Feature area {feat_area:.2f} km² exceeds the {MAX_POLYGON_AREA_KM2} km² limit.")
                    elif sig != st.session_state.feature_sig:
                        st.session_state.feature_sig = sig
                        set_aoi(geom, feature_label(gdf, feature_idx, label_col))

    st.subheader("Analysis period")
    start_date = st.date_input("Start date", value=today - timedelta(days=DEFAULT_LOOKBACK_DAYS), max_value=today)
    end_date = st.date_input("End date", value=today, max_value=today)
    dates_ok = start_date < end_date
    if not dates_ok:
        st.error("Start date must be before end date.")
    elif (end_date - start_date).days > LONG_RANGE_WARN_DAYS:
        st.warning("Long period selected: extraction is slower and at most two crop cycles are detected.")
    max_cloud = st.slider("Max scene cloud cover (%)", 0, 100, DEFAULT_MAX_CLOUD)

    f_sos, f_eos = DEFAULT_SOS_FRACTION, DEFAULT_EOS_FRACTION

    aoi = st.session_state.aoi
    run_clicked = st.button("Run analysis", type="primary", disabled=(aoi is None or not dates_ok))
    st.button("Clear selection", on_click=clear_selection)

st.markdown(f"<div class='app-title'>{APP_TITLE}</div>", unsafe_allow_html=True)

aoi = st.session_state.aoi
aoi_geom = wkt.loads(aoi["wkt"]) if aoi else None
current_sig = (aoi["wkt"] if aoi else None, str(start_date), str(end_date), max_cloud, f_sos, f_eos)
if run_clicked and aoi is not None and dates_ok:
    run_analysis(aoi, str(start_date), str(end_date), max_cloud, f_sos, f_eos, current_sig)

results = st.session_state.results
col_map, col_chart = st.columns([1, 1], gap="small")

with col_map:
    map_box = st.container()
    ctrl_box = st.container()
    scene_row = None
    if results is not None and not results["scenes"].empty:
        scenes = results["scenes"]
        n_scenes = len(scenes)
        if "scene_idx" not in st.session_state:
            st.session_state.scene_idx = n_scenes
        st.session_state.scene_idx = min(max(1, st.session_state.scene_idx), n_scenes)
        with ctrl_box:
            c_prev, c_slider, c_next = st.columns([1, 6, 1])
            c_prev.button("Prev", on_click=step_scene, args=(-1, n_scenes))
            if n_scenes > 1:
                c_slider.select_slider("Scene", options=list(range(1, n_scenes + 1)), key="scene_idx",
                                       format_func=lambda i: scenes.at[i - 1, "date"],
                                       label_visibility="collapsed")
            c_next.button("Next", on_click=step_scene, args=(1, n_scenes))
            scene_row = scenes.iloc[st.session_state.scene_idx - 1]
            st.caption(f"Showing: {scene_row['label']}")
    if aoi_geom is not None and aoi_geom.geom_type != "Point":
        ctrl_box.caption(f"Inward buffer: {BUFFER_M} m applied")

    features = None
    if mode == "Upload file" and gdf is not None:
        features = gdf[[gdf.geometry.name]].assign(
            _label=[feature_label(gdf, i, label_col) for i in range(len(gdf))])

    with map_box:
        fmap, map_groups, map_control = build_map(aoi_geom, features, scene_row)
        map_out = st_folium(
            fmap, key="main_map", height=MAP_HEIGHT, use_container_width=True,
            center=list(st.session_state.view_center), zoom=st.session_state.view_zoom,
            feature_group_to_add=map_groups, layer_control=map_control,
            returned_objects=["last_clicked", "last_object_clicked", "zoom"],
        ) or {}

    # Remember the current zoom level so a click keeps it
    current_zoom = int(map_out["zoom"]) if map_out.get("zoom") is not None else st.session_state.view_zoom

    click_key = coord_key(map_out.get("last_clicked"))
    obj_key = coord_key(map_out.get("last_object_clicked"))
    new_click = click_key if click_key and click_key != st.session_state.last_click else None
    new_obj = obj_key if obj_key and obj_key != st.session_state.last_obj_click else None
    st.session_state.last_click = click_key or st.session_state.last_click
    st.session_state.last_obj_click = obj_key or st.session_state.last_obj_click

    if mode == "Click on map" and new_click:
        set_aoi(Point(new_click[1], new_click[0]), f"Point {new_click[0]:.5f}, {new_click[1]:.5f}",
                move_view=False)
        st.session_state.view_center = new_click
        st.session_state.view_zoom = current_zoom
        st.rerun()
    elif mode == "Upload file" and gdf is not None and (new_obj or new_click):
        pick_lat, pick_lng = new_obj or new_click
        picked = find_feature(gdf, pick_lat, pick_lng)
        if picked is not None and picked != st.session_state.get("feature_idx"):
            st.session_state.pending_feature = picked
            st.rerun()

with col_chart:
    if results is None:
        if aoi is None:
            st.info("Choose a location method in the left panel, select a location, then click Run analysis.")
        else:
            st.info(f"Selected: {aoi['label']}. Click Run analysis in the left panel to start.")
    else:
        if results["sig"] != current_sig:
            st.warning("Inputs have changed since this result. Click Run analysis to update.")
        if results["small_field"]:
            st.error(f"Field excluded: polygon is too small after the {BUFFER_M} m inward buffer.")
        elif results["series"].empty:
            st.warning("No imagery found for this location and date range.")
        else:
            if results["capped"]:
                st.warning(f"Scene limit of {MAX_SCENES} reached. Only the latest scenes were used.")
            if results["failures"]:
                st.warning(f"{results['failures']} scene(s) could not be read (error or timeout). "
                           "Run again to retry them.")
            show_field_summary(results["pheno"])
            st.markdown("**Parameters**")
            p_cols = st.columns(len(INDEX_NAMES))
            display = [name for name, col in zip(INDEX_NAMES, p_cols)
                       if col.checkbox(name, value=name in DEFAULT_DISPLAY, key=f"show_{name}")]
            st.markdown("**Event lines**")
            l_cols = st.columns(EVENT_LINE_COLS)
            lines_on = [name for i, name in enumerate(EVENT_LINE_NAMES)
                        if l_cols[i % EVENT_LINE_COLS].checkbox(name, value=True, key=f"line_{name}")]
            if not display:
                st.info("Select at least one parameter above the chart.")
            elif results["series"]["NDVI"].notna().sum() == 0:
                st.warning("No clear observations found for this location and date range.")
            else:
                st.plotly_chart(phenology_figure(results, display, lines_on),
                                config={"scrollZoom": True, "displayModeBar": True})
            n_clear = int(results["series"]["NDVI"].notna().sum())
            n_open = int(results["pheno"]["open_mask"].sum())
            n_flood = int(results["pheno"]["flood_mask"].sum())
            water_txt = (f" | {n_open} open water | {n_flood} flooded / wet observations"
                         if n_open or n_flood else "")
            st.caption(f"{results['n_found']} scenes found | {len(results['series'])} unique dates | "
                       f"{n_clear} clear observations{water_txt}")

if results is not None and "pheno" in results:
    start_ts = pd.Timestamp(results["start"])
    pheno = results["pheno"]
    segments = pheno["segments"]
    if not segments:
        st.info(f"Phenology not derived: field classified as {pheno['field_type']}.")
    for i, seg in enumerate(segments):
        show_segment(seg, i, len(segments), start_ts)
    st.caption(f"Flags: Reliable = cloud-free images within {RELIABLE_WINDOW_DAYS} days around the date | "
               f"Uncertain = up to {MAX_WINDOW_DAYS} days | Not reliable = larger cloud gap around the date.")