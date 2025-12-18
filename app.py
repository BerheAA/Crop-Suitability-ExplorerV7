import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import altair as alt
from pathlib import Path

st.set_page_config(page_title="Ethiopia Crop Suitability Explorer", layout="wide")
ROOT = Path(__file__).parent  # CSVs live next to app.py

def find_rain_yield():
    candidates = [
        "rainfall_chirps_mean_1990_2020_crop_yield.csv",
        "rainfall_with_chirps_mean_1990_2020_&_crop_yield.csv",
    ]
    for c in candidates:
        p = ROOT / c
        if p.exists():
            return p
    for p in ROOT.glob("*.csv"):
        try:
            df = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        cols = set(df.columns)
        if "mean_rain_mm" in cols and any(col.endswith("_a") for col in cols):
            return p
    return None

def find_et():
    candidates = [
        "gleam_total_et_apr_sep_1990_2020.csv",
        "climate_with_GLEAM_ET_apr_sep.csv",
    ]
    for c in candidates:
        p = ROOT / c
        if p.exists():
            return p
    for p in ROOT.glob("*.csv"):
        try:
            df = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        if "point_id" in cols and any(("mean_et" in c) or ("et" in c and "apr" in c) for c in cols):
            return p
    return None

def find_temp():
    candidates = [
        "era5land_t2m_apr_sep_by_point.csv",
        "ERA5Land_T2M_AprSep_seasonal_mean_by_point.csv",
    ]
    for c in candidates:
        p = ROOT / c
        if p.exists():
            return p
    for p in ROOT.glob("*.csv"):
        try:
            df = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        cols = [c.lower() for c in df.columns]
        if "point_id" in cols and any(("t2m" in c) or ("temp" in c) for c in cols):
            return p
    return None

RAIN_YIELD = find_rain_yield()
ET_FILE    = find_et()
TEMP_FILE  = find_temp()

CROP_PARAMS = {
    "maiz_a": {"label":"Maize",   "tmin":10, "topt":24, "tmax":35},
    "whea_a": {"label":"Wheat",   "tmin":2,  "topt":16, "tmax":28},
    "barl_a": {"label":"Barley",  "tmin":2,  "topt":15, "tmax":26},
    "sorg_a": {"label":"Sorghum", "tmin":12, "topt":27, "tmax":38},
    "soyb_a": {"label":"Soybean",   "tmin":10, "topt":25, "tmax":35},
    "grou_a": {"label":"Groundnut", "tmin":12, "topt":26, "tmax":36},
    "bean_a": {"label":"Beans",     "tmin":8,  "topt":22, "tmax":32},
}
CEREALS = ["maiz_a","whea_a","barl_a","sorg_a"]
LEGUMES = ["soyb_a","grou_a","bean_a"]

def tri(x,a,b,c):
    if pd.isna(x) or x<=a or x>=c: return 0.0
    if x==b: return 1.0
    return (x-a)/(b-a) if x<b else (c-x)/(c-b)

def moisture_score(mi, ai):
    if pd.isna(mi) or pd.isna(ai): return np.nan
    mi_s = np.clip((mi + 200)/400, 0, 1)
    ai_s = np.clip((ai - 0.6)/0.6, 0, 1)
    return 0.5*mi_s + 0.5*ai_s

def thermal_zone(T):
    if pd.isna(T): return "unknown"
    if T < 15: return "cool"
    if T < 20: return "temperate"
    if T < 25: return "warm"
    return "hot"

def moisture_zone(AI):
    if pd.isna(AI): return "unknown"
    if AI < 0.6: return "arid"
    if AI < 0.9: return "semi_arid"
    if AI < 1.2: return "sub_humid"
    return "humid"

def default_thresholds():
    return (0.75, 0.50, 0.25)

def classify(score, thr):
    if pd.isna(score): return "No data"
    hi, md, lo = thr
    if score >= hi: return "High"
    if score >= md: return "Moderate"
    if score >= lo: return "Low"
    return "Unsuitable"

def yield_band(y):
    if pd.isna(y) or y <= 0: return "not_planted"
    if y < 500:  return "failure"
    if y < 1500: return "low"
    if y < 3000: return "moderate"
    return "high"

def extension_summary(aez, crop_label, suit_class):
    thermo, moist = (aez.split("__") + ["unknown","unknown"])[:2]
    if suit_class == "High":
        return f"{crop_label}: recommended for {thermo}/{moist} (Apr–Sep). Promote improved seed, timely planting, and legume rotations for fertility."
    if suit_class == "Moderate":
        return f"{crop_label}: feasible but with risk in {thermo}/{moist}. Emphasize planting date, moisture conservation, adapted varieties, and rotation with legumes."
    if suit_class == "Low":
        return f"{crop_label}: marginal in {thermo}/{moist}. Recommend drought/heat tolerant varieties, soil-water conservation, and diversification."
    if suit_class == "Unsuitable":
        return f"{crop_label}: not recommended in {thermo}/{moist} for Apr–Sep under typical rainfed farmer management. Consider alternatives or irrigation."
    return "Insufficient data for a recommendation."

@st.cache_data(show_spinner=False)
def load_inputs(rain_path, et_path, temp_path):
    rain = pd.read_csv(rain_path)
    et   = pd.read_csv(et_path)
    temp = pd.read_csv(temp_path)

    temp_clim = (temp.groupby("point_id", as_index=False)["T2M_AprSep_mean_C"]
                 .mean()
                 .rename(columns={"T2M_AprSep_mean_C":"T2M_AprSep_mean_C_1990_2020"}))

    base = (rain
            .merge(et[["point_id","mean_ET_apr_sep_mm_1990_2020"]], on="point_id", how="left")
            .merge(temp_clim, on="point_id", how="left"))

    base["Rain_AprSep_mm"] = base["mean_rain_mm"]
    base["ET_AprSep_mm"]   = base["mean_ET_apr_sep_mm_1990_2020"]  # TOTAL ET (GLEAM E)
    return base

def compute(base, rain_delta_pct=0.0, temp_delta_c=0.0):
    df = base.copy()
    df["Rain_AprSep_mm_scn"] = df["Rain_AprSep_mm"] * (1.0 + rain_delta_pct/100.0)
    df["T2M_scn_C"] = df["T2M_AprSep_mean_C_1990_2020"] + temp_delta_c
    df["MI_RainMinusET_mm_scn"] = df["Rain_AprSep_mm_scn"] - df["ET_AprSep_mm"]
    df["AI_RainOverET_scn"] = df["Rain_AprSep_mm_scn"] / df["ET_AprSep_mm"]
    df["AEZ"] = df["T2M_scn_C"].apply(thermal_zone) + "__" + df["AI_RainOverET_scn"].apply(moisture_zone)

    yield_cols = [c for c in CROP_PARAMS if c in df.columns]
    p95 = {c: (np.nanpercentile(df.loc[df[c]>0, c], 95) if (df[c]>0).any() else np.nan) for c in yield_cols}

    def yscore(y, crop):
        if pd.isna(y) or y == 0:
            return np.nan
        denom = p95.get(crop, np.nan)
        if pd.isna(denom) or denom <= 0:
            return np.nan
        s = float(np.clip(y/denom, 0, 1))
        if 0 < y < 500:
            s *= 0.5
        return s

    moist_s = np.array([moisture_score(mi, ai) for mi, ai in zip(df["MI_RainMinusET_mm_scn"], df["AI_RainOverET_scn"])], dtype=float)
    T = df["T2M_scn_C"].to_numpy()

    leg_scores = []
    for leg in LEGUMES:
        p = CROP_PARAMS[leg]
        t_s = np.array([tri(x, p["tmin"], p["topt"], p["tmax"]) for x in T], dtype=float)
        leg_scores.append(0.5*t_s + 0.5*moist_s)
    rotation_possible = (np.nanmax(np.vstack(leg_scores), axis=0) >= 0.6)

    out = []
    for crop, p in CROP_PARAMS.items():
        t_s = np.array([tri(x, p["tmin"], p["topt"], p["tmax"]) for x in T], dtype=float)
        m_s = moist_s.copy()
        clim = 0.5*t_s + 0.5*m_s
        if crop in yield_cols:
            y = df[crop].to_numpy()
            y_s = np.array([yscore(v, crop) for v in y], dtype=float)
            final = np.where(np.isnan(y_s), clim, 0.4*t_s + 0.4*m_s + 0.2*y_s)
        else:
            y_s = np.full(len(df), np.nan, dtype=float)
            final = clim

        systems = [("crop_only", final)]
        if crop in CEREALS:
            final_rot = np.clip(final + rotation_possible.astype(float)*0.05, 0, 1)
            systems = [("cereal_only", final), ("cereal_plus_legume_rotation", final_rot)]

        for system, sc in systems:
            tmp = df[["point_id","x","lon","lat","name_adm1","name_adm2","AEZ"]].copy()
            tmp["crop"] = crop
            tmp["crop_label"] = p["label"]
            tmp["system"] = system
            tmp["thermal_suitability_0_1"] = t_s
            tmp["moisture_suitability_0_1"] = m_s
            tmp["yield_scaled_0_1"] = (np.nan if crop not in df.columns else np.nan)  # placeholder for brevity
            tmp["yield_kg_ha"] = df[crop] if crop in df.columns else np.nan
            tmp["Rain_AprSep_mm_scn"] = df["Rain_AprSep_mm_scn"]
            tmp["ET_AprSep_mm"] = df["ET_AprSep_mm"]
            tmp["MI_RainMinusET_mm_scn"] = df["MI_RainMinusET_mm_scn"]
            tmp["T2M_scn_C"] = df["T2M_scn_C"]
            tmp["suitability_score_0_1"] = sc
            tmp["suitability_class_AEZ"] = pd.cut(sc, bins=[-1,0.25,0.5,0.75,2], labels=["Unsuitable","Low","Moderate","High"]).astype(str)
            out.append(tmp)

    return df, pd.concat(out, ignore_index=True), rotation_possible

def best_crop(suit, system_choice):
    sub = suit[suit["system"] == system_choice].copy()
    sub = sub.sort_values(["point_id","suitability_score_0_1"], ascending=[True, False])
    return sub.groupby("point_id", as_index=False).first()

st.title("🇪🇹 Ethiopia Crop Suitability Explorer")
st.caption("Apr–Sep climate (1990–2020 means). CSVs should be next to app.py. ET uses GLEAM total ET (E = evaporation + transpiration).")

if RAIN_YIELD is None or ET_FILE is None or TEMP_FILE is None:
    st.error("Missing input file(s) next to app.py.")
    st.write("CSV files found in repo root:", [p.name for p in sorted(ROOT.glob('*.csv'))])
    st.stop()

base = load_inputs(RAIN_YIELD, ET_FILE, TEMP_FILE)

with st.sidebar:
    st.header("Scenario sliders")
    rain_delta = st.slider("Rainfall change (Apr–Sep) %", -30, 30, 0, 1)
    temp_delta = st.slider("Temperature change (Apr–Sep) °C", -3.0, 3.0, 0.0, 0.1)
    st.divider()
    st.header("Map view")
    crop_sel = st.selectbox("Crop view", ["Best crop per location"] + [CROP_PARAMS[k]["label"] for k in CROP_PARAMS.keys()], index=0)
    system_sel = st.selectbox("System", ["cereal_only","cereal_plus_legume_rotation","crop_only"], index=0)

df_scn, suit, rotation_possible = compute(base, rain_delta, temp_delta)

if crop_sel == "Best crop per location":
    map_df = best_crop(suit, system_sel).copy()
    map_df["map_label"] = map_df["crop_label"] + " (" + map_df["suitability_class_AEZ"] + ")"
else:
    crop_code = [k for k,v in CROP_PARAMS.items() if v["label"] == crop_sel][0]
    map_df = suit[(suit["crop"]==crop_code) & (suit["system"]==system_sel)].copy()
    map_df["map_label"] = map_df["crop_label"] + " (" + map_df["suitability_class_AEZ"] + ")"

vv = map_df["suitability_score_0_1"].fillna(0).clip(0,1).to_numpy()
map_df["r"]=(255*(1-vv)).astype(int); map_df["g"]=(255*vv).astype(int); map_df["b"]=60

layer = pdk.Layer(
    "ScatterplotLayer",
    data=map_df,
    get_position='[lon, lat]',
    get_radius=4000,
    pickable=True,
    auto_highlight=True,
    get_fill_color='[r, g, b, 160]',
)
view_state = pdk.ViewState(
    latitude=float(map_df["lat"].mean()) if len(map_df) else 9.0,
    longitude=float(map_df["lon"].mean()) if len(map_df) else 39.5,
    zoom=5.0,
)
tooltip = {"html": "<b>{map_label}</b><br/>Score: {suitability_score_0_1}<br/>T: {T2M_scn_C} °C<br/>Rain: {Rain_AprSep_mm_scn} mm<br/>ET: {ET_AprSep_mm} mm", "style": {"backgroundColor": "white", "color": "black"}}
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip), use_container_width=True)

st.write(f"Rotation-feasible locations (≥1 legume climate-suitable): {float(np.mean(rotation_possible)):.1%}")
