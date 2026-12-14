import os
import sqlite3
import zipfile
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyproj
import streamlit as st
from shapely import ops, wkb
from shapely.geometry import Point, mapping, GeometryCollection

# Detect Plotly version capabilities for map traces
if hasattr(go, "Scattermap"):
    ScatterMapTrace = go.Scattermap
    ChoroplethMapTrace = go.Choroplethmap
    MAP_DICT_KEY = "map"
else:
    ScatterMapTrace = go.Scattermapbox
    ChoroplethMapTrace = go.Choroplethmapbox
    MAP_DICT_KEY = "mapbox"

# ---------------------------------------------------------
# Code-Level Data Source & Site Selection Configuration
# ---------------------------------------------------------
# Switch prediction CSV source here in code:
# ACTIVE_PRED_FILE = "compiled_site_adaptive_predictions_with_risk_levels.csv"
ACTIVE_PRED_FILE = "demo_data_v3.csv"
# ACTIVE_PRED_FILE = "compiled_site_adaptive_predictions_with_risk_levels - voting_method.csv"

INITIAL_SITE = "River_Thames_Farmoor"

DEFAULT_RIVER_BUFFER_M = 1800
DEFAULT_FALLBACK_BUFFER_M = 4000

# Per-site buffer radius overrides in meters (OSGB)
# Use a smaller value (e.g., 400 - 700) for short/small catchments so they follow the river shape
SITE_BUFFER_OVERRIDES = {
    "SurfaceWater_LOUTH_CANAL_INPUT_TO_COVENHAM_RESERVOIR": 1000,
}

ENABLE_CUSTOM_SITE_FILTER = True #False

"""
SITES_TO_DISPLAY = [
    "River_Blackwater_Langford",
    "River_Bure_Belaugh",
    "River_Chelmer_Langford",
    "River_Dee_Invercannie",
    "River_Derwent_Elvington_2",
    "River_Derwent_Wressle",
    "River_Deveron_TurriffMuiresk",
    "River_Esk_Whitby",
    "River_Great_Ouse_Bedford",
    "River_Hull_Driffield",
    "River_Itchen_Otterbourne",
    "River_Lee_Girling",
    "River_Lee_NewGauge",
    "River_Nar_Marham",
    "River_Ouse_York",
    "River_Rother_Hardham",
    "River_Rother_Robertsbridge",
    #"River_Severn_Shelton",
    #"River_Severn_TrimpleyWTW",
    "River_Stour_Langham",
    "River_Tay_Perth",
    "River_Test_Testwood",
    "River_Thames_Datchet",
    "River_Thames_Farmoor",
    "River_Thames_Laleham",
    "River_Thames_Walton",
    "River_Tillingbourne_Shalford",
    "River_Ugie_Forehill",
    "River_Waveney",
    "River_Wear_Lumley",
    "River_Wensum_Costessey",
    "River_Wensum_Heigham",
    "River_Wey_Shalford",
    "River_Wissey_StokeFerry",
    "SurfaceWater_LOUTH_CANAL_INPUT_TO_COVENHAM_RESERVOIR",
    ]
"""

SITES_TO_DISPLAY = [
    "River_Deveron_TurriffMuiresk",
    "River_Ugie_Forehill",
    "River_Deveron_CairnfordBridgeHuntly",
    "Allt_a_Choire_Burn_Tomnavoulin",
    "River_Dee_Invercannie",
    "River_Tay_Perth",
    "River_Wear_Lumley",
    "River_Gelt",
    "River_Eden",
    "River_Duddon",
    "River_Dee_3",
    "River_Dee_2",
    "River_Esk_Whitby",
    "River_Ure_Masham",
    "River_Ouse_York",
    "River_Hull_Driffield",
    "River_Derwent_Elvington_2",
    "River_Derwent_Wressle",
    "Afon_Ddu_BrynCowlyd",
    "River_Dee_1",
    "River_Teifi_Llechryd",
    "River_Severn_Shelton",
    #"River_Severn_TrimpleyWTW",
    "River_Bure_Belaugh",
    "River_Wensum_Costessey",
    "River_Nar_Marham",
    "River_Wensum_Heigham",
    "River_Wissey_StokeFerry",
    "River_Waveney",
    "River_Great_Ouse_GrafhamSystem",
    "River_Great_Ouse_Bedford",
    "River_Stour_Langham",
    "River_Blackwater_Langford",
    "River_Lee_NewGauge",
    "River_Chelmer_Langford",
    "River_Lee_Girling",
    "River_Cherwell_Grimsbury",
    "River_Great_Ouse_Foxcote",
    "River_Thames_Farmoor",
    "River_Thames_Datchet",
    "River_Thames_HytheEnd",
    "River_Thames_Walton",
    "River_Thames_Laleham",
    "RIver_Kennet_Fobney",
    "River_Tillingbourne_Shalford",
    "River_Wey_Shalford",
    "River_Rother_Robertsbridge",
    "River_Itchen_Otterbourne",
    "River_Rother_Hardham",
    "River_Test_Testwood",
    "River_Exe_AllersWTW",
    "RIver_Dart_Littlehempston",
    ]


CUSTOM_SITE_LIST = SITES_TO_DISPLAY if ENABLE_CUSTOM_SITE_FILTER else None

# ---------------------------------------------------------
# 1. UI Password Guard
# ---------------------------------------------------------
def check_password():
    if "password_correct" not in st.session_state:
        st.session_state["password_correct"] = False

    if not st.session_state["password_correct"]:
        st.title("🔒 UK Water Intake Risk Portal")
        st.subheader("Restricted Access")

        entered_password = st.text_input(
            "Enter Access Password:", type="password"
        )
        if st.button("Log In"):
            correct_password = st.secrets.get("APP_PASSWORD", "demo123")
            if entered_password == correct_password:
                st.session_state["password_correct"] = True
                st.rerun()
            else:
                st.error("Incorrect password. Access denied.")
        return False
    return True


if not check_password():
    st.stop()

# ---------------------------------------------------------
# 2. Page Configuration & Coordinate Transformer
# ---------------------------------------------------------
st.set_page_config(
    page_title="UK Cryptosporidium Risk Map",
    layout="wide",
    initial_sidebar_state="expanded",
)

transformer = pyproj.Transformer.from_crs(
    "EPSG:27700", "EPSG:4326", always_xy=True
)

# ---------------------------------------------------------
# 3. Secure Data Loading & Helper Functions
# ---------------------------------------------------------
@st.cache_data
def load_and_prepare_data(pred_url):
    meta_url = st.secrets.get("META_DATA_URL", "zs_combined_(all)_REORDERED.csv")

    try:
        meta_df = pd.read_csv(meta_url)
        pred_df = pd.read_csv(pred_url)
    except Exception as e:
        st.error(
            f"⚠️ Failed to load CSV data ({pred_url}). Please check file paths or Streamlit Secrets. Details: {e}"
        )
        st.stop()

    meta_df["lon"], meta_df["lat"] = transformer.transform(
        meta_df["Eastings"].values, meta_df["Northings"].values
    )

    pred_df["predicted_risk_level"] = pred_df["predicted_risk_level"].fillna(
        "No Data"
    )
    if "observed_risk_level" in pred_df.columns:
        pred_df["observed_risk_level"] = pred_df["observed_risk_level"].fillna(
            "No Data"
        )

    merged_df = pd.merge(
        pred_df,
        meta_df[["Site", "Site_No", "Region", "Eastings", "Northings", "lat", "lon"]],
        on="Site",
        how="left",
    )

    return merged_df


def parse_gpkg_geom(blob):
    """Parses binary GeoPackage BLOB into Shapely geometry."""
    if blob is None:
        return None
    try:
        flags = blob[3]
        envelope_type = (flags >> 1) & 0x07
        env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
        header_len = 8 + env_sizes.get(envelope_type, 0)
        return wkb.loads(blob[header_len:])
    except Exception:
        return None


def normalize_name(s):
    """Normalizes site names for case- and symbol-insensitive matching."""
    return str(s).lower().replace(" ", "_").replace("-", "_")


@st.cache_data
def get_source_dashboard_image(site_name, zip_path="dashboard_v4_simple_basemap.zip"):
    """Extracts source_dashboard.png bytes for the selected site from the ZIP archive."""
    if not os.path.exists(zip_path):
        return None

    norm_target = normalize_name(site_name)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            available = {}
            for member in zf.namelist():
                if member.endswith("source_dashboard.png"):
                    parts = member.strip("/").split("/")
                    if len(parts) >= 2:
                        available[normalize_name(parts[-2])] = member

            if norm_target in available:
                return zf.read(available[norm_target])

            # Prefix fallback (e.g. SurfaceWater_LOUTH_CANAL_INPUT_*)
            for folder_norm, member in available.items():
                if norm_target.startswith("surfacewater_louth_canal_input") and folder_norm.startswith("surfacewater_louth_canal_input"):
                    return zf.read(member)
    except Exception as e:
        st.warning(f"Could not read source dashboard archive: {e}")

    return None


@st.cache_data
def load_catchment_polygons_from_coords(sites_tuples):
    """Memory-efficient generation of catchment polygons with per-site buffer support."""
    features_by_site = {}

    site_dict = {}
    for s_name, e_val, n_val, custom_buf in sites_tuples:
        norm_s = normalize_name(s_name)
        if norm_s not in site_dict:
            site_dict[norm_s] = {
                "canonical_name": s_name,
                "eastings": e_val,
                "northings": n_val,
                "custom_buf": custom_buf,
            }

    # Load OSGB upstream river reach geometries
    site_osgb_geoms = {}
    gpkg_net_file = "riversage_52_catchments__upstream_networks.gpkg"
    if os.path.exists(gpkg_net_file):
        try:
            conn = sqlite3.connect(gpkg_net_file)
            net_df = pd.read_sql_query(
                "SELECT target_name, geom FROM riversage_52_catchments__upstream_networks",
                conn,
            )
            conn.close()

            for _, row in net_df.iterrows():
                raw_target = row["target_name"]
                norm_target = normalize_name(raw_target)
                geom_blob = row["geom"]
                if geom_blob and norm_target in site_dict:
                    geom_osgb = parse_gpkg_geom(geom_blob)
                    if geom_osgb and not geom_osgb.is_empty:
                        if norm_target not in site_osgb_geoms:
                            site_osgb_geoms[norm_target] = []
                        custom_buf = site_dict[norm_target]["custom_buf"]
                        eff_buf = (
                            float(custom_buf)
                            if custom_buf is not None
                            else float(DEFAULT_RIVER_BUFFER_M)
                        )
                        simp_tol = min(100.0, eff_buf * 0.1)
                        site_osgb_geoms[norm_target].append(
                            geom_osgb.simplify(simp_tol, preserve_topology=False)
                        )
        except Exception:
            pass

    # Build organic catchment basin polygons
    for norm_s, s_info in site_dict.items():
        canonical_name = s_info["canonical_name"]
        custom_buf = s_info["custom_buf"]
        river_buf = (
            float(custom_buf)
            if custom_buf is not None
            else float(DEFAULT_RIVER_BUFFER_M)
        )
        fallback_buf = (
            float(custom_buf)
            if custom_buf is not None
            else float(DEFAULT_FALLBACK_BUFFER_M)
        )
        catchment_osgb = None

        if norm_s in site_osgb_geoms and len(site_osgb_geoms[norm_s]) > 0:
            all_reaches = GeometryCollection(site_osgb_geoms[norm_s])
            catchment_osgb = all_reaches.buffer(river_buf, resolution=6)

        # Fallback if no network vectors exist
        e_val, n_val = s_info["eastings"], s_info["northings"]
        if (
            (catchment_osgb is None or catchment_osgb.is_empty)
            and pd.notna(e_val)
            and pd.notna(n_val)
        ):
            try:
                intake_pt = Point(float(e_val), float(n_val))
                catchment_osgb = intake_pt.buffer(fallback_buf, resolution=8)
            except Exception:
                catchment_osgb = None

        if catchment_osgb and not catchment_osgb.is_empty:
            area_sq_km = float(catchment_osgb.area / 1e6)

            catchment_wgs84 = ops.transform(
                transformer.transform, catchment_osgb
            )
            wgs_tol = 0.0001 if custom_buf is not None else 0.0003
            catchment_simple = catchment_wgs84.simplify(
                wgs_tol, preserve_topology=True
            )

            feature = {
                "type": "Feature",
                "id": canonical_name,
                "properties": {
                    "Site": canonical_name,
                    "area_sq_km": area_sq_km,
                },
                "geometry": mapping(catchment_simple),
            }
            features_by_site[canonical_name] = feature

    return features_by_site


def apply_adaptive_time_axis(fig, x_months, chart_height):
    """Applies unified single-letter month labels, year sub-labels, and full-height year dividers."""
    n = len(x_months)
    if n == 0:
        return

    month_letters = {
        "01": "J",
        "02": "F",
        "03": "M",
        "04": "A",
        "05": "M",
        "06": "J",
        "07": "J",
        "08": "A",
        "09": "S",
        "10": "O",
        "11": "N",
        "12": "D",
    }

    # Proportionally thin month labels based on total visible months
    if n <= 18:
        step = 1
    elif n <= 36:
        step = 2
    elif n <= 60:
        step = 3
    else:
        step = None  # Omit month letters for long multi-year spans

    tick_vals = []
    tick_text = []

    if step is not None:
        for ym in x_months:
            parts = str(ym).split("-")
            m_str = parts[1] if len(parts) > 1 else "01"
            m_num = int(m_str)
            if (m_num - 1) % step == 0:
                tick_vals.append(ym)
                tick_text.append(month_letters.get(m_str, ""))

    # Group consecutive indices by year to place centered year labels & vertical separators
    year_spans = {}
    for idx, ym in enumerate(x_months):
        yr = str(ym).split("-")[0]
        if yr not in year_spans:
            year_spans[yr] = [idx, idx]
        else:
            year_spans[yr][1] = idx

    # Span the vertical divider across ~3 text lines (~34px) from the axis baseline through the year row
    line_px = 34.0
    line_h_paper = line_px / float(chart_height)
    # Span downward from the top of the month row (-0.02) to the bottom of the year row
    if step is not None:
        yr_y = -0.105
        div_y1 = -0.02
        div_y0 = div_y1 - (48.0 / float(chart_height))
        bottom_margin = 60
    else:
        yr_y = -0.04
        div_y1 = -0.02
        div_y0 = div_y1 - (22.0 / float(chart_height))
        bottom_margin = 42

    sorted_years = list(year_spans.keys())
    for i, yr in enumerate(sorted_years):
        start_idx, end_idx = year_spans[yr]
        mid_x = (start_idx + end_idx) / 2.0
        span_len = end_idx - start_idx + 1

        # Hide partial edge-year text only when overcrowded and clipped to 1-2 months
        if len(sorted_years) > 6 and span_len < 3 and (i == 0 or i == len(sorted_years) - 1):
            yr_label = ""
        else:
            yr_label = yr

        if yr_label:
            fig.add_annotation(
                x=mid_x,
                y=yr_y,
                xref="x",
                yref="paper",
                text=yr_label,
                showarrow=False,
                xanchor="center",
                yanchor="top",
                font=dict(size=11, color="#334155"),
            )

        # Add a vertical divider line spanning from the month row down through the year row
        if i > 0:
            boundary_x = start_idx - 0.5
            fig.add_shape(
                type="line",
                x0=boundary_x,
                x1=boundary_x,
                y0=div_y0,
                y1=div_y1,
                xref="x",
                yref="paper",
                line=dict(color="#94A3B8", width=1.2),
            )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=x_months,
        range=[-0.5, n - 0.5],
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_text,
        tickangle=0,
        tickfont=dict(size=10, color="#475569"),
        title_text="",
    )
    fig.update_layout(margin=dict(b=bottom_margin))



# Load dataset configured in code
df = load_and_prepare_data(ACTIVE_PRED_FILE)

# Filter sites if a custom list is defined
all_available_sites = sorted(df["Site"].unique())
if CUSTOM_SITE_LIST and len(CUSTOM_SITE_LIST) > 0:
    norm_custom = [normalize_name(s) for s in CUSTOM_SITE_LIST]
    site_list = [
        s for s in all_available_sites if normalize_name(s) in norm_custom
    ]
    if not site_list:
        site_list = all_available_sites
else:
    site_list = all_available_sites

# Initialize session state for initial load site and view mode
if (
    "selected_site" not in st.session_state
    or st.session_state["selected_site"] not in site_list
):
    if INITIAL_SITE in site_list:
        st.session_state["selected_site"] = INITIAL_SITE
    else:
        st.session_state["selected_site"] = site_list[0]

if "show_source_outputs" not in st.session_state:
    st.session_state["show_source_outputs"] = False

# ---------------------------------------------------------
# 4. Compressed Sidebar Controls & Metrics
# ---------------------------------------------------------
st.sidebar.markdown("### Navigation & Controls")

# A. Site Selectbox & Prev/Next Clicker Buttons
site_idx = site_list.index(st.session_state["selected_site"])
chosen_site = st.sidebar.selectbox(
    "Target Intake Site:", site_list, index=site_idx
)
if chosen_site != st.session_state["selected_site"]:
    st.session_state["selected_site"] = chosen_site
    st.rerun()

col_sprev, col_snext = st.sidebar.columns(2)
if col_sprev.button("◀ Prev Site", key="btn_prev_site", use_container_width=True):
    new_site_idx = (site_idx - 1) % len(site_list)
    st.session_state["selected_site"] = site_list[new_site_idx]
    st.rerun()

if col_snext.button("Next Site ▶", key="btn_next_site", use_container_width=True):
    new_site_idx = (site_idx + 1) % len(site_list)
    st.session_state["selected_site"] = site_list[new_site_idx]
    st.rerun()

selected_site = st.session_state["selected_site"]

filtered_df = df[df["Site"].isin(site_list)].copy()
available_months = sorted(filtered_df["YearMonth"].unique(), reverse=True)

if (
    "selected_month" not in st.session_state
    or st.session_state["selected_month"] not in available_months
):
    st.session_state["selected_month"] = available_months[0]

# B. Month Selectbox & Prev/Next Clicker Buttons
current_month = st.session_state["selected_month"]
month_idx = available_months.index(current_month)

chosen_month = st.sidebar.selectbox(
    "Model Calendar Month:", available_months, index=month_idx
)
if chosen_month != st.session_state["selected_month"]:
    st.session_state["selected_month"] = chosen_month
    st.rerun()

col_mprev, col_mnext = st.sidebar.columns(2)
if col_mprev.button("◀ Prev Month", key="btn_prev_month", use_container_width=True):
    new_m_idx = (month_idx + 1) % len(available_months)
    st.session_state["selected_month"] = available_months[new_m_idx]
    st.rerun()

if col_mnext.button("Next Month ▶", key="btn_next_month", use_container_width=True):
    new_m_idx = (month_idx - 1) % len(available_months)
    st.session_state["selected_month"] = available_months[new_m_idx]
    st.rerun()

selected_month = st.session_state["selected_month"]
latest_df = filtered_df[filtered_df["YearMonth"] == selected_month].copy()

# C. Compact Summary Metrics
high_count = (latest_df["predicted_risk_level"] == "High").sum()
med_count = (latest_df["predicted_risk_level"] == "Medium").sum()
low_count = (latest_df["predicted_risk_level"] == "Low").sum()

st.sidebar.markdown(f"**Summary ({selected_month}):** {len(latest_df)} Active Sites")
st.sidebar.markdown(
    f"🔴 **High:** {high_count} *(>0.50)* &nbsp;|&nbsp; "
    f"🟡 **Med:** {med_count} *(0.25-0.5)* &nbsp;|&nbsp; "
    f"🟢 **Low:** {low_count} *(<0.25)*"
)

# D. Map Display Mode & Controls
st.sidebar.markdown("**Map Display Mode**")
map_view_mode = st.sidebar.radio(
    "Map View Mode:",
    ["Catchment Polygons", "Intake Point Markers"],
    index=0,
    label_visibility="collapsed",
)

amber_thresh = st.sidebar.slider(
    "Amber Threshold (% Gain)", 0.0, 2.0, 0.5, step=0.1
)
red_thresh = st.sidebar.slider(
    "Red Threshold (% Gain)", 1.0, 10.0, 2.0, step=0.5
)

show_terrain = st.sidebar.checkbox(
    "Enable Topo Map Background", value=False
)
base_map_style = "open-street-map" if show_terrain else "carto-positron"

if st.sidebar.button("Reload App Data", use_container_width=True):
    st.session_state.clear()
    st.cache_data.clear()
    st.rerun()

with st.sidebar.expander("ℹ️ Portal Disclaimer & Thresholds"):
    st.warning(
        "**Trial Version:** Values are hypothetical and for demonstration purposes only."
    )
    st.markdown("""
    **Monthly Mean Concentrations:**
    * 🟢 **Low Risk:** < 0.25 oocysts/L
    * 🟡 **Medium Risk:** 0.25 – 0.50 oocysts/L
    * 🔴 **High Risk:** > 0.50 oocysts/L
    """)

# ---------------------------------------------------------
# 5. Main Header & View Switcher
# ---------------------------------------------------------
col_title, col_toggle = st.columns([3.2, 1.0])

with col_title:
    st.title("UK Cryptosporidium Catchment Risk Portal")
    st.caption("Interactive Risk Predictions & Historical Water Intake Monitoring")

with col_toggle:
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    if not st.session_state["show_source_outputs"]:
        if st.button(
            "📊 Source Outputs",
            key="btn_source_outputs",
            use_container_width=True,
        ):
            st.session_state["show_source_outputs"] = True
            st.rerun()
    else:
        if st.button(
            "🗺️ Return to UK risk map",
            key="btn_return_map",
            use_container_width=True,
        ):
            st.session_state["show_source_outputs"] = False
            st.rerun()

# ---------------------------------------------------------
# 6. Conditional Main View: Source Outputs vs Map & Graph
# ---------------------------------------------------------
if st.session_state["show_source_outputs"]:
    st.subheader(f"Source Outputs: {selected_site}")
    dashboard_img_bytes = get_source_dashboard_image(selected_site)
    if dashboard_img_bytes:
        st.image(dashboard_img_bytes, use_container_width=True)
    else:
        st.info(
            f"No `source_dashboard.png` found in `dashboard_v4_simple_basemap.zip` for **{selected_site}**."
        )
else:
    col_map, col_chart = st.columns([1.5, 1.0])

    with col_map:
        st.subheader(f"Catchment Risk Levels ({selected_month})")
        st.caption(
            "💡 *Click any catchment area or marker on the map to inspect its trend.*"
        )

        risk_color_map = {
            "High": "#E63946",
            "Medium": "#FFB703",
            "Low": "#2A9D8F",
            "No Data": "#94A3B8",
        }
        category_order = ["High", "Medium", "Low", "No Data"]

        if map_view_mode == "Catchment Polygons":
            norm_overrides = {
                normalize_name(k): v for k, v in SITE_BUFFER_OVERRIDES.items()
            }
            site_meta_unique = latest_df.drop_duplicates(subset=["Site"])
            sites_tuples = tuple(
                (
                    row["Site"],
                    row.get("Eastings", None),
                    row.get("Northings", None),
                    norm_overrides.get(normalize_name(row["Site"]), None),
                )
                for _, row in site_meta_unique.iterrows()
            )

            features_by_site = load_catchment_polygons_from_coords(sites_tuples)

            fig_map = go.Figure()

            if features_by_site:
                latest_df["area_sq_km"] = latest_df["Site"].map(
                    lambda s: features_by_site[s]["properties"]["area_sq_km"]
                    if s in features_by_site
                    else 0.0
                )

                latest_df_sorted = latest_df.sort_values(
                    "area_sq_km", ascending=False
                )

                for _, row in latest_df_sorted.iterrows():
                    site_name = row["Site"]
                    if site_name in features_by_site:
                        risk_lvl = row["predicted_risk_level"]
                        risk_score = row.get("predicted_risk", 0.0)
                        color_hex = risk_color_map.get(risk_lvl, "#94A3B8")
                        feat = features_by_site[site_name]

                        single_geojson = {
                            "type": "FeatureCollection",
                            "features": [feat],
                        }

                        hover_txt = (
                            f"<b>{site_name}</b><br>"
                            f"Risk Level: <b>{risk_lvl}</b><br>"
                            f"Predicted Conc: <b>{risk_score:.4f} oocysts/L</b>"
                        )

                        fig_map.add_trace(
                            ChoroplethMapTrace(
                                geojson=single_geojson,
                                locations=[site_name],
                                z=[1],
                                colorscale=[[0, color_hex], [1, color_hex]],
                                showscale=False,
                                name=site_name,
                                text=hover_txt,
                                hoverinfo="text",
                                customdata=[[site_name]],
                            )
                        )

                fig_map.add_trace(
                    ScatterMapTrace(
                        lat=latest_df_sorted["lat"],
                        lon=latest_df_sorted["lon"],
                        mode="markers",
                        marker=dict(size=7, color="#1D3557"),
                        customdata=latest_df_sorted[["Site"]].values,
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

                selected_row = latest_df[latest_df["Site"] == selected_site]
                if not selected_row.empty:
                    fig_map.add_trace(
                        ScatterMapTrace(
                            lat=selected_row["lat"],
                            lon=selected_row["lon"],
                            mode="markers",
                            marker=dict(size=12, color="black"),
                            hoverinfo="skip",
                            showlegend=False,
                        )
                    )

                map_layout_kwargs = {
                    MAP_DICT_KEY: dict(
                        style=base_map_style,
                        center=dict(lat=54.5, lon=-3.0),
                        zoom=5.2,
                    ),
                    "height": 680,
                    "showlegend": False,
                    "margin": dict(r=0, t=0, l=0, b=0),
                }
                fig_map.update_layout(**map_layout_kwargs)

            else:
                if hasattr(px, "scatter_map"):
                    fig_map = px.scatter_map(
                        latest_df,
                        lat="lat",
                        lon="lon",
                        color="predicted_risk_level",
                        color_discrete_map=risk_color_map,
                        category_orders={"predicted_risk_level": category_order},
                        hover_name="Site",
                        custom_data=["Site"],
                        zoom=5.2,
                        center={"lat": 54.5, "lon": -3.0},
                        map_style=base_map_style,
                    )
                else:
                    fig_map = px.scatter_mapbox(
                        latest_df,
                        lat="lat",
                        lon="lon",
                        color="predicted_risk_level",
                        color_discrete_map=risk_color_map,
                        category_orders={"predicted_risk_level": category_order},
                        hover_name="Site",
                        custom_data=["Site"],
                        zoom=5.2,
                        center={"lat": 54.5, "lon": -3.0},
                        mapbox_style=base_map_style,
                    )

                fig_map.update_layout(
                    height=680,
                    showlegend=False,
                    margin={"r": 0, "t": 0, "l": 0, "b": 0},
                )

        else:
            if hasattr(px, "scatter_map"):
                fig_map = px.scatter_map(
                    latest_df,
                    lat="lat",
                    lon="lon",
                    color="predicted_risk_level",
                    color_discrete_map=risk_color_map,
                    category_orders={"predicted_risk_level": category_order},
                    hover_name="Site",
                    custom_data=["Site"],
                    hover_data={
                        "predicted_risk_level": True,
                        "predicted_risk": ":.4f",
                        "lat": False,
                        "lon": False,
                    },
                    zoom=5.2,
                    center={"lat": 54.5, "lon": -3.0},
                    map_style=base_map_style,
                )
            else:
                fig_map = px.scatter_mapbox(
                    latest_df,
                    lat="lat",
                    lon="lon",
                    color="predicted_risk_level",
                    color_discrete_map=risk_color_map,
                    category_orders={"predicted_risk_level": category_order},
                    hover_name="Site",
                    custom_data=["Site"],
                    hover_data={
                        "predicted_risk_level": True,
                        "predicted_risk": ":.4f",
                        "lat": False,
                        "lon": False,
                    },
                    zoom=5.2,
                    center={"lat": 54.5, "lon": -3.0},
                    mapbox_style=base_map_style,
                )

            fig_map.update_traces(
                marker={"size": 14, "opacity": 0.85},
                unselected={"marker": {"opacity": 0.85}},
                selected={"marker": {"opacity": 0.85}},
            )

            selected_row = latest_df[latest_df["Site"] == selected_site]
            if not selected_row.empty:
                fig_map.add_trace(
                    ScatterMapTrace(
                        lat=selected_row["lat"],
                        lon=selected_row["lon"],
                        mode="markers",
                        marker=dict(size=6, color="black"),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

            fig_map.update_layout(
                height=680,
                showlegend=False,
                margin={"r": 0, "t": 0, "l": 0, "b": 0},
            )

        map_event = st.plotly_chart(
            fig_map,
            use_container_width=True,
            on_select="rerun",
            selection_mode="points",
            key="map_plot",
        )

        if (
            map_event
            and "selection" in map_event
            and map_event["selection"].get("points")
        ):
            points = map_event["selection"]["points"]
            if points and "customdata" in points[0]:
                clicked_site = points[0]["customdata"][0]
                if clicked_site != st.session_state["selected_site"]:
                    st.session_state["selected_site"] = clicked_site
                    st.rerun()

    with col_chart:
        st.subheader(f"Site Risk Inspector: {selected_site}")

        graph_type = st.radio(
            "Select Graph Display Mode:",
            ["Heatmap (Risk Levels)", "Line Chart (Concentrations)"],
            horizontal=True,
            key="graph_type_selector",
        )

        site_df = df[df["Site"] == selected_site].sort_values("YearMonth")

        with st.expander("⚙️ Chart Range Settings"):
            use_manual_x = st.checkbox(
                "Override Date Range (X-Axis)", value=False
            )
            if use_manual_x:
                cx1, cx2 = st.columns(2)
                x_min = cx1.text_input("Start Month (YYYY-MM)", value="2018-01")
                x_max = cx2.text_input("End Month (YYYY-MM)", value="2023-12")
                if x_min and x_max:
                    site_df = site_df[
                        (site_df["YearMonth"] >= x_min)
                        & (site_df["YearMonth"] <= x_max)
                    ]

            if graph_type == "Line Chart (Concentrations)":
                use_manual_y = st.checkbox("Override Y-Axis Range", value=False)
                if use_manual_y:
                    cy1, cy2 = st.columns(2)
                    y_min = cy1.number_input("Y Min", value=0.0, step=0.05)
                    y_max = cy2.number_input("Y Max", value=1.0, step=0.1)
                else:
                    use_manual_y = False

        x_months = site_df["YearMonth"].tolist()

        if graph_type == "Heatmap (Risk Levels)":
            chart_height = 315
            risk_num_map = {"No Data": 0, "Low": 1, "Medium": 2, "High": 3}

            z_pred = [
                risk_num_map.get(lvl, 0) for lvl in site_df["predicted_risk_level"]
            ]
            obs_col = (
                site_df["observed_risk_level"]
                if "observed_risk_level" in site_df.columns
                else ["No Data"] * len(site_df)
            )
            z_obs = [risk_num_map.get(lvl, 0) for lvl in obs_col]

            z_matrix = [z_pred, z_obs]
            y_labels = ["Predicted Risk", "Observed Risk"]

            text_pred = [
                f"<b>Predicted Risk</b><br>Month: {m}<br>Level: {lvl}"
                for m, lvl in zip(x_months, site_df["predicted_risk_level"])
            ]
            text_obs = [
                f"<b>Observed Risk</b><br>Month: {m}<br>Level: {lvl}"
                for m, lvl in zip(x_months, obs_col)
            ]
            hover_matrix = [text_pred, text_obs]

            discrete_colorscale = [
                [0.00, "#94A3B8"],
                [0.25, "#94A3B8"],
                [0.25, "#2A9D8F"],
                [0.50, "#2A9D8F"],
                [0.50, "#FFB703"],
                [0.75, "#FFB703"],
                [0.75, "#E63946"],
                [1.00, "#E63946"],
            ]

            fig_chart = go.Figure(
                data=go.Heatmap(
                    z=z_matrix,
                    x=x_months,
                    y=y_labels,
                    hoverinfo="text",
                    text=hover_matrix,
                    colorscale=discrete_colorscale,
                    zmin=0,
                    zmax=3,
                    showscale=False,
                    xgap=2,
                    ygap=6,
                )
            )

            fig_chart.update_layout(
                title=dict(
                    text=f"Risk Level Timeline: {selected_site}", pad=dict(b=15)
                ),
                yaxis=dict(autorange="reversed"),
                template="plotly_white",
                height=chart_height,
                showlegend=False,
                margin=dict(t=60, b=55, l=20, r=20),
            )
            apply_adaptive_time_axis(fig_chart, x_months, chart_height)

        else:
            chart_height = 365
            fig_chart = go.Figure()
            fig_chart.add_trace(
                go.Scatter(
                    x=x_months,
                    y=site_df["predicted_risk"],
                    mode="lines+markers",
                    name="Predicted Risk",
                    line=dict(color="#2563EB", width=2.5),
                )
            )

            if "observed_risk" in site_df.columns:
                fig_chart.add_trace(
                    go.Scatter(
                        x=x_months,
                        y=site_df["observed_risk"],
                        mode="lines+markers",
                        name="Observed Risk",
                        line=dict(color="#475569", width=2, dash="dot"),
                    )
                )

            line_layout = dict(
                title=dict(
                    text=f"Risk Score Trend: {selected_site}", pad=dict(b=15)
                ),
                yaxis_title="Mean Crypto conc (oocysts/L)",
                hovermode="x unified",
                template="plotly_white",
                height=chart_height,
                margin=dict(t=80, b=55, l=20, r=20),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
                ),
            )

            if "use_manual_y" in locals() and use_manual_y:
                line_layout["yaxis"] = dict(
                    title="Mean Crypto conc (oocysts/L)", range=[y_min, y_max]
                )

            fig_chart.update_layout(**line_layout)
            apply_adaptive_time_axis(fig_chart, x_months, chart_height)

        st.plotly_chart(fig_chart, use_container_width=True)

        latest_site_row = site_df[site_df["YearMonth"] == selected_month]
        if not latest_site_row.empty:
            curr_pred = latest_site_row["predicted_risk_level"].values[0]
            curr_model = (
                latest_site_row["Selected_Model"].values[0]
                if "Selected_Model" in latest_site_row.columns
                else "Adaptive"
            )
            st.info(
                f"**Latest Status ({selected_month}):** Risk Level = **{curr_pred}** | Selected Model = **{curr_model}**"
            )

# ---------------------------------------------------------
# 7. Footer / Active CSV File Indicator
# ---------------------------------------------------------
st.divider()
st.caption(f"📁 **Data Source File:** `{ACTIVE_PRED_FILE}`")