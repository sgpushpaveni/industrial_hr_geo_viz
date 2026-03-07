"""
app.py
------
Streamlit dashboard for Industrial Human Resource Geo-Visualization.
Run with:  streamlit run app.py
Follows PEP-8 coding standards.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Resolve project root so imports work when run from any directory
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import load_all_states, clean_dataframe
from nlp_categorizer import add_industry_category
from eda import compute_summary_stats

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Industrial HR Geo-Visualization",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(ROOT, "data")


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load, clean, and categorize the dataset (cached for performance)."""
    raw = load_all_states(DATA_DIR)
    cleaned = clean_dataframe(raw)
    categorized = add_industry_category(cleaned)
    return categorized


df = load_data()
stats = compute_summary_stats(df)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.title("🔍 Filters")

states_available = sorted(df["state"].unique().tolist())
selected_states = st.sidebar.multiselect(
    "Select State(s)", states_available, default=states_available
)

categories_available = sorted(df["industry_category"].unique().tolist())
selected_cats = st.sidebar.multiselect(
    "Industry Category", categories_available, default=categories_available
)

worker_type = st.sidebar.radio(
    "Worker Type",
    ["Main Workers", "Marginal Workers"],
    index=0,
)

area_type = st.sidebar.radio(
    "Area", ["Total", "Urban", "Rural"], index=0
)

# Apply filters
fdf = df[
    df["state"].isin(selected_states) & df["industry_category"].isin(selected_cats)
].copy()

# Derive the correct column based on selections
prefix = "mw" if worker_type == "Main Workers" else "mgw"
area_suffix = {"Total": "total", "Urban": "urban", "Rural": "rural"}[area_type]
persons_col = f"{prefix}_{area_suffix}_persons"
males_col = f"{prefix}_{area_suffix}_males" if area_suffix == "total" else f"{prefix}_{area_suffix}_males"
females_col = f"{prefix}_{area_suffix}_females" if area_suffix == "total" else f"{prefix}_{area_suffix}_females"
# Adjust for urban/rural column naming
if area_suffix in ("urban", "rural"):
    males_col = f"{prefix}_{area_suffix}_males"
    females_col = f"{prefix}_{area_suffix}_females"

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.title("🏭 Industrial Human Resource Geo-Visualization")
st.markdown(
    "Explore the industrial classification of workers across Indian states — "
    "Census 2011 data by NIC categories."
)

# ---------------------------------------------------------------------------
# KPI metrics row
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📊 Total Main Workers", f"{stats['total_main_workers']:,}")
c2.metric("👷 Marginal Workers", f"{stats['total_marginal_workers']:,}")
c3.metric("👩 Female Participation", f"{stats['female_participation_pct']}%")
c4.metric("🏙️ Urban Workers", f"{stats['urban_workers_pct']}%")
c5.metric("🗺️ States Loaded", str(stats["num_states"]))

st.divider()

# ---------------------------------------------------------------------------
# Row 1: State comparison  |  Industry category pie
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([1.4, 1])

with col_left:
    st.subheader("Workers by State")
    state_agg = (
        fdf.groupby("state")[persons_col].sum().reset_index()
        .sort_values(persons_col, ascending=False)
    )
    fig_state = px.bar(
        state_agg,
        x="state",
        y=persons_col,
        color="state",
        labels={persons_col: "Workers", "state": "State"},
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig_state.update_layout(showlegend=False, height=340, margin=dict(t=10, b=30))
    st.plotly_chart(fig_state, use_container_width=True)

with col_right:
    st.subheader("Industry Category Share")
    cat_agg = fdf.groupby("industry_category")[persons_col].sum().reset_index()
    fig_pie = px.pie(
        cat_agg,
        values=persons_col,
        names="industry_category",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(showlegend=False, height=340, margin=dict(t=10, b=10))
    st.plotly_chart(fig_pie, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 2: Top industries  |  Gender split
# ---------------------------------------------------------------------------
col2_left, col2_right = st.columns([1.4, 1])

with col2_left:
    st.subheader("Top 20 Industries by Workers")
    detail = fdf[fdf["class"] != "0000"]
    top_ind = (
        detail.groupby("nic_name")[persons_col].sum()
        .sort_values(ascending=False).head(20).reset_index()
    )
    top_ind["nic_short"] = top_ind["nic_name"].str[:60]
    fig_top = px.bar(
        top_ind,
        x=persons_col,
        y="nic_short",
        orientation="h",
        labels={persons_col: "Workers", "nic_short": "Industry"},
        color=persons_col,
        color_continuous_scale="Blues",
    )
    fig_top.update_layout(yaxis=dict(autorange="reversed"), height=480,
                          margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_top, use_container_width=True)

with col2_right:
    st.subheader("Gender Distribution")
    gender_agg = fdf.groupby("state")[[males_col, females_col]].sum().reset_index()
    gender_long = gender_agg.melt(
        id_vars="state",
        value_vars=[males_col, females_col],
        var_name="gender",
        value_name="workers",
    )
    gender_long["gender"] = gender_long["gender"].str.extract(r"_(males|females)$")
    fig_gender = px.bar(
        gender_long,
        x="state",
        y="workers",
        color="gender",
        barmode="group",
        labels={"workers": "Workers", "state": "State", "gender": "Gender"},
        color_discrete_map={"males": "#1B4F72", "females": "#C39BD3"},
    )
    fig_gender.update_layout(height=480, margin=dict(t=10, b=30), legend_title_text="")
    st.plotly_chart(fig_gender, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 3: Urban vs Rural treemap
# ---------------------------------------------------------------------------
st.subheader("Urban vs Rural Workers by Category & State")
urban_rural = fdf.groupby(["state", "industry_category"])[
    ["mw_urban_persons", "mw_rural_persons"]
].sum().reset_index()
urban_rural["total"] = urban_rural["mw_urban_persons"] + urban_rural["mw_rural_persons"]
fig_tree = px.treemap(
    urban_rural,
    path=["state", "industry_category"],
    values="total",
    color="mw_urban_persons",
    color_continuous_scale="RdYlGn",
    labels={"mw_urban_persons": "Urban Workers"},
)
fig_tree.update_layout(height=420, margin=dict(t=10, b=10))
st.plotly_chart(fig_tree, use_container_width=True)

# ---------------------------------------------------------------------------
# Row 4: Female participation  |  Main vs Marginal scatter
# ---------------------------------------------------------------------------
col4_left, col4_right = st.columns(2)

with col4_left:
    st.subheader("Female Participation % by Category")
    fp = fdf.groupby("industry_category")[["mw_total_persons", "mw_total_females"]].sum().reset_index()
    fp["female_pct"] = (fp["mw_total_females"] / fp["mw_total_persons"] * 100).fillna(0)
    fp = fp.sort_values("female_pct", ascending=False)
    fig_fp = px.bar(
        fp, x="female_pct", y="industry_category", orientation="h",
        labels={"female_pct": "Female %", "industry_category": "Category"},
        color="female_pct", color_continuous_scale="Purples",
    )
    fig_fp.update_layout(yaxis=dict(autorange="reversed"), height=400,
                         margin=dict(t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_fp, use_container_width=True)

with col4_right:
    st.subheader("Main vs Marginal Workers")
    scatter_agg = fdf.groupby(["state", "industry_category"])[
        ["mw_total_persons", "mgw_total_persons"]
    ].sum().reset_index()
    fig_sc = px.scatter(
        scatter_agg,
        x="mw_total_persons",
        y="mgw_total_persons",
        color="state",
        symbol="industry_category",
        hover_data=["industry_category"],
        labels={
            "mw_total_persons": "Main Workers",
            "mgw_total_persons": "Marginal Workers",
            "state": "State",
        },
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig_sc.update_layout(height=400, margin=dict(t=10, b=10))
    st.plotly_chart(fig_sc, use_container_width=True)

# ---------------------------------------------------------------------------
# Raw data explorer
# ---------------------------------------------------------------------------
with st.expander("📋 Explore Raw Data"):
    show_cols = [
        "state", "nic_name", "industry_category",
        "mw_total_persons", "mw_total_males", "mw_total_females",
        "mw_urban_persons", "mw_rural_persons",
        "mgw_total_persons",
    ]
    st.dataframe(
        fdf[show_cols].sort_values("mw_total_persons", ascending=False),
        use_container_width=True,
    )

st.caption("Data source: Census of India 2011 — B18sc Industrial Classification of Workers")
