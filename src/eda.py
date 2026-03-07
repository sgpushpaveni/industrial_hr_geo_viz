"""
eda.py
------
Exploratory Data Analysis module for the Industrial Geo-Visualization project.
Generates insights and saves matplotlib charts to the outputs/ folder.
Follows PEP-8 coding standards.
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.colors as pc
import re


warnings.filterwarnings("ignore")

# Colour palette aligned with the project theme
PALETTE = ["#1B4F72", "#2E86C1", "#AED6F1", "#117A65", "#1ABC9C",
           "#A9DFBF", "#7D3C98", "#C39BD3", "#D35400", "#FAD7A0"]
sns.set_theme(style="whitegrid", palette=PALETTE)


def save_figure(fig: plt.Figure, filename: str, output_dir: str) -> str:
    """Save a matplotlib figure and return its path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[eda] Saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Individual chart functions
# ---------------------------------------------------------------------------

def plot_state_total_workers(df: pd.DataFrame, output_dir: str) -> str:
    """Bar chart: Total main workers by state."""
    agg = (
        df.groupby("state")["mw_total_persons"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(agg["state"], agg["mw_total_persons"] / 1e6, color=PALETTE[:len(agg)])
    ax.set_title("Total Main Workers by State (Millions)", fontsize=14, fontweight="bold")
    ax.set_xlabel("State")
    ax.set_ylabel("Workers (Millions)")
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{bar.get_height():.2f}M",
            ha="center", va="bottom", fontsize=8,
        )
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return save_figure(fig, "01_state_total_workers.png", output_dir)


def plot_gender_distribution(df: pd.DataFrame, output_dir: str) -> str:
    """Grouped bar chart: Male vs Female main workers per state."""
    agg = (
        df.groupby("state")[["mw_total_males", "mw_total_females"]]
        .sum()
        .reset_index()
    )
    x = np.arange(len(agg))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - width / 2, agg["mw_total_males"] / 1e6, width, label="Male", color="#1B4F72")
    ax.bar(x + width / 2, agg["mw_total_females"] / 1e6, width, label="Female", color="#1ABC9C")
    ax.set_xticks(x)
    ax.set_xticklabels(agg["state"], rotation=15)
    ax.set_title("Main Workers – Gender Distribution by State", fontsize=14, fontweight="bold")
    ax.set_ylabel("Workers (Millions)")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, "02_gender_distribution.png", output_dir)


def plot_urban_rural_split(df: pd.DataFrame, output_dir: str) -> str:
    """Stacked bar: Urban vs Rural main workers per state."""
    agg = (
        df.groupby("state")[["mw_urban_persons", "mw_rural_persons"]]
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(agg["state"], agg["mw_urban_persons"] / 1e6, label="Urban", color="#2E86C1")
    ax.bar(
        agg["state"],
        agg["mw_rural_persons"] / 1e6,
        bottom=agg["mw_urban_persons"] / 1e6,
        label="Rural",
        color="#A9DFBF",
    )
    ax.set_title("Urban vs Rural Main Workers by State", fontsize=14, fontweight="bold")
    ax.set_ylabel("Workers (Millions)")
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, "03_urban_rural_split.png", output_dir)


def plot_top_industries(df: pd.DataFrame, output_dir: str) -> str:
    """Horizontal bar chart: Top 15 NIC industries by total workers."""
    # Use leaf-level rows (class != '0000')
    detail = df[df["class"] != "0000"].copy()
    agg = (
        detail.groupby("nic_name")["mw_total_persons"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = PALETTE * 2
    bars = ax.barh(agg["nic_name"], agg["mw_total_persons"] / 1e3, color=colors[:len(agg)])
    ax.set_title("Top 15 Industries by Main Workers (Thousands)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Workers (Thousands)")
    ax.invert_yaxis()
    for bar in bars:
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.0f}K",
            va="center", fontsize=7,
        )
    # Wrap long labels
    ax.set_yticklabels([t[:55] for t in agg["nic_name"]], fontsize=7)
    fig.tight_layout()
    return save_figure(fig, "04_top_industries.png", output_dir)


def plot_category_distribution(df: pd.DataFrame, output_dir: str) -> str:
    """Pie chart: Industry category share of total workers."""
    if "industry_category" not in df.columns:
        return ""
    agg = (
        df.groupby("industry_category")["mw_total_persons"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    # Consolidate tiny slices
    threshold = agg["mw_total_persons"].sum() * 0.02
    small = agg[agg["mw_total_persons"] < threshold]
    main = agg[agg["mw_total_persons"] >= threshold]
    if len(small):
        other_row = pd.DataFrame(
            [{"industry_category": "Other", "mw_total_persons": small["mw_total_persons"].sum()}]
        )
        main = pd.concat([main, other_row], ignore_index=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    wedges, texts, autotexts = ax.pie(
        main["mw_total_persons"],
        labels=None,
        autopct="%1.1f%%",
        startangle=140,
        colors=PALETTE * 3,
        pctdistance=0.75,
    )
    ax.legend(
        wedges,
        main["industry_category"],
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1),
        fontsize=8,
    )
    ax.set_title("Industry Category Share of Total Main Workers", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, "05_category_distribution.png", output_dir)

def rgb_to_hex(rgb_str: str) -> str:
    """Convert 'rgb(r, g, b)' string to '#rrggbb' hex format."""
    r, g, b = map(int, re.findall(r"\d+", rgb_str))
    return "#{:02X}{:02X}{:02X}".format(r, g, b)

def build_state_palette(states: list) -> dict:
    """Dynamically assign a unique color to each state in the dataframe."""
    #states = sorted(df["state"].unique().tolist())
    colors = pc.qualitative.Bold + pc.qualitative.Pastel + pc.qualitative.Safe
    #return {state: colors[i % len(colors)] for i, state in enumerate(states)}
    raw_colors = [colors[i % len(colors)] for i in range(len(states))]
    return {
        state: rgb_to_hex(color) if color.startswith("rgb") else color
        for state, color in zip(states, raw_colors)
    }


def plot_marginal_vs_main(df: pd.DataFrame, output_dir: str) -> str:
    """Scatter: Main vs Marginal workers at division level."""
    agg = (
        df.groupby(["state", "industry_category"])[
            ["mw_total_persons", "mgw_total_persons"]
        ]
        .sum()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    states = agg["state"].unique()
    print("Unique states")
    print(states)
    #colors = PALETTE * 3
    #state_colors = dict(zip(states, PALETTE))
    #state_colors = dict(zip(states,colors))
    STATE_PALETTE = build_state_palette(states.tolist()) 

    print("state colors")
    print(STATE_PALETTE)
    for state, grp in agg.groupby("state"):
        ax.scatter(
            grp["mw_total_persons"] / 1e3,
            grp["mgw_total_persons"] / 1e3,
            label=state,
            alpha=0.7,
            s=40,
            color=STATE_PALETTE[state],
        )
    ax.set_xlabel("Main Workers (Thousands)")
    ax.set_ylabel("Marginal Workers (Thousands)")
    ax.set_title("Main vs Marginal Workers by Industry Category & State",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "06_marginal_vs_main.png", output_dir)


def plot_female_participation(df: pd.DataFrame, output_dir: str) -> str:
    """Bar: Female participation rate (%) per industry category."""
    if "industry_category" not in df.columns:
        return ""
    agg = (
        df.groupby("industry_category")[
            ["mw_total_persons", "mw_total_females"]
        ]
        .sum()
        .reset_index()
    )
    agg["female_pct"] = (agg["mw_total_females"] / agg["mw_total_persons"] * 100).fillna(0)
    agg = agg.sort_values("female_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(agg["industry_category"], agg["female_pct"], color="#C39BD3")
    ax.set_xlabel("Female Workers (%)")
    ax.set_title("Female Participation Rate by Industry Category", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    for bar in bars:
        ax.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%",
            va="center", fontsize=7,
        )
    fig.tight_layout()
    return save_figure(fig, "07_female_participation.png", output_dir)


# ---------------------------------------------------------------------------
# Master function
# ---------------------------------------------------------------------------

def run_eda(df: pd.DataFrame, output_dir: str) -> dict:
    """
    Run all EDA plots and return a dict of {chart_name: filepath}.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned, categorized dataframe.
    output_dir : str
        Directory where PNG files are saved.

    Returns
    -------
    dict
    """
    charts = {}
    charts["state_totals"] = plot_state_total_workers(df, output_dir)
    charts["gender"] = plot_gender_distribution(df, output_dir)
    charts["urban_rural"] = plot_urban_rural_split(df, output_dir)
    charts["top_industries"] = plot_top_industries(df, output_dir)
    charts["categories"] = plot_category_distribution(df, output_dir)
    charts["marginal_vs_main"] = plot_marginal_vs_main(df, output_dir)
    charts["female_pct"] = plot_female_participation(df, output_dir)
    print(f"\n[eda] Generated {len(charts)} charts in: {output_dir}")
    return charts


def compute_summary_stats(df: pd.DataFrame) -> dict:
    """Return a dict of key summary statistics for the dataset."""
    total_main = int(df["mw_total_persons"].sum())
    total_marginal = int(df["mgw_total_persons"].sum())
    total_female = int(df["mw_total_females"].sum())
    female_pct = round(total_female / total_main * 100, 1) if total_main else 0
    urban_pct = round(df["mw_urban_persons"].sum() / total_main * 100, 1) if total_main else 0
    top_state = df.groupby("state")["mw_total_persons"].sum().idxmax()
    n_categories = df["industry_category"].nunique() if "industry_category" in df.columns else 0

    return {
        "total_main_workers": total_main,
        "total_marginal_workers": total_marginal,
        "female_participation_pct": female_pct,
        "urban_workers_pct": urban_pct,
        "top_state_by_workers": top_state,
        "num_industry_categories": n_categories,
        "num_states": df["state"].nunique(),
        "num_nic_entries": len(df),
    }
