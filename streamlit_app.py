import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
from pathlib import Path

# ---------- LOAD DATA ----------

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "output"

@st.cache_data
def load_config():
    with open(OUT_DIR / "dashboard_config.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_data():
    cfg = load_config()
    raw = pd.read_csv(OUT_DIR / cfg["panels"]["p_raw"])
    quant = pd.read_csv(OUT_DIR / cfg["panels"]["p_quantiles"])
    risk = pd.read_csv(OUT_DIR / cfg["panels"]["p_risk_matrix"])
    corr = pd.read_csv(OUT_DIR / cfg["panels"]["p_correlations"], index_col=0)
    return cfg, raw, quant, risk, corr

cfg, raw, quant, risk_counts, corr = load_data()

durations = sorted(cfg["metadata"]["durations"])
risk_zones = sorted(cfg["metadata"]["risk_zones"])

# ---------- HELPER LOGIC ----------

def get_severity_label(p_level: str) -> str:
    return {"P10": "Low severity", "P50": "Base case", "P90": "High severity"}[p_level]

def archetype_for_duration(duration, shock_idx, stress_idx):
    # simple heuristic, can be refined
    if duration <= 3:
        return "Short Shock, Fast Recovery"
    if 3 < duration <= 9 and shock_idx >= 0.4 and stress_idx < 0.6:
        return "Supply Shock, Demand Holds"
    if 9 < duration <= 15 and stress_idx >= 0.6:
        return "Stagflationary Energy Crisis"
    if duration > 15:
        return "Prolonged Global Fragmentation"
    return "Mixed / Transitional"

def strategies_for_state(duration, shock_idx, stress_idx):
    # map into risk level
    severity = (shock_idx + stress_idx) / 2.0
    if severity < 0.25:
        zone = "Low"
    elif severity < 0.45:
        zone = "Medium"
    elif severity < 0.70:
        zone = "High"
    else:
        zone = "Extreme"

    strategies = []

    # 1. Strategic Energy Buffering
    if duration >= 4 and zone in ["Medium", "High", "Extreme"]:
        strategies.append({
            "Name": "Strategic Energy Buffering",
            "Objective": "Reduce domestic exposure to extreme gas/oil price spikes via reserves and gas reservation*.",
            "Mechanism": "Expand oil/gas strategic stocks; tighten east coast gas reservation*; trigger contingency LNG import options*.",
            "Lead": "DCCEEW with AEMO, Treasury",
            "Horizon": "Short–Medium"
        })

    # 2. Market Stabilisation Instruments
    if duration >= 6 and zone in ["High", "Extreme"]:
        strategies.append({
            "Name": "Market Stabilisation Instruments",
            "Objective": "Cap extreme wholesale electricity/gas prices while maintaining reliability.",
            "Mechanism": "Temporary price caps/collars*; contracted strategic reserves (CSR-type)*; enhanced reliability options.",
            "Lead": "Treasury, AEMO, AER",
            "Horizon": "Short"
        })

    # 3. Trade Flow Reconfiguration
    if duration >= 6:
        strategies.append({
            "Name": "Trade Flow Reconfiguration",
            "Objective": "Secure LNG and critical energy trade flows with key partners.",
            "Mechanism": "Bilateral LNG swap and diversion protocols with Japan, Korea; alignment with US/EU on sanctions carve-outs.",
            "Lead": "DFAT with DCCEEW",
            "Horizon": "Medium"
        })

    # 4. Industrial Demand Shielding
    if duration >= 6 and zone in ["High", "Extreme"]:
        strategies.append({
            "Name": "Industrial Demand Shielding",
            "Objective": "Prevent disorderly closure of strategic, energy-intensive loads.",
            "Mechanism": "Structured firming value (SFV)-type contracts*; targeted time-limited subsidies; demand response contracts for large loads.",
            "Lead": "Treasury, DCCEEW, State Govts",
            "Horizon": "Short–Medium"
        })

    # 5. Financial & Fiscal Shock Absorption
    if duration >= 9 and zone in ["Medium", "High", "Extreme"]:
        strategies.append({
            "Name": "Financial & Fiscal Shock Absorption",
            "Objective": "Contain inflation and FX volatility; protect vulnerable households.",
            "Mechanism": "FX hedging frameworks*; CPI-linked transfer top-ups; targeted, sunsetted bill relief.",
            "Lead": "Treasury, RBA, DSS",
            "Horizon": "Short–Long"
        })

    return zone, strategies

def compute_quant_row(duration, p_level):
    row = quant[quant["duration_mo"] == duration]
    if row.empty:
        return None
    row = row.iloc[0]
    if p_level == "P10":
        return {
            "Brent": row["brent_p10"],
            "JKM": row["jkm_p10"],
            "GDP": row["gdp_p10"],
            "Trade": row["trade_p10"],
        }
    if p_level == "P90":
        return {
            "Brent": row["brent_p90"],
            "JKM": row["jkm_p90"],
            "GDP": row["gdp_p90"],
            "Trade": row["trade_p90"],
        }
    # default P50
    return {
        "Brent": row["brent_p50"],
        "JKM": row["jkm_p50"],
        "GDP": row["gdp_p50"],
        "Trade": row["trade_p50"],
    }

# ---------- LAYOUT ----------

st.set_page_config(
    page_title="Energy & Trade Volatility Strategy Dashboard",
    layout="wide",
)

st.title("Energy & Trade Volatility Strategy Dashboard")
st.caption("US–Iran conflict scenario • Monte Carlo (25,000 sims) • Australia exposure")

# --- SIDEBAR CONTROLS ---

st.sidebar.header("Scenario Controls")

duration = st.sidebar.slider(
    "Conflict duration (months)",
    min_value=int(min(durations)),
    max_value=int(max(durations)),
    value=6,
    step=1,
)

severity_choice = st.sidebar.selectbox(
    "Scenario severity (quantile)",
    options=["P10", "P50", "P90"],
    index=1,
    help="P10 = low severity, P50 = base case, P90 = tail risk"
)

st.sidebar.markdown("---")

user_shock = st.sidebar.slider(
    "Supply shock index",
    min_value=0.0,
    max_value=1.0,
    value=0.45,
    step=0.01,
)

user_stress = st.sidebar.slider(
    "Demand & financial stress index",
    min_value=0.0,
    max_value=1.0,
    value=0.45,
    step=0.01,
)

focus_strategies = st.sidebar.multiselect(
    "Highlight strategy themes",
    options=[
        "Strategic Energy Buffering",
        "Market Stabilisation Instruments",
        "Trade Flow Reconfiguration",
        "Industrial Demand Shielding",
        "Financial & Fiscal Shock Absorption",
    ],
    default=[
        "Strategic Energy Buffering",
        "Market Stabilisation Instruments",
    ]
)

st.sidebar.markdown("---")
st.sidebar.write(f"Simulations: **{cfg['metadata']['simulations']}**")

# ---------- TOP SUMMARY STRIP ----------

col1, col2, col3, col4 = st.columns(4)

quant_row = compute_quant_row(duration, severity_choice)
sev_label = get_severity_label(severity_choice)

if quant_row:
    col1.metric(
        f"Brent ({sev_label})",
        f"{quant_row['Brent']:.0f} USD/bbl"
    )
    col2.metric(
        f"JKM ({sev_label})",
        f"{quant_row['JKM']:.1f} USD/MMBtu"
    )
    col3.metric(
        f"GDP impact ({sev_label})",
        f"{quant_row['GDP']:.2f} %"
    )
    col4.metric(
        f"Trade balance ({sev_label})",
        f"{quant_row['Trade']:.2f} b"
    )

# approximate archetype & strategies
arch = archetype_for_duration(duration, user_shock, user_stress)
risk_zone, strat_list = strategies_for_state(duration, user_shock, user_stress)

st.markdown(
    f"**Dominant archetype**: {arch}  •  **Risk zone**: {risk_zone}"
)

# ---------- TABS ----------

tab_prices, tab_macro, tab_risk, tab_strat = st.tabs(
    ["Prices & Quantiles", "Macro & Trade", "Risk Matrix", "Strategies & Archetypes"]
)

# --- TAB 1: PRICES & QUANTILES ---

with tab_prices:
    st.subheader("Energy price paths by duration")

    q = quant.copy()

    fig_brent = go.Figure()
    fig_brent.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["brent_p10"],
        mode="lines+markers",
        name="Brent P10"
    ))
    fig_brent.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["brent_p50"],
        mode="lines+markers",
        name="Brent P50"
    ))
    fig_brent.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["brent_p90"],
        mode="lines+markers",
        name="Brent P90"
    ))
    fig_brent.update_layout(
        title="Brent outcomes by duration (P10/P50/P90)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig_brent.update_xaxes(title_text="Duration (months)")
    fig_brent.update_yaxes(title_text="USD/bbl")

    st.plotly_chart(fig_brent, use_container_width=True)

    fig_jkm = go.Figure()
    fig_jkm.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["jkm_p10"],
        mode="lines+markers",
        name="JKM P10"
    ))
    fig_jkm.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["jkm_p50"],
        mode="lines+markers",
        name="JKM P50"
    ))
    fig_jkm.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["jkm_p90"],
        mode="lines+markers",
        name="JKM P90"
    ))
    fig_jkm.update_layout(
        title="JKM outcomes by duration (P10/P50/P90)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig_jkm.update_xaxes(title_text="Duration (months)")
    fig_jkm.update_yaxes(title_text="USD/MMBtu")

    st.plotly_chart(fig_jkm, use_container_width=True)

    st.caption("Source: Monte Carlo model on conflict scenarios (25,000 simulations).")

# --- TAB 2: MACRO & TRADE ---

with tab_macro:
    st.subheader("Macro spillovers and trade balance")

    fig_gdp = go.Figure()
    fig_gdp.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["gdp_p10"],
        mode="lines+markers",
        name="GDP P10"
    ))
    fig_gdp.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["gdp_p50"],
        mode="lines+markers",
        name="GDP P50"
    ))
    fig_gdp.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["gdp_p90"],
        mode="lines+markers",
        name="GDP P90"
    ))
    fig_gdp.update_layout(
        title="GDP impact vs duration (P10/P50/P90)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig_gdp.update_xaxes(title_text="Duration (months)")
    fig_gdp.update_yaxes(title_text="% deviation")

    st.plotly_chart(fig_gdp, use_container_width=True)

    fig_trade = go.Figure()
    fig_trade.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["trade_p10"],
        mode="lines+markers",
        name="Trade P10"
    ))
    fig_trade.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["trade_p50"],
        mode="lines+markers",
        name="Trade P50"
    ))
    fig_trade.add_trace(go.Scatter(
        x=q["duration_mo"],
        y=q["trade_p90"],
        mode="lines+markers",
        name="Trade P90"
    ))
    fig_trade.update_layout(
        title="Trade balance vs duration (P10/P50/P90)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig_trade.update_xaxes(title_text="Duration (months)")
    fig_trade.update_yaxes(title_text="b AUD")

    st.plotly_chart(fig_trade, use_container_width=True)

    st.caption("Early durations show terms-of-trade gains; longer durations push GDP and trade into stress territory.")

# --- TAB 3: RISK MATRIX ---

with tab_risk:
    st.subheader("Risk matrix: likelihood vs impact")

    # normalise counts to shares by duration
    risk_shares = risk_counts.copy()
    total_by_d = risk_shares.groupby("duration_mo")["count"].transform("sum")
    risk_shares["share"] = risk_shares["count"] / total_by_d

    # stacked bar
    fig_risk = px.bar(
        risk_shares,
        x="duration_mo",
        y="share",
        color="risk_zone",
        title="Share of simulations by risk zone and duration",
        labels={"duration_mo": "Duration (months)", "share": "Share of simulations"},
    )
    fig_risk.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_risk, use_container_width=True)

    st.markdown(
        "- **Likelihood**: proxied by the share of simulations in each risk zone at a given duration.\n"
        "- **Impact**: encoded via zones (Low/Medium/High/Extreme) tied to energy, trade, and fiscal stress."
    )

# --- TAB 4: STRATEGIES & ARCHETYPES ---

with tab_strat:
    st.subheader("Strategy mapping")

    st.write(
        f"Current configuration: **{duration} months**, shock index **{user_shock:.2f}**, "
        f"stress index **{user_stress:.2f}** → risk zone **{risk_zone}**."
    )
    st.write(f"Archetype: **{arch}**")

    if strat_list:
        st.markdown("### Activated strategies")
        for s in strat_list:
            highlight = (not focus_strategies) or (s["Name"] in focus_strategies)
            if not highlight:
                # de-emphasise non-selected strategies
                st.markdown(f"**{s['Name']}** (de-emphasised)")
                continue
            st.markdown(f"**{s['Name']}**")
            st.write(f"- Objective: {s['Objective']}")
            st.write(f"- Mechanism: {s['Mechanism']}")
            st.write(f"- Lead: {s['Lead']} | Horizon: {s['Horizon']}")
            st.markdown("---")
    else:
        st.info("No major Commonwealth interventions triggered under this configuration (monitoring mode).")

    st.markdown("### Correlation view")

    st.caption("Correlation matrix across supply shock, stress, prices, and macro outcomes.")
    fig_corr = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation matrix (25,000 simulations)"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.caption(
        "The coupling between the Supply Shock Index and Demand/Financial Stress Index "
        "is a key indicator of transition from short shock to systemic crisis."
    )
