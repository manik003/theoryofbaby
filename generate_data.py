"""Generate synthetic Monte Carlo simulation data for the dashboard."""
import numpy as np
import pandas as pd
import json
from pathlib import Path

np.random.seed(42)

OUT_DIR = Path(__file__).parent / "output"
OUT_DIR.mkdir(exist_ok=True)

N_SIMS = 25000
DURATIONS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18, 21, 24]
RISK_ZONES = ["Extreme", "High", "Low", "Medium"]

# --- Generate raw simulation data (sampled subset for CSV size) ---
rows = []
for d in DURATIONS:
    for _ in range(200):  # 200 representative sims per duration
        shock = np.clip(np.random.beta(2 + d * 0.3, 5) , 0, 1)
        stress = np.clip(np.random.beta(2 + d * 0.2, 4), 0, 1)
        brent_base = 82 + d * 3.5 + shock * 40 + np.random.normal(0, 8)
        jkm_base = 12 + d * 0.8 + shock * 15 + stress * 5 + np.random.normal(0, 3)
        gdp_impact = -0.1 - d * 0.08 - shock * 1.2 - stress * 0.8 + np.random.normal(0, 0.3)
        trade_balance = 2.0 - d * 0.25 + shock * 3.0 - stress * 4.0 + np.random.normal(0, 1.5)
        rows.append({
            "sim_id": len(rows),
            "duration_mo": d,
            "shock_idx": round(shock, 4),
            "stress_idx": round(stress, 4),
            "brent": round(brent_base, 2),
            "jkm": round(max(jkm_base, 5), 2),
            "gdp_impact": round(gdp_impact, 4),
            "trade_balance": round(trade_balance, 4),
        })

raw = pd.DataFrame(rows)
raw.to_csv(OUT_DIR / "raw_simulations.csv", index=False)

# --- Quantiles by duration ---
quant_rows = []
for d in DURATIONS:
    sub = raw[raw["duration_mo"] == d]
    quant_rows.append({
        "duration_mo": d,
        "brent_p10": round(sub["brent"].quantile(0.10), 2),
        "brent_p50": round(sub["brent"].quantile(0.50), 2),
        "brent_p90": round(sub["brent"].quantile(0.90), 2),
        "jkm_p10": round(sub["jkm"].quantile(0.10), 2),
        "jkm_p50": round(sub["jkm"].quantile(0.50), 2),
        "jkm_p90": round(sub["jkm"].quantile(0.90), 2),
        "gdp_p10": round(sub["gdp_impact"].quantile(0.10), 4),
        "gdp_p50": round(sub["gdp_impact"].quantile(0.50), 4),
        "gdp_p90": round(sub["gdp_impact"].quantile(0.90), 4),
        "trade_p10": round(sub["trade_balance"].quantile(0.10), 4),
        "trade_p50": round(sub["trade_balance"].quantile(0.50), 4),
        "trade_p90": round(sub["trade_balance"].quantile(0.90), 4),
    })

quant = pd.DataFrame(quant_rows)
quant.to_csv(OUT_DIR / "quantiles.csv", index=False)

# --- Risk matrix ---
def classify_risk(row):
    severity = (row["shock_idx"] + row["stress_idx"]) / 2.0
    if severity < 0.25:
        return "Low"
    elif severity < 0.45:
        return "Medium"
    elif severity < 0.70:
        return "High"
    else:
        return "Extreme"

raw["risk_zone"] = raw.apply(classify_risk, axis=1)
risk_matrix = raw.groupby(["duration_mo", "risk_zone"]).size().reset_index(name="count")
# ensure all zones present for each duration
full_index = pd.MultiIndex.from_product([DURATIONS, RISK_ZONES], names=["duration_mo", "risk_zone"])
risk_matrix = risk_matrix.set_index(["duration_mo", "risk_zone"]).reindex(full_index, fill_value=0).reset_index()
risk_matrix.to_csv(OUT_DIR / "risk_matrix.csv", index=False)

# --- Correlation matrix ---
corr_cols = ["shock_idx", "stress_idx", "brent", "jkm", "gdp_impact", "trade_balance"]
corr = raw[corr_cols].corr().round(3)
corr.to_csv(OUT_DIR / "correlations.csv")

# --- Dashboard config ---
config = {
    "metadata": {
        "simulations": N_SIMS,
        "durations": DURATIONS,
        "risk_zones": RISK_ZONES,
    },
    "panels": {
        "p_raw": "raw_simulations.csv",
        "p_quantiles": "quantiles.csv",
        "p_risk_matrix": "risk_matrix.csv",
        "p_correlations": "correlations.csv",
    }
}

with open(OUT_DIR / "dashboard_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("Data generated successfully in output/")
