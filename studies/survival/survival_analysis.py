import os
import json
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are written to disk, never shown
import matplotlib.pyplot as plt  # noqa: E402

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.preprocessing import StandardScaler


# Names every output file, so set it to the model whose embeddings you passed in.
MODEL_TYPE = os.environ.get("SURVIVAL_MODEL_TYPE", "graphmae")
model_name_map = {
    "dino": "DINOv2",
    "dinov2": "DINOv2",
    "mae": "MAE",
    "graphmae": "GrapHist",
    "v2reg": "GrapHist++",
}


def _display_name(key):
    return model_name_map.get(key, key)

# Publication font. LaTeX is off unless SURVIVAL_USETEX=1, since rendering
# through it fails outright on a machine without a TeX installation.
plt.rcParams.update(
    {
        "text.usetex": os.environ.get("SURVIVAL_USETEX") == "1",
        "font.family": "serif",
        "font.serif": ["cm10"],
        "font.size": 22,
    }
)
plt.rc("text.latex", preamble=r"\usepackage{amsmath,bm}")
percent_formatter = plt.FuncFormatter(lambda x, _: "{:.0%}".format(x))


# Set the color for axes edges (spines)
plt.rcParams["axes.edgecolor"] = "darkgray"
# Enable the grid for the y-axis only
plt.rcParams["axes.grid"] = True  # Enable grid
plt.rcParams["grid.linestyle"] = "--"  # Optional: Set grid line style
plt.rcParams["grid.color"] = "lightgray"  # Optional: Set grid line color
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
# # Increase font of title, axes labels, and ticks
# plt.rcParams["axes.titlesize"] = 18
# plt.rcParams["axes.labelsize"] = 16
plt.rcParams["xtick.labelsize"] = 22
plt.rcParams["ytick.labelsize"] = 22


def _require_path(var, what):
    """Read a required path from the environment; no default is meaningful here."""
    val = os.environ.get(var)
    if not val:
        raise SystemExit(f"[ERROR] set {var} to the {what}")
    return val


input_csv = _require_path("SURVIVAL_INPUT_CSV", "survival input csv")
output_dir = _require_path("SURVIVAL_OUTPUT_DIR", "survival output directory")
os.makedirs(output_dir, exist_ok=True)

data = pd.read_csv(input_csv)
feature_cols = [c for c in data.columns if c.startswith("e") and c != "event"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data[feature_cols])
X_scaled = pd.DataFrame(X_scaled, columns=feature_cols, index=data.index)

cox_input = pd.concat([data[["time", "event"]], X_scaled], axis=1)

cph = CoxPHFitter(penalizer=0.1)  # penalizer helps with high-dimensional features
cph.fit(cox_input, duration_col="time", event_col="event")
cph.print_summary()

# Risk scores and groups
data["risk_score"] = cph.predict_partial_hazard(cox_input)
median_risk = data["risk_score"].median()
data["risk_group"] = (data["risk_score"] > median_risk).astype(int)  # 1=high, 0=low

# -------------------------------------------------------------------------
# KM by Cox risk group (high vs low risk)
# -------------------------------------------------------------------------
kmf = KaplanMeierFitter()

fig = plt.figure()
ax = plt.gca()
colors = {0: "#5F216E", 1: "#A0A5DC"}

for grp in sorted(data["risk_group"].unique()):
    mask = data["risk_group"] == grp
    label = "High risk" if grp == 1 else "Low risk"
    kmf.fit(
        durations=data.loc[mask, "time"],
        event_observed=data.loc[mask, "event"],
        label=label,
    )
    kmf.plot_survival_function(ax=ax, color=colors[grp])

plt.xlabel("Days")
plt.ylabel("Survival probability")
plt.title(f"{_display_name(MODEL_TYPE)}")

fig_path_pdf = os.path.join(output_dir, f"{MODEL_TYPE}_km_risk_groups.pdf")
plt.savefig(fig_path_pdf, bbox_inches="tight")
plt.close(fig)

# Log-rank test between risk groups
mask_low = data["risk_group"] == 0
mask_high = data["risk_group"] == 1
res_risk = logrank_test(
    data.loc[mask_low, "time"],
    data.loc[mask_high, "time"],
    event_observed_A=data.loc[mask_low, "event"],
    event_observed_B=data.loc[mask_high, "event"],
)

# -------------------------------------------------------------------------
# Save model + test results as JSON
# -------------------------------------------------------------------------
cox_summary_df = cph.summary.reset_index().rename(columns={"index": "variable"})
logrank_risk_df = res_risk.summary.reset_index().rename(columns={"index": "test"})

results = {
    "model_type": MODEL_TYPE,
    "n_samples": int(len(data)),
    "n_features": int(len(feature_cols)),
    "cox": {
        "concordance_index": float(cph.concordance_index_),
        "log_likelihood": float(cph.log_likelihood_),
        "summary": cox_summary_df.to_dict(orient="records"),
    },
    "logrank_risk_groups": {
        "test_statistic": float(res_risk.test_statistic),
        "p_value": float(res_risk.p_value),
        "summary": logrank_risk_df.to_dict(orient="records"),
    },
}

results_path = os.path.join(output_dir, f"{MODEL_TYPE}_survival_results.json")
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"Saved JSON results to: {results_path}")

# -------------------------------------------------------------------------
# Save per-patient outputs (for sanity checks / downstream use)
# -------------------------------------------------------------------------
out_cols = [
    "cases.submitter_id",
    "time",
    "event",
    "risk_score",
    "risk_group",
    "cluster",
]
# Only keep columns that actually exist
out_cols = [c for c in out_cols if c in data.columns]

patient_output_path = os.path.join(
    output_dir, f"{MODEL_TYPE}_patient_level_outputs.csv"
)
data[out_cols].to_csv(patient_output_path, index=False)

print(f"Saved patient-level outputs to: {patient_output_path}")
