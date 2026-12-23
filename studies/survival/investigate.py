# Cox proportional-hazards and Kaplan-Meier survival analysis on TCGA-BRCA.
#
# python investigate.py \
#     --input_csv /path/to/tcga_brca_<model>_survival_analysis.csv \
#     --output_dir /path/to/outputs/<model> \
#     --model_type <model>

import os
import json
import argparse

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are written to disk, never shown
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test


def main():
    parser = argparse.ArgumentParser(
        description="Cox PH + Kaplan-Meier survival analysis on patient embeddings."
    )
    parser.add_argument(
        "--input_csv", required=True, help="CSV from prepare_dataframe.py"
    )
    parser.add_argument("--output_dir", required=True, help="Where to write results")
    parser.add_argument(
        "--model_type", required=True, help="Label used in output filenames"
    )
    parser.add_argument(
        "--penalizer",
        type=float,
        default=0.1,
        help="Cox L2 penalty; needed for high-dimensional embeddings (default: 0.1)",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for KMeans (default: 0)"
    )
    args = parser.parse_args()

    model_type = args.model_type
    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    data = pd.read_csv(args.input_csv)
    feature_cols = [c for c in data.columns if c.startswith("e") and c != "event"]
    print(f"{len(data)} patients, {len(feature_cols)} embedding features")

    # -------------------------------------------------------------------------
    # Cox proportional hazards model
    # -------------------------------------------------------------------------
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(data[feature_cols]),
        columns=feature_cols,
        index=data.index,
    )
    cox_input = pd.concat([data[["time", "event"]], X_scaled], axis=1)

    cph = CoxPHFitter(penalizer=args.penalizer)
    cph.fit(cox_input, duration_col="time", event_col="event")
    cph.print_summary()

    # Risk scores and groups
    data["risk_score"] = cph.predict_partial_hazard(cox_input)
    median_risk = data["risk_score"].median()
    data["risk_group"] = (data["risk_score"] > median_risk).astype(int)  # 1=high, 0=low

    # -------------------------------------------------------------------------
    # KM by embedding-derived clusters (from original embedding space)
    # -------------------------------------------------------------------------
    kmeans = KMeans(n_clusters=2, random_state=args.seed)
    data["cluster"] = kmeans.fit_predict(data[feature_cols])

    kmf = KaplanMeierFitter()

    fig1 = plt.figure()
    for cl in sorted(data["cluster"].unique()):
        mask = data["cluster"] == cl
        kmf.fit(
            durations=data.loc[mask, "time"],
            event_observed=data.loc[mask, "event"],
            label=f"Cluster {cl}",
        )
        kmf.plot_survival_function()

    plt.xlabel("Days")
    plt.ylabel("Survival probability")
    plt.title("KM curves by embedding-derived clusters")

    fig1_path_pdf = os.path.join(args.output_dir, f"{model_type}_km_clusters.pdf")
    plt.savefig(fig1_path_pdf, bbox_inches="tight")
    plt.close(fig1)

    mask0 = data["cluster"] == 0
    mask1 = data["cluster"] == 1
    res_clusters = logrank_test(
        data.loc[mask0, "time"],
        data.loc[mask1, "time"],
        event_observed_A=data.loc[mask0, "event"],
        event_observed_B=data.loc[mask1, "event"],
    )

    # -------------------------------------------------------------------------
    # KM by Cox risk group (high vs low risk)
    # -------------------------------------------------------------------------
    kmf = KaplanMeierFitter()

    fig2 = plt.figure()
    for grp in sorted(data["risk_group"].unique()):
        mask = data["risk_group"] == grp
        label = "High risk" if grp == 1 else "Low risk"
        kmf.fit(
            durations=data.loc[mask, "time"],
            event_observed=data.loc[mask, "event"],
            label=label,
        )
        kmf.plot_survival_function()

    plt.xlabel("Days")
    plt.ylabel("Survival probability")
    plt.title("KM curves by Cox risk group")

    fig2_path_pdf = os.path.join(args.output_dir, f"{model_type}_km_risk_groups.pdf")
    plt.savefig(fig2_path_pdf, bbox_inches="tight")
    plt.close(fig2)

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
    logrank_clusters_df = res_clusters.summary.reset_index().rename(
        columns={"index": "test"}
    )
    logrank_risk_df = res_risk.summary.reset_index().rename(columns={"index": "test"})

    results = {
        "model_type": model_type,
        "n_samples": int(len(data)),
        "n_features": int(len(feature_cols)),
        "cox": {
            "concordance_index": float(cph.concordance_index_),
            "log_likelihood": float(cph.log_likelihood_),
            "penalizer": float(args.penalizer),
            "summary": cox_summary_df.to_dict(orient="records"),
        },
        "logrank_clusters": {
            "test_statistic": float(res_clusters.test_statistic),
            "p_value": float(res_clusters.p_value),
            "summary": logrank_clusters_df.to_dict(orient="records"),
        },
        "logrank_risk_groups": {
            "test_statistic": float(res_risk.test_statistic),
            "p_value": float(res_risk.p_value),
            "summary": logrank_risk_df.to_dict(orient="records"),
        },
        "figures": {
            "km_clusters_pdf": fig1_path_pdf,
            "km_risk_groups_pdf": fig2_path_pdf,
        },
    }

    results_path = os.path.join(args.output_dir, f"{model_type}_survival_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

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
    out_cols = [c for c in out_cols if c in data.columns]

    patient_output_path = os.path.join(
        args.output_dir, f"{model_type}_patient_level_outputs.csv"
    )
    data[out_cols].to_csv(patient_output_path, index=False)

    print(f"\nC-index: {cph.concordance_index_:.4f}")
    print(f"Log-rank p (risk groups): {res_risk.p_value:.3e}")
    print(f"Saved JSON results to: {results_path}")
    print(f"Saved patient-level outputs to: {patient_output_path}")


if __name__ == "__main__":
    main()
