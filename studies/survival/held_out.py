# Held-out C-index of the survival models on TCGA-BRCA, on the patients common to all.
#
# python held_out.py --input_csv v2reg=/path/a.csv graphmae=/path/b.csv [name=/path.csv ...]
#
# The CSVs come from prepare_dataframe.py. Every model gets the same folds, and the
# standardization and the Cox model are fitted on the training folds only. "+-" is the
# standard deviation across all test folds.

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from prepare_dataframe import SUBMITTER_ID


def held_out_c_index(data, features, train, test, penalizer):
    """Fit scaler and Cox model on *train*, return the C-index on *test*."""
    scaler = StandardScaler().fit(data.iloc[train][features])
    fit_data = pd.DataFrame(scaler.transform(data.iloc[train][features]), columns=features)
    fit_data[["time", "event"]] = data.iloc[train][["time", "event"]].to_numpy()
    cox = CoxPHFitter(penalizer=penalizer).fit(fit_data, "time", "event")
    risk = scaler.transform(data.iloc[test][features]) @ cox.params_[features].to_numpy()
    return concordance_index(data["time"].iloc[test], -risk, data["event"].iloc[test])


def main():
    parser = argparse.ArgumentParser(description="Held-out C-index by repeated k-fold CV.")
    parser.add_argument("--input_csv", nargs="+", required=True, metavar="NAME=CSV")
    parser.add_argument("--penalizer", type=float, default=0.1, help="Cox L2 penalty")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=5, help="KFold seeds 0, 1, ...")
    parser.add_argument("--jobs", type=int, default=4, help="parallel Cox fits")
    args = parser.parse_args()

    models = {}
    for item in args.input_csv:
        name, path = item.split("=", 1)
        models[name] = pd.read_csv(path).set_index(SUBMITTER_ID)
    common = sorted(set.intersection(*(set(d.index) for d in models.values())))
    models = {name: d.loc[common] for name, d in models.items()}
    labels = next(iter(models.values()))[["time", "event"]]
    for name, d in models.items():
        if not d[["time", "event"]].equals(labels):
            raise ValueError(f"{name}: survival labels differ from the first model")
    print(f"{len(common)} common patients, {labels['event'].sum()} events")

    splits = [
        split
        for seed in range(args.repetitions)
        for split in KFold(args.folds, shuffle=True, random_state=seed).split(common)
    ]
    for name, d in models.items():
        features = [c for c in d.columns if c.startswith("e") and c != "event"]
        scores = Parallel(n_jobs=args.jobs)(
            delayed(held_out_c_index)(d, features, train, test, args.penalizer)
            for train, test in splits
        )
        print(f"{name}: held-out C-index {np.mean(scores):.4f} +- {np.std(scores):.4f}", flush=True)


if __name__ == "__main__":
    main()
