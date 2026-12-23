import sys, pandas as pd
target, repro = sys.argv[1], sys.argv[2]

def cmp_csv(name, key):
    import os
    tp, rp = f"{target}/{name}", f"{repro}/{name}"
    if not (os.path.exists(tp) and os.path.exists(rp)):
        print(f"\n=== {name} ===\n  MISSING (target={os.path.exists(tp)} repro={os.path.exists(rp)})"); return
    t = pd.read_csv(tp); r = pd.read_csv(rp)
    print(f"\n=== {name} ===")
    if key is None:
        key = t.columns[0]
    t = t.set_index(key).sort_index(); r = r.set_index(key).sort_index()
    ci = t.index.intersection(r.index)
    num_t = t.select_dtypes("number"); num_r = r.select_dtypes("number")
    cols = [c for c in num_t.columns if c in num_r.columns]
    print(f"  key={key}  rows target={len(t)} repro={len(r)} common={len(ci)}  numeric cols={len(cols)}")
    maxd = 0.0
    for c in cols:
        d = float((num_t.loc[ci, c] - num_r.loc[ci, c]).abs().max())
        maxd = max(maxd, d)
        flag = "" if d < 1e-9 else ("  ~" if d < 1e-4 else "  <-- CHECK")
        print(f"    {c:28s} max|d|={d:.3e}{flag}")
    verdict = "IDENTICAL (<1e-9)" if maxd < 1e-9 else ("MATCH within 1e-4" if maxd < 1e-4 else "DIFFERS")
    print(f"  >>> {name}: OVERALL max|d| = {maxd:.3e}  ->  {verdict}")

cmp_csv("metrics.csv", "model")
cmp_csv("permutation_results.csv", "model")
cmp_csv("per_sample_lisi.csv", None)
