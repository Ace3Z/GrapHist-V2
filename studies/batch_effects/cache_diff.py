import sys, numpy as np
d1, d2 = sys.argv[1], sys.argv[2]
for m in ["DINOv2", "GrapHist", "MAE"]:
    a = np.load(f"{d1}/{m}.npz", allow_pickle=True)
    b = np.load(f"{d2}/{m}.npz", allow_pickle=True)
    ida = [str(x) for x in a["ids"]]; idb = [str(x) for x in b["ids"]]
    ema = np.asarray(a["emb"], float); emb = np.asarray(b["emb"], float)
    posa = {s: i for i, s in enumerate(ida)}; posb = {s: i for i, s in enumerate(idb)}
    common = [s for s in ida if s in posb]
    A = ema[[posa[s] for s in common]]; B = emb[[posb[s] for s in common]]
    md = float(np.abs(A - B).max()) if common else float("nan")
    print(f"  {m}: ids {len(ida)} vs {len(idb)} (common {len(common)}) | dim {ema.shape[1]} vs {emb.shape[1]} | max|d|={md:.3e}")
