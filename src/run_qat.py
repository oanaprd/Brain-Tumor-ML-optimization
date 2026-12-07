import os, sys, torch, pandas as pd
from src.common import *
from src.models_q import QSmallCNN

THR = 0.20                                   # operating threshold, chosen on val in Phase 2
CONFIGS = [(8, 8), (4, 4), (2, 2)]           # add (4, 8), (8, 4) if time allows
OUT = "results/qat_val.csv"

def at_thr(y, pr, t):
    pred = (pr >= t).astype(int)
    return dict(sens_thr=((pred == 1) & (y == 1)).sum() / (y == 1).sum(),
                spec_thr=((pred == 0) & (y == 0)).sum() / (y == 0).sum())

done = set(pd.read_csv(OUT)[["wb", "ab", "seed"]].apply(tuple, axis=1)) if os.path.exists(OUT) else set()
for wb, ab in CONFIGS:
    for s in [42, 43, 44]:
        if (wb, ab, s) in done: continue
        set_seed(s); loaders = get_loaders()
        model = QSmallCNN(wb, ab)
        model = fit(model, loaders, epochs=60, lr=1e-3)
        y, p, pr = evaluate(model, loaders["val"])
        r = dict(wb=wb, ab=ab, seed=s, **report(y, p, pr), **at_thr(y, pr, THR))
        pd.DataFrame([r]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        torch.save(model.state_dict(), f"models/q_w{wb}a{ab}_seed{s}.pt")
        print(r)

df = pd.read_csv(OUT)
print(df.groupby(["wb", "ab"]).agg(["mean", "std"]).round(4).T)
