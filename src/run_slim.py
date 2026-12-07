import os, torch, pandas as pd
from src.common import *
from src.models_q import QSmallCNN

THR = 0.20
WB, AB = 4, 4
VARIANTS = {                       # name: (channels, fc)
    "fcsmall": ((16, 32, 64), 32),
    "slim":    ((8, 16, 32), 64),
    "slimmer": ((8, 16, 16), 32),
}
OUT = "results/slim_val.csv"

def cost(c, fc, wb, ab):
    macs   = [62*62*c[0]*9, 29*29*c[1]*c[0]*9, 12*12*c[2]*c[1]*9, c[2]*36*fc, fc*2]
    params = [c[0]*9, c[1]*c[0]*9, c[2]*c[1]*9, c[2]*36*fc, fc*2]
    wbits  = [8, wb, wb, wb, 8]
    abits  = [8, ab, ab, ab, ab]       # input bits seen by each layer's MACs
    return dict(MACs_M=sum(macs)/1e6, params_k=sum(params)/1e3,
                BOPs_G=sum(m*w*a for m, w, a in zip(macs, wbits, abits))/1e9,
                weight_KB=sum(p*w for p, w in zip(params, wbits))/8/1000)

def at_thr(y, pr, t):
    pred = (pr >= t).astype(int)
    return dict(sens_thr=((pred == 1) & (y == 1)).sum() / (y == 1).sum(),
                spec_thr=((pred == 0) & (y == 0)).sum() / (y == 0).sum())

done = set(pd.read_csv(OUT)[["name", "seed"]].apply(tuple, axis=1)) if os.path.exists(OUT) else set()
for name, (c, fc) in VARIANTS.items():
    for s in [42, 43, 44]:
        if (name, s) in done: continue
        set_seed(s); loaders = get_loaders()
        model = fit(QSmallCNN(WB, AB, c=c, fc=fc), loaders, epochs=60, lr=1e-3)
        y, p, pr = evaluate(model, loaders["val"])
        r = dict(name=name, c=str(c), fc=fc, wb=WB, ab=AB, seed=s,
                 **report(y, p, pr), **at_thr(y, pr, THR), **cost(c, fc, WB, AB))
        pd.DataFrame([r]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        torch.save(model.state_dict(), f"models/q_{name}_w{WB}a{AB}_seed{s}.pt")
        print(name, s, round(r["acc"], 4), round(r["sensitivity"], 4))

df = pd.read_csv(OUT).drop(columns=["seed", "c"])
print(df.groupby("name").agg(["mean", "std"]).round(4).T)
