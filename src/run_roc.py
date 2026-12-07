import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from src.common import *

loaders = get_loaders()
thr = np.linspace(0.05, 0.95, 19)
rows = []
plt.figure(figsize=(5, 5))
for s in [42, 43, 44]:
    m = SmallCNN(); m(torch.zeros(1, 1, SIZE, SIZE))
    m.load_state_dict(torch.load(f"models/smallcnn_fp32_seed{s}.pt", map_location="cpu"))
    y, p, pr = evaluate(m, loaders["val"])
    fpr, tpr, _ = roc_curve(y, pr)
    plt.plot(fpr, tpr, label=f"seed {s}")
    for t in thr:
        pred = (pr >= t).astype(int)
        rows.append(dict(seed=s, thr=round(t, 2),
                         sens=((pred == 1) & (y == 1)).sum() / (y == 1).sum(),
                         spec=((pred == 0) & (y == 0)).sum() / (y == 0).sum()))
plt.plot([0, 1], [0, 1], "k--", lw=0.5)
plt.xlabel("False positive rate"); plt.ylabel("Sensitivity"); plt.legend()
plt.savefig("results/smallcnn_roc.png", dpi=200, bbox_inches="tight")

df = pd.DataFrame(rows).groupby("thr").mean(numeric_only=True).drop(columns="seed")
df.to_csv("results/smallcnn_threshold_sweep.csv")
print(df.round(3))
