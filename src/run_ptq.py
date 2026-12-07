import copy, torch, pandas as pd
from src.common import *

loaders = get_loaders()
def quant_weights(model, bits):
    m = copy.deepcopy(model); qmax = 2 ** (bits - 1) - 1
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight.data; s = w.abs().max() / qmax
            mod.weight.data = torch.round(w / s).clamp(-qmax, qmax) * s
    return m

rows = []
for s in [42, 43, 44]:
    base = SmallCNN(); base(torch.zeros(1, 1, SIZE, SIZE))
    base.load_state_dict(torch.load(f"models/smallcnn_fp32_seed{s}.pt", map_location="cpu"))
    for b in [32, 8, 6, 4, 3, 2]:
        m = base if b == 32 else quant_weights(base, b)
        y, p, pr = evaluate(m, loaders["val"])
        rows.append(dict(seed=s, bits=b, **report(y, p, pr)))
df = pd.DataFrame(rows); df.to_csv("results/ptq_weights_val.csv", index=False)
print(df.groupby("bits")[["acc", "sensitivity", "auc"]].mean().round(4))
