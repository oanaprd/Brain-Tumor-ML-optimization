import copy, time, torch, torch.nn as nn, pandas as pd
from torchvision import models as tvm
from thop import profile
from src.common import *

class Gray(nn.Module):
    def __init__(self):
        super().__init__()
        m = tvm.resnet18(weights="IMAGENET1K_V1")
        w = m.conv1.weight.data.sum(1, keepdim=True)          # 64x1x7x7
        m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.conv1.weight.data = w
        m.fc = nn.Linear(512, 2)
        self.m = m
    def forward(self, x): return self.m((x - 0.449) / 0.226)  # ImageNet gray stats

rows = []
for s in [42, 43, 44]:
    set_seed(s); loaders = get_loaders()
    model = fit(Gray(), loaders, epochs=20, lr=3e-4)
    y, p, pr = evaluate(model, loaders["val"])
    r = report(y, p, pr); r["seed"] = s; rows.append(r); print(s, r)
    torch.save(model.state_dict(), f"models/resnet18_seed{s}.pt")

df = pd.DataFrame(rows)
m = copy.deepcopy(model).cpu().eval(); x = torch.zeros(1, 1, SIZE, SIZE)
macs, params = profile(copy.deepcopy(m), inputs=(x,), verbose=False)
with torch.no_grad():
    for _ in range(20): m(x)
    t = time.perf_counter()
    for _ in range(100): m(x)
df["macs_M"] = macs / 1e6; df["params_M"] = params / 1e6
df["cpu_ms"] = (time.perf_counter() - t) * 10
df.to_csv("results/resnet18_val.csv", index=False)
print(df.mean(numeric_only=True).round(4)); print(df.std(numeric_only=True).round(4))
