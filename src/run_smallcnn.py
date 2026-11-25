import sys, time, copy, torch, pandas as pd
from thop import profile
from src.common import *

seeds = [42, 43, 44]
rows = []
for s in seeds:
    set_seed(s)
    loaders = get_loaders()
    model = SmallCNN()
    model(torch.zeros(1, 1, SIZE, SIZE))          # init LazyLinear (on CPU)
    model = fit(model, loaders, epochs=40)
    y, p, pr = evaluate(model, loaders["val"])
    r = report(y, p, pr); r["seed"] = s; rows.append(r)
    print(s, r)
    torch.save(model.state_dict(), f"models/smallcnn_fp32_seed{s}.pt")

df = pd.DataFrame(rows)
print(df.mean(numeric_only=True).round(4)); print(df.std(numeric_only=True).round(4))

# complexity and latency (last model)
m = copy.deepcopy(model).cpu().eval(); x = torch.zeros(1, 1, SIZE, SIZE)
macs, params = profile(copy.deepcopy(m), inputs=(x,), verbose=False)
with torch.no_grad():
    for _ in range(20): m(x)
    t = time.perf_counter()
    for _ in range(100): m(x)
lat = (time.perf_counter() - t) * 10
print(f"MACs={macs/1e6:.2f}M params={params/1e3:.1f}k latency={lat:.2f} ms")

df["macs_M"] = macs / 1e6; df["params_k"] = params / 1e3; df["cpu_ms"] = lat
df.to_csv("results/smallcnn_val.csv", index=False)
torch.onnx.export(m, x, "models/smallcnn_fp32.onnx", opset_version=13,
                  input_names=["input"], output_names=["logits"])
