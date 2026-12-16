import torch, numpy as np, pandas as pd
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.util.cleanup import cleanup
from src.common import *
from src.models_q import QSmallCNN

CANDS = {   # name: (wb, ab, c, fc, csv, row filter, checkpoint pattern)
 "w8a8":    (8, 8, (16,32,64), 64, "results/qat_val.csv",  lambda d: (d.wb==8)&(d.ab==8), "models/q_w8a8_seed{s}.pt"),
 "w2a2":    (2, 2, (16,32,64), 64, "results/qat_val.csv",  lambda d: (d.wb==2)&(d.ab==2), "models/q_w2a2_seed{s}.pt"),
 "fcsmall": (4, 4, (16,32,64), 32, "results/slim_val.csv", lambda d: d.name=="fcsmall",   "models/q_fcsmall_w4a4_seed{s}.pt"),
 "slimmer": (4, 4, (8,16,16),  32, "results/slim_val.csv", lambda d: d.name=="slimmer",   "models/q_slimmer_w4a4_seed{s}.pt"),
}
x, _ = next(iter(get_loaders(batch=64)["val"]))        # real validation images

for name, (wb, ab, c, fc, csv, flt, ck) in CANDS.items():
    d = pd.read_csv(csv); d = d[flt(d)].sort_values("acc")
    seed = int(d.iloc[len(d) // 2]["seed"])            # median-accuracy seed
    m = QSmallCNN(4, 4, c=(8,16,16), fc=32)
    m.load_state_dict(torch.load("models/q_slimmer_w4a4_seed44.pt", map_location="cpu")); m.eval()
    raw, out = f"models/cand_{name}_raw.onnx", f"models/cand_{name}.onnx"
    export_qonnx(m, torch.zeros(1, 1, SIZE, SIZE), raw)
    cleanup(raw, out_file=out)
    mw = ModelWrapper("models/cand_slimmer.onnx")
    diffs, agree = [], 0
    for i in range(len(x)):
        o = list(execute_onnx(mw, {inp: x[i:i+1].numpy()}).values())[0]
        r = m(x[i:i+1]).detach().numpy()
        diffs.append(np.abs(o - r).max()); agree += int(o.argmax() == r.argmax())
    print(f"{name}: seed {seed}  max|dlogit|={max(diffs):.2e}  argmax agree {agree}/{len(x)}")
