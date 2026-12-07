import sys, torch, numpy as np
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.util.cleanup import cleanup
from src.common import *
from src.models_q import QSmallCNN

wb, ab, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = QSmallCNN(wb, ab); m(torch.zeros(1, 1, SIZE, SIZE))
m.load_state_dict(torch.load(f"models/q_w{wb}a{ab}_seed{seed}.pt", map_location="cpu"))
m.eval()
raw, clean = f"models/q_w{wb}a{ab}_raw.onnx", f"models/q_w{wb}a{ab}.onnx"
export_qonnx(m, torch.zeros(1, 1, SIZE, SIZE), raw)
cleanup(raw, out_file=clean)

mw = ModelWrapper(clean)
x = torch.rand(8, 1, SIZE, SIZE)
diffs = []
for i in range(8):
    out = execute_onnx(mw, {mw.graph.input[0].name: x[i:i+1].numpy()})
    ref = m(x[i:i+1]).detach().numpy()
    diffs.append(np.abs(list(out.values())[0] - ref).max())
print("max abs logit difference:", max(diffs))
