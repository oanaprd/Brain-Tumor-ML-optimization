import sys, numpy as np, torch
sys.path.insert(0, "/home/oana/thesis")
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from src.models_q import QSmallCNN
T = "/home/oana/thesis/"
CANDS = {"w8a8": (8,8,(16,32,64),64,"models/q_w8a8_seed44.pt"),
         "w2a2": (2,2,(16,32,64),64,"models/q_w2a2_seed44.pt"),
         "fcsmall": (4,4,(16,32,64),32,"models/q_fcsmall_w4a4_seed44.pt"),
         "slimmer": (4,4,(8,16,16),32,"models/q_slimmer_w4a4_seed44.pt")}
x = np.load(T + "models/valall_x.npy"); y = np.load(T + "models/valall_y.npy")
def s(a, b):
    d = np.abs(a - b).max(1); return f"max={d.max():.1e} n>1e-3={(d > 1e-3).sum()}/{len(d)}"
for n, (wb, ab, c, fc, ck) in CANDS.items():
    m = QSmallCNN(wb, ab, c=c, fc=fc); m.load_state_dict(torch.load(T + ck, map_location="cpu")); m.eval()
    ref12 = m(torch.from_numpy(x)).detach().numpy(); ref13 = np.load(T + f"models/ref13_{n}.npy")
    mw = ModelWrapper(T + f"models/finn_{n}.onnx"); inp = mw.graph.input[0].name
    onx = np.concatenate([list(execute_onnx(mw, {inp: x[i:i+1]}).values())[0] for i in range(len(x))])
    acc = lambda l: (l.argmax(1) == y).mean()
    print(f"{n}: eager 0.13 vs 0.12: {s(ref13, ref12)} | eager 0.12 vs onnx: {s(ref12, onx)} | "
          f"acc 0.13={acc(ref13):.4f} 0.12={acc(ref12):.4f} onnx={acc(onx):.4f}")
