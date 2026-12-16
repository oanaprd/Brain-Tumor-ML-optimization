import sys, numpy as np, torch
sys.path.insert(0, "/home/oana/thesis")
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.util.cleanup import cleanup
from src.models_q import QSmallCNN

CANDS = {   # name: (wb, ab, c, fc, checkpoint)
 "w8a8":    (8, 8, (16,32,64), 64, "models/q_w8a8_seed44.pt"),
 "w2a2":    (2, 2, (16,32,64), 64, "models/q_w2a2_seed44.pt"),
 "fcsmall": (4, 4, (16,32,64), 32, "models/q_fcsmall_w4a4_seed44.pt"),
 "slimmer": (4, 4, (8,16,16),  32, "models/q_slimmer_w4a4_seed44.pt"),
}
x = np.load("/home/oana/thesis/models/val100_x.npy")

def load(wb, ab, c, fc, ck):
    m = QSmallCNN(wb, ab, c=c, fc=fc)
    m.load_state_dict(torch.load("/home/oana/thesis/" + ck, map_location="cpu"))
    return m.eval()

for name, (wb, ab, c, fc, ck) in CANDS.items():
    exp = load(wb, ab, c, fc, ck)
    raw, out = f"/home/oana/thesis/models/finn_{name}_raw.onnx", f"/home/oana/thesis/models/finn_{name}.onnx"
    export_qonnx(exp, torch.zeros(1, 1, 64, 64), raw)
    cleanup(raw, out_file=out)
    ref_model = load(wb, ab, c, fc, ck)                      # fresh copy for the reference
    mw = ModelWrapper(out); inp = mw.graph.input[0].name
    d, agree = [], 0
    for i in range(len(x)):
        o = list(execute_onnx(mw, {inp: x[i:i+1]}).values())[0]
        r = ref_model(torch.from_numpy(x[i:i+1])).detach().numpy()
        d.append(np.abs(o - r).max()); agree += int(o.argmax() == r.argmax())
    print(f"{name}: max|dlogit|={max(d):.2e}  argmax agree {agree}/{len(x)}")
