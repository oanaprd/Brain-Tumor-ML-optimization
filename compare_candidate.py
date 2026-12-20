
import torch
import numpy as np

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx

from src.common import *
from src.models_q import QSmallCNN


# 1. Load trained quantized model
m = QSmallCNN(4, 4, c=(16, 32, 64), fc=32)

checkpoint = "models/q_fcsmall_w4a4_seed44.pt"
onnx_file = "models/cand_fcsmall.onnx"

m.load_state_dict(torch.load(checkpoint, map_location="cpu"))
m.eval()

# 2. Load exported ONNX/QONNX model
mw = ModelWrapper(onnx_file)

inp = mw.graph.input[0].name
out_name = mw.graph.output[0].name

# 3. Load validation data
loaders = get_loaders(batch=64)
x, y = next(iter(loaders["val"]))

# 4. PyTorch reference inference
with torch.no_grad():
    ref = m(x).detach().cpu().numpy()

# 5. QONNX inference
onnx_outputs = []

for i in range(len(x)):
    result = execute_onnx(
        mw,
        {inp: x[i:i+1].cpu().numpy()}
    )
    onnx_outputs.append(result[out_name])

out = np.concatenate(onnx_outputs, axis=0)

# 6. Compare predictions
d = np.abs(out - ref).max(axis=1)

print("\n=== PyTorch vs QONNX comparison ===")
print("PyTorch output shape:", ref.shape)
print("QONNX output shape:", out.shape)
print("Per-image max diff:")
print("Median:", np.median(d))
print("Maximum:", d.max())
print("Images with diff > 1e-3:", (d > 1e-3).sum())
print("Total images:", len(d))
