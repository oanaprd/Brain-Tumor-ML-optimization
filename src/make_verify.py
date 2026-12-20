import sys, numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
T = "/home/oana/thesis/"
name, n = sys.argv[1], int(sys.argv[2])
x = np.load(T + "models/valall_x.npy")[:n]; y = np.load(T + "models/valall_y.npy")[:n]
mw = ModelWrapper(T + f"models/finn_{name}.onnx"); inp = mw.graph.input[0].name
out = np.concatenate([list(execute_onnx(mw, {inp: x[i:i+1]}).values())[0] for i in range(n)])
np.save(T + f"verify/{name}_in.npy", x.astype(np.float32)); np.save(T + f"verify/{name}_out.npy", out)
print(x.shape, out.shape, "QONNX accuracy on these:", (out.argmax(1) == y).mean())
