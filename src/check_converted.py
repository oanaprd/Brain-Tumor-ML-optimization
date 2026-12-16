import sys, numpy as np
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
b = "/home/oana/thesis/build/fcsmall_fps1000/intermediate_models/"
x = np.load("/home/oana/thesis/models/val100_x.npy"); y = np.load("/home/oana/thesis/models/val100_y.npy")
for stage in ["step_qonnx_to_finn", "step_streamline"]:
    mw = ModelWrapper(b + stage + ".onnx"); inp = mw.graph.input[0].name
    print(stage, "input", inp, mw.get_tensor_shape(inp), mw.get_tensor_datatype(inp))
    for scale in [1.0, 255.0]:
        pred = [int(list(execute_onnx(mw, {inp: (x[i:i+1] * scale).astype(np.float32)}).values())[0].argmax())
                for i in range(len(x))]
        print(f"  input x{scale:.0f}: accuracy vs labels = {(np.array(pred) == y).mean():.2f}")
