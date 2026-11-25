import torch, copy
from thop import profile
from src.common import *

m = SmallCNN(); m(torch.zeros(1, 1, SIZE, SIZE))
m.load_state_dict(torch.load("models/smallcnn_fp32_seed44.pt", map_location="cpu"))
m.eval(); x = torch.zeros(1, 1, SIZE, SIZE)
torch.onnx.export(m, x, "models/smallcnn_fp32.onnx", opset_version=13,
                  input_names=["input"], output_names=["logits"], dynamo=False)
print("exported")
