import torch.nn as nn
from brevitas.nn import QuantConv2d, QuantLinear, QuantReLU, QuantIdentity
from brevitas.quant import Uint8ActPerTensorFloat
from brevitas.inject.enum import ScalingImplType

class QSmallCNN(nn.Module):
    """wb/ab = weight/activation bits for the hidden layers.
    Input (8 bit) and final layer weights (8 bit) stay at 8 bits."""
    def __init__(self, wb=4, ab=4, c=(16, 32, 64), fc=64, n_classes=2):
        super().__init__()
        self.inp = QuantIdentity(act_quant=Uint8ActPerTensorFloat, bit_width=8,
                                 max_val=1.0, scaling_impl_type=ScalingImplType.CONST,
                                 return_quant_tensor=True)
        def blk(i, o, w):
            return nn.Sequential(
                QuantConv2d(i, o, 3, padding=0, bias=False, weight_bit_width=w),
                nn.BatchNorm2d(o),
                QuantReLU(bit_width=ab, return_quant_tensor=True),
                nn.MaxPool2d(2))
        # first conv gets 8-bit weights, the rest get wb
        self.f = nn.Sequential(blk(1, c[0], 8), blk(c[0], c[1], wb), blk(c[1], c[2], wb))
        self.flat = nn.Flatten()
        self.fc1 = QuantLinear(c[2] * 6 * 6, fc, bias=True, weight_bit_width=wb)
        self.act = QuantReLU(bit_width=ab, return_quant_tensor=True)
        self.fc2 = QuantLinear(fc, n_classes, bias=True, weight_bit_width=8)
    def forward(self, x):
        x = self.f(self.inp(x))
        return self.fc2(self.act(self.fc1(self.flat(x))))
