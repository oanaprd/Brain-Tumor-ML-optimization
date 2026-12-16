import numpy as np, torch
from src.common import get_loaders
from src.models_q import QSmallCNN
CANDS = {"w8a8": (8,8,(16,32,64),64,"models/q_w8a8_seed44.pt"),
         "w2a2": (2,2,(16,32,64),64,"models/q_w2a2_seed44.pt"),
         "fcsmall": (4,4,(16,32,64),32,"models/q_fcsmall_w4a4_seed44.pt"),
         "slimmer": (4,4,(8,16,16),32,"models/q_slimmer_w4a4_seed44.pt")}
xs, ys = [], []
for x, y in get_loaders(batch=128, workers=0)["val"]:
    xs.append(x.numpy()); ys.append(y.numpy())
x, y = np.concatenate(xs), np.concatenate(ys)
np.save("models/valall_x.npy", x); np.save("models/valall_y.npy", y)
for n, (wb, ab, c, fc, ck) in CANDS.items():
    m = QSmallCNN(wb, ab, c=c, fc=fc); m.load_state_dict(torch.load(ck, map_location="cpu")); m.eval()
    np.save(f"models/ref13_{n}.npy", m(torch.from_numpy(x)).detach().numpy())
print(x.shape)
