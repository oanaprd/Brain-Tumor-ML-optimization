import numpy as np, glob, re
T = "/home/oana/thesis/"
d = T + "build_full_z2/fcsmall_fps2000_ver/verification_output/"
exp = np.load(T + "verify/fcsmall_out.npy")
y = np.load(T + "models/valall_y.npy")[:len(exp)]
fs = sorted(glob.glob(d + "verify_stitched_ip_rtlsim_*.npy"),
            key=lambda f: int(re.search(r"rtlsim_(\d+)_", f).group(1)))
hw = np.stack([np.load(f).reshape(-1) for f in fs])
print("files:", len(fs), "shape:", hw.shape)
print("argmax agrees with QONNX:", (hw.argmax(1) == exp.argmax(1)).sum(), "/", len(exp))
print("accuracy vs labels:", (hw.argmax(1) == y).mean(), "| max logit diff:", np.abs(hw - exp).max())
