import numpy as np, glob, re, sys
T = "/home/oana/thesis/"
name, fps = sys.argv[1], sys.argv[2]
d = f"{T}build_full_z2/{name}_fps{fps}_ver/verification_output/"
exp = np.load(f"{T}verify/{name}_out.npy")
y = np.load(T + "models/valall_y.npy")[:len(exp)]
fs = sorted(glob.glob(d + "verify_stitched_ip_rtlsim_*.npy"),
            key=lambda f: int(re.search(r"rtlsim_(\d+)_", f).group(1)))
hw = np.stack([np.load(f).reshape(-1) for f in fs])
print(name, fps, "| files:", len(fs), "SUCCESS:", sum("SUCCESS" in f for f in fs),
      "| argmax agrees:", (hw.argmax(1) == exp.argmax(1)).sum(), "/", len(exp),
      "| acc vs labels:", (hw.argmax(1) == y).mean(), "| max logit diff: %.1e" % np.abs(hw - exp).max())
