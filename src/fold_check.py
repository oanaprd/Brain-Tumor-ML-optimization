import sys, os, json
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
T = "/home/oana/thesis/"
C3 = {"fcsmall": 64, "w8a8": 64, "w2a2": 64, "slimmer": 16}   # channels entering FC1
name, fps = sys.argv[1], int(sys.argv[2]); tag = f"{name}_fps{fps}"
cfg = json.load(open(f"{T}build/{tag}/auto_folding_config.json"))

def dims():
    d = f"{T}build/{tag}/intermediate_models/"
    for f in ["step_apply_folding_config.onnx", "step_specialize_layers.onnx"]:
        if not os.path.exists(d + f): continue
        m, out = ModelWrapper(d + f), {}
        for n in m.graph.node:
            if "MVAU" in n.name:
                try:
                    op = getCustomOp(n); out[n.name] = (op.get_nodeattr("MW"), op.get_nodeattr("MH"))
                except Exception as e:
                    print("could not read", n.name, e)
        if out: return out
    return {}

D = dims()
if not D: sys.exit("no MVAU dimensions found: check the intermediate_models folder names")
for node, (mw, mh) in D.items():
    if node not in cfg: continue
    pe, simd = cfg[node].get("PE", 1), cfg[node].get("SIMD", 1)
    ch = C3[name] if mw == 36 * C3[name] else None
    def ok(s):
        return mw % s == 0 and ("_hls_" not in node or mw // s <= 1024) and (ch is None or ch % s == 0)
    if mh % pe: print(f"WARNING {node}: PE={pe} does not divide MH={mh}")
    if not ok(simd):
        new = next(s for s in range(simd, mw + 1) if ok(s))
        print(f"{node}: MW={mw} SIMD {simd} -> {new}"); cfg[node]["SIMD"] = new
    else:
        print(f"{node}: MW={mw} MH={mh} PE={pe} SIMD={simd} ok")
json.dump(cfg, open(f"{T}folds/{tag}.json", "w"), indent=2)
print("wrote", f"{T}folds/{tag}.json")
