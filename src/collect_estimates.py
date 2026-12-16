import json, glob, os, re, csv
LUT_T, BRAM_T, DSP_T = 53200, 280, 220          # xc7z020, BRAM in 18K units
rows = []
for d in sorted(glob.glob("/home/oana/thesis/build/*_fps*")):
    m = re.match(r"(.+)_fps(\d+)$", os.path.basename(d))
    rep = d + "/report/"
    if not m or not os.path.exists(rep + "estimate_network_performance.json"): continue
    perf = json.load(open(rep + "estimate_network_performance.json"))
    res = json.load(open(rep + "estimate_layer_resources.json"))
    res = {k: v for k, v in res.items() if isinstance(v, dict) and k != "total"}
    lut = sum(v.get("LUT", 0) for v in res.values())
    bram = sum(v.get("BRAM_18K", 0) for v in res.values())
    dsp = sum(v.get("DSP", 0) for v in res.values())
    rows.append(dict(model=m[1], target_fps=int(m[2]),
        est_fps=round(perf["estimated_throughput_fps"]), latency_ms=perf["estimated_latency_ns"] / 1e6,
        bottleneck=perf["max_cycles_node_name"], max_cycles=perf["max_cycles"],
        LUT=lut, LUT_pct=round(100 * lut / LUT_T, 1), BRAM18K=bram,
        BRAM_pct=round(100 * bram / BRAM_T, 1), DSP=dsp, DSP_pct=round(100 * dsp / DSP_T, 1)))
w = csv.DictWriter(open("/home/oana/thesis/results/est_sweep.csv", "w"), fieldnames=rows[0].keys())
w.writeheader(); w.writerows(rows)
for r in rows: print(r)
