import json, glob, os, re, pandas as pd
rows = []
for d in sorted(glob.glob("/home/oana/thesis/build_full_z2/*")):
    try:
        r = json.load(open(d + "/report/post_synth_resources.json"))["(top)"]
        p = json.load(open(d + "/report/rtlsim_performance.json"))
        t = open(d + "/report/post_route_timing.rpt").read()
        ws = re.search(r"Setup\s*:.*?Worst Slack\s+(-?[\d.]+)ns", t)
    except Exception as e:
        print("skip", d, e); continue
    rows.append(dict(design=os.path.basename(d), LUT=r["LUT"], LUT_pct=round(100 * r["LUT"] / 53200, 1),
        FF=r["FF"], BRAM36=r["BRAM_36K"], BRAM18=r["BRAM_18K"], DSP=r["DSP"],
        latency_cycles=p["latency_cycles"], interval_cycles=p["interval_cycles"],
        fps=round(p["stable_throughput[images/s]"]), setup_slack_ns=float(ws.group(1)) if ws else None))
df = pd.DataFrame(rows)
df.to_csv("/home/oana/thesis/results/real_builds_z2.csv", index=False)
print(df.to_string())
