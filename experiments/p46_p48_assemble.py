# -*- coding: utf-8 -*-
"""P46/P48 汇总器:把 sglang.bench_serving 的 jsonl(H200 logs)合成
p46_longctx_serving.json(长上下文 TTFT/TPOT/分位矩阵)与
p48_pareto.json(并发–吞吐前沿,fp16 vs witcert 双曲线)。

在 H200 上运行:python p46_p48_assemble.py --logs /workspace/logs --out /workspace/rsc/experiments/out
"""
import argparse, glob, json, os, re

KEEP = ("completed", "concurrency", "duration", "output_throughput", "total_throughput",
        "request_throughput", "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms", "median_itl_ms", "p95_itl_ms",
        "p99_itl_ms", "median_e2e_latency_ms", "p90_e2e_latency_ms", "p99_e2e_latency_ms",
        "random_input_len", "random_output_len")


def take(fp):
    d = json.loads(open(fp).readline())
    return {k: d.get(k) for k in KEEP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="/workspace/logs")
    ap.add_argument("--out", default="/workspace/rsc/experiments/out")
    a = ap.parse_args()

    # ---- P48:p48_<cfg>_c<conc>.jsonl ----
    p48 = {"protocol": "Qwen2.5-7B,H200 单卡,random 1024in/256out,num_prompts=4×conc(16..1024),"
                       "sglang.bench_serving,单次;fp16 vs witcert(WITCERT_KV=1)", "curves": {}}
    for fp in sorted(glob.glob(os.path.join(a.logs, "p48_*_c*.jsonl"))):
        m = re.match(r"p48_(\w+)_c(\d+)\.jsonl", os.path.basename(fp))
        if not m:
            continue
        cfg, conc = m.group(1), int(m.group(2))
        p48["curves"].setdefault(cfg, {})[conc] = take(fp)
    if p48["curves"]:
        json.dump(p48, open(os.path.join(a.out, "p48_pareto.json"), "w"),
                  ensure_ascii=False, indent=1)
        for cfg, cur in p48["curves"].items():
            pts = [(c, round(v["output_throughput"], 1)) for c, v in sorted(cur.items())]
            print("p48", cfg, pts)

    # ---- P46:p46_<tag>_<cfg>_i<ilen>.jsonl + 覆盖率 stats ----
    p46 = {"protocol": "H200 单卡,random in∈{8192,32768}/128out,conc=16,num_prompts=64,单次;"
                       "witcert 档同时开 CERT+SAMPLE=1 记请求级覆盖率", "cells": {}}
    for fp in sorted(glob.glob(os.path.join(a.logs, "p46_*_i*.jsonl"))
                     + glob.glob(os.path.join(a.logs, "p46r_*_i*.jsonl"))):
        m = re.match(r"(p46r?)_(\w+?)_(fp16|witcert)_i(\d+)\.jsonl", os.path.basename(fp))
        if not m:
            continue
        pref, tag, cfg, ilen = m.groups()
        key = f"{tag}/{cfg}/i{ilen}" + ("/nograph" if pref == "p46r" else "")
        p46["cells"][key] = take(fp)
    for sf in glob.glob("/tmp/wc_p46_*.json") + glob.glob(os.path.join(a.out, "wc_p46_*.json")):
        try:
            st = json.load(open(sf))
            p46.setdefault("coverage", {})[os.path.basename(sf)] = {
                "coverage": st.get("coverage"), "n": st.get("n"),
                "fallback": st.get("fallback")}
        except Exception:
            pass
    if p46["cells"]:
        json.dump(p46, open(os.path.join(a.out, "p46_longctx_serving.json"), "w"),
                  ensure_ascii=False, indent=1)
        for k, v in sorted(p46["cells"].items()):
            print("p46", k, "ttft_med", v["median_ttft_ms"], "tpot_med", v["median_tpot_ms"],
                  "out_tps", round(v["output_throughput"], 1))


if __name__ == "__main__":
    main()
