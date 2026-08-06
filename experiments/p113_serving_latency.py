# -*- coding: utf-8 -*-
"""C 层 serving_latency 产物生成:bench_serving 双臂对照。

输入:{rid}_{native,staging1}_bench.json(sglang bench_serving 原始输出)
     + {rid}_{native,staging1}.json(臂产物:manifest/质量锚/validity)。
输出:experiments/out/p113_serving_latency.json,前向契约 gate.passed。

判据(测量有效性 —— 收益数字是报告不是门):
  L1 双臂 bench 完成数 == 提交数(零失败请求)
  L2 双臂 bench 负载参数一致(ilen/olen/n/rate 同,seed=42)
  L3 双臂臂产物 valid 且质量锚一致(niah acc 相等)
  L4 manifest 一致(run_id 外)且 code 锁定

指标:吞吐(output tok/s)、TTFT(mean/median ms)、ITL(mean ms)、
cost_per_successful_output_token = duration×8GPU / total_output_tokens
(GPU·s/token,同硬件仅臂间可比)。

python3 experiments/p113_serving_latency.py [--run-id p113lat] [--force]
"""
import argparse
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def _load(name):
    try:
        with open(os.path.join(OUT, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def req(d, key, src):
    v = d.get(key)
    if v is None:
        raise SystemExit("硬门:%s 缺字段 %s(仪器坏)—— 不判 PASS" % (src, key))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p113lat")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    arms, bench = {}, {}
    for tag in ("native", "staging1"):
        arms[tag] = _load("%s_%s.json" % (a.run_id, tag))
        bench[tag] = _load("%s_%s_bench.json" % (a.run_id, tag))
    missing = [t for t in arms if arms[t] is None or bench[t] is None]
    if missing:
        print(json.dumps({"verdict": "PENDING", "missing": missing},
                         ensure_ascii=False))
        return 2

    M = {}
    for tag in ("native", "staging1"):
        b = bench[tag]
        src = "%s_bench" % tag
        dur = float(req(b, "duration", src))
        otok = float(req(b, "total_output_tokens", src))
        M[tag] = {
            "completed": req(b, "completed", src),
            "duration_s": round(dur, 2),
            "output_throughput_tok_s": round(
                float(req(b, "output_throughput", src)), 2),
            "mean_ttft_ms": round(float(req(b, "mean_ttft_ms", src)), 2),
            "median_ttft_ms": round(float(req(b, "median_ttft_ms", src)), 2),
            "mean_itl_ms": round(float(req(b, "mean_itl_ms", src)), 3),
            "total_output_tokens": int(otok),
            "cost_gpu_s_per_output_token": round(dur * 8 / max(otok, 1), 6),
        }

    C = {}
    n_prompt = (arms["native"].get("manifest") or {}).get("bench") or {}
    want_n = int(n_prompt.get("BENCH_N") or 32)
    C["L1_零失败请求"] = all(M[t]["completed"] == want_n for t in M)
    mb_n = (arms["native"].get("manifest") or {}).get("bench")
    mb_s = (arms["staging1"].get("manifest") or {}).get("bench")
    C["L2_负载参数一致"] = mb_n is not None and mb_n == mb_s
    C["L3_臂有效且质量锚一致"] = all(
        arms[t].get("valid") is True and (arms[t].get("n_error") or 0) == 0
        for t in arms) and arms["native"].get("acc") == \
        arms["staging1"].get("acc") is not None
    m_n = arms["native"].get("manifest") or {}
    m_s = arms["staging1"].get("manifest") or {}
    mdiff = {k for k in set(m_n) | set(m_s) if m_n.get(k) != m_s.get(k)}
    C["L4_manifest一致且code锁定"] = (
        not mdiff and m_n.get("code") not in (None, "unset"))

    passed = all(C.values())
    ratio = {k: round(M["staging1"][k] / M["native"][k], 4)
             for k in ("output_throughput_tok_s", "mean_ttft_ms",
                       "mean_itl_ms", "cost_gpu_s_per_output_token")
             if M["native"][k]}
    rep = {
        "what": "bench_serving 双臂:native FP8(无装配)vs stage-B staging1;"
                "吞吐/TTFT/ITL/每输出token GPU·s 成本",
        "machine": "hgx", "stack": "sglang 0.5.13.post1 TP/EP=8",
        "gate": {"passed": passed,
                 "criteria": {k: bool(v) for k, v in C.items()}},
        "summary": ("staging1/native:吞吐×%.3f TTFT×%.3f ITL×%.3f "
                    "成本×%.3f(仅臂间可比)" % (
                        ratio.get("output_throughput_tok_s", 0),
                        ratio.get("mean_ttft_ms", 0),
                        ratio.get("mean_itl_ms", 0),
                        ratio.get("cost_gpu_s_per_output_token", 0))),
        "metrics": M,
        "ratio_staging1_over_native": ratio,
        "caliber": ("random 数据集 seed=42,负载参数见 manifest.bench;"
                    "探针配置(双 CUDA graph 关,Radix 关)—— 非生产配置,"
                    "生产双图属 Q6;staging1 为每调用全量物化的未优化实现,"
                    "本数字是其**上界开销**;cost = duration×8GPU/输出token,"
                    "同硬件仅臂间可比"),
        "sources": {t: ["%s_%s.json" % (a.run_id, t),
                        "%s_%s_bench.json" % (a.run_id, t)] for t in arms},
        "generated_by": "p113_serving_latency.py",
    }
    outp = os.path.join(OUT, "p113_serving_latency.json")
    if os.path.exists(outp) and not a.force:
        old = _load("p113_serving_latency.json") or {}
        if old.get("generated_by") not in (None, "p113_serving_latency.py"):
            print("拒绝覆盖他人产物(generated_by=%s);--force 覆盖"
                  % old.get("generated_by"))
            return 125
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-24s %s" % (k, "PASS" if v else "FAIL"))
    print("gate.passed=%s → %s" % (passed, outp))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
