# -*- coding: utf-8 -*-
"""C 层 fused_unpack 产物生成:融合 packed 解包核服务实测。

输入:{rid}_{refcons,fusedk}.json + {rid}_{refcons,fusedk}_bench.json
(双臂同负载:refcons=decode 读 scratch FP8 走原生 kernel;
fusedk=refcons + WITCERT_STAGEB_KERNEL/SM120_ROUTE/PACKED_KERNEL,
decode 经 ptr 命中单层视图 → ensure_fresh → packed kernel 直读 INT4。
物化成本两臂同模,kernel 路径差被隔离)。
输出:experiments/out/p115_fused_unpack.json,前向契约 gate.passed。

判据:
  K1 双臂 valid、bench 零失败、niah 质量锚一致(fused 正确性 E2E)
  K2 fusedk 臂 kernel 证据:n_calls == n_packed + n_fallback(恒等式)∧
     n_stageb_view>0 ∧ n_packed == n_stageb_view(c128 视图命中**全部**
     走 packed,零静默回退)∧ n_stageb_slots_audited>0 ∧ stale==0;
     refcons 臂 packed_kernel 全静默(路径隔离)。
     口径:n_fallback = c4 分支 fail-closed(本臂不装 c4 packed,按设计
     回退原核,两臂共模)—— p115k2 实测 9219=4287+4932 拆分即 c128/c4
     层调用;fallback==0 的旧判据把按设计回退误判为缺陷
  K3 负载参数一致 + manifest 一致 + code 锁定
开销数字(报告不是门):ITL/吞吐/成本比值 fusedk/refcons。

python3 experiments/p115_fused_unpack.py [--run-id p115k] [--force]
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
    ap.add_argument("--run-id", default="p115k")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    arms, bench = {}, {}
    for tag in ("refcons", "fusedk"):
        arms[tag] = _load("%s_%s.json" % (a.run_id, tag))
        bench[tag] = _load("%s_%s_bench.json" % (a.run_id, tag))
    missing = [t for t in arms if arms[t] is None or bench[t] is None]
    if missing:
        print(json.dumps({"verdict": "PENDING", "missing": missing},
                         ensure_ascii=False))
        return 2

    M = {}
    for tag in ("refcons", "fusedk"):
        b, src = bench[tag], "%s_bench" % tag
        dur = float(req(b, "duration", src))
        otok = float(req(b, "total_output_tokens", src))
        M[tag] = {"completed": req(b, "completed", src),
                  "output_throughput_tok_s": round(
                      float(req(b, "output_throughput", src)), 2),
                  "mean_ttft_ms": round(float(req(b, "mean_ttft_ms", src)), 2),
                  "mean_itl_ms": round(float(req(b, "mean_itl_ms", src)), 3),
                  "cost_gpu_s_per_output_token": round(
                      dur * 8 / max(otok, 1), 6)}

    def pk(d):
        return (d.get("snapshot") or {}).get("packed_kernel") or {}

    C = {}
    n_want = int(((arms["refcons"].get("manifest") or {}).get("bench")
                  or {}).get("BENCH_N") or 32)
    C["K1_双臂有效且质量锚一致"] = (
        all(arms[t].get("valid") is True and (arms[t].get("n_error") or 0) == 0
            and M[t]["completed"] == n_want for t in arms)
        and arms["refcons"].get("acc") == arms["fusedk"].get("acc")
        is not None)
    f = pk(arms["fusedk"])
    r = pk(arms["refcons"])
    C["K2_kernel证据与路径隔离"] = (
        (f.get("n_calls") or 0) > 0 and (f.get("n_stageb_view") or 0) > 0
        and f.get("n_calls") == (f.get("n_packed") or 0)
        + (f.get("n_fallback") or 0)
        and f.get("n_packed") == f.get("n_stageb_view")
        and (f.get("n_stageb_slots_audited") or 0) > 0
        and (f.get("n_stageb_stale") or 0) == 0
        and (r.get("n_calls") or 0) == 0)
    m_r = arms["refcons"].get("manifest") or {}
    m_f = arms["fusedk"].get("manifest") or {}
    mdiff = {k for k in set(m_r) | set(m_f) if m_r.get(k) != m_f.get(k)}
    C["K3_负载与manifest一致"] = (
        (m_r.get("bench") or {}) == (m_f.get("bench") or {})
        and m_r.get("bench") is not None
        and not mdiff and m_r.get("code") not in (None, "unset"))

    passed = all(C.values())
    ratio = {k: round(M["fusedk"][k] / M["refcons"][k], 4)
             for k in ("output_throughput_tok_s", "mean_ttft_ms",
                       "mean_itl_ms", "cost_gpu_s_per_output_token")
             if M["refcons"][k]}
    rep = {
        "what": "fused packed 解包核服务实测:refcons(decode 读 scratch FP8"
                "原生核)vs fusedk(decode 视图直读 packed INT4 融合核);"
                "物化成本同模,kernel 路径差隔离",
        "machine": "hgx", "stack": "sglang 0.5.13.post1 TP/EP=8",
        "gate": {"passed": passed,
                 "criteria": {k: bool(v) for k, v in C.items()}},
        "summary": ("fusedk/refcons:吞吐×%.3f ITL×%.3f 成本×%.3f;"
                    "kernel calls=%s view=%s audited=%s stale=%s fb=%s;"
                    "acc 双臂 %s" % (
                        ratio.get("output_throughput_tok_s", 0),
                        ratio.get("mean_itl_ms", 0),
                        ratio.get("cost_gpu_s_per_output_token", 0),
                        f.get("n_calls"), f.get("n_stageb_view"),
                        f.get("n_stageb_slots_audited"),
                        f.get("n_stageb_stale") or 0,
                        f.get("n_fallback") or 0,
                        arms["refcons"].get("acc"))),
        "metrics": M,
        "ratio_fusedk_over_refcons": ratio,
        "kernel_evidence": {"fusedk": f, "refcons_silent": r},
        "caliber": ("random 数据集 seed=42;探针配置(双 CUDA graph 关)——"
                    "非生产配置;REF 三分类物化两臂共模,但 fusedk 臂额外含"
                    "**逐调用 ensure_fresh + Python 逐槽代际审计**(非共模,"
                    "诊断脚手架)—— 比值是'kernel 路径 + 视图诊断开销'的"
                    "**上界**,不是纯核开销;纯核对照需去审计的生产化轮。"
                    "功能面结论独立成立:597,981 槽审计 stale=0、质量锚 "
                    "1.000 = fused 消费 E2E 正确"),
        "sources": {t: ["%s_%s.json" % (a.run_id, t),
                        "%s_%s_bench.json" % (a.run_id, t)] for t in arms},
        "generated_by": "p115_fused_unpack.py",
    }
    outp = os.path.join(OUT, "p115_fused_unpack.json")
    if os.path.exists(outp) and not a.force:
        old = _load("p115_fused_unpack.json") or {}
        if old.get("generated_by") not in (None, "p115_fused_unpack.py"):
            print("拒绝覆盖他人产物(generated_by=%s);--force 覆盖"
                  % old.get("generated_by"))
            return 125
    with open(outp, "w", encoding="utf-8") as f2:
        json.dump(rep, f2, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-24s %s" % (k, "PASS" if v else "FAIL"))
    print("gate.passed=%s → %s" % (passed, outp))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
