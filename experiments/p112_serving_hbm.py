# -*- coding: utf-8 -*-
"""C 层 hbm_serving 产物生成:同负载双臂起服的 HBM 差分 + 总账。

输入:p112hbm_{native,staging1}.json(ruler_ab 双臂,native=无装配 FP8,
staging1=stage-B 单层共享 staging,同 manifest 同负载)。
输出:experiments/out/p112_serving_hbm.json,前向契约 gate.passed。

判据(可证伪,均为测量有效性而非收益阈值 —— 收益数字是报告不是门):
  H1 双臂 valid 且质量一致(acc 相等;native err=0 快照 0,staging1 8 rank)
  H2 字节真值恒等式:staging1_freed == (n_bufs-1) × buf0(张量直读口径)
  H3 字节模型:净差 = freed − (ring_bytes + packed_bytes)(全部张量直读);
     实测差中位数落在净差 ±max(100 MiB, 25%) 内(rank0 有既知基线不对称,
     用中位数;p112hbm 首轮教训:拿 freed 全额判 = 忘了 staging1 臂新增
     ring+packed,316 vs 639 被误判 FAIL)
  H4 manifest 一致(排除 run_id 外差异)且 code 锁定

口径:c128 stage-B 单臂替换 —— c4 池(32× 收益主体,Q4)未替换;
总账含 q0 加权投影(compressed_pool_saving=18.53% 为压缩池字节口径)。

python3 experiments/p112_serving_hbm.py [--run-id p112hbm] [--force]
"""
import argparse
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
MIB = 1024 * 1024


def _load(name):
    p = os.path.join(OUT, name)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p112hbm")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    nat = _load("%s_native.json" % a.run_id)
    st = _load("%s_staging1.json" % a.run_id)
    if nat is None or st is None:
        print(json.dumps({"verdict": "PENDING",
                          "missing": [t for t, d in
                                      (("native", nat), ("staging1", st))
                                      if d is None]}, ensure_ascii=False))
        return 2

    sw = (st.get("snapshot") or {}).get("pool_swap") or {}
    freed = sw.get("staging1_freed_bytes")
    buf0 = sw.get("staging1_buf0_bytes")
    nbuf = sw.get("staging1_n_bufs")
    hbm_n = nat.get("hbm_mib_per_gpu") or []
    hbm_s = st.get("hbm_mib_per_gpu") or []
    diffs = [x - y for x, y in zip(hbm_n, hbm_s)]

    C = {}
    C["H1_双臂有效且质量一致"] = (
        nat.get("valid") is True and st.get("valid") is True
        and (nat.get("n_error") or 0) == 0 and (st.get("n_error") or 0) == 0
        and nat.get("acc") == st.get("acc") and nat.get("acc") is not None
        and nat.get("n_rank_files") == 0 and st.get("n_rank_files") == 8)
    C["H2_字节真值恒等式"] = (
        isinstance(freed, int) and isinstance(buf0, int)
        and isinstance(nbuf, int) and freed == (nbuf - 1) * buf0)
    ring_b = sw.get("ring_bytes")
    packed_b = sw.get("packed_bytes")
    net = (freed - ring_b - packed_b) \
        if None not in (freed, ring_b, packed_b) else None
    med = sorted(diffs)[len(diffs) // 2] * MIB if diffs else None
    tol = max(100 * MIB, 0.25 * net) if net else 0
    C["H3_字节模型净差吻合"] = bool(
        net and med and net > 0 and abs(med - net) <= tol)
    m_n, m_s = nat.get("manifest") or {}, st.get("manifest") or {}
    mdiff = {k for k in set(m_n) | set(m_s) if m_n.get(k) != m_s.get(k)}
    C["H4_manifest一致且code锁定"] = (
        not mdiff and m_n.get("code") not in (None, "unset"))

    passed = all(C.values())
    freed_mib = round(freed / MIB, 2) if freed else None
    rep = {
        "what": "同负载双臂起服 HBM 差分:native FP8(无装配)vs stage-B "
                "staging1(ring+packed 真理源 + 单层共享 staging)",
        "machine": "hgx", "stack": "sglang 0.5.13.post1 TP/EP=8",
        "gate": {"passed": passed,
                 "criteria": {k: bool(v) for k, v in C.items()}},
        "summary": ("每GPU差 %s MiB(中位 %.1f)vs 字节净差 %.1f MiB"
                    "(freed %.1f − ring+packed %.1f);acc 双臂 %s" % (
                        diffs, (med or 0) / MIB, (net or 0) / MIB,
                        (freed or 0) / MIB,
                        ((ring_b or 0) + (packed_b or 0)) / MIB,
                        nat.get("acc"))) if diffs else "无 HBM 数据",
        "hbm_mib_per_gpu": {"native": hbm_n, "staging1": hbm_s,
                            "diff": diffs},
        "byte_truth": {"staging1_freed_bytes": freed,
                       "staging1_buf0_bytes": buf0,
                       "staging1_n_bufs": nbuf,
                       "ring_bytes": ring_b, "packed_bytes": packed_b,
                       "net_expected_bytes": net,
                       "measured_median_bytes": med,
                       "freed_mib_per_gpu": freed_mib,
                       "caliber": "untyped_storage().nbytes() 张量直读;"
                                  "freed = 池 %s 层缓冲中 %s 层被别名释放"
                                  % (nbuf, (nbuf - 1) if nbuf else None)},
        "ledger": {
            "realized": "c128 stage-B 单臂:池 %s→1 层共享 staging" % nbuf,
            "q0_weighted_projection": {
                "compressed_pool_saving": 0.1853,
                "caliber": "q0_sweep memory_weighted:压缩池字节口径,"
                           "c4(had64_INT6,32× 权重大头)+ c128;c4 替换属 "
                           "Q4 未完成 —— 本产物只落已实现部分的实测,投影"
                           "不计入 gate"},
        },
        "caliber": ("SMOKE 6-doc niah 同负载;WORKERS=4;65,536 context;"
                    "探针配置(双 CUDA graph 关,Radix 关)—— 生产双图配置"
                    "属 Q6;ring 129 页;nvidia-smi 口径含 allocator 缓存,"
                    "字节真值为准、实测差交叉核对"),
        "sources": {"native": "%s_native.json" % a.run_id,
                    "staging1": "%s_staging1.json" % a.run_id},
        "generated_by": "p112_serving_hbm.py",
    }
    outp = os.path.join(OUT, "p112_serving_hbm.json")
    if os.path.exists(outp) and not a.force:
        old = _load("p112_serving_hbm.json") or {}
        if old.get("generated_by") not in (None, "p112_serving_hbm.py"):
            print("拒绝覆盖他人产物(generated_by=%s);--force 覆盖"
                  % old.get("generated_by"))
            return 125
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-28s %s" % (k, "PASS" if v else "FAIL"))
    print("gate.passed=%s → %s" % (passed, outp))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
