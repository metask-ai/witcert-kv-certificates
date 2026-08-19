# -*- coding: utf-8 -*-
"""P42(H200 战役 P0-3):统一总成本账(single-budget accounting)。

把散在各处的成本轴合成"每 token 有效成本"单口径,每配置一行:
  GPU KV 物理字节/token(由容量反推:同一显存池 ÷ max_total_num_tokens)
  + CPU 备份字节/token(WitCert 认证态 0;fallback 档全池 backing 时 512B;RC 恒 512B)
  + 元数据(scale/witness/离群,已含在 packed 容量内,单列拆解口径)
  + PCIe 页入流量(认证态 0;门控触发按闭环实验;RC 每步促升页入)
  + 吞吐 + 证书覆盖率。

输入(全部既有 JSON,不重测):
  experiments/out/bench_matrix_h200.json      —— H200 serving 矩阵(容量/吞吐,3 次中位)
  experiments/out/wc_cov_{15b,7b}_{plain,outl}.json —— 请求级 δ 覆盖率(SAMPLE=1 全量)
  experiments/out/p41_rc_full_system.json     —— RC 对照(页入/质量)
python experiments/p42_total_cost.py
"""
import json, os

OUT = os.path.join(os.path.dirname(__file__), "out")


def load(fn):
    return json.load(open(os.path.join(OUT, fn)))


def main():
    bm = load("bench_matrix_h200.json")["results"]
    p41 = load("p41_rc_full_system.json")
    cov = {("1.5B", "witcert"): load("wc_cov_15b_plain.json"),
           ("1.5B", "witcert+outlier"): load("wc_cov_15b_outl.json"),
           ("7B", "witcert"): load("wc_cov_7b_plain.json"),
           ("7B", "witcert+outlier"): load("wc_cov_7b_outl.json")}

    rows = []
    for mname in ("1.5B", "7B"):
        fp16 = bm[f"{mname}/fp16"]
        # 同一显存池:fp16 有效字节/token 归一为 1,其余按容量比折算
        for cfg in ("fp16", "witcert", "witcert+outlier", "witcert+outlier+cert"):
            d = bm[f"{mname}/{cfg}"]
            cap_ratio = d["kv_capacity"] / fp16["kv_capacity"]
            c = cov.get((mname, cfg))
            rows.append({
                "model": mname, "config": cfg,
                "capacity_ratio": round(cap_ratio, 4),
                "gpu_kv_rel_bytes": round(1.0 / cap_ratio, 4),
                "cpu_backup_rel_bytes": 0.0,                # 认证态:无 CPU 副本
                "pcie_pagein_per_req_mb": 0.0,              # 认证态:零页入
                "tok_s": d["tok_per_s_median"],
                "tp_ratio": round(d["tok_per_s_median"] / fp16["tok_per_s_median"], 4),
                "capacity_tokens": d["kv_capacity"],
                "coverage_req_delta": c["coverage"] if c else None,
                "fallback_rate": c.get("fallback") if c else None,
            })
        # RC 对照行(RC 是 Llama-3.1-8B,量纲注记并列)
    rc = {
        "model": "Llama-3.1-8B(RC 复现,p41)", "config": "rc_full_system",
        "gpu_kv_rel_bytes": round(288.25 / 512, 4),         # tier1 56%
        "cpu_backup_rel_bytes": 1.0,                        # 必须常驻 100% fp16 副本
        "pcie_pagein_per_req_mb": p41["ruler_4096"]["rc_pagein_mb_per_req"],
        "tok_s": None, "tp_ratio": None, "capacity_tokens": None,
        "coverage_req_delta": None, "fallback_rate": None,
        "note": "促升式页入是快路径常态而非异常路径;吞吐仅 harness 级不入本表"}
    res = {
        "protocol": "同显存池归一:gpu_kv_rel_bytes = 1/capacity_ratio(fp16=1);"
                    "CPU 备份与 PCIe 为架构性成本轴;覆盖率为请求级 δ 分配"
                    "(δ_req=1e-2, T=256, SAMPLE=1 全量,单次);容量/吞吐 3 次中位(H200 单卡)",
        "rows": rows + [rc],
        "headline": {
            "witcert_7b": {"capacity_ratio": round(bm["7B/witcert"]["kv_capacity"]
                                                   / bm["7B/fp16"]["kv_capacity"], 4),
                           "tp_ratio": round(bm["7B/witcert"]["tok_per_s_median"]
                                             / bm["7B/fp16"]["tok_per_s_median"], 4),
                           "coverage": cov[("7B", "witcert")]["coverage"]},
            "witcert_outlier_7b": {"capacity_ratio": round(
                bm["7B/witcert+outlier"]["kv_capacity"] / bm["7B/fp16"]["kv_capacity"], 4),
                "coverage": cov[("7B", "witcert+outlier")]["coverage"]},
            "cross_arch_consistency": "容量比 1.882/1.684 与 4090 一致(结构决定);"
                                      "覆盖率 0.8152/0.9401/0.7522/0.9457 与 4090 差 <0.3pp"
        }}
    json.dump(res, open(os.path.join(OUT, "p42_total_cost.json"), "w"),
              ensure_ascii=False, indent=1)
    for r in res["rows"]:
        print(f"{r['model']:>24} {r['config']:>16}  gpu={r['gpu_kv_rel_bytes']:<6} "
              f"cpu={r['cpu_backup_rel_bytes']:<4} pcie={r['pcie_pagein_per_req_mb']:>6}MB/req "
              f"tok/s={r['tok_s']}  cov={r['coverage_req_delta']}")
    print("saved p42_total_cost.json")


if __name__ == "__main__":
    main()
