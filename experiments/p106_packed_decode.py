# -*- coding: utf-8 -*-
"""Q2c ③(p106):sm120 参考路由 + packed decode 真实消费的判读。

臂 a(route):sm90 上强制 torch 参考 decode —— 输出 vs p105 FP8 基线,
  等价性 = 参考路径正确(贪心重启地板口径 6/8,p88);
臂 b(packed):c128 gather 换 packed 源 —— n_packed_rows>0 = attention
  真实消费 packed INT4;输出 vs 臂 a 的分歧应在地板量级。
口径:**验证档**(参考路径性能非生产 kernel);fail-closed(未 pack 行 FP8)。
python3 experiments/p106_packed_decode.py
"""
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def outs(name):
    return json.load(open(os.path.join(OUT, name)))["outputs"]


def match(a, b):
    return sum(1 for x, y in zip(a, b) if x == y), len(a)


def main():
    base = outs("p105_out.json")
    route = outs("p106_out_route.json")
    packed = outs("p106_out_packed.json")
    snap = json.load(open(os.path.join(OUT, "p106_packed_wc_q2f.json.rank0")))
    sr = snap.get("sm120_route") or {}
    pc = snap.get("packshadow_check") or {}
    m_rb, n = match(route, base)
    m_pr, _ = match(packed, route)
    gate = {
        "route_forced": bool(sr.get("forced")),
        "packed_rows_gt0": (sr.get("n_packed_rows") or 0) > 0,
        "err_none": snap.get("err") is None,
        "route_vs_base_at_floor": m_rb >= round(n * 0.65),   # 地板 75% 容 ~1.5
        "packed_vs_route_at_floor": m_pr >= round(n * 0.65),
        "selfcheck_stable": 0.05 < (pc.get("rel_mean") or 0) < 0.15,
    }
    ok = all(gate.values())
    rep = {"what": "Q2c ③:参考路由 + packed decode 真实消费(验证档)",
           "machine": "hgx",
           "caliber": ["参考路径(torch)性能非生产 kernel;fail-closed 到 FP8",
                       "输出等价按贪心重启地板 6/8(p88)口径,n=16 方向性"],
           "sm120_route": sr, "packshadow_check": pc,
           "outputs": {"route_vs_fp8base": f"{m_rb}/{n}",
                       "packed_vs_route": f"{m_pr}/{n}"},
           "gate": {"criteria": gate, "passed": ok}}
    rep["findings"] = {"0_headline": (
        "**packed INT4 真实消费(验证档)gate %s**(%d/%d):强制参考路由 %s;"
        "attention 消费 packed 行 %s;route vs FP8 基线输出 %s;packed vs route %s;"
        "自洽 rel %.1f%%"
        % ("PASS" if ok else "**FAIL**", sum(gate.values()), len(gate),
           sr.get("forced"), f"{sr.get('n_packed_rows', 0):,}",
           rep["outputs"]["route_vs_fp8base"], rep["outputs"]["packed_vs_route"],
           100 * (pc.get("rel_mean") or 0)))}
    dst = os.path.join(OUT, "p106_packed_decode.json")
    json.dump(rep, open(dst, "w"), ensure_ascii=False, indent=1)
    print("写出", dst)
    print(" ", rep["findings"]["0_headline"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
