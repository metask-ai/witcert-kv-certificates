# -*- coding: utf-8 -*-
"""p120 裁决:代际失效的**第二次因果确认** —— 六条全满足才算成立。

p119 已证 packonce 0.050 / everyread 1.000。但 every-read 是诊断配置,同时消除了
失效遗漏、写入时序和部分生命周期错误,**不能**据此唯一归因到"写入站点缺代际失效"。
本轮 every-read 全程关闭,两臂只差 WITCERT_NO_INVALIDATE:

  V1 两臂无请求错误(含错误的臂不是质量测量)
  V2 每臂 8 个 rank 文件齐全且 err 全空
  V3 inval_on 的 n_invalidate>0,**且 inval_off 的为 0** —— 双向证据,
     只看正向会漏掉"对照臂其实也失效了"这种失败模式
  V4 inval_on 的 c4 池 rel_mean 回到 q5 实测本征(0.02448)附近
  V5 inval_on 的 niah 恢复到接近 FP8 基线
  V6 inval_off 仍明显退化(否则两臂无差异,实验没有区分度)

六条全过的**结论边界**:代际失效缺失是 p118/p119 退化的主因,且写入站点失效是
充分修法。仍**不**覆盖:并发多请求、abort/preemption、Radix 开启、HiCache/HiSparse、
槽位驱逐复用、MTP/PD —— 这些路径各自还可能有独立的失效遗漏,需逐条覆盖。

python3 experiments/p120_verdict.py [--out-dir D]
"""
import argparse
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
Q5_REL_MEAN = 0.02448          # q5_pack_roundtrip 实测(真实 c4 条目,生产路径)


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT)
    a = ap.parse_args()

    base = _load(os.path.join(a.out_dir, "p118_ruler_base_off.json"))
    on = _load(os.path.join(a.out_dir, "p120_invalidate_inval_on.json"))
    off = _load(os.path.join(a.out_dir, "p120_invalidate_inval_off.json"))
    missing = [k for k, v in (("p118_base", base), ("inval_on", on),
                              ("inval_off", off)) if v is None]
    if missing:
        print(json.dumps({"verdict": "PENDING", "missing": missing,
                          "note": "产物不齐,不作裁决(缺数据 fail-closed)"},
                         ensure_ascii=False, indent=1))
        return 2

    def tot(d):
        return ((d.get("snapshot") or {}).get("all_ranks") or {})

    def c4(d):
        return (((d.get("snapshot") or {}).get("by_pool_all_ranks") or {})
                .get("c4") or {})

    ab, a_on, a_off = base.get("acc"), on.get("acc"), off.get("acc")
    C = {}
    C["V1_两臂无请求错误"] = {
        "ok": (on.get("n_error") or 0) == 0 and (off.get("n_error") or 0) == 0,
        "value": "on n_error=%s / off n_error=%s" % (on.get("n_error"),
                                                     off.get("n_error"))}
    C["V2_八rank齐全且err全空"] = {
        "ok": bool(tot(on).get("all_rank_err_clean")) and
              bool(tot(off).get("all_rank_err_clean")),
        "value": "on rank=%s clean=%s / off rank=%s clean=%s" % (
            tot(on).get("n_rank_files"), tot(on).get("all_rank_err_clean"),
            tot(off).get("n_rank_files"), tot(off).get("all_rank_err_clean"))}
    n_on, n_off = tot(on).get("n_invalidate"), tot(off).get("n_invalidate")
    C["V3_失效开关双向证据"] = {
        "ok": (n_on or 0) > 0 and (n_off or 0) == 0,
        "value": "on n_invalidate=%s(须>0)/ off n_invalidate=%s(须=0)" % (
            n_on, n_off)}
    rm = c4(on).get("rel_mean", -1)
    C["V4_c4保真度回到本征"] = {
        "ok": 0 <= rm <= 1.5 * Q5_REL_MEAN,
        "value": "on c4 rel_mean=%.5f(本征 %.5f,容许 ≤%.5f,对照臂 %.5f)" % (
            rm, Q5_REL_MEAN, 1.5 * Q5_REL_MEAN, c4(off).get("rel_mean", -1))}
    C["V5_失效开启后任务分恢复"] = {
        "ok": a_on is not None and ab is not None and a_on >= ab - 0.05,
        "value": "on acc=%.3f vs FP8 base=%.3f" % (a_on, ab)}
    C["V6_对照臂仍明显退化"] = {
        "ok": a_off is not None and ab is not None and a_off <= ab - 0.30,
        "value": "off acc=%.3f vs FP8 base=%.3f" % (a_off, ab)}

    ok = all(c["ok"] for c in C.values())
    rep = {
        "verdict": "INVALIDATION_CONFIRMED" if ok else "NOT_CONFIRMED",
        "criteria": C,
        "context": {
            "acc_fp8_base": ab, "acc_inval_on": a_on, "acc_inval_off": a_off,
            "c4_rel_mean_on": rm, "c4_rel_mean_off": c4(off).get("rel_mean"),
            "p119_reference": "packonce 0.050 / everyread 1.000(诊断配置)",
        },
        "claim_scope": (
            "六条全过 = 代际失效缺失是 p118/p119 退化的主因,且写入站点失效是充分修法。"
            "**不覆盖**:并发多请求、abort/preemption、Radix 开启、HiCache/HiSparse、"
            "槽位驱逐复用、MTP/PD —— 各路径可能有独立的失效遗漏,需逐条覆盖后才能"
            "声称生产就绪。"),
        "sources": {"base": "p118_ruler_base_off.json",
                    "on": "p120_invalidate_inval_on.json",
                    "off": "p120_invalidate_inval_off.json"},
        "generated_by": "p120_verdict.py",
    }
    p = os.path.join(a.out_dir, "p120_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-24s %s  %s" % (k, "PASS" if v["ok"] else "FAIL", v["value"]))
    print("裁决:%s  → %s" % (rep["verdict"], p))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
