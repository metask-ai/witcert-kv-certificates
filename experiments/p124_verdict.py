# -*- coding: utf-8 -*-
"""p124 裁决:代际失效第二次因果确认(解码侧度量版,并发 4 口径)。

与 p120_verdict 的差异:
  · V4 改用 **decode_shadow.c4**(内核即将读到的 packed vs 此刻 FP8 源)——
    centry 侧度量已被 p120 证明对 c4 零区分度(双写者,构造性跨代比较);
  · 两臂均为并发 4、WORKERS=4 口径,**两臂之间严格 matched**;
    p118 base(串行)只作参考锚,V5/V6 主判据改为两臂差:
      V5 inval_on 绝对恢复(acc ≥ 0.95)
      V6 两臂拉开(acc_on − acc_off ≥ 0.5)
  · on 臂产物为 p124c(前两跑均因 /health 早于 fired up 导致评测抢跑饿死
    启动器判定、服务被杀,err=18;两份无效产物保留作 confounded 记录)。

python3 experiments/p124_verdict.py [--out-dir D]
"""
import argparse
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
Q5_REL_MEAN = 0.02448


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

    on = _load(os.path.join(a.out_dir, "p124c_conc_inval_on.json"))
    off = _load(os.path.join(a.out_dir, "p124_conc_inval_off.json"))
    base = _load(os.path.join(a.out_dir, "p118_ruler_base_off.json"))
    missing = [k for k, v in (("inval_on(p124b)", on), ("inval_off(p124)", off))
               if v is None]
    if missing:
        print(json.dumps({"verdict": "PENDING", "missing": missing},
                         ensure_ascii=False, indent=1))
        return 2

    def tot(d):
        return ((d.get("snapshot") or {}).get("all_ranks") or {})

    def dc4(d):
        return (((d.get("snapshot") or {}).get("decode_shadow_all_ranks") or {})
                .get("c4") or {})

    a_on, a_off = on.get("acc"), off.get("acc")
    ab = base.get("acc") if base else None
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
    rm_on, rm_off = dc4(on).get("rel_mean", -1), dc4(off).get("rel_mean", -1)
    C["V4_解码侧c4保真度回本征"] = {
        "ok": 0 <= rm_on <= 1.5 * Q5_REL_MEAN and rm_off > 5 * rm_on > 0,
        "value": "on rel_mean=%.5f(本征 %.5f,容许 ≤%.5f)/ off rel_mean=%.5f"
                 "(须 >5× on)" % (rm_on, Q5_REL_MEAN, 1.5 * Q5_REL_MEAN, rm_off)}
    C["V5_失效开启后任务分恢复"] = {
        "ok": a_on is not None and a_on >= 0.95,
        "value": "on acc=%.3f(须 ≥0.95;串行 base 参考=%s)" % (
            a_on, ("%.3f" % ab) if ab is not None else "缺")}
    C["V6_两臂明显拉开"] = {
        "ok": a_on is not None and a_off is not None and (a_on - a_off) >= 0.5,
        "value": "on−off = %.3f − %.3f = %.3f(须 ≥0.5)" % (
            a_on, a_off, a_on - a_off)}

    ok = all(c["ok"] for c in C.values())
    rep = {
        "verdict": "INVALIDATION_CONFIRMED" if ok else "NOT_CONFIRMED",
        "criteria": C,
        "caliber": ("两臂均并发 4(WORKERS=4)、PACK_EVERY_READ=0、radix off;"
                    "两臂之间严格 matched;p118 base 为串行口径仅作参考锚。"
                    "on 臂为 p124c 三跑(前两跑起服失败产物保留作 confounded)。"),
        "claim_scope": (
            "六条全过 = 代际失效缺失是退化主因,写入站点失效是充分修法,且该结论"
            "在并发 4 口径下同样成立。**不覆盖**:abort/preemption、Radix 开启、"
            "HiCache/HiSparse、驱逐复用、MTP/PD;并发口径下 off 臂退化幅度与串行"
            "不同(0.200 vs 0.050,槽位复用时序差异),属预期内变异。"),
        "sources": {"on": "p124c_conc_inval_on.json",
                    "off": "p124_conc_inval_off.json",
                    "base_ref": "p118_ruler_base_off.json"},
        "generated_by": "p124_verdict.py",
    }
    p = os.path.join(a.out_dir, "p124_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-26s %s  %s" % (k, "PASS" if v["ok"] else "FAIL", v["value"]))
    print("裁决:%s  → %s" % (rep["verdict"], p))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
