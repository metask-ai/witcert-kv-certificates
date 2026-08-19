# -*- coding: utf-8 -*-
"""p119 裁决:freshness 假设的因果判定 —— 六条条件全满足才算成立。

条件(2026-08-02 评审给定,逐条机器判定,不靠人读日志):
  C1 两臂都没有请求错误(n_error==0)
  C2 每臂 8 个 rank 文件齐全,且**全部** err=null
     —— 此前 launcher 只存 rank0 的 err,另外七个 rank 打包异常时产物仍显示
        err=null,是审计漏洞
  C3 everyread 的 n_refill_every > 0(读路径开关真的生效)
  C4 everyread 的 rel 回到量化器本征水平(mean≈2.45%,max≈3.04%)
  C5 everyread 的 RULER 从 ~5% 恢复到接近 FP8 基线
  C6 pack-once 仍明显退化(否则两臂无差异,实验没有区分度)

**结论的措辞边界**:六条全过只能得到"freshness / 代际一致性问题是主因"。
every-read 同时消除了失效遗漏、写入时序和部分生命周期错误,**不能**据此唯一
归因到"free_compressed 缺 invalidate()"。唯一归因需要第二次因果确认:实现
真正的释放失效(或 (slot, generation) 版本号),关掉 every-read 后重测 matched。

python3 experiments/p119_verdict.py --ranks <rank 快照目录> [--out-dir D]
"""
import argparse
import glob
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
Q5_REL_MEAN = 0.02448   # q5_pack_roundtrip 实测(真实 c4 条目,生产路径三档同值)
Q5_REL_MAX = 0.0304


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def cluster_ranks(ranks_dir):
    """按**计数器归零**分臂,不按时间断层。

    时间断层判据已被实测证伪:切臂后新服务在起服暖机阶段(约 1 分钟内)就开始
    写 rank 文件,两臂的快照时间是连续的。可靠的分界是 `n_checked` 回落 ——
    每臂重起进程即从 0 重新累计。
    """
    per_rank = {}
    for p in glob.glob(os.path.join(ranks_dir, "*_wc_p119.json.rank*")):
        base = os.path.basename(p)
        try:
            mt = int(base.split("_", 1)[0])
        except ValueError:
            continue
        per_rank.setdefault(base.rsplit(".rank", 1)[-1], []).append((mt, p))

    segs_by_rank = {}
    for rk, items in per_rank.items():
        items.sort()
        segs, cur, last_n = [], [], -1
        for mt, p in items:
            d = _load(p) or {}
            n = int(((d.get("packshadow_check") or {}).get("n_checked")) or 0)
            if n < last_n and cur:          # 计数回落 = 新臂
                segs.append(cur); cur = []
            cur.append((mt, p, d))
            last_n = n
        if cur:
            segs.append(cur)
        segs_by_rank[rk] = segs

    n_seg = max((len(v) for v in segs_by_rank.values()), default=0)
    out = []
    for i in range(n_seg):
        ranks, ev = {}, 0
        for rk, segs in segs_by_rank.items():
            if i >= len(segs):
                continue
            mt, p, d = segs[i][-1]          # 该臂该 rank 的终态快照
            ranks[rk] = p
            ev += int(((d.get("packed_kernel") or {}).get("n_refill_every")) or 0)
        out.append({"ranks": ranks, "n_refill_every": ev})
    return out


def rank_audit(cluster):
    """C2:8 个 rank 齐全 + 全部 err=null;顺带跨 rank 汇总计数与保真度。"""
    if cluster is None:
        return {"n_rank_files": 0, "errors": {}, "ok": False}
    errs, tot = {}, {"n_repack": 0, "n_refill_every": 0, "n_fill_on_demand": 0,
                     "rel_sum": 0.0, "n_checked": 0, "rel_max": 0.0}
    for rk, p in sorted(cluster["ranks"].items()):
        d = _load(p)
        if d is None:
            errs["rank" + rk] = "产物不可读"
            continue
        if d.get("err") is not None:
            errs["rank" + rk] = str(d["err"])[:200]
        pk = d.get("packed_kernel") or {}
        ps = d.get("packshadow_check") or {}
        tot["n_repack"] += int(d.get("n_repack") or 0)
        tot["n_refill_every"] += int(pk.get("n_refill_every") or 0)
        tot["n_fill_on_demand"] += int(pk.get("n_fill_on_demand") or 0)
        tot["rel_sum"] += float(ps.get("rel_sum") or 0.0)
        tot["n_checked"] += int(ps.get("n_checked") or 0)
        tot["rel_max"] = max(tot["rel_max"], float(ps.get("rel_max") or 0.0))
    tot["rel_mean"] = tot["rel_sum"] / max(1, tot["n_checked"])
    n = len(cluster["ranks"])
    return {"n_rank_files": n, "errors": errs, "totals": tot,
            "ok": n == 8 and not errs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True, help="rank 快照目录(<mtime>_wc_p119.json.rankN)")
    ap.add_argument("--out-dir", default=OUT)
    a = ap.parse_args()

    base = _load(os.path.join(a.out_dir, "p118_ruler_base_off.json"))
    po = _load(os.path.join(a.out_dir, "p119_freshness_packonce.json"))
    ev = _load(os.path.join(a.out_dir, "p119_freshness_everyread.json"))
    # 分臂靠内容:n_refill_every>0 的段是 everyread(读路径全量重填只在该臂开)。
    # 顺序假设(先 packonce 后 everyread)只作兜底,不作主判据。
    cl = cluster_ranks(a.ranks)
    seg_ev = next((s for s in reversed(cl) if s["n_refill_every"] > 0), None)
    seg_po = next((s for s in cl if s["n_refill_every"] == 0), None)
    au_po = rank_audit(seg_po)
    au_ev = rank_audit(seg_ev)

    C, missing = {}, [k for k, v in (("p118_base", base), ("packonce", po),
                                     ("everyread", ev)) if v is None]
    if missing:
        rep = {"verdict": "PENDING", "missing": missing,
               "note": "产物不齐,不作裁决(缺数据 fail-closed,不降级成结论)"}
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 2

    ab, apo, aev = base.get("acc"), po.get("acc"), ev.get("acc")
    C["C1_两臂无请求错误"] = {
        "ok": (po.get("n_error") or 0) == 0 and (ev.get("n_error") or 0) == 0,
        "value": "packonce n_error=%s / everyread n_error=%s" % (
            po.get("n_error"), ev.get("n_error"))}
    C["C2_八rank齐全且err全空"] = {
        "ok": au_po["ok"] and au_ev["ok"],
        "value": "packonce n=%s errs=%s / everyread n=%s errs=%s" % (
            au_po["n_rank_files"], au_po["errors"] or "无",
            au_ev["n_rank_files"], au_ev["errors"] or "无")}
    # 计数与保真度以**臂终态产物**(launcher 收尾时的跨 rank 汇总)为准;
    # rank 快照是飞行中采样,只用于逐 rank err 审计与分臂。
    ev_tot = ((ev.get("snapshot") or {}).get("all_ranks")
              or au_ev.get("totals", {}) or {})
    po_tot = ((po.get("snapshot") or {}).get("all_ranks")
              or au_po.get("totals", {}) or {})
    nre = ev_tot.get("n_refill_every", 0)
    C["C3_读路径开关生效"] = {"ok": (nre or 0) > 0, "value": "n_refill_every=%s" % nre}
    rm = ev_tot.get("rel_mean", -1)
    rx = ev_tot.get("rel_max", -1)
    C["C4_保真度回到量化器本征"] = {
        "ok": 0 <= rm <= 1.5 * Q5_REL_MEAN and 0 <= rx <= 2.0 * Q5_REL_MAX,
        "value": "rel_mean=%.5f(基准 %.5f,容许 ≤%.5f)rel_max=%.4f(基准 %.4f,容许 ≤%.4f)"
                 % (rm, Q5_REL_MEAN, 1.5 * Q5_REL_MEAN, rx, Q5_REL_MAX, 2.0 * Q5_REL_MAX)}
    C["C5_everyread任务分恢复"] = {
        "ok": aev is not None and ab is not None and aev >= ab - 0.05,
        "value": "everyread acc=%.3f vs FP8 base=%.3f" % (aev, ab)}
    C["C6_packonce仍明显退化"] = {
        "ok": apo is not None and ab is not None and apo <= ab - 0.30,
        "value": "packonce acc=%.3f vs FP8 base=%.3f" % (apo, ab)}

    ok = all(c["ok"] for c in C.values())
    # 语境量:两臂同一指标的改善倍数。C4 用绝对阈值(用户判据"回到约 2.45%"),
    # 但若 C4 边缘不过,这个比值能区分"仍有残余陈旧"与"q5 基准取样偏窄"。
    po_rel = po_tot.get("rel_mean")
    ratio = (po_rel / rm) if (po_rel and rm and rm > 0) else None
    rep = {
        "verdict": "FRESHNESS_CONFIRMED" if ok else "NOT_CONFIRMED",
        "criteria": C,
        "context": {
            "rel_mean_packonce": po_rel, "rel_mean_everyread": rm,
            "rel_improve_ratio": ratio,
            "q5_baseline_note": ("q5 基准 0.02448 来自 p100 dump 的 32 行/层取样;"
                                 "若 everyread 的 rel 稳定在 1.5–2× 基准而任务分已恢复,"
                                 "需分辨是残余陈旧还是基准取样偏窄,不可默认后者"),
        },
        "claim_scope": (
            "六条全过 = **freshness / 代际一致性问题是主因**。every-read 同时消除了"
            "失效遗漏、写入时序和部分生命周期错误,**不可**据此唯一归因到"
            "'free_compressed 缺 invalidate()';唯一归因需第二次因果确认:实现真正的"
            "释放失效或 (slot, generation) 版本号,关掉 every-read 后重测 matched。"),
        "next_step": (
            "不保留 every-read(太贵)。在真实释放/复用路径建立 (slot, generation) "
            "生命周期,调用失效或版本更新,再跑 matched FP8 vs INT6;覆盖面需含并发请求、"
            "abort/preemption、Radix、HiCache/HiSparse、槽位驱逐复用、MTP/PD。"),
        "sources": {"base": "p118_ruler_base_off.json",
                    "packonce": "p119_freshness_packonce.json",
                    "everyread": "p119_freshness_everyread.json",
                    "ranks": a.ranks},
        "generated_by": "p119_verdict.py",
    }
    p = os.path.join(a.out_dir, "p119_verdict.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-24s %s  %s" % (k, "PASS" if v["ok"] else "FAIL", v["value"]))
    print("裁决:%s  → %s" % (rep["verdict"], p))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
