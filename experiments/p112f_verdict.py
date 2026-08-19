# -*- coding: utf-8 -*-
"""p112 系列裁决:stage-B ring 诊断门(ring 写入→finalize 页拷→scratch decode)。

范围写死:formal 全过 = **并发 ring 诊断门通过**(逐层逐槽内容代际检查未
发现任何读取当前代际之外的 scratch 副本)——**不称无损**;不证明 packed
INT4 数据、非驻留 packed 读取、或 Q5 kernel 正确,那些各有自己的门。

  V1 两臂无请求错误,且产物 valid=true(= 8 rank 快照齐,launcher 已收紧)
  V2 rank 恰为 0..7 且全部 err=null(逐 rank 审计,不只 rank0)
  V3 installed=1(两臂,POOL_SWAP_B 常开)且 scratch 臂 fp8_scratch=true、
     对照臂 false(双向)
  V4 关键计数 >0:n_translate_write / n_final_slots / n_scratch_pages /
     n_decode_scratch(scratch 臂);negative_slot 与 orphan_rows == 0(两臂)
  V5 两臂 witcert_env 仅差 WITCERT_STAGEB_FP8_SCRATCH(matched 机器核验)
  V6 scratch 臂 acc == 1.0 且对照臂明显退化(≤0.85)—— poison 打底下,
     acc=1.0 即被读页全部来自环页拷贝且内容正确

python3 experiments/p112f_verdict.py [--run-id p112f] [--out-dir D]
"""
import argparse
import glob
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def _load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _rank_audit(run_id, tag):
    """远端 rank 归档由模板拷到 <RUN_ID>_ranks/<tag>_ 前缀;本地无归档时用
    产物内 rank_errors + n_rank_files(模板已跨 rank 汇总)。"""
    return None   # 产物内字段为准(V1/V2 用产物)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p112f")
    ap.add_argument("--formal", action="store_true",
                    help="正式并发裁决:加压力激活门(V7)与逐 rank 硬核验;"
                         "缺省为 exploratory(结果只作探索记录)")
    ap.add_argument("--tags", default="noscratch,scratch",
                    help="两臂标签(对照臂,干预臂)")
    ap.add_argument("--out-dir", default=OUT)
    a = ap.parse_args()
    rid = a.run_id
    tag_no, tag_sc = a.tags.split(",")

    arms = {}
    for tag in (tag_no, tag_sc):
        p = os.path.join(a.out_dir, "%s_%s.json" % (rid, tag))
        arms[tag] = _load(p)
    missing = [t for t, d in arms.items() if d is None]
    if missing:
        print(json.dumps({"verdict": "PENDING", "missing": missing,
                          "note": "有效产物缺失(invalid 后缀 = 证据链不齐,"
                                  "同样计缺)"}, ensure_ascii=False, indent=1))
        return 2

    no, sc = arms[tag_no], arms[tag_sc]
    C = {}

    def snap(d):
        return d.get("snapshot") or {}

    def sw(d):
        return snap(d).get("pool_swap") or {}

    def rs(d):
        return sw(d).get("ring_stats") or {}

    def req(d, dic, key):
        """缺字段即败(硬门 2):None/缺失 ≠ 0 —— 仪器坏,不是没发生。"""
        v = dic.get(key)
        if v is None:
            raise SystemExit("硬门:字段 %s 缺失(仪器坏)—— 不判 PASS" % key)
        return v

    C["V1_无错且valid"] = {
        "ok": all((d.get("n_error") or 0) == 0 and d.get("valid") is True
                  for d in (no, sc)),
        "value": "no: err=%s valid=%s / sc: err=%s valid=%s" % (
            no.get("n_error"), no.get("valid"), sc.get("n_error"), sc.get("valid"))}
    C["V2_八rank齐且err全空"] = {
        "ok": all(d.get("n_rank_files") == 8 and
                  not (snap(d).get("rank_errors") or {}) for d in (no, sc)),
        "value": "no: n=%s errs=%s / sc: n=%s errs=%s" % (
            no.get("n_rank_files"), snap(no).get("rank_errors") or "空",
            sc.get("n_rank_files"), snap(sc).get("rank_errors") or "空")}
    C["V3_装配双向证据"] = {
        "ok": (sw(no).get("installed") == 1 and sw(sc).get("installed") == 1
               and sw(sc).get("fp8_scratch") is True
               and sw(no).get("fp8_scratch") in (False, None)),
        "value": "no: installed=%s scratch=%s / sc: installed=%s scratch=%s" % (
            sw(no).get("installed"), sw(no).get("fp8_scratch"),
            sw(sc).get("installed"), sw(sc).get("fp8_scratch"))}
    ok4 = (all(req(sc, rs(sc), k) > 0 for k in
               ("n_translate_write", "n_final_slots", "n_scratch_pages"))
           and req(sc, sw(sc), "n_decode_scratch") > 0
           and all(req(d, rs(d), "negative_slot") == 0 and
                   req(d, rs(d), "orphan_rows") == 0 for d in (no, sc))
           # uncovered_poison_read 仅 formal 判(p112g 实测其单位口径存疑:
           # 192,200 与 acc=1.000 矛盾 = 槽/页单位假阳性;实证单位并修正后
           # 才能作硬门,exploratory 只记 raw)
           and (not a.formal or req(sc, rs(sc), "uncovered_poison_read") == 0))
    C["V4_关键计数"] = {
        "ok": ok4,
        "value": "sc: translate=%s final=%s copy=%s decode_scratch=%s | "
                 "neg/orphan no=%s/%s sc=%s/%s" % (
            rs(sc).get("n_translate_write"), rs(sc).get("n_final_slots"),
            rs(sc).get("n_scratch_pages"), sw(sc).get("n_decode_scratch"),
            rs(no).get("negative_slot"), rs(no).get("orphan_rows"),
            rs(sc).get("negative_slot"), rs(sc).get("orphan_rows"))}
    e_no = no.get("witcert_env") or {}
    e_sc = sc.get("witcert_env") or {}
    diff = {k for k in set(e_no) | set(e_sc) if e_no.get(k) != e_sc.get(k)}
    m_no, m_sc = no.get("manifest") or {}, sc.get("manifest") or {}
    mdiff = {k for k in set(m_no) | set(m_sc) if m_no.get(k) != m_sc.get(k)}
    # P0-2:两份同样残缺的 manifest 也能通过'相等'检查 —— required keys 强制
    MREQ = ("workers", "ndoc", "seed", "adapters", "run_id", "model",
            "code", "ring_pages_env", "context_len", "tp")
    m_complete = all(m_no.get(k) is not None for k in MREQ) and \
        m_no.get("run_id") == rid and m_no.get("code") not in (None, "unset")
    C["V5_两臂仅差scratch"] = {
        "ok": diff == {"WITCERT_STAGEB_FP8_SCRATCH"} and not mdiff and m_complete,
        "value": "env diff=%s | manifest diff=%s | 完整=%s(run_id/code 锁定)" % (
            sorted(diff), sorted(mdiff) or "无", m_complete)}
    C["V6_质量分岔"] = {
        "ok": sc.get("acc") == 1.0 and (no.get("acc") or 1) <= 0.85,
        "value": "scratch acc=%s / noscratch acc=%s" % (sc.get("acc"), no.get("acc"))}

    # 文本级比较(review:不只看命中率)—— 逐题 out 全文比对,报告首异
    txt_diff = []
    for i, (x, y) in enumerate(zip(no.get("items") or [], sc.get("items") or [])):
        if x.get("out") != y.get("out"):
            txt_diff.append({"i": i, "doc": x.get("doc"),
                             "no": x.get("out"), "sc": y.get("out")})
    C["V6b_文本一致性(报告)"] = {
        "ok": True,   # 报告项:c128 差异可致尾部分歧而不伤命中,不判死,入产物
        "value": "%d/%d 题生成文本不同" % (len(txt_diff),
                                          len(no.get("items") or []))}
    if a.formal:
        # 硬门 4(整改 3:**两臂**都必须压力激活)—— 未触顶的环测不到回收/驱逐
        ok7, v7 = True, []
        for tag, d in (("no", no), ("sc", sc)):
            hw = req(d, rs(d), "high_water")
            arm_ok = (hw >= int(sw(d).get("ring_pages") or 10**9) - 1
                      and req(d, rs(d), "n_evict") > 0
                      and req(d, rs(d), "n_recycle") > 0)
            ok7 = ok7 and arm_ok
            v7.append("%s: hw=%s/%s evict=%s recycle=%s" % (
                tag, hw, sw(d).get("ring_pages"),
                rs(d).get("n_evict"), rs(d).get("n_recycle")))
        C["V7_压力激活(formal,两臂)"] = {"ok": ok7, "value": " | ".join(v7)}
        # 硬门 1(P0-2 修:逐 rank **逐项硬判**,不只"存在且非 None" ——
        # 变异测试证明旧版对 rank1 installed=0/压力全零/uncovered=999 仍放行)
        def rank_hard(tag, d, want_scratch):
            pr = snap(d).get("per_rank_pool_swap") or {}
            if sorted(pr.keys()) != [str(i) for i in range(8)]:
                return False, "%s: ranks=%s" % (tag, sorted(pr.keys()))
            for rk, v in pr.items():
                v = v or {}
                rst = v.get("ring_stats") or {}
                ringp = int(v.get("ring_pages") or 0)
                S = int(rst.get("idx_page_size") or 0)
                npg = int(rst.get("idx_num_pages") or 0)
                imin = rst.get("idx_raw_min")
                imax = rst.get("idx_raw_max")
                checks = (
                    v.get("installed") == 1,
                    v.get("stage") == "B",
                    # 缺口 3:精确判 —— 缺字段的 None 不得冒充 False
                    v.get("fp8_scratch") is want_scratch,
                    ringp > 0,
                    (rst.get("high_water") or 0) >= ringp - 1,   # 逐 rank 压力
                    (rst.get("n_evict") or 0) > 0,
                    (rst.get("n_recycle") or 0) > 0,
                    rst.get("negative_slot") == 0,
                    rst.get("orphan_rows") == 0,
                    rst.get("uncovered_poison_read") == 0
                    if want_scratch else True,
                    (rst.get("n_scratch_pages") or 0) > 0
                    if want_scratch else True,
                    # 缺口 2:非空性 —— 检查真的跑了、真的查了槽、几何合法;
                    # 否则 uncovered=0 是真空通过
                    (rst.get("n_coverage_calls") == rst.get("n_decode_scratch")
                     and (rst.get("n_decode_slots_checked") or 0) > 0
                     and S > 0 and npg > 0
                     and imin is not None and imax is not None
                     and 0 <= imin <= imax < npg * S)
                    if want_scratch else True,
                )
                if not all(checks):
                    return False, "%s rank%s 硬判失败(%s)" % (
                        tag, rk, [i for i, c in enumerate(checks) if not c])
            return True, "%s: 8rank 逐项过" % tag
        ok_no, v_no = rank_hard("no", no, False)
        ok_sc, v_sc = rank_hard("sc", sc, True)
        C["V8_两臂八rank逐项硬判(formal)"] = {
            "ok": ok_no and ok_sc, "value": v_no + " | " + v_sc}
    ok = all(c["ok"] for c in C.values())
    rep = {
        # 对外枚举名(验收后更名);旧名 CONCURRENT_RING_CHAIN_OK 由
        # legacy_verdict 字段保留兼容(p112i 已落盘产物不改)
        "verdict": ("CONCURRENT_RING_DIAGNOSTIC_GATE_PASS" if (ok and a.formal) else
                    "EXPLORATORY_PASS" if ok else "NOT_CONFIRMED"),
        "legacy_verdict": ("CONCURRENT_RING_CHAIN_OK"
                           if (ok and a.formal) else None),
        "mode": "formal" if a.formal else "exploratory",
        "text_diff": txt_diff,
        "criteria": C,
        "claim_scope": (
            "exploratory 全过 = **强方向性信号**;formal 全过 = **并发 ring "
            "诊断门通过**(含 (layer, logical-slot, write_epoch) 覆盖账本、两臂×8rank×全字段、"
            "压力激活)—— 均**不**称'无损',亦**不证明**:packed INT4 数据、"
            "非驻留 packed 读取、Q5 kernel。"),
        "sources": {t: "%s_%s.json" % (rid, t) for t in arms},
        "generated_by": "p112f_verdict.py",
    }
    outp = os.path.join(a.out_dir, "%s_verdict.json" % rid)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    for k, v in C.items():
        print("  %-24s %s  %s" % (k, "PASS" if v["ok"] else "FAIL", v["value"]))
    print("裁决:%s  → %s" % (rep["verdict"], outp))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
