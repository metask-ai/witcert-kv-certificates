# -*- coding: utf-8 -*-
"""六路径验证矩阵(p110)统一判读。

矩阵:①cudagraph ②radix ③mtp ④hisparse ⑤tpcouple ⑥pd(SKIP:需双机拓扑)。
数据由 experiments/launchers/p110_sixpath_<item>.sh 产出(LANE=0|1 双路)。

逐项 gate(全部满足才 PASS):
  1. 服务健康:该项全部臂 health=true;
  2. packed 臂快照 packed_kernel.n_packed > 0(生产 kernel 真实消费,零触发即败);
  3. packed 臂快照 err = None;
  4. 输出 vs 本项 FP8 对照臂过地板(p88 口径:贪心解码、右删失、完全一致率)。
     地板 = 本项 base vs base2(同配置重启对照,分歧度量的地板);
     tpcouple 项特殊:地板 = base(lane0) vs base(lane1),测量 = packed(lane0) vs
     packed(lane1)。地板臂缺失时仅当测量完全一致(1.0)才放行,否则判败并注明。
  5. radix 项附加:packed 臂 pass0 vs pass1(前缀复用遍)完全一致 —— 复用路径上
     packed 池与 radix 树的耦合就在这条上现形。

定位(gate 不过时逐项给 localize):快照 err 字段 + srvlog 摘录(captur/graph/
CUDA error 关键行)+ 计数分型:health=false 且日志见 capture 关键字 → 图捕获冲突;
n_calls>0 且 n_packed=0 → packed 池未命中(hisparse 换池 ptr 失配为首要嫌疑);
packed_kernel 缺失 → 包装器未生效。

退出码 = 位掩码:bit0..4 = cudagraph radix mtp hisparse tpcouple,未 PASS(含
PENDING,数据未产出)即置位;pd 为 SKIP 不置位;全过 = 0。

python3 experiments/p110_sixpath.py
"""
import glob
import json
import os
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
GENERATED_BY = "p110_sixpath.py"
ITEMS = ("cudagraph", "radix", "mtp", "hisparse", "tpcouple")   # bit0..bit4
CAPTURE_KEYS = ("captur", "cudaerrorstreamcapture", "cuda graph", "cudagraph",
                "piecewise")


def load_out(item, arm, lane=0):
    p = os.path.join(OUT, "p110_%s_out_%s_lane%d.json" % (item, arm, lane))
    return json.load(open(p)) if os.path.exists(p) else None


def load_snap(item, arm="packed", lane=0):
    fs = sorted(glob.glob(os.path.join(OUT, "p110_%s_wc_%s_lane%d.rank*"
                                       % (item, arm, lane))))
    return json.load(open(fs[0])) if fs else None


def srvlog_hits(item, arm, lane=0):
    p = os.path.join(OUT, "p110_%s_srvlog_%s_lane%d.txt" % (item, arm, lane))
    if not os.path.exists(p):
        return []
    lines = open(p, errors="ignore").read().splitlines()
    return [ln for ln in lines
            if any(k in ln.lower() for k in CAPTURE_KEYS + ("error",))][-12:]


def texts(out, pass_no=0):
    if not out or not out.get("health"):
        return None
    return [o["text"] for o in out.get("outputs", []) if o.get("pass", 0) == pass_no]


def divergence(a, b):
    """p88 口径:右删失 —— 完全一致的不计首异,分开报一致数与仅分歧样本首异。"""
    firsts = []
    for x, y in zip(a, b):
        if x == y:
            continue
        n = min(len(x), len(y))
        firsts.append(next((i for i in range(n) if x[i] != y[i]), n))
    n_exact = sum(x == y for x, y in zip(a, b))
    return {"exact_match": "%d/%d" % (n_exact, len(a)),
            "exact_rate": n_exact / max(1, len(a)),
            "n_divergent": len(firsts),
            "first_div_divergent_only": sorted(firsts)[len(firsts) // 2] if firsts else None}


def packed_gates(item, lane=0):
    """gate 2/3 + 计数分型定位。返回 (ok, info, localize_or_None)。"""
    snap = load_snap(item, "packed", lane)
    if snap is None:
        return False, {"snapshot": None}, "packed 臂快照缺失(未跑到落盘,或起服即死)"
    pk = snap.get("packed_kernel")
    err = snap.get("err")
    info = {"packed_kernel": pk, "err": err,
            "packshadow_check": snap.get("packshadow_check"),
            "sm120_route": snap.get("sm120_route"),
            "coverage_n_calls": (snap.get("coverage") or {}).get("n_calls")}
    if pk is None:
        return False, info, ("packed_kernel 计数缺失:kernel 包装器未生效"
                             "(WITCERT_SM120_ROUTE/WITCERT_PACKED_KERNEL 未到位,"
                             "或本路径根本不经 flash_mla_sparse_decode_triton)")
    if err is not None:
        return False, info, "快照 err 非空:%s" % err
    if pk.get("n_packed", 0) <= 0:
        if pk.get("n_calls", 0) > 0:
            suspect = {"hisparse": "HiSparse 换池(host offload 池的 data_ptr 与 "
                                   "packed_by_ptr 识层失配)",
                       "cudagraph": "图内地址与 packed_by_ptr 的 data_ptr 识层失配,"
                                    "或计数在 capture 冻结",
                       "radix": "前缀复用槽位的 written 终态与复用请求失配",
                       "mtp": "draft/verify 双前向的 extra_k_cache 形状或池身份失配",
                       }.get(item, "packed 池身份失配")
            return False, info, ("kernel 已调用 %d 次但 n_packed=0:packed 池未命中,"
                                 "全部走 fail-closed 回退 —— 本项首要嫌疑:%s"
                                 % (pk["n_calls"], suspect))
        return False, info, "n_calls=0:被测路径未触发(负载没走到 sparse decode?)"
    return True, info, None


def floor_gate(meas, floor, floor_name):
    """gate 4:测量一致率 ≥ 地板一致率;地板缺失时仅完全一致放行。"""
    if floor is None:
        ok = meas["exact_rate"] >= 1.0
        note = ("地板臂缺失:仅测量完全一致(1.0)才放行,当前 %.3f"
                % meas["exact_rate"]) if not ok else "地板臂缺失,但测量完全一致,放行"
        return ok, note
    ok = meas["exact_rate"] >= floor["exact_rate"]
    return ok, ("测量 %.3f vs 地板(%s) %.3f"
                % (meas["exact_rate"], floor_name, floor["exact_rate"]))


def health_of(*outs):
    return all(o is not None and o.get("health") for o in outs)


def judge_std(item):
    """cudagraph/radix/mtp/hisparse:单 lane(缺 lane0 用 lane1),base(+base2)+packed。"""
    lane = 0 if (load_out(item, "packed", 0) or load_out(item, "base", 0)) else 1
    base, base2, packed = (load_out(item, a, lane) for a in ("base", "base2", "packed"))
    if base is None and packed is None:
        return {"item": item, "gate": "PENDING", "reason": "无产物(尚未跑)"}
    rep = {"item": item, "lane": lane}
    checks, localize = {}, []

    checks["health"] = health_of(base, packed)
    if not checks["health"]:
        for arm, o in (("base", base), ("packed", packed)):
            if o is None or not o.get("health"):
                hits = srvlog_hits(item, arm, lane)
                cap = any(any(k in ln.lower() for k in CAPTURE_KEYS) for ln in hits)
                localize.append({"arm": arm, "srvlog_tail": hits,
                                 "classify": ("图捕获阶段崩溃:packed 链 host 侧操作"
                                              "(centry pack-on-read / cwrite 数据依赖分支)"
                                              "与 CUDA graph capture 冲突" if cap else
                                              "起服失败(非 capture 关键字,见 srvlog_tail)")})

    ok_pk, pk_info, pk_loc = packed_gates(item, lane)
    checks["n_packed_gt_0_and_err_none"] = ok_pk
    rep["packed_snapshot"] = pk_info
    if pk_loc:
        localize.append({"arm": "packed", "classify": pk_loc})

    tb, tp = texts(base), texts(packed)
    if tb and tp:
        floor = None
        if texts(base2):
            floor = divergence(texts(base), texts(base2))
        meas = divergence(tb, tp)
        ok_fl, note = floor_gate(meas, floor, "base vs base2")
        checks["output_floor"] = ok_fl
        rep["divergence"] = {"packed_vs_base": meas, "floor_base_vs_base2": floor,
                             "note": note}
    else:
        checks["output_floor"] = False
        rep["divergence"] = {"note": "两臂输出不齐,无法比对"}

    if item == "radix" and tp is not None:
        tp1 = texts(packed, pass_no=1)
        d = divergence(tp, tp1) if tp1 else None
        checks["radix_pass0_vs_pass1_exact"] = bool(d) and d["exact_rate"] >= 1.0
        rep["radix_reuse_consistency"] = d or {"note": "packed 臂缺第二遍输出"}

    rep["checks"] = checks
    rep["gate"] = "PASS" if all(checks.values()) else "FAIL"
    if localize:
        rep["localize"] = localize
    return rep


def judge_tpcouple():
    outs = {(a, l): load_out("tpcouple", a, l)
            for a in ("base", "packed") for l in (0, 1)}
    if all(v is None for v in outs.values()):
        return {"item": "tpcouple", "gate": "PENDING", "reason": "无产物(尚未跑)"}
    if any(v is None for v in outs.values()):
        missing = ["%s_lane%d" % k for k, v in outs.items() if v is None]
        return {"item": "tpcouple", "gate": "PENDING",
                "reason": "双 lane 未齐,缺:%s(本项必须 LANE=0/1 各跑一次)" % missing}
    rep = {"item": "tpcouple"}
    checks, localize = {}, []
    checks["health"] = health_of(*outs.values())
    for lane in (0, 1):
        ok_pk, pk_info, pk_loc = packed_gates("tpcouple", lane)
        checks["n_packed_gt_0_and_err_none_lane%d" % lane] = ok_pk
        rep["packed_snapshot_lane%d" % lane] = pk_info
        if pk_loc:
            localize.append({"arm": "packed", "lane": lane, "classify": pk_loc})
    tb0, tb1 = texts(outs[("base", 0)]), texts(outs[("base", 1)])
    tp0, tp1 = texts(outs[("packed", 0)]), texts(outs[("packed", 1)])
    if all(t is not None for t in (tb0, tb1, tp0, tp1)):
        floor = divergence(tb0, tb1)
        meas = divergence(tp0, tp1)
        ok_fl, note = floor_gate(meas, floor, "base lane0 vs lane1")
        checks["cross_lane_output_floor"] = ok_fl
        rep["divergence"] = {"packed_lane0_vs_lane1": meas,
                             "floor_base_lane0_vs_lane1": floor, "note": note,
                             "packed_vs_base_lane0": divergence(tp0, tb0),
                             "packed_vs_base_lane1": divergence(tp1, tb1)}
    else:
        checks["cross_lane_output_floor"] = False
        rep["divergence"] = {"note": "四臂输出不齐,无法比对"}
    rep["checks"] = checks
    rep["gate"] = "PASS" if all(checks.values()) else "FAIL"
    if localize:
        rep["localize"] = localize
    return rep


def main():
    per_item = {}
    for item in ITEMS:
        per_item[item] = judge_tpcouple() if item == "tpcouple" else judge_std(item)
    per_item["pd"] = {"item": "pd", "gate": "SKIP",
                      "reason": "需双机拓扑(prefill/decode 两套服务 + KV 传输后端);"
                                "单机双 lane 不构成 PD,伪 PD 会短路被测路径"}

    exit_code = 0
    for bit, item in enumerate(ITEMS):
        if per_item[item]["gate"] != "PASS":
            exit_code |= 1 << bit

    rep = {
        "what": "p110:六路径验证矩阵统一判读(packed INT4 生产链 × serving 特性)",
        "generated_by": GENERATED_BY,
        "machine": "hgx",
        "stack": "DeepSeek-V4-Flash-FP8, sglang 0.5.13.post1, tp4+ep4 双 lane",
        "caliber": [
            "gate = 服务健康 ∧ packed 臂 n_packed>0 ∧ err=None ∧ 输出过地板;"
            "四条同时满足才 PASS,任一不满足即 FAIL 并给 localize",
            "地板口径沿 p88:贪心解码、右删失、完全一致率;地板 = 本项 base vs base2"
            "(同配置重启),tpcouple 项地板 = base 跨 lane;地板臂缺失时仅测量完全"
            "一致才放行(注明);9 条 prompt(第 9 条重复第 1 条),小样本方向性结论",
            "packed 链 = WITCERT_PACKED_C128+SM120_ROUTE+PACKED_KERNEL + 适配器"
            "dsv4-cwrite-c/dsv4-sm120route(mutating)+ dsv4-centry-all/dsv4-selbridge;"
            "两臂唯一差异是 packed 链,项内 serving 旗标两臂相同(单变量口径)",
            "n_packed 计数在 cudagraph 项受 capture 冻结语义影响(Python 计数只在"
            "capture 时执行):开图下 n_packed 只反映 capture/非图路径的调用,"
            "不是重放次数 —— 引用该数字必须带此口径",
            "SGLANG_OPT_*(DPSK_V4_RADIX/USE_COMPRESSOR_V2/USE_ONLINE_COMPRESS/"
            "FLASHMLA_SPARSE_PREFILL 等)全程保持默认,hisparse 项只切 "
            "--enable-hisparse --disable-radix-cache(其 validate 硬性要求关 radix)",
            "退出码 = 位掩码 bit0..4 = cudagraph radix mtp hisparse tpcouple,"
            "未 PASS(含 PENDING)置位;pd 恒 SKIP 不置位;0 = 全过",
        ],
        "matrix": per_item,
        "summary": {item: per_item[item]["gate"] for item in ITEMS + ("pd",)},
        "exit_code": exit_code,
    }

    dst = os.path.join(OUT, "p110_sixpath.json")
    if os.path.exists(dst):
        try:
            old = json.load(open(dst))
        except ValueError:
            old = {}
        if old.get("generated_by") not in (None, GENERATED_BY) \
                and "--force" not in sys.argv:
            print("拒绝覆盖:%s 由 %r 生成(非本判读器);确认后加 --force"
                  % (dst, old.get("generated_by")))
            sys.exit(125)
    json.dump(rep, open(dst, "w"), ensure_ascii=False, indent=1)
    print("写出", dst)
    for item in ITEMS + ("pd",):
        r = per_item[item]
        line = "  %-10s %s" % (item, r["gate"])
        if r["gate"] == "FAIL":
            line += "  <- " + "; ".join(k for k, v in r.get("checks", {}).items() if not v)
        elif r["gate"] == "PENDING":
            line += "  (%s)" % r.get("reason", "")
        print(line)
    print("退出码(位掩码 bit0..4 = %s):%d" % (",".join(ITEMS), exit_code))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
