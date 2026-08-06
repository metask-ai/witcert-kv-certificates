# -*- coding: utf-8 -*-
"""P40(H200 战役 P0-1):自适应查询违约实测(adaptive-query stress test)。

第四轮评审最重一条的实验侧回应:Tier B 证书的 sub-Gaussian 论证假设 query 与抖动
独立(非自适应)。自由自回归解码下,query 经生成 token 依赖被抖动的 cache——理论
不再覆盖。本实验直接测:自适应轨迹下,真实 TV 是否超过运行时证书界。

设计:
  · 自由解码(free):WitCert cache 上贪心生成,轨迹依赖抖动(自适应);
  · 对照(forced):同 prompt、同 seed,teacher-forcing 喂 fp16 基线轨迹
    (轨迹与抖动无关;层内 query 经低层量化输出的依赖两组都有,差分隔离轨迹级自适应);
  · 每个 decode 步、每层、每 q-head 一个 cell:
      TV_true = ½‖softmax(qK/√D) − softmax(qK̂/√D)‖₁
      b_B     = Tier B 证书(sc²/12 代理方差 + 离群通道置零,log 域不截断,p35 口径)
      b_A     = Tier A 带见证界(NBAND=8 分带 Cauchy-Schwarz,残差实算,p35 口径)
    违约 = TV_true > b(b≥1 的 cell 为空虚界,单列);
  · 统计请求级违约率 + rule-of-three 95% 上界。

措辞定位(论文 §4.2):validation, not proof —— Tier A 有定理,Tier B 只有此实证。

python p40_adaptive_stress.py --shard 0 --nshards 8         # 单分片
python p40_adaptive_stress.py --merge                       # 合并全部分片
"""
import argparse, glob, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from p30_e2e_decode import WitCertCache, BLK

OUT = os.path.join(os.path.dirname(__file__), "out")
NBAND = 8
DELTA_REQ = 1e-2
TAU = 0.2
# 数值容差:TV 与界均为 double 计算,logsumexp/softmax 舍入在 1e-15 量级;
# 违约判定 tv > b + EPS。有效 TV 尺度(δ 档、τ 门)在 1e-2 以上,EPS 远低于一切
# 物理意义阈值。零容差原始计数以 viol_*_eps0 如实并报。
EPS_NUM = 1e-9


class ShadowCache(WitCertCache):
    """WitCertCache + 精确 K 影子(逐层 post-RoPE fp16),供 TV_true 与 Tier A 残差。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.exact_k = [None] * self.n_layers

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        ek = self.exact_k[layer_idx]
        self.exact_k[layer_idx] = key_states.detach() if ek is None else \
            torch.cat([ek, key_states.detach()], dim=2)
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


def tier_bounds_batch(q_rot, K_ex, K_hat, sc_blocks, oi_blocks, lnf, blk=BLK):
    """全层×全 kv-head 一次算完:N=L·Hkv 个 (layer, kv-head),各 G 个 q-head cell。
    q_rot:[N,G,D];K_ex/K_hat:[N,S,D];sc:[N,nb,D];oi:[N,nb,2m](nb=0 允许)。
    返回 (tv, b_B, b_A) 各 [N,G]。"""
    N, G, D = q_rot.shape
    S = K_ex.shape[1]
    sm = 1.0 / math.sqrt(D)
    qd = q_rot.double()
    lg_ex = torch.bmm(qd, K_ex.double().transpose(1, 2)) * sm      # [N,G,S]
    lg_c = torch.bmm(qd, K_hat.double().transpose(1, 2)) * sm
    tv = 0.5 * (lg_ex.softmax(-1) - lg_c.softmax(-1)).abs().sum(-1)  # [N,G]

    lp = lg_c - torch.logsumexp(lg_c, -1, keepdim=True)            # log p̃, double

    # Tier B:u_t 逐块 sub-Gaussian 半径(尾块 u=0),log 域 A,不截断
    nb = sc_blocks.shape[1]
    u_t = torch.zeros(N, G, S, dtype=torch.float64, device=q_rot.device)
    if nb:
        var = (sc_blocks.double() ** 2) / 12.0                     # [N,nb,D]
        var.scatter_(2, oi_blocks.long(), 0.0)                     # 离群通道方差置零
        sig2 = torch.einsum("ngd,nbd->ngb", qd ** 2, var) / D      # [N,G,nb]
        u_blk = (2.0 * sig2 * lnf).clamp_min(0).sqrt()
        n_full = nb * blk
        u_t[:, :, :n_full] = u_blk.repeat_interleave(blk, dim=2)[:, :, :n_full]
    logA_B = torch.logsumexp(lp + u_t, -1).clamp_min(0.0)
    b_B = 0.5 * torch.expm1(2 * logA_B)                            # 溢出→inf(平凡界)

    # Tier A:分带 Cauchy-Schwarz 见证(残差实算,p35 口径)
    R = (K_ex - K_hat).double()
    qb = qd.view(N, G, NBAND, D // NBAND).norm(dim=-1)             # [N,G,B]
    rb = R.view(N, S, NBAND, D // NBAND).norm(dim=-1)              # [N,S,B]
    c = torch.bmm(qb, rb.transpose(1, 2)) * sm                     # [N,G,S]
    logA_A = torch.logsumexp(lp + c, -1).clamp_min(0.0)
    b_A = 0.5 * torch.expm1(2 * logA_A)
    return tv, b_B, b_A


def build_prompts(tok, corpus, prefill, want):
    """corpus 三域全部文件 × 滑动窗口,凑够 want 个 prefill 长度的 prompt。"""
    prompts = []
    files = []
    for dom in ("natural", "code", "needle"):
        files += sorted(glob.glob(os.path.join(corpus, dom, "*")))
    for fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(),
                  return_tensors="pt").input_ids[0]
        for off in range(0, max(1, ids.shape[0] - prefill + 1), prefill):
            if off + prefill <= ids.shape[0]:
                prompts.append((os.path.basename(fp), off, ids[off:off + prefill]))
            if len(prompts) >= want * 3:
                break
        if len(prompts) >= want * 3:
            break
    # 均匀抽 want 个,保持文件多样性
    step = max(1, len(prompts) // want)
    sel = prompts[::step][:want]
    assert len(sel) == want, f"语料不足:{len(sel)}/{want}"
    return sel


def run_one(model, tok, ids, seed, decode, forced=None):
    """一次生成:返回逐 cell 统计与轨迹。forced=None → 自由贪心(自适应)。"""
    cfg = model.config
    L, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    Hq = cfg.num_attention_heads
    D = cfg.hidden_size // Hq
    G = Hq // Hkv
    P = D // 2
    DEV = ids.device
    from rsc.operator import rope_freqs
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)

    wc = ShadowCache(L, run_one.m_pairs, seed_base=seed)
    qcap = {}
    hooks = [model.model.layers[li].self_attn.q_proj.register_forward_hook(
        (lambda li_: lambda m_, i_, o_: qcap.__setitem__(li_, o_.detach()))(li))
        for li in range(L)]

    stats = {"n_cells": 0, "n_info_B": 0, "n_info_A": 0,
             "viol_B": 0, "viol_A": 0, "viol_B_eps0": 0, "viol_A_eps0": 0,
             "max_tv": 0.0, "min_margin_B": float("inf"), "min_margin_A": float("inf"),
             "max_ratio_B": 0.0, "cov_tau": 0, "tvs": [], "bBs": []}
    toks = []
    try:
        cur = ids[None]
        with torch.no_grad():
            for step in range(decode):
                out = model(cur, past_key_values=wc, use_cache=True)
                lg = out.logits[:, -1].float()
                nxt = int(lg.argmax(-1)) if forced is None else int(forced[step])
                toks.append(int(lg.argmax(-1)))
                cur = torch.tensor([[nxt]], device=DEV)
                # —— 逐 cell 监测(每步、每层、每 q-head,跨层跨头一次批量)——
                S_now = wc.get_seq_length(0)
                qpos = S_now - 1
                ang = torch.exp(1j * float(qpos) * theta)
                T_mon = decode
                lnf = math.log(2 * S_now * L * Hq * T_mon / DELTA_REQ)
                Kh, Ke, scs, ois, qrs = [], [], [], [], []
                for li in range(L):
                    st_ = wc.st[li]
                    Kh.append(wc._unpack(li, "k")[0].float())           # [Hkv,S,D]
                    Ke.append(wc.exact_k[li][0].float())
                    if st_["kq"]:
                        scs.append(torch.cat([x[0] for x in st_["ksc"]], dim=1))
                        ois.append(torch.cat([x[0] for x in st_["koi"]], dim=1))
                    qraw = qcap[li][0, -1].view(Hq, D).float()
                    qc = torch.complex(qraw[:, :P], qraw[:, P:]) * ang[None, :]
                    qrs.append(torch.cat([qc.real, qc.imag], -1))       # [Hq,D]
                N = L * Hkv
                K_hat = torch.stack(Kh).view(N, S_now, D)
                K_ex = torch.stack(Ke).view(N, S_now, D)
                if scs:
                    sc = torch.stack(scs).view(N, -1, D)                # [N,nb,D]
                    oi = torch.stack(ois).view(N, sc.shape[1], -1)
                else:
                    sc = torch.zeros(N, 0, D, device=DEV)
                    oi = torch.zeros(N, 0, 0, dtype=torch.long, device=DEV)
                q_rot = torch.stack(qrs).view(L, Hkv, G, D).view(N, G, D)
                tv, bB, bA = tier_bounds_batch(q_rot, K_ex, K_hat, sc, oi, lnf)
                infB = bB < 1.0
                infA = bA < 1.0
                stats["n_cells"] += tv.numel()
                stats["n_info_B"] += int(infB.sum())
                stats["n_info_A"] += int(infA.sum())
                stats["viol_B"] += int((tv > bB + EPS_NUM).sum())
                stats["viol_A"] += int((tv > bA + EPS_NUM).sum())
                stats["viol_B_eps0"] += int((tv > bB).sum())
                stats["viol_A_eps0"] += int((tv > bA).sum())
                stats["cov_tau"] += int((bB <= TAU).sum())
                stats["max_tv"] = max(stats["max_tv"], float(tv.max()))
                if infB.any():
                    stats["min_margin_B"] = min(stats["min_margin_B"],
                                                float((bB - tv)[infB].min()))
                    safe = infB & (bB > 1e-12)
                    if safe.any():
                        stats["max_ratio_B"] = max(stats["max_ratio_B"],
                                                   float((tv / bB)[safe].max()))
                if infA.any():
                    stats["min_margin_A"] = min(stats["min_margin_A"],
                                                float((bA - tv)[infA].min()))
                stats["tvs"].append(float(tv.median()))
                stats["bBs"].append(float(bB.clamp(max=1.0).median()))
    finally:
        for h_ in hooks:
            h_.remove()
    stats["tv_median"] = float(torch.tensor(stats.pop("tvs")).median())
    stats["bB_median"] = float(torch.tensor(stats.pop("bBs")).median())
    for k in ("min_margin_B", "min_margin_A"):
        if not math.isfinite(stats[k]):
            stats[k] = None
    stats["toks"] = toks
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--prefill", type=int, default=4096)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--prompts", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.merge:
        rows = []
        for f in sorted(glob.glob(os.path.join(OUT, "p40_shard*.json"))):
            rows += json.load(open(f))["rows"]
        n_free = sum(1 for r in rows if r["mode"] == "free")
        n_forced = sum(1 for r in rows if r["mode"] == "forced")
        vf = sum(1 for r in rows if r["mode"] == "free" and r["viol_B"] > 0)
        vc = sum(1 for r in rows if r["mode"] == "forced" and r["viol_B"] > 0)
        vA = sum(1 for r in rows if r["viol_A"] > 0)
        cells = sum(r["n_cells"] for r in rows)
        res = {
            "model": "Qwen2.5-7B-Instruct", "prefill": args.prefill, "decode": args.decode,
            "m": args.m, "delta_req": DELTA_REQ, "nband": NBAND,
            "n_req_free": n_free, "n_req_forced": n_forced, "n_cells_total": cells,
            "req_viol_B_free": vf, "req_viol_B_forced": vc, "req_viol_A": vA,
            "rule3_free": 3.0 / n_free if vf == 0 and n_free else None,
            "rule3_forced": 3.0 / n_forced if vc == 0 and n_forced else None,
            "cell_viol_B_free": sum(r["viol_B"] for r in rows if r["mode"] == "free"),
            "cell_viol_B_forced": sum(r["viol_B"] for r in rows if r["mode"] == "forced"),
            "cell_viol_A": sum(r["viol_A"] for r in rows),
            "eps_num": EPS_NUM,
            "cell_viol_B_eps0": sum(r["viol_B_eps0"] for r in rows),
            "cell_viol_A_eps0": sum(r["viol_A_eps0"] for r in rows),
            "min_margin_B_free": min((r["min_margin_B"] for r in rows
                                      if r["mode"] == "free" and r["min_margin_B"] is not None),
                                     default=None),
            "max_ratio_B_free": max((r["max_ratio_B"] for r in rows if r["mode"] == "free"),
                                    default=None),
            "diverged_frac_free": sum(1 for r in rows if r["mode"] == "free" and
                                      r["div_step"] is not None) / max(1, n_free),
            "div_step_median": None, "rows": rows}
        ds = sorted(r["div_step"] for r in rows if r["mode"] == "free" and r["div_step"] is not None)
        if ds:
            res["div_step_median"] = ds[len(ds) // 2]
        json.dump(res, open(os.path.join(OUT, "p40_adaptive_stress.json"), "w"), indent=1)
        print(f"merged {len(rows)} rows: free {vf}/{n_free} 违约请求, forced {vc}/{n_forced}, "
              f"TierA {vA}/{len(rows)}; cells={cells}")
        return

    DEV = "cuda"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(DEV).eval()
    run_one.m_pairs = args.m
    sel = build_prompts(tok, args.corpus, args.prefill, args.prompts)
    my = [i for i in range(len(sel)) if i % args.nshards == args.shard]
    print(f"shard {args.shard}/{args.nshards}: {len(my)} prompts × {args.seeds} seeds × 2 模式",
          flush=True)

    rows = []
    t00 = time.time()
    for pi in my:
        fn, off, ids = sel[pi]
        ids = ids.to(DEV)
        # fp16 基线轨迹(固定,供 forced 对照)
        from transformers import DynamicCache
        with torch.no_grad():
            cache = DynamicCache()
            cur, base_toks = ids[None], []
            for _ in range(args.decode):
                out = model(cur, past_key_values=cache, use_cache=True)
                nt = int(out.logits[:, -1].argmax(-1))
                base_toks.append(nt)
                cur = torch.tensor([[nt]], device=DEV)
        del cache
        torch.cuda.empty_cache()
        for si in range(args.seeds):
            seed = 0xA0000000 + pi * 1000 + si
            for mode in ("free", "forced"):
                st = run_one(model, tok, ids, seed, args.decode,
                             forced=None if mode == "free" else base_toks)
                div = next((k for k, (a, b) in enumerate(zip(st["toks"], base_toks))
                            if a != b), None) if mode == "free" else None
                st.pop("toks")
                st.update(prompt=fn, offset=off, pidx=pi, seed=seed, mode=mode,
                          div_step=div)
                rows.append(st)
                torch.cuda.empty_cache()
        el = time.time() - t00
        done = len(rows) // (2 * args.seeds)
        print(f"[{args.shard}] prompt {pi}({fn}) 完成 {done}/{len(my)}  "
              f"{el/60:.1f} min  违约B={sum(r['viol_B'] for r in rows)}", flush=True)
        json.dump({"rows": rows}, open(os.path.join(OUT, f"p40_shard{args.shard}.json"), "w"),
                  indent=1)
    print(f"shard {args.shard} 全部完成: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
