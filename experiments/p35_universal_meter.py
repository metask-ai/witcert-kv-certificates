"""P35:通用量化风险计 —— 确定性残差见证对任意量化器(含激进 1-bit)。

## 与驱逐(P34)的本质区别

驱逐:被丢 token 的信息**没了**,见证只能用 ‖q‖‖k‖ 界完整 logit → 相消使界空洞(P34 负结果)。
量化:k̂ 还在 cache,写入时 r = k − k̂ **精确已知**。见证只需界住 |q·r|,r 是小量。
     c_t = Σ_b ‖q_b‖·‖r_{t,b}‖(分带 Cauchy-Schwarz),对**任意**量化器 sound、无分布假设。
     这正是本项目最初的"残差见证"形态,后被(只适用自家抖动器的)概率证书盖过。

## 量化器矩阵(全部黑盒对待,只看残差)

  sign-1bit    : sign(k)·E|k_c|(逐通道 scale)—— 最激进
  rtn-2bit / rtn-4bit / rtn-8bit : 逐通道对称 RTN(KIVI/KVQuant 家族的基础形态)
  dither-int8  : 我们自己的抖动量化(对照:通用见证 vs 专用概率证书的差距)

## 报告

  每 (量化器):真实 TV(离线可算,因为 k̂ 在)/ 见证上界 / 紧度 / 覆盖率@τ
  以及"逐头判别力":见证能否把'哪些头受得了 1-bit'挑出来(与真实 TV 的头级排序一致性)。
  见证存储:B=8 带 × fp16 = 16 B/token/head(与离群旁路同级,如实计入)。

python p35_universal_meter.py [--seqlen 4096]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
NBAND = 8
TAUS = (0.2, 0.5)


def q_sign1(K):
    sc = K.abs().mean(0, keepdim=True)
    return torch.sign(K) * sc


def q_rtn(K, bits):
    qm = 2 ** (bits - 1) - 1
    sc = (K.abs().amax(0, keepdim=True) / qm).clamp_min(1e-8)
    return (K / sc).round().clamp(-qm, qm) * sc


def q_dither(K, gen):
    qm = 126.5
    sc = (K.abs().amax(0, keepdim=True) / qm).clamp_min(1e-8)
    u = (torch.rand(K.shape, generator=gen) - 0.5).to(K.device)
    return ((K / sc + u).round() - u) * sc


def q_kivi2(K, grp=32, resid=128):
    """KIVI K 侧忠实复刻([S,D] 单头口径):逐通道 token 组 2-bit 非对称 + 残差窗全精度。"""
    S, D = K.shape
    if S <= resid:
        return K.clone()
    old_, tail = K[: S - resid], K[S - resid:]
    Sq = old_.shape[0] // grp * grp
    q, rest = old_[:Sq], old_[Sq:]
    g = q.view(Sq // grp, grp, D)
    mn = g.amin(1, keepdim=True); mx = g.amax(1, keepdim=True)
    sc = ((mx - mn) / 3.0).clamp_min(1e-8)
    qz = ((g - mn) / sc).round().clamp(0, 3) * sc + mn
    return torch.cat([qz.view(Sq, D), rest, tail], 0)


QUANT = {
    "kivi-2bit": lambda K, g: q_kivi2(K),
    "sign-1bit": lambda K, g: q_sign1(K),
    "rtn-2bit": lambda K, g: q_rtn(K, 2),
    "rtn-4bit": lambda K, g: q_rtn(K, 4),
    "rtn-8bit": lambda K, g: q_rtn(K, 8),
    "dither-int8": q_dither,
}


def witness_bound_batch(Q, R):
    """确定性残差见证:c[g,t] = Σ_b ‖q_{g,b}‖·‖r_{t,b}‖。Q:[G,D], R:[S,D]。"""
    G, D = Q.shape
    S = R.shape[0]
    qb = Q.view(G, NBAND, D // NBAND).norm(dim=-1)          # [G, B]
    rb = R.view(S, NBAND, D // NBAND).norm(dim=-1)          # [S, B]
    return qb @ rb.T                                        # [G, S]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--seqlen", type=int, default=4096)
    ap.add_argument("--docs", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P, S = D // 2, args.seqlen
    L, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    G = cfg.num_attention_heads // Hkv
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    SAMPLE = list(range(0, L, 6))
    NQ = 8
    qpos = torch.linspace(S // 2, S - 1, NQ).long().to(DEV)
    sm = 1.0 / math.sqrt(D)

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    files = []
    for dom in ("natural", "needle"):
        files += sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[: args.docs]
    gen = torch.Generator().manual_seed(7)
    agg = {m: {"tv": [], "bound": [], "log10bd": [], "head_tv": [], "head_bd": []} for m in QUANT}
    for fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(),
                  return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for li in SAMPLE:
            lc = {}; caps[li] = lc
            for nm in ("q", "k"):
                hooks.append(getattr(model.model.layers[li].self_attn, nm + "_proj")
                             .register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))
        for h in hooks:
            h.remove()
        for li in SAMPLE:
            q_all = caps[li]["q"][0].view(S, cfg.num_attention_heads, D)
            k_all = caps[li]["k"][0].view(S, Hkv, D)
            for hk in range(Hkv):
                K = rot(k_all[:, hk, :]).contiguous()
                Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)]
                                 ).reshape(-1, D)                       # [G*NQ, D]
                mask = (pos[None, :] <= pos[qpos].repeat(G)[:, None])
                lg_ex = (Qg @ K.T) * sm
                p_ex = lg_ex.masked_fill(~mask, -1e30).softmax(-1)
                for mname, qz in QUANT.items():
                    Khat = qz(K, gen)
                    R = K - Khat
                    lg_c = (Qg @ Khat.T) * sm
                    p_c = lg_c.masked_fill(~mask, -1e30).softmax(-1)
                    tv = 0.5 * (p_ex - p_c).abs().sum(-1)               # [G*NQ] 真实 TV
                    c = (witness_bound_batch(Qg, R) * sm).double()       # [G*NQ, S] 不截断
                    # log 域计算 A(论文 §3:溢出返回平凡界,不截断误差参数)。
                    # log p 必须直接从 double logits 算:p_c 是 fp32,clamp_min(1e-300)
                    # 在 fp32 上是 no-op(1e-300→0),log(0)=-inf 会把"极小 p × 极大 e^c"
                    # 的合法贡献直接丢掉 —— 低估 A,不 sound 方向(第三轮抽查)。
                    lgm = lg_c.double().masked_fill(~mask, float("-inf"))
                    lp = lgm - torch.logsumexp(lgm, -1, keepdim=True) + c
                    logA = torch.logsumexp(lp, -1).clamp_min(0.0)
                    bd = 0.5 * torch.expm1(2 * logA)                    # 溢出 → inf(=平凡界 1 经 min)
                    # 供图用的有限表示:log10(bound)
                    x2 = 2 * logA
                    lbd = torch.where(x2 > 60, x2 + torch.log1p(-torch.exp(-x2.clamp(max=60))),
                                      torch.log(torch.expm1(x2).clamp_min(1e-300)))
                    log10bd = (math.log(0.5) + lbd) / math.log(10.0)
                    agg[mname]["tv"] += tv.tolist()
                    agg[mname]["bound"] += bd.tolist()
                    agg[mname]["log10bd"] += log10bd.tolist()
                    agg[mname]["head_tv"].append(float(tv.median()))
                    agg[mname]["head_bd"].append(float(log10bd.median()))   # 头级排序用 log10(单调等价)
                del K, Qg, lg_ex, p_ex
                torch.cuda.empty_cache()
            del q_all, k_all
        del caps
        torch.cuda.empty_cache()
        print(f"{os.path.basename(fp)} done", flush=True)

    import statistics as st
    print(f"\n=== P35 通用量化风险计({os.path.basename(args.model)}, S={S}, "
          f"B={NBAND} 带见证 = {NBAND*2}B/tok/head) ===")
    print(f"{'量化器':<12}{'真TV中位':>10}{'界中位':>10}{'紧度':>8}"
          f"{'覆盖@0.2':>10}{'真·危@0.2':>10}{'漏报':>7}")
    res = {}
    for m in QUANT:
        tv = agg[m]["tv"]; bd = agg[m]["bound"]
        tight = st.median([b / max(t, 1e-6) for t, b in zip(tv, bd)])
        cov = st.mean([1.0 if b <= 0.2 else 0.0 for b in bd])
        danger = st.mean([1.0 if t > 0.2 else 0.0 for t in tv])
        # 漏报 = 界说安全(≤τ)但真实危险(>τ):sound 界应为 0
        miss = sum(1 for t, b in zip(tv, bd) if b <= 0.2 < t)
        # 头级判别:见证的头排序 vs 真实的头排序(Spearman 简化为符号一致率)
        ht, hb = agg[m]["head_tv"], agg[m]["head_bd"]
        n_pair = ok_pair = 0
        for i in range(0, len(ht), 3):
            for j in range(i + 1, min(i + 8, len(ht))):
                if abs(ht[i] - ht[j]) < 1e-4:
                    continue
                n_pair += 1
                ok_pair += ((ht[i] < ht[j]) == (hb[i] < hb[j]))
        res[m] = {"tv_median": st.median(tv), "bound_median": st.median(bd),
                  "log10_bound_median": st.median(agg[m]["log10bd"]),
                  "log10_bound_max": max(agg[m]["log10bd"]),
                  "tightness": tight, "coverage_tau02": cov, "true_danger_tau02": danger,
                  "missed_danger": miss, "n": len(tv),
                  "head_rank_agree": ok_pair / max(n_pair, 1)}
        print(f"{m:<12}{st.median(tv):>10.4f}{st.median(bd):>10.4f}{tight:>7.1f}×"
              f"{cov:>10.3f}{danger:>10.3f}{miss:>7d}")
    print(f"\n头级排序一致率(见证 vs 真实): " +
          "  ".join(f"{m}={res[m]['head_rank_agree']:.2f}" for m in QUANT))
    json.dump({"model": os.path.basename(args.model), "S": S, "nband": NBAND,
               "witness_bytes_per_tok_head": NBAND * 2, "results": res,
               "cells": {m: {"tv": [round(x, 6) for x in agg[m]["tv"]],
                             "log10bd": [round(x, 3) for x in agg[m]["log10bd"]]}
                         for m in QUANT}},
              open(os.path.join(OUT, "p35_universal_meter.json"), "w"), indent=1, ensure_ascii=False)
    print("saved")


if __name__ == "__main__":
    main()
