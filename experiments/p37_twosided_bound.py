"""P37:双侧收紧界的离线实证(评审 A-2b,TinyKG 10308(a))。

命题(已证,main.tex §4.3):设 A = Σ_t p̃_t e^{c_t},B⁻ = Σ_t p̃_t e^{−c_t},则
  TV ≤ ½(A/B⁻ − B⁻/A),
与旧界 ½(A²−1) 互不支配,meter = min(1, 旧, 双侧) sound。
massive-activation 情形(单 token 质量 η、界 C 极大,M=ηe^C≫1):旧界≈½M² 二次,双侧≈½M 一次。

本实验在 P35 同一 harness(六量化器、真实激活、B=8 带见证)上离线复算三个量:
  bound_old = ½(A²−1)、bound_two = ½(A/B⁻−B⁻/A)、meter = min(1, old, two)
并报告:(i) soundness 数值复核(meter ≥ 真 TV,期望违约 0);(ii) 中位/最大值对比;
(iii) 双侧界胜出比例与缩减倍数;(iv) 各量化器 meter<1(有信息量)的比例变化。

python p37_twosided_bound.py [--seqlen 4096]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
NBAND = 8   # 与 P35 一致,保证 bound_old 可直接对表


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
    G, D = Q.shape
    S = R.shape[0]
    qb = Q.view(G, NBAND, D // NBAND).norm(dim=-1)
    rb = R.view(S, NBAND, D // NBAND).norm(dim=-1)
    return qb @ rb.T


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
    agg = {m: {"tv": [], "l_old": [], "l_two": [], "l_ptm": [], "meter": []} for m in QUANT}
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
                                 ).reshape(-1, D)
                mask = (pos[None, :] <= pos[qpos].repeat(G)[:, None])
                lg_ex = (Qg @ K.T) * sm
                p_ex = lg_ex.masked_fill(~mask, -1e30).softmax(-1)
                for mname, qz in QUANT.items():
                    Khat = qz(K, gen)
                    R = K - Khat
                    lg_c = (Qg @ Khat.T) * sm
                    p_c = lg_c.masked_fill(~mask, -1e30).softmax(-1)
                    tv = 0.5 * (p_ex - p_c).abs().sum(-1)
                    c = (witness_bound_batch(Qg, R) * sm).double()      # 不截断;全 log 域
                    NEG = torch.full_like(c, float("-inf"))
                    # log p 直接从 double logits 的 log_softmax 得到(fp32 clamp 下溢教训,同 P35)
                    lgm = lg_c.double().masked_fill(~mask, float("-inf"))
                    lpm = lgm - torch.logsumexp(lgm, -1, keepdim=True)
                    logA = torch.logsumexp(lpm + c, -1).clamp_min(0.0)   # A ≥ 1
                    logB = torch.logsumexp(lpm - c, -1).clamp(max=0.0)   # B⁻ ≤ 1

                    def logexpm1(x):
                        return torch.where(x > 60, x + torch.log1p(-torch.exp(-x.clamp(max=60))),
                                           torch.log(torch.expm1(x.clamp(min=1e-300)).clamp_min(1e-300)))

                    LHALF = math.log(0.5)
                    log_old = LHALF + logexpm1(2 * logA)
                    d = (logA - logB).clamp_min(1e-300)                  # log(A/B⁻) ≥ 0
                    log_two = LHALF + d + torch.log1p(-torch.exp(-2 * d))
                    # 逐 token 保留形:log(bmin+1) = min( logA+c, max(c−logB, log(2−e^{−c−logA})) )
                    l1 = logA[:, None] + c
                    l2 = torch.maximum(c - logB[:, None],
                                       torch.log(2 - torch.exp(-(c + logA[:, None]))))
                    lmin = torch.minimum(l1, l2)
                    log_bmin = logexpm1(lmin)
                    log_ptm = LHALF + torch.logsumexp(torch.where(mask, lpm + log_bmin, NEG), -1)
                    log_meter = torch.minimum(log_old, torch.minimum(log_two, log_ptm))
                    meter = torch.exp(log_meter.clamp(max=0.0))          # min(1,·)
                    agg[mname]["tv"] += tv.tolist()
                    agg[mname]["l_old"] += log_old.tolist()
                    agg[mname]["l_two"] += log_two.tolist()
                    agg[mname]["l_ptm"] += log_ptm.tolist()
                    agg[mname]["meter"] += meter.tolist()
                del K, Qg, lg_ex, p_ex
                torch.cuda.empty_cache()
            del q_all, k_all
        del caps
        torch.cuda.empty_cache()
        print(f"{os.path.basename(fp)} done", flush=True)

    import statistics as st
    import math as _m
    res = {}
    LN10 = _m.log(10.0)
    def ev(lx):  # log→值(溢出→inf)
        return _m.exp(lx) if lx < 700 else float("inf")
    print(f"\n=== P37 双侧收紧界(log 域,无截断;{os.path.basename(args.model)}, S={S}, B={NBAND}) ===")
    for m in QUANT:
        tv, lo, lt, lp2, meter = (agg[m][k] for k in ("tv", "l_old", "l_two", "l_ptm", "meter"))
        miss = sum(1 for t_, b in zip(tv, meter) if b + 1e-4 < t_)
        win = st.mean([1.0 if b2 < bo else 0.0 for bo, b2 in zip(lo, lt)])
        shrink = _m.exp(st.median([bo - b2 for bo, b2 in zip(lo, lt)]))
        shrink_ptm = _m.exp(st.median([bo - bp for bo, bp in zip(lo, lp2)]))
        res[m] = {
            "tv_median": st.median(tv),
            "old_median": ev(st.median(lo)), "two_median": ev(st.median(lt)),
            "ptm_median": ev(st.median(lp2)), "meter_median": st.median(meter),
            "log10_old_median": st.median(lo) / LN10, "log10_old_max": max(lo) / LN10,
            "log10_two_median": st.median(lt) / LN10, "log10_two_max": max(lt) / LN10,
            "log10_ptm_median": st.median(lp2) / LN10, "log10_ptm_max": max(lp2) / LN10,
            "two_wins_frac": win, "median_shrink_old_over_two": shrink,
            "ptm_wins_frac": st.mean([1.0 if bp < bo else 0.0 for bo, bp in zip(lo, lp2)]),
            "median_shrink_old_over_ptm": shrink_ptm,
            "informative_frac_old": st.mean([1.0 if b < 0 else 0.0 for b in lo]),
            "informative_frac_meter": st.mean([1.0 if b < 1 else 0.0 for b in meter]),
            "coverage_tau02_old": st.mean([1.0 if b <= _m.log(0.2) else 0.0 for b in lo]),
            "coverage_tau02_meter": st.mean([1.0 if b <= 0.2 else 0.0 for b in meter]),
            "missed_danger_meter": miss, "n": len(tv)}
        r = res[m]
        print(f"{m:<12} tv_med={r['tv_median']:.4f} log10_old_med={r['log10_old_median']:.2f} "
              f"log10_two_med={r['log10_two_median']:.2f} 双侧胜={win*100:.1f}% "
              f"缩减={shrink:.2f}x ptm缩减={shrink_ptm:.2f}x cov_old={r['coverage_tau02_old']:.3f} "
              f"cov_meter={r['coverage_tau02_meter']:.3f} 漏报={miss}")
    json.dump({"model": os.path.basename(args.model), "S": S, "nband": NBAND,
               "note": "log 域 float64 无截断;bound_old=0.5(A^2-1); bound_two=0.5(A/B- - B-/A); "
                       "ptm=逐token min 保留形; meter=min(1,old,two,ptm),溢出=平凡界 1",
               "results": res},
              open(os.path.join(OUT, "p37_twosided_bound.json"), "w"), indent=1, ensure_ascii=False)
    print("saved -> experiments/out/p37_twosided_bound.json")


if __name__ == "__main__":
    main()
