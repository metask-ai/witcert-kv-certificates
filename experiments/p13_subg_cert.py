"""P13(二审后):post-RoPE 写入路径 + uniform sub-Gaussian 证书 + 请求级 delta。
对比三版 cert_P:bernstein / subG / subG+离群精确(m=4,按写时 scale 选择)。
cert_D(witness CS)同场对照。无非法 clamp:最终界 min(.,1),中间量 log 域。
python p13_subg_cert.py --model Qwen/Qwen2.5-1.5B-Instruct --seqlen 2048
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
from p0_premises import load_corpus, capture_qk

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4]
TAUS = [0.05, 0.1, 0.2]
BANDS = 8
DELTA_REQ = 0.01          # 请求级失败预算
M_EXACT = 4               # 离群对(=8通道)按写时scale选择


def rotate_real(x_real, theta, pos):
    """x:[S,D]实 → post-RoPE 实布局 [Re,Im](rotate_half约定)"""
    D = x_real.shape[-1]
    xc = complexify(x_real, D) * torch.exp(1j * pos[:, None] * theta[None, :])
    return torch.cat([xc.real, xc.imag], -1)


def dither_quant(x, bits, gen):
    amax = x.abs().amax(0).clamp_min(1e-8)
    qmax = 2 ** (bits - 1) - 1
    s = amax / (qmax - 0.5)
    u = torch.rand(x.shape, generator=gen) - 0.5
    return ((x / s + u).round() - u) * s, s


def tv_rows(ex, aq, mask):
    p = ex.masked_fill(~mask, -1e30).softmax(-1)
    pq = aq.masked_fill(~mask, -1e30).softmax(-1)
    return 0.5 * (p - pq).abs().sum(-1), pq


def bound_from_u(u):
    """TV<=min(0.5(e^{2u}-1),1),u过大直接1,不截u。u:[N]"""
    b = torch.where(u < 0.34, 0.5 * torch.expm1(2 * u), torch.ones_like(u))
    return torch.minimum(b, torch.ones_like(b))


def cert_D_rows(c, pq):
    """log域:logEc=logsumexp(log pq + c);界=min(0.5(e^{2logEc}-1),1)"""
    logpq = pq.clamp_min(1e-30).log()
    logEc = torch.logsumexp(logpq + c, dim=-1)
    return bound_from_u(logEc.clamp_min(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seqlen", type=int, default=2048)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gen = torch.Generator().manual_seed(0)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    theta = rope_freqs(D, cfg.rope_theta)
    _, valid_ids = load_corpus(args.seqlen, tok)
    qk_v = capture_qk(model, valid_ids)
    del model

    S = args.seqlen
    NQ = 64
    pos = torch.arange(S, dtype=torch.float32)
    # 请求级delta → 局部delta;token联合含在 ln(2S/δ_loc)
    delta_loc = DELTA_REQ / (L * cfg.num_attention_heads * S)
    ln_loc = math.log(2 * S / delta_loc)
    ln_head = math.log(2 * S / DELTA_REQ)     # 旧口径(每头步0.01)对照
    print(f"delta_req={DELTA_REQ} -> delta_loc={delta_loc:.2e}, ln含token联合={ln_loc:.1f} (旧口径{ln_head:.1f})")

    rows = []
    for li in range(0, len(qk_v), 2):
        q_r, k_r = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            Krot = rotate_real(k_r[:, hk, :], theta, pos)          # [S,D] post-RoPE
            for bits in BITS:
                Khat, s = dither_quant(Krot, bits, gen)
                out_ch = s.topk(2 * M_EXACT).indices               # 写时按scale选离群通道
                Khat_o = Khat.clone(); Khat_o[:, out_ch] = Krot[:, out_ch]
                R = Krot - Khat                                     # [S,D]
                R_o = Krot - Khat_o
                # witness(post-RoPE残差带范数;布局:D通道按频率对分带,Re/Im各半)
                def band_norms(Rx):
                    rb = Rx.view(S, 2, P)                           # [S,(Re,Im),P]
                    rb = (rb ** 2).sum(1).view(S, BANDS, P // BANDS).sum(-1).sqrt()
                    return rb                                       # [S,B]
                rbw = band_norms(R)
                var_ch = s ** 2 / 12.0
                var_ch_o = var_ch.clone(); var_ch_o[out_ch] = 0
                Mr = s / 2.0
                Mr_o = Mr.clone(); Mr_o[out_ch] = 0
                for hq in range(G):
                    Qrot = rotate_real(q_r[:, hk * G + hq, :], theta, pos)[-NQ:]   # [NQ,D]
                    ex = Qrot @ Krot.T / math.sqrt(D)
                    mask = pos[None, :] <= pos[-NQ:, None]
                    aq = Qrot @ Khat.T / math.sqrt(D)
                    aq_o = Qrot @ Khat_o.T / math.sqrt(D)
                    tv, pq = tv_rows(ex, aq, mask)
                    tv_o, pq_o = tv_rows(ex, aq_o, mask)
                    # cert_D: witness CS(全量化版)
                    qb = (Qrot.view(NQ, 2, P) ** 2).sum(1).view(NQ, BANDS, P // BANDS).sum(-1).sqrt()
                    cD = (qb @ rbw.T / math.sqrt(D)).masked_fill(~mask, 0.0)
                    bD = cert_D_rows(cD, pq)
                    # cert_P 三版(u与t无关):
                    q2 = Qrot ** 2
                    V = (q2 * var_ch[None, :]).sum(-1) / D
                    V_o = (q2 * var_ch_o[None, :]).sum(-1) / D
                    Mx = (Qrot.abs() * Mr[None, :]).amax(-1) / math.sqrt(D)
                    u_bern = (2 * V * ln_loc).sqrt() + (2 / 3) * Mx * ln_loc
                    u_subg = (2 * V * ln_loc).sqrt()
                    u_subg_o = (2 * V_o * ln_loc).sqrt()
                    b_bern, b_subg, b_subg_o = bound_from_u(u_bern), bound_from_u(u_subg), bound_from_u(u_subg_o)
                    rec = {"layer": li, "kv_head": hk, "q_head": hq, "bits": bits, "n_q": NQ,
                           "violD": int((tv > bD + 1e-6).sum()),
                           "violP": int((tv > b_subg + 1e-6).sum()),        # subG界 vs 全量化dither的真实TV
                           "violPo": int((tv_o > b_subg_o + 1e-6).sum()),
                           "bD_max": float(bD.max()),
                           "bern_max": float(b_bern.max()), "subg_max": float(b_subg.max()),
                           "subgo_max": float(b_subg_o.max())}
                    for t in TAUS:
                        rec[f"passD_{t}"] = float((bD <= t).float().mean())
                        rec[f"passS_{t}"] = float((b_subg <= t).float().mean())
                        rec[f"passSo_{t}"] = float((b_subg_o <= t).float().mean())
                    rows.append(rec)
        print(f"layer {li} done", flush=True)

    import statistics as st
    totq = sum(r["n_q"] for r in rows)
    print(f"\n逐query违约: cert_D {sum(r['violD'] for r in rows)}/{totq}  "
          f"subG {sum(r['violP'] for r in rows)}/{totq}  subG+离群 {sum(r['violPo'] for r in rows)}/{totq}")
    heads = sorted({(r["layer"], r["kv_head"], r["q_head"]) for r in rows})
    print("\n逐头静态授权平均bits(max<=tau):")
    print("tau  | cert_D | bern | subG | subG+离群m4")
    for tau in TAUS:
        line = []
        for key in ("bD_max", "bern_max", "subg_max", "subgo_max"):
            bc = []
            for h in heads:
                ok = [r["bits"] for r in rows if (r["layer"], r["kv_head"], r["q_head"]) == h and r[key] <= tau]
                bc.append(min(ok, default=16))
            line.append(st.mean(bc))
        print(f"{tau:4.2f} | " + " | ".join(f"{x:5.2f}" for x in line))
    print("\n8bit档逐query通过率(=1-回退率):")
    for t in TAUS:
        pD = st.mean(r[f"passD_{t}"] for r in rows if r["bits"] == 8)
        pS = st.mean(r[f"passS_{t}"] for r in rows if r["bits"] == 8)
        pSo = st.mean(r[f"passSo_{t}"] for r in rows if r["bits"] == 8)
        print(f"  tau={t}: cert_D {pD:.3f}  subG {pS:.3f}  subG+离群 {pSo:.3f}")
    json.dump(rows, open(os.path.join(OUT, f"p13_{os.path.basename(args.model)}_{S}.json"), "w"))


if __name__ == "__main__":
    main()
