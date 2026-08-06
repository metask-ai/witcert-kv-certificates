"""P12 修正版证书(红队审计后,F1-F4):
cert_D: TV <= 0.5*((E_p~[e^{c_t}])^2 - 1),c_t=带内CS(实际残差范数,与量化器一致)
cert_P: 抖动(无clamp的sigma缩放),Bernstein逐token u_t(delta/S),TV_P=0.5*((E e^{u_t})^2-1),失败率<=delta
检查:逐query×逐head违约计数(不取均值),GQA全部G个query头。
python p12_fixed_cert.py --model <path> --seqlen 2048 [--dtype float32]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
from p0_premises import load_corpus, capture_qk
from p5_cert_quant import head_logits

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4]
TAUS = [0.05, 0.1, 0.2]
BANDS = 8
DELTA = 0.01     # cert_P 每(头,步)失败概率预算


def quant_rtn(k, bits):
    amax = k.abs().amax(0).clamp_min(1e-8)
    qmax = 2 ** (bits - 1) - 1
    s = amax / qmax
    return (k / s).round().clamp(-qmax, qmax) * s, s


def quant_dither_noclamp(k, bits, gen):
    """sigma=amax/(qmax-0.5) ⟹ |k/s|<=qmax-0.5,加抖动±0.5后round不超qmax,无clamp。"""
    amax = k.abs().amax(0).clamp_min(1e-8)
    qmax = 2 ** (bits - 1) - 1
    s = amax / (qmax - 0.5)
    u = (torch.rand(k.shape, generator=gen) - 0.5)
    kq = ((k / s + u).round() - u) * s
    return kq, s


def tv_true_rows(ex, aq, mask):
    p = ex.masked_fill(~mask, -1e30).softmax(-1)
    pq = aq.masked_fill(~mask, -1e30).softmax(-1)
    return 0.5 * (p - pq).abs().sum(-1)          # [N] 逐query,不取均值


def cert_D_rows(c, pq, mask):
    """TV <= 0.5*((E_p~[e^c])^2 - 1) 逐query。c:[N,S]"""
    Ec = (pq * torch.exp(c.clamp(max=30))).sum(-1)
    return 0.5 * (Ec * Ec - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--m-exact", type=int, default=0, help="每头精确保留的离群频率对数(校准窗选择,query无关)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dt = torch.float32 if args.dtype == "float32" else torch.bfloat16
    gen = torch.Generator().manual_seed(0)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    Pb = P // BANDS
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)
    calib_ids, valid_ids = load_corpus(args.seqlen, tok)
    qk_c = capture_qk(model, calib_ids)
    qk_v = capture_qk(model, valid_ids)
    del model

    S = args.seqlen
    NQ = 64                                     # 每个query头评测64个query位置
    lnS = math.log(2 * S / DELTA)
    rows = []
    for li in range(0, len(qk_v), 2):           # 隔层
        q_r, k_r = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            k_head = k_r[:, hk, :]
            kc = complexify(k_head, D)
            # 离群对选择:校准窗全组q能量 x key幅值(query无关,写时可判)
            qc_cal = complexify(qk_c[li][0][:, hk * G:(hk + 1) * G, :], D).reshape(-1, P)
            outlier_score = qc_cal.abs().mean(0) * complexify(qk_c[li][1][:, hk, :], D).abs().amax(0)
            ex_pairs = outlier_score.topk(args.m_exact).indices if args.m_exact else torch.tensor([], dtype=torch.long)
            ex_ch = torch.cat([ex_pairs, ex_pairs + P]) if args.m_exact else ex_pairs
            for bits in BITS:
                kq_r, s_r = quant_rtn(k_head, bits)
                kq_d, s_d = quant_dither_noclamp(k_head, bits, gen)
                if args.m_exact:
                    kq_r[:, ex_ch] = k_head[:, ex_ch]      # 离群通道精确
                    kq_d[:, ex_ch] = k_head[:, ex_ch]
                rc_r = kc - complexify(kq_r, D)
                rb_r = rc_r.abs().pow(2).view(-1, BANDS, Pb).sum(-1).sqrt()   # witness(RTN)
                # cert_P 的方差/范围项:逐channel sigma_d,按配对聚成复坐标粒度
                sig2 = (s_d.view(2, P).pow(2).sum(0))                          # [P] 每复坐标两通道σ²和
                var_pair = sig2 / 12.0
                Mrange = sig2.sqrt() / 2
                if args.m_exact:
                    var_pair = var_pair.clone(); Mrange = Mrange.clone()
                    var_pair[ex_pairs] = 0; Mrange[ex_pairs] = 0
                for hq in range(G):                                            # GQA 全部query头
                    qh = q_r[:, hk * G + hq, :]
                    qc = complexify(qh, D)
                    qcp = qc[-NQ:]
                    pos = torch.arange(S, dtype=torch.float32)
                    rk = kc * torch.exp(1j * pos[:, None] * theta[None, :])
                    rq = qcp * torch.exp(1j * pos[-NQ:, None] * theta[None, :])
                    ex = (rq @ rk.mH).real / math.sqrt(D)
                    mask = pos[None, :] <= pos[-NQ:, None]
                    def logits_of(kqx):
                        rkq = complexify(kqx, D) * torch.exp(1j * pos[:, None] * theta[None, :])
                        return (rq @ rkq.mH).real / math.sqrt(D)
                    aq_r = logits_of(kq_r)
                    aq_d = logits_of(kq_d)
                    tvr = tv_true_rows(ex, aq_r, mask)
                    tvd = tv_true_rows(ex, aq_d, mask)
                    pq_r = aq_r.masked_fill(~mask, -1e30).softmax(-1)
                    pq_d = aq_d.masked_fill(~mask, -1e30).softmax(-1)
                    # cert_D (RTN): c_t = Σ_b ‖q_b‖ρ_{t,b}/√D
                    qb = qcp.abs().pow(2).view(NQ, BANDS, Pb).sum(-1).sqrt()
                    cD = (qb @ rb_r.T / math.sqrt(D)).masked_fill(~mask, 0.0)
                    bD = cert_D_rows(cD, pq_r, mask)
                    # cert_P (dither): Bernstein u_t 与 t 无关(σ逐通道同一),但依赖q:
                    #   V = Σ_pair |q_pair|²·var_pair/D ; M = max_pair |q_pair|·Mrange/√D
                    qp2 = qcp.abs().pow(2)                                     # [NQ,P]
                    V = (qp2 * var_pair[None, :]).sum(-1) / D                  # [NQ]
                    Mx = (qcp.abs() * Mrange[None, :]).amax(-1) / math.sqrt(D)
                    # Bernstein: u = sqrt(2 V lnS) + (2/3) M lnS
                    u = (2 * V * lnS).sqrt() + (2.0 / 3.0) * Mx * lnS          # [NQ] 对所有t同界
                    Eu = torch.exp(u.clamp(max=30))
                    bP = 0.5 * ((pq_d.sum(-1) * 0 + Eu) ** 2 - 1)              # c_t均一 ⟹ E_p~[e^u]=e^u
                    rows.append({
                        "layer": li, "kv_head": hk, "q_head": hq, "bits": bits,
                        "violD": int((tvr > bD + 1e-6).sum()),
                        "violP": int((tvd > bP + 1e-6).sum()), "n_q": NQ,
                        "bD_max": float(bD.max()), "bP_max": float(bP.max()),
                        "passD": {str(t): float((bD <= t).float().mean()) for t in (0.05, 0.1, 0.2, 0.3)},
                        "passP": {str(t): float((bP <= t).float().mean()) for t in (0.05, 0.1, 0.2, 0.3)},
                    })
        print(f"layer {li} done", flush=True)

    import statistics as st
    totq = sum(r["n_q"] for r in rows)
    vD = sum(r["violD"] for r in rows); vP = sum(r["violP"] for r in rows)
    print(f"\n逐query违约: cert_D {vD}/{totq}  cert_P {vP}/{totq} (delta={DELTA}/头步)")
    heads = sorted({(r["layer"], r["kv_head"], r["q_head"]) for r in rows})
    print("tau  | cert_D平均bits | cert_P平均bits | min(D,P)平均bits")
    res = {}
    for tau in TAUS:
        out = {}
        for cert in ("D", "P"):
            key = "bD_max" if cert == "D" else "bP_max"
            bc = []
            for h in heads:
                ok = [r["bits"] for r in rows if (r["layer"], r["kv_head"], r["q_head"]) == h
                      and r[key] <= tau]          # 逐query全部成立(max<=tau)
                bc.append(min(ok, default=16))
            out[cert] = st.mean(bc)
        both = []
        for h in heads:
            ok = [r["bits"] for r in rows if (r["layer"], r["kv_head"], r["q_head"]) == h
                  and min(r["bD_max"], r["bP_max"]) <= tau]
            both.append(min(ok, default=16))
        res[tau] = {"D": out["D"], "P": out["P"], "min": st.mean(both)}
        print(f"{tau:4.2f} | {out['D']:13.2f} | {out['P']:13.2f} | {st.mean(both):10.2f}")
    print("\n8bit档逐query通过率(=1-回退率),按tau:")
    for t in ("0.05", "0.1", "0.2", "0.3"):
        pD = st.mean(r["passD"][t] for r in rows if r["bits"] == 8)
        pP = st.mean(r["passP"][t] for r in rows if r["bits"] == 8)
        print(f"  tau={t}: cert_D {pD:.3f}  cert_P {pP:.3f}")
    json.dump({"violD": vD, "violP": vP, "total_q": totq, "auth": {str(k): v for k, v in res.items()}},
              open(os.path.join(OUT, f"p12_{os.path.basename(args.model)}_{S}_m{args.m_exact}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
