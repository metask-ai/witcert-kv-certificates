"""P29:随机舍入(SR)变体 —— proof–kernel contract 的回退分支。

契约(TinyKG 10057)规定:若 PRNG 重建开销超阈,切换随机舍入并**同步更换证书**。
实测 Philox 占 kernel 77.9%,触发该分支。

两种量化的证书对比:
  减性抖动 dither:e ~ U[-s/2, s/2],与输入独立,sub-Gaussian proxy = s²/12(=方差)
                   读侧必须重建 u ⟹ PRNG 开销
  随机舍入 SR:    x̂ = s·(⌊x/s⌋ + Bern(f)),f = frac(x/s)
                   E[e|x] = 0(条件零均值),e ∈ {-s·f, s·(1-f)} 支撑宽度 s
                   Hoeffding 引理 ⟹ proxy = s²/4(比 dither 大 3×,u 放大 √3)
                   **读侧无需任何随机数**(舍入已固化在存储的 int8 里)⟹ kernel 可达 RTN 速度

本实验回答:1.73× 更松的 u 之下,覆盖率还剩多少?用更多离群对能否补回?
python p29_stochastic_rounding.py [--S 32768]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
TAU = 0.2
DELTA_REQ = 1e-2


def quant_dither(Kb, sc, gen):
    u = (torch.rand(Kb.shape, generator=gen) - 0.5).to(Kb.device)
    return ((Kb / sc[:, None, :] + u).round() - u) * sc[:, None, :]


def quant_sr(Kb, sc, gen):
    """随机舍入:⌊y⌋ + Bernoulli(frac(y))。误差条件零均值,支撑宽度 s。"""
    y = Kb / sc[:, None, :]
    fl = y.floor()
    f = y - fl
    b = (torch.rand(y.shape, generator=gen).to(y.device) < f).float()
    return (fl + b) * sc[:, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--nq", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, D, H, NQ = args.S, args.D, args.heads, args.nq
    P, nb = D // 2, S // BLK
    dloc = DELTA_REQ / (28 * 28 * S)
    lnf = math.log(2 * S / dloc)
    gen = torch.Generator().manual_seed(7)
    torch.manual_seed(7)

    rows = []
    for m_pairs in (4, 8, 16):
        cov = {"dither": [], "sr": []}
        errs = {"dither": [], "sr": []}
        for h in range(H):
            K = (torch.randn(S, D, device="cuda") * 2).contiguous()
            Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()
            Kb = K.view(nb, BLK, D)
            for name, qf, proxy_div in (("dither", quant_dither, 12.0), ("sr", quant_sr, 4.0)):
                qmax = 127
                sc = (Kb.abs().amax(1) / (qmax - 0.5 if name == "dither" else qmax)).clamp_min(1e-8).half().float()
                Khat = qf(Kb, sc, gen)
                psc = sc[:, :P] ** 2 + sc[:, P:] ** 2
                op = psc.topk(m_pairs, dim=-1).indices
                oc = torch.cat([op, op + P], -1)
                bidx = torch.arange(nb, device=K.device)
                for m in range(oc.shape[1]):
                    Khat[bidx, :, oc[:, m]] = Kb[bidx, :, oc[:, m]]
                Khat = Khat.view(S, D)
                var = sc ** 2 / proxy_div
                var.scatter_(1, oc, 0.0)
                pq = (Q @ Khat.T / math.sqrt(D)).softmax(-1)
                p_ex = (Q @ K.T / math.sqrt(D)).softmax(-1)
                sig2_b = (Q ** 2 @ var.T) / D                    # [NQ, nb]
                u_b = (2 * sig2_b * lnf).sqrt()
                mass_b = pq.view(NQ, nb, BLK).sum(-1)
                A = (mass_b * u_b.clamp(max=50).exp()).sum(-1)
                cert = (0.5 * (A * A - 1)).clamp(0, 1)
                cov[name].append(float((cert <= TAU).float().mean()))
                tv = 0.5 * (p_ex - pq).abs().sum(-1)
                assert int((tv > cert + 1e-6).sum()) == 0, f"{name} 证书违约!"
                errs[name].append(float(((pq @ Khat - p_ex @ K).norm(dim=-1) /
                                         (p_ex @ K).norm(dim=-1)).mean()))
                del Khat, pq, p_ex, sig2_b, u_b, mass_b, A, cert
                torch.cuda.empty_cache()
            del K, Q, Kb
            torch.cuda.empty_cache()
        import statistics as st
        # 字节账:主体 int8 + scale + 离群
        b = D + D * 2 / BLK + (2 * m_pairs * 2) / BLK + 2 * m_pairs * 2
        r = {"m_pairs": m_pairs, "bytes": b, "saving_pct": (1 - b / (D * 2)) * 100,
             "cov_dither": st.mean(cov["dither"]), "cov_sr": st.mean(cov["sr"]),
             "err_dither": st.mean(errs["dither"]), "err_sr": st.mean(errs["sr"])}
        rows.append(r)
        print(f"离群对 m={m_pairs:2d}({b:6.1f} B/tok/head, 省 {r['saving_pct']:4.1f}%): "
              f"覆盖率 dither {r['cov_dither']:.3f} / SR {r['cov_sr']:.3f}   "
              f"误差 {r['err_dither']:.2e} / {r['err_sr']:.2e}", flush=True)

    print(f"\n=== 设计空间(S={S}, τ={TAU}, δ_req={DELTA_REQ}, {H} 头) ===")
    print("dither:证书紧(proxy=s²/12),但读侧需重建 PRNG(占 kernel 77.9%)")
    print("SR    :读侧零随机数(可达 RTN 速度),但 proxy=s²/4(u 放大 √3)")
    print("⟹ 用更多离群对可换回 SR 的覆盖率,代价是内存")
    json.dump(rows, open(os.path.join(OUT, f"p29_sr_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
