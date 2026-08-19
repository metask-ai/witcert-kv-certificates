"""P10 概率见证证书:sub-Gaussian 界替代 Cauchy-Schwarz。
c_t = kappa * sqrt(sum_b ||q_b||^2 * rho_{t,b}^2 / D_b),kappa=sqrt(2 ln(S*128/delta))。
量化两版:rtn(确定性,残差可能与q相关,启发式)/ dither(抖动,残差零均值独立,严格)。
python p10_prob_cert.py --model <path> --seqlen 8192 --dtype bfloat16
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
from p0_premises import load_corpus, capture_qk
from p5_cert_quant import head_logits

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4, 3, 2]
TAUS = [0.05, 0.1, 0.2]
BANDS = 8
DELTA = 0.01


def quantize_v(k, bits, dither, gen):
    amax = k.abs().amax(0).clamp_min(1e-8)
    qmax = 2 ** (bits - 1) - 1
    sigma = amax / qmax
    x = k / sigma
    if dither:
        u = torch.rand(k.shape, generator=gen) - 0.5     # 减性抖动:E[残差]=0且与信号独立
        kq = (x + u).round() - u
    else:
        kq = x.round()
    return kq.clamp(-qmax, qmax) * sigma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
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
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)
    _, valid_ids = load_corpus(args.seqlen, tok)
    qk_v = capture_qk(model, valid_ids)
    del model

    S = args.seqlen
    kappa = math.sqrt(2 * math.log(S * 128 / DELTA))
    print(f"kappa={kappa:.2f}")
    bw = D // BANDS                                    # 实数域按 D 分带(范数在带内旋转不变)
    rows = []
    for li in range(len(qk_v)):
        q_r, k_r = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            k_head = k_r[:, hk, :]
            qc = complexify(q_r[:, hk * G, :], D)
            kc = complexify(k_head, D)
            ex, mask = head_logits(kc, qc, theta, D)
            p = ex.masked_fill(~mask, -1e30).softmax(-1)
            qr = q_r[:, hk * G, :][-128:]
            # 复化配对(j,j+P)同频,分带要在复索引上做:直接用复模长分带
            qcp = qc[-128:]
            for bits in BITS:
                for qmode in ("rtn", "dither"):
                    kq = quantize_v(k_head, bits, qmode == "dither", gen)
                    rc = kc - complexify(kq, D)
                    aq, _ = head_logits(complexify(kq, D), qc, theta, D)
                    pq = aq.masked_fill(~mask, -1e30).softmax(-1)
                    eps = (aq - ex).masked_fill(~mask, 0.0)
                    tv_true = float((0.5 * (p - pq).abs().sum(-1)).mean())
                    # 概率界:std_t^2(n) = sum_b ||q_b||^2 * rho_{t,b}^2 / P_b(复坐标数)
                    Pb = P // BANDS
                    qb2 = qcp.abs().pow(2).view(128, BANDS, Pb).sum(-1)      # [N,B]
                    rb2 = rc.abs().pow(2).view(-1, BANDS, Pb).sum(-1)        # [S,B]
                    var = (qb2 @ (rb2 / Pb).T) / D                            # [N,S] (含1/sqrt(D)缩放的平方)
                    c = (kappa * var.sqrt()).masked_fill(~mask, 0.0)
                    cbar = (pq * c).sum(-1, keepdim=True)
                    cmax = c.amax(-1).clamp(max=8)
                    devB = (pq * (c - cbar).abs()).sum(-1) + cbar.squeeze(-1) * (torch.exp(cmax) - 1)
                    wb = float((0.5 * torch.exp(2 * cmax) * devB).mean())
                    # 逐token经验违约:|eps_t| > c_t 的比率(概率证书允许<=DELTA)
                    tok_viol = float(((eps.abs() > c) & mask).float().sum() / mask.float().sum())
                    rows.append({"layer": li, "kv_head": hk, "bits": bits, "q": qmode,
                                 "tv_true": tv_true, "witness": wb, "tok_viol": tok_viol})
        if li % 7 == 0:
            print(f"layer {li}/{len(qk_v)} done", flush=True)

    import statistics as st
    heads = sorted({(r["layer"], r["kv_head"]) for r in rows})
    print(f"\nmodel={os.path.basename(args.model)} seqlen={S} bands={BANDS} kappa={kappa:.2f}")
    print("tau  | 量化    | 平均bits | TV违约 | token级经验违约率")
    summary = {}
    for tau in TAUS:
        for qmode in ("rtn", "dither"):
            bc = {}
            for h in heads:
                ok = [r["bits"] for r in rows
                      if (r["layer"], r["kv_head"]) == h and r["q"] == qmode and r["witness"] <= tau]
                bc[h] = min(ok, default=16)
            sel = [r for r in rows if r["q"] == qmode and r["witness"] <= tau]
            viol = sum(1 for r in sel if r["tv_true"] > r["witness"] + 1e-3)
            tv_mean = st.mean(r["tok_viol"] for r in sel) if sel else 0.0
            print(f"{tau:4.2f} | {qmode:6s} | {st.mean(bc.values()):7.2f} | {viol}/{len(sel)} | {tv_mean:.5f}")
            summary[f"{tau}_{qmode}"] = {"bits": st.mean(bc.values()), "viol": f"{viol}/{len(sel)}",
                                          "tok_viol": tv_mean}
    fn = os.path.join(OUT, f"p10_{os.path.basename(args.model)}_{S}.json")
    json.dump({"kappa": kappa, "summary": summary}, open(fn, "w"), indent=1)
    print("saved", fn)


if __name__ == "__main__":
    main()
