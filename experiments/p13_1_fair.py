"""P13.1(三审后):公平口径版。
- 四列证书:cert_D / cert_D+离群 / subG / subG+离群(同一离群处理,同一量化)
- 离群=真 RoPE 对(按对分数 s_j^2+s_{j+P}^2 选 M_EXACT 对=2M 通道)
- 静态授权按 KV-head 聚合(全组 G 个 query 头都通过才授权)
- 全部层;多 seed 请求级违约统计(每 seed 记"是否出现至少一次违约")
- JSON 带完整复现元数据
python p13_1_fair.py [--model ...] [--seqlen 2048] [--seeds 5]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from p0_premises import load_corpus, capture_qk
from p13_subg_cert import rotate_real, dither_quant, tv_rows, bound_from_u, cert_D_rows

OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4]
TAUS = [0.05, 0.1, 0.2]
BANDS = 8
DELTA_REQ = 0.01
M_PAIRS = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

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
    delta_loc = DELTA_REQ / (L * cfg.num_attention_heads * S)
    ln_loc = math.log(2 * S / delta_loc)
    print(f"ln因子={ln_loc:.2f} 层数=全部{L} 离群={M_PAIRS}对(={2*M_PAIRS}通道)")

    rows = []
    seed_req_viol = {sd: 0 for sd in range(args.seeds)}   # 请求级:该seed是否出现>=1次违约
    for li in range(L):
        q_r, k_r = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            Krot = rotate_real(k_r[:, hk, :], theta, pos)
            for bits in BITS:
                # seed0 用于授权/通过率统计;其余seed只做违约统计
                for sd in range(args.seeds):
                    gen = torch.Generator().manual_seed(1000 + sd)
                    Khat, s = dither_quant(Krot, bits, gen)
                    pair_score = s[:P] ** 2 + s[P:] ** 2
                    op = pair_score.topk(M_PAIRS).indices
                    out_ch = torch.cat([op, op + P])
                    Khat_o = Khat.clone(); Khat_o[:, out_ch] = Krot[:, out_ch]
                    R, R_o = Krot - Khat, Krot - Khat_o
                    var_ch = s ** 2 / 12.0
                    var_o = var_ch.clone(); var_o[out_ch] = 0
                    def bnorm(Rx):
                        rb = Rx.view(S, 2, P)
                        return (rb ** 2).sum(1).view(S, BANDS, P // BANDS).sum(-1).sqrt()
                    rb, rb_o = bnorm(R), bnorm(R_o)
                    for hq in range(G):
                        Qrot = rotate_real(q_r[:, hk * G + hq, :], theta, pos)[-NQ:]
                        mask = pos[None, :] <= pos[-NQ:, None]
                        ex = Qrot @ Krot.T / math.sqrt(D)
                        aq = Qrot @ Khat.T / math.sqrt(D)
                        aq_o = Qrot @ Khat_o.T / math.sqrt(D)
                        tv, pq = tv_rows(ex, aq, mask)
                        tv_o, pq_o = tv_rows(ex, aq_o, mask)
                        qb = (Qrot.view(NQ, 2, P) ** 2).sum(1).view(NQ, BANDS, P // BANDS).sum(-1).sqrt()
                        cD = (qb @ rb.T / math.sqrt(D)).masked_fill(~mask, 0.0)
                        cDo = (qb @ rb_o.T / math.sqrt(D)).masked_fill(~mask, 0.0)
                        bD, bDo = cert_D_rows(cD, pq), cert_D_rows(cDo, pq_o)
                        q2 = Qrot ** 2
                        V = (q2 * var_ch[None, :]).sum(-1) / D
                        Vo = (q2 * var_o[None, :]).sum(-1) / D
                        bS = bound_from_u((2 * V * ln_loc).sqrt())
                        bSo = bound_from_u((2 * Vo * ln_loc).sqrt())
                        vio = int((tv > bD + 1e-6).sum() + (tv_o > bDo + 1e-6).sum()
                                  + (tv > bS + 1e-6).sum() + (tv_o > bSo + 1e-6).sum())
                        if vio:
                            seed_req_viol[sd] = 1
                        if sd == 0:
                            rec = {"layer": li, "kv_head": hk, "q_head": hq, "bits": bits,
                                   "bD": float(bD.max()), "bDo": float(bDo.max()),
                                   "bS": float(bS.max()), "bSo": float(bSo.max())}
                            for t in TAUS:
                                rec[f"pDo_{t}"] = float((bDo <= t).float().mean())
                                rec[f"pSo_{t}"] = float((bSo <= t).float().mean())
                            rows.append(rec)
        if li % 7 == 0:
            print(f"layer {li}/{L} done", flush=True)

    import statistics as st
    kv_heads = sorted({(r["layer"], r["kv_head"]) for r in rows})
    print("\nKV-head口径静态授权平均bits(该kv头全部G个query头的max界<=tau):")
    print("tau  | cert_D | cert_D+离群 | subG | subG+离群")
    auth = {}
    for tau in TAUS:
        line = []
        for key in ("bD", "bDo", "bS", "bSo"):
            bc = []
            for (l, h) in kv_heads:
                ok = []
                for b in BITS:
                    grp = [r[key] for r in rows if r["layer"] == l and r["kv_head"] == h and r["bits"] == b]
                    if grp and max(grp) <= tau:
                        ok.append(b)
                bc.append(min(ok, default=16))
            line.append(st.mean(bc))
        auth[str(tau)] = dict(zip(("D", "Do", "S", "So"), line))
        print(f"{tau:4.2f} | " + " | ".join(f"{x:5.2f}" for x in line))
    print("\n8bit档逐query门控通过率(公平对照,离群侧):")
    for t in TAUS:
        pDo = st.mean(r[f"pDo_{t}"] for r in rows if r["bits"] == 8)
        pSo = st.mean(r[f"pSo_{t}"] for r in rows if r["bits"] == 8)
        print(f"  tau={t}: cert_D+离群 {pDo:.3f}  subG+离群 {pSo:.3f}")
    nrv = sum(seed_req_viol.values())
    print(f"\n请求级违约(全模型全层全头全档,每seed一次请求): {nrv}/{args.seeds} seeds出现>=1次违约 (预算delta_req={DELTA_REQ})")
    meta = {"model": args.model, "seqlen": S, "NQ": NQ, "layers": "all", "seeds": args.seeds,
            "delta_req": DELTA_REQ, "delta_loc": delta_loc, "ln_loc": ln_loc,
            "m_pairs": M_PAIRS, "outlier": "true RoPE pairs by s_j^2+s_{j+P}^2",
            "quant": "post-RoPE subtractive dither, sigma=amax/(qmax-0.5), no clamp",
            "auth_scope": "per KV-head (all G query heads must pass)", "auth": auth,
            "req_viol_seeds": nrv}
    json.dump({"meta": meta, "rows": rows},
              open(os.path.join(OUT, f"p13_1_{os.path.basename(args.model)}_{S}.json"), "w"))
    print("saved with metadata")


if __name__ == "__main__":
    main()
