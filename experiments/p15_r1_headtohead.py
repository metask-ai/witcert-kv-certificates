"""P15(R1):与 Runtime-Certified worst-case 证书的精确对决。
五列(全部同离群4对处理):
  W_rtn : tanh(Delta) @ RTN(对手原生;Delta=Σ|q_c|σ_c/(2√d),其Lemma A.2)
  W_dith: tanh(Delta) @ dither(同量化对照;|residual|<=σ/2对dither同样成立)
  D_rtn : 我方确定性witness证书 @ RTN
  S_dith: 我方subG概率证书 @ dither(请求级delta=0.01)
指标:KV-head静态授权bits / 8bit query-head通过率 / KV-head any-of-G换页率。
python p15_r1_headtohead.py
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from p0_premises import load_corpus, capture_qk

OUT = os.path.join(os.path.dirname(__file__), "out")
TAUS = [0.1, 0.2]
BANDS = 8
DELTA_REQ = 0.01
M_PAIRS = 4
BITS = [8, 6, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--seqlen", type=int, default=2048)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    Hkv = cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    _, valid_ids = load_corpus(args.seqlen, tok)
    qk_v = capture_qk(model, valid_ids)
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None

    S = args.seqlen
    NQ = 64
    qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    mask = pos[None, :] <= pos[qpos][:, None]
    delta_loc = DELTA_REQ / (L * cfg.num_attention_heads * S)
    ln_loc = math.log(2 * S / delta_loc)

    def rot(x):
        xc = torch.complex(x[:, :P], x[:, P:]) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    gen = torch.Generator().manual_seed(0)
    rows = []
    for li in range(L):
        q_r, k_r = qk_v[li]
        for hk in range(Hkv):
            Krot = rot(k_r[:, hk, :].to(DEV))
            for bits in BITS:
                qmax = 2 ** (bits - 1) - 1
                amax = Krot.abs().amax(0).clamp_min(1e-8)
                # RTN
                s_r = amax / qmax
                K_rtn = (Krot / s_r).round().clamp(-qmax, qmax) * s_r
                # dither(无clamp)
                s_d = amax / (qmax - 0.5)
                u = (torch.rand(Krot.shape, generator=gen) - 0.5).to(DEV)
                K_dit = ((Krot / s_d + u).round() - u) * s_d
                # 同一离群选择(用RTN scale的对分数;两套量化同享)
                psc = s_r[:P] ** 2 + s_r[P:] ** 2
                op = psc.topk(M_PAIRS).indices
                oc = torch.cat([op, op + P])
                K_rtn[:, oc] = Krot[:, oc]; K_dit[:, oc] = Krot[:, oc]
                sr_o = s_r.clone(); sr_o[oc] = 0
                sd_o = s_d.clone(); sd_o[oc] = 0
                R_rtn = Krot - K_rtn
                rb = R_rtn.view(S, 2, P).pow(2).sum(1).view(S, BANDS, P // BANDS).sum(-1).sqrt()
                var_o = sd_o ** 2 / 12.0
                Qg = torch.stack([rot(q_r[:, hk * G + g, :].to(DEV))[qpos] for g in range(G)])  # [G,NQ,D]
                ex = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                p_ex = ex.masked_fill(~mask[None], -1e30).softmax(-1)
                def tv_of(Kx):
                    a = torch.einsum("gnd,sd->gns", Qg, Kx) / math.sqrt(D)
                    pq = a.masked_fill(~mask[None], -1e30).softmax(-1)
                    return 0.5 * (p_ex - pq).abs().sum(-1), pq
                tv_r, pq_r = tv_of(K_rtn)
                tv_d, pq_d = tv_of(K_dit)
                # W列:tanh(Delta),Delta=Σ|q_c|σ_c/(2√d)(逐query,t无关)
                Dw_r = (Qg.abs() * (sr_o / 2)[None, None, :]).sum(-1) / math.sqrt(D)
                Dw_d = (Qg.abs() * (sd_o / 2)[None, None, :]).sum(-1) / math.sqrt(D)
                bW_r, bW_d = torch.tanh(Dw_r), torch.tanh(Dw_d)
                # D列(witness CS + sound F1界)@RTN
                qb = Qg.pow(2).view(G, NQ, 2, P).sum(2).view(G, NQ, BANDS, P // BANDS).sum(-1).sqrt()
                cD = torch.einsum("gnb,sb->gns", qb, rb) / math.sqrt(D)
                cD = cD.masked_fill(~mask[None], 0.0)
                logEc = torch.logsumexp(pq_r.clamp_min(1e-30).log() + cD, dim=-1).clamp_min(0)
                bD = torch.where(logEc < 0.34, 0.5 * torch.expm1(2 * logEc), torch.ones_like(logEc)).clamp(max=1)
                # S列:subG @dither
                V = (Qg ** 2 * var_o[None, None, :]).sum(-1) / D
                uu = (2 * V * ln_loc).sqrt()
                bS = torch.where(uu < 0.34, 0.5 * torch.expm1(2 * uu), torch.ones_like(uu)).clamp(max=1)
                viol = int((tv_r > bW_r + 1e-6).sum() + (tv_d > bW_d + 1e-6).sum()
                           + (tv_r > bD + 1e-6).sum() + (tv_d > bS + 1e-6).sum())
                rec = {"layer": li, "kv_head": hk, "bits": bits, "viol": viol,
                       "Wr": float(bW_r.max()), "Wd": float(bW_d.max()),
                       "Dr": float(bD.max()), "Sd": float(bS.max())}
                for t in TAUS:
                    for key, b in (("Wr", bW_r), ("Wd", bW_d), ("Dr", bD), ("Sd", bS)):
                        rec[f"p{key}_{t}"] = float((b <= t).float().mean())
                        rec[f"g{key}_{t}"] = float(((b <= t).all(0)).float().mean())   # KV-head all-of-G 通过
                rows.append(rec)
        if li % 7 == 0:
            print(f"layer {li}/{L}", flush=True)

    import statistics as st
    tv_viol = sum(r["viol"] for r in rows)
    print(f"\n全部证书违约合计: {tv_viol}")
    kvh = sorted({(r["layer"], r["kv_head"]) for r in rows})
    print("KV-head静态授权平均bits:")
    print("tau  | W_rtn(对手) | W_dith | D_rtn(我D) | S_dith(我subG)")
    auth = {}
    for t in TAUS:
        line = []
        for key in ("Wr", "Wd", "Dr", "Sd"):
            bc = []
            for (l, h) in kvh:
                ok = [r["bits"] for r in rows if r["layer"] == l and r["kv_head"] == h and r[key] <= t]
                bc.append(min(ok, default=16))
            line.append(st.mean(bc))
        auth[str(t)] = dict(zip(("Wr", "Wd", "Dr", "Sd"), line))
        print(f"{t:4.2f} | " + " | ".join(f"{x:6.2f}" for x in line))
    print("\n8bit档 query-head通过率 / KV-head步通过率(1-换页率):")
    for t in TAUS:
        for key, name in (("Wr", "对手W_rtn"), ("Sd", "我subG")):
            pq_ = st.mean(r[f"p{key}_{t}"] for r in rows if r["bits"] == 8)
            gq = st.mean(r[f"g{key}_{t}"] for r in rows if r["bits"] == 8)
            print(f"  tau={t} {name}: q头通过={pq_:.3f}  KV头步通过={gq:.3f} (换页率={1-gq:.3f})")
    meta = {"model": args.model, "S": S, "NQ": NQ, "delta_req": DELTA_REQ, "m_pairs": M_PAIRS,
            "W_formula": "tanh(sum|q_c|sigma_c/(2 sqrt d)) per 2605.20868 Lemma A.2 (Hoelder per-token uniform)",
            "auth": auth}
    json.dump({"meta": meta, "rows": rows}, open(os.path.join(OUT, f"p15_{os.path.basename(args.model)}_{S}.json"), "w"))
    print("saved")


if __name__ == "__main__":
    main()
