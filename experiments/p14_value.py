"""P14(F5):value 侧证书与总 K+V 账单。
value 无 RoPE;输出误差界(线性,直接 sound):
  ||Δy|| <= Σ_t p̃_t ||v_t − v̂_t||  (确定性,witness=逐token残差范数,写时可算)
相对口径:归一到 E_p̃||v||(输出量级),阈值 tau_v = 相对输出误差。
量化:减性抖动 INT{8,6,4},无clamp。检查:逐query×全部query头,KV-head聚合授权。
python p14_value.py --seeds 5
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from p0_premises import load_corpus, capture_qk

OUT = os.path.join(os.path.dirname(__file__), "out")
BITS = [8, 6, 4]
TAUS_V = [0.02, 0.05, 0.1]     # 相对输出误差阈值
M_PAIRS_K = 4                   # 与key侧口径一致时的总账单参数


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=5)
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

    # 需要 v:capture v_proj 输出
    caps = []
    hooks = []
    def mk(lc, name):
        def h(mod, inp, out):
            lc[name] = out.detach().float()
        return h
    for layer in model.model.layers:
        lc = {}
        caps.append(lc)
        hooks.append(layer.self_attn.q_proj.register_forward_hook(mk(lc, "q")))
        hooks.append(layer.self_attn.k_proj.register_forward_hook(mk(lc, "k")))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(mk(lc, "v")))
    _, valid_ids = load_corpus(args.seqlen, tok)
    with torch.no_grad():
        model(valid_ids.to(DEV))
    for h in hooks:
        h.remove()
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None

    S = args.seqlen
    NQ = 64
    qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    mask = pos[None, :] <= pos[qpos][:, None]

    def rot(x):
        xc = torch.complex(x[:, :P], x[:, P:]) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    rows = []
    for sd in range(args.seeds):
        gen = torch.Generator().manual_seed(3000 + sd)
        viol = 0
        for li in range(L):
            lc = caps[li]
            q_all = lc["q"][0].view(S, cfg.num_attention_heads, D)
            k_all = lc["k"][0].view(S, Hkv, D)
            v_all = lc["v"][0].view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :])
                Vv = v_all[:, hk, :]                                # [S,D] 无RoPE
                for bits in BITS:
                    amax = Vv.abs().amax(0).clamp_min(1e-8)
                    s = amax / (2 ** (bits - 1) - 1 - 0.5)
                    u = (torch.rand(Vv.shape, generator=gen) - 0.5).to(DEV)
                    Vhat = ((Vv / s + u).round() - u) * s
                    rho = (Vv - Vhat).norm(dim=-1)                  # [S] witness
                    Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                    lg = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                    p = lg.masked_fill(~mask[None], -1e30).softmax(-1)   # 精确注意力(value侧证书用精确p即可:
                    # y−ŷ = Σp_t(v_t−v̂_t),p 相同(key未动),线性无反例)
                    err_bound = (p * rho[None, None, :]).sum(-1)          # [G,NQ] sound:||Δy||<=Σp ρ
                    y = torch.einsum("gns,sd->gnd", p, Vv)
                    yhat = torch.einsum("gns,sd->gnd", p, Vhat)
                    err_true = (y - yhat).norm(dim=-1)
                    ynorm = (p * Vv.norm(dim=-1)[None, None, :]).sum(-1).clamp_min(1e-8)
                    rel_bound = err_bound / ynorm
                    rel_true = err_true / ynorm
                    viol += int((rel_true > rel_bound + 1e-6).sum())
                    if sd == 0:
                        rows.append({"layer": li, "kv_head": hk, "bits": bits,
                                     "relb_max": float(rel_bound.max()),
                                     **{f"pass_{t}": float((rel_bound <= t).float().mean()) for t in TAUS_V}})
        if sd == 0:
            import statistics as st
            kvh = sorted({(r["layer"], r["kv_head"]) for r in rows})
            print("value侧 KV-head 静态授权平均bits(max相对界<=tau_v):")
            auth = {}
            for t in TAUS_V:
                bc = []
                for (l, h) in kvh:
                    ok = [r["bits"] for r in rows if r["layer"] == l and r["kv_head"] == h and r["relb_max"] <= t]
                    bc.append(min(ok, default=16))
                auth[str(t)] = st.mean(bc)
                p8 = st.mean(r[f"pass_{t}"] for r in rows if r["bits"] == 8)
                print(f"tau_v={t}: 静态={st.mean(bc):.2f}bits  8bit逐query通过率={p8:.3f}")
        print(f"seed {sd}: 累计违约 {viol}", flush=True)

    # 总账单(key侧取P13.2口径:8bit+4对,静态30/56授权 → 11.98bits;value按本实验tau_v=0.05档)
    print("\n=== 总 K+V payload 账单(与四审口径一致,精确) ===")
    print("key: 11.98 bits/dim(P13.2静态);value: 见上表授权值;合计=(K+V)/2/16 → 节省率")
    json.dump({"rows": rows, "meta": {"model": args.model, "S": S, "NQ": NQ, "seeds": args.seeds,
               "note": "value证书为线性确定性界,p为精确注意力(key未动);K+V联合时p̃侧需并入key证书事件"}},
              open(os.path.join(OUT, f"p14_{os.path.basename(args.model)}_{S}.json"), "w"))
    print("saved")


if __name__ == "__main__":
    main()
