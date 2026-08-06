"""P18(M3设计门):原生fp8_e4m3 + 确定性witness证书的覆盖率测量。
假设:fp8相对误差特性自动压制离群通道 → cert_D(sound e-form)与tanh在fp8上可能远好于INT8。
对照:fp8+cert_D / fp8+tanh(witness版:Delta_t=Σ|q_c|·rho_ch上界) vs 已知的dither INT8+subG。
python p18_m3_gate.py --model <path>
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
TAU_K = 0.2
BANDS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--seqlen", type=int, default=8192)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    Hkv = cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    S = args.seqlen
    NQ = 64
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
    mask = pos[None, :] <= pos[qpos][:, None]

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    def capture(ids):
        caps, hooks = [], []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for layer in model.model.layers:
            lc = {}; caps.append(lc)
            for nm in ("q", "k"):
                hooks.append(getattr(layer.self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model(ids.to(DEV))
        for h in hooks: h.remove()
        return caps

    stats = {"D": [0, 0], "T": [0, 0], "violD": 0, "violT": 0, "kvD": [0, 0], "kvT": [0, 0]}
    files = []
    for dom in ("natural", "code", "needle"):
        files += sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[: args.docs // 3 + 1]
    done = 0
    for fp in files:
        if done >= args.docs:
            break
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        done += 1
        caps = capture(ids)
        for li in range(0, L, 2):
            lc = caps[li]
            q_all = lc["q"][0].view(S, cfg.num_attention_heads, D)
            k_all = lc["k"][0].view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :])
                Khat = Krot.to(torch.float8_e4m3fn).float()          # 原生fp8路径(k_scale=None)
                R = Krot - Khat
                rb = R.view(S, 2, P).pow(2).sum(1).view(S, BANDS, P // BANDS).sum(-1).sqrt()  # [S,B]
                rch = R.abs()                                         # [S,D] 逐通道|residual|(tanh witness用)
                Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                ex = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                aq = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                p_ex = ex.masked_fill(~mask[None], -1e30).softmax(-1)
                pq = aq.masked_fill(~mask[None], -1e30).softmax(-1)
                tv = 0.5 * (p_ex - pq).abs().sum(-1)                 # [G,NQ]
                # cert_D: witness带CS + sound e-form
                qb = Qg.pow(2).view(G, NQ, 2, P).sum(2).view(G, NQ, BANDS, P // BANDS).sum(-1).sqrt()
                cD = torch.einsum("gnb,sb->gns", qb, rb).masked_fill(~mask[None], 0.0) / math.sqrt(D)
                logEc = torch.logsumexp(pq.clamp_min(1e-30).log() + cD, -1).clamp_min(0)
                bD = torch.where(logEc < 0.34, 0.5 * torch.expm1(2 * logEc), torch.ones_like(logEc)).clamp(max=1)
                # tanh witness版: Delta_t=max_t Σ_c|q_c|·rho_{t,c}/√d(uniform要求取max over t)
                Dt = torch.einsum("gnd,sd->gns", Qg.abs(), rch).masked_fill(~mask[None], 0) / math.sqrt(D)
                bT = torch.tanh(Dt.amax(-1))
                passD, passT = bD <= TAU_K, bT <= TAU_K
                stats["D"][0] += int(passD.sum()); stats["D"][1] += passD.numel()
                stats["T"][0] += int(passT.sum()); stats["T"][1] += passT.numel()
                stats["kvD"][0] += int(passD.all(0).sum()); stats["kvD"][1] += passD.shape[1]
                stats["kvT"][0] += int(passT.all(0).sum()); stats["kvT"][1] += passT.shape[1]
                stats["violD"] += int((tv > bD + 1e-6).sum())
                stats["violT"] += int((tv > bT + 1e-6).sum())
        print(f"{os.path.basename(fp)} done", flush=True)

    r = {k: (v[0] / max(v[1], 1) if isinstance(v, list) else v) for k, v in stats.items()}
    print(f"\n=== M3设计门:原生fp8 + 确定性证书(tau_K={TAU_K},{done}文档,隔层) ===")
    print(f"cert_D(e-form): q头通过率={r['D']:.3f}  KV头步通过率={r['kvD']:.3f}  违约={stats['violD']}")
    print(f"tanh(witness):  q头通过率={r['T']:.3f}  KV头步通过率={r['kvT']:.3f}  违约={stats['violT']}")
    print("参照(dither INT8+离群+subG@delta=1e-2, p17): KV头步通过率0.76-0.81")
    json.dump({"stats": r, "docs": done, "note": "fp8_e4m3 native, deterministic certs"},
              open(os.path.join(OUT, f"p18_{os.path.basename(args.model)}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
