"""P16(R0):联合K+V事件级门控。
冻结口径:联合输出误差 ||y-ŷ|| <= 2·TV_K·max_t||v_t|| + Σ_t p̃_t·ρ^v_t(事件E_K上,P(E_K)>=1-δ_K)
联合事件:pass = (bK<=tau_K) ∧ (bV_rel<=tau_V) 逐(层,kv头,query头,位置)
输出:联合通过率(query头/KV头any-of-G两种粒度)+有效bits+边际对照
K: 8bit dither+4离群对,subG证书(δ_req=0.01);V: 8bit dither,线性确定性证书
python p16_joint.py
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from p0_premises import load_corpus

OUT = os.path.join(os.path.dirname(__file__), "out")
TAU_K = 0.2
TAU_V = 0.05
DELTA_REQ = 0.01
M_PAIRS = 4
BITS = 8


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
    caps = []
    hooks = []
    def mk(lc, name):
        def h(m, i, o): lc[name] = o.detach().float()
        return h
    for layer in model.model.layers:
        lc = {}; caps.append(lc)
        for nm in ("q", "k", "v"):
            hooks.append(getattr(layer.self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
    _, valid_ids = load_corpus(args.seqlen, tok)
    with torch.no_grad():
        model(valid_ids.to(DEV))
    for h in hooks: h.remove()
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
    stats = {"jq": 0, "jkv": 0, "mk": 0, "mv": 0, "n": 0, "nkv": 0}
    for li in range(L):
        lc = caps[li]
        q_all = lc["q"][0].view(S, cfg.num_attention_heads, D)
        k_all = lc["k"][0].view(S, Hkv, D)
        v_all = lc["v"][0].view(S, Hkv, D)
        for hk in range(Hkv):
            Krot = rot(k_all[:, hk, :])
            Vv = v_all[:, hk, :]
            qmax = 2 ** (BITS - 1) - 1
            # K: dither+离群
            amk = Krot.abs().amax(0).clamp_min(1e-8)
            sk = amk / (qmax - 0.5)
            uk = (torch.rand(Krot.shape, generator=gen) - 0.5).to(DEV)
            Khat = ((Krot / sk + uk).round() - uk) * sk
            op = (sk[:P] ** 2 + sk[P:] ** 2).topk(M_PAIRS).indices
            oc = torch.cat([op, op + P])
            Khat[:, oc] = Krot[:, oc]
            vark = sk ** 2 / 12.0; vark[oc] = 0
            # V: dither
            amv = Vv.abs().amax(0).clamp_min(1e-8)
            sv = amv / (qmax - 0.5)
            uv = (torch.rand(Vv.shape, generator=gen) - 0.5).to(DEV)
            Vhat = ((Vv / sv + uv).round() - uv) * sv
            rhov = (Vv - Vhat).norm(dim=-1)
            Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
            aq = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
            pq = aq.masked_fill(~mask[None], -1e30).softmax(-1)      # 压缩侧p̃(运行时可得)
            # K证书(subG)
            V_ = (Qg ** 2 * vark[None, None, :]).sum(-1) / D
            uu = (2 * V_ * ln_loc).sqrt()
            bK = torch.where(uu < 0.34, 0.5 * torch.expm1(2 * uu), torch.ones_like(uu)).clamp(max=1)
            # V证书(相对口径,用p̃加权=运行时版本)
            bV = (pq * rhov[None, None, :]).sum(-1)
            ynorm = (pq * Vv.norm(dim=-1)[None, None, :]).sum(-1).clamp_min(1e-8)
            bVr = bV / ynorm
            passK = bK <= TAU_K
            passV = bVr <= TAU_V
            joint = passK & passV                                     # [G,NQ]
            stats["jq"] += int(joint.sum()); stats["n"] += joint.numel()
            stats["mk"] += int(passK.sum()); stats["mv"] += int(passV.sum())
            stats["jkv"] += int(joint.all(0).sum()); stats["nkv"] += joint.shape[1]
        if li % 7 == 0:
            print(f"layer {li}/{L}", flush=True)

    jq = stats["jq"] / stats["n"]; jkv = stats["jkv"] / stats["nkv"]
    mk_ = stats["mk"] / stats["n"]; mv_ = stats["mv"] / stats["n"]
    print(f"\n=== 联合K+V事件级(tau_K={TAU_K}, tau_V={TAU_V}, 8bit双侧, δ_req={DELTA_REQ}) ===")
    print(f"边际: pass_K={mk_:.3f}  pass_V={mv_:.3f}  (五审预测联合区间[{max(0,mk_+mv_-1):.3f},{min(mk_,mv_):.3f}])")
    print(f"联合 query-head 通过率: {jq:.3f}")
    print(f"联合 KV-head any-of-{G} 步通过率: {jkv:.3f} (换页率={1-jkv:.3f})")
    comp_k = ((D - 2 * M_PAIRS) * BITS + 2 * M_PAIRS * 16) / D
    eff = (jkv * (comp_k + BITS) + (1 - jkv) * 32) / 2
    print(f"门控有效bits(K+V平均/dim,换页步按FP16计): {eff:.2f} → 相对FP16节省 {(1-eff/16)*100:.1f}%")
    json.dump({"tau_K": TAU_K, "tau_V": TAU_V, "delta_req": DELTA_REQ, "bits": BITS,
               "marginal_K": mk_, "marginal_V": mv_, "joint_q": jq, "joint_kv": jkv,
               "eff_bits_gated": eff, "model": args.model, "S": S, "NQ": NQ},
              open(os.path.join(OUT, f"p16_{os.path.basename(args.model)}_{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
