"""P33:离群通道的稳定性 + 固定通道集旁路的覆盖率增益 + Yi 根因检验。

三个问题:
 (1) massive-activation 通道在 token 间是否稳定?若稳定,旁路可用**固定通道集**
     (逐 (层,kv头) profile 一次),省掉逐 token 索引(每 token 每头省 2m·2 B);
 (2) 固定集旁路能把证书覆盖率提到多少?
 (3) Yi 覆盖率显著低于 Qwen(54-65% vs 80%)的根因是否是通道能量分布更分散?
     若是,则同样的 m 对 Yi 覆盖不足,应按模型自适应。

python p33_outlier_stability.py --model ... [--seqlen 4096]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
GROUP, QMAX, TAU = 32, 126.5, 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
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
    NQ = 32
    qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
    mask = pos[None, :] <= pos[qpos][:, None]
    SAMPLE = list(range(0, L, 6))

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    files = []
    for dom in ("natural", "code", "needle"):
        files += sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[: args.docs]
    stash = []
    for fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for li in SAMPLE:
            lc = {}; caps[li] = lc
            for nm in ("q", "k"):
                hooks.append(getattr(model.model.layers[li].self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))
        for h in hooks: h.remove()
        stash.append({li: {nm: caps[li][nm][0].cpu() for nm in ("q", "k")} for li in SAMPLE})
        torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()
    print(f"captured {len(stash)} docs", flush=True)

    DL = 1e-2 / (L * cfg.num_attention_heads * S)
    lnf = math.log(2 * S / DL)
    MS = (0, 2, 4, 8, 16)
    cov = {m: [] for m in MS}
    jac, energy = [], []
    for di, layers in enumerate(stash):
        for li in SAMPLE:
            q_all = layers[li]["q"].to(DEV).view(S, cfg.num_attention_heads, D)
            k_all = layers[li]["k"].to(DEV).view(S, Hkv, D)
            for hk in range(Hkv):
                K = rot(k_all[:, hk, :]).contiguous()
                # 逐 token 逐组 scale(与 witcert_pool 一致)
                sc = (K.view(S, D // GROUP, GROUP).abs().amax(-1) / QMAX).clamp_min(1e-8).half().float()
                s_full = sc.unsqueeze(-1).expand(S, D // GROUP, GROUP).reshape(S, D)
                # RoPE 对能量:用整段的 per-pair 平均能量选固定集
                pair_e = (K[:, :P] ** 2 + K[:, P:] ** 2).mean(0)          # [P]
                energy.append((pair_e / pair_e.sum()).sort(descending=True).values[:16].cpu())
                # 稳定性:前半/后半 token 各自选 top-8 对的 Jaccard
                h1 = (K[:S//2, :P]**2 + K[:S//2, P:]**2).mean(0).topk(8).indices
                h2 = (K[S//2:, :P]**2 + K[S//2:, P:]**2).mean(0).topk(8).indices
                jac.append(len(set(h1.tolist()) & set(h2.tolist())) / 8.0)
                Qg = torch.stack([rot(q_all[:, hk*G+g, :])[qpos] for g in range(G)])
                p = (torch.einsum("gnd,sd->gns", Qg, K) / math.sqrt(D)
                     ).masked_fill(~mask[None], -1e30).softmax(-1)
                for m in MS:
                    if m:
                        op = pair_e.topk(m).indices
                        oc = torch.cat([op, op + P])
                        # **关键**:旁路通道必须排除在组 amax 之外,否则组内其余通道
                        # 仍在为已旁路的巨值通道买单,scale 不降、证书几乎不改善
                        # (实测不排除时证书上界只降 8%,排除后降 32×)
                        Km = K.clone(); Km[:, oc] = 0.0
                        sc_m = (Km.view(S, D // GROUP, GROUP).abs().amax(-1) / QMAX
                                ).clamp_min(1e-8).half().float()
                        var = (sc_m.unsqueeze(-1).expand(S, D // GROUP, GROUP)
                               .reshape(S, D) ** 2) / 12.0
                        var[:, oc] = 0.0
                    else:
                        var = (s_full ** 2) / 12.0
                    sig2 = torch.einsum("gnd,sd->gns", Qg ** 2, var) / D
                    u = (2 * sig2 * lnf).clamp_min(0).sqrt().clamp(max=40)
                    A = (p * torch.exp(u)).sum(-1)
                    cov[m].append(float(((0.5*(A*A-1)) <= TAU).float().mean()))
                del K, sc, s_full, Qg, p
                torch.cuda.empty_cache()
            del q_all, k_all
        print(f"doc {di} done", flush=True)

    import statistics as st
    E = torch.stack(energy)
    name = os.path.basename(args.model)
    print(f"\n=== P33 {name} (S={S}, {len(stash)}文档, 每6层) ===")
    print(f"离群通道稳定性(前半 vs 后半 token 的 top-8 RoPE 对 Jaccard): "
          f"均值 {st.mean(jac):.3f}  最低 {min(jac):.3f}")
    print(f"能量集中度(top-k 对占总能量比例): "
          f"top1 {float(E[:,0].mean()):.3f}  top4 {float(E[:,:4].sum(1).mean()):.3f}  "
          f"top8 {float(E[:,:8].sum(1).mean()):.3f}  top16 {float(E[:,:16].sum(1).mean()):.3f}")
    print(f"{'m(固定集离群对)':<18}{'覆盖率':>10}{'额外字节/tok/head':>18}")
    res = {}
    for m in MS:
        c = st.mean(cov[m]); b = 2 * m * 2
        res[m] = {"coverage": c, "extra_bytes": b, "total_bytes": 136 + b,
                  "saving_pct": (1 - (136 + b) / 256) * 100}
        print(f"{m:<18}{c:10.3f}{b:18.1f}   (总 {136+b:.0f} B, 省 {(1-(136+b)/256)*100:.1f}%)")
    json.dump({"model": name, "S": S, "docs": len(stash),
               "jaccard_mean": st.mean(jac), "jaccard_min": min(jac),
               "energy_top1": float(E[:,0].mean()), "energy_top4": float(E[:,:4].sum(1).mean()),
               "energy_top8": float(E[:,:8].sum(1).mean()), "energy_top16": float(E[:,:16].sum(1).mean()),
               "coverage_by_m": {str(k): v for k, v in res.items()}},
              open(os.path.join(OUT, f"p33_outlier_{name}.json"), "w"), indent=1, ensure_ascii=False)
    print("saved")


if __name__ == "__main__":
    main()
