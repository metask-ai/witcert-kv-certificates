"""P32:scale 粒度的质量代价(为 SGLang 存储侧集成选型)。

论文用"逐块(256 token)逐通道"scale,但 SGLang 的内存池是 **token 粒度分页**的,
块结构不随序列连续,且解码时页是增量填充的(无法预先算块 amax)。
故需要一个**逐 token 即可定标**的方案。三个候选:

  A. per-block-per-channel  : 论文口径(基准),[nb, D] scale,分页不兼容
  B. per-token-scalar       : 每 token 一个标量,分页兼容但一个 scale 管 128 通道
  C. per-token-per-group(G) : 每 token 每 G 个通道一个 scale,分页兼容(本文提议)

字节账(D=128,fp16 scale):A = 128 + 256/256 = 129.0;B = 128 + 2 = 130.0;
C(G=16)= 128 + 8*2 = 144.0;C(G=32)= 128 + 4*2 = 136.0。

证书对 C 仍然 sound:σ² = sm_scale²·Σ_g (s_g²/12)·Σ_{c∈g} q_c²。

python p32_scale_granularity.py [--seqlen 8192] [--docs 3]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
QM = 126.5          # 与 witcert_quant 一致:保证非离群通道严格无 clipping


def q_block_channel(x, gen):
    """A:逐块逐通道(论文口径)。"""
    S, D = x.shape
    nb = S // BLK
    xb = x[: nb * BLK].view(nb, BLK, D)
    sc = (xb.abs().amax(1) / QM).clamp_min(1e-8).half().float()
    u = (torch.rand(xb.shape, generator=gen) - 0.5).to(x.device)
    xq = ((xb / sc[:, None, :] + u).round() - u) * sc[:, None, :]
    out = x.clone(); out[: nb * BLK] = xq.reshape(-1, D)
    return out, D + D * 2 / BLK


def q_token_group(x, gen, G):
    """C:逐 token 逐 G 通道组;G=D 时退化为 B(逐 token 标量)。"""
    S, D = x.shape
    ng = D // G
    xg = x.view(S, ng, G)
    sc = (xg.abs().amax(-1, keepdim=True) / QM).clamp_min(1e-8).half().float()
    u = (torch.rand(xg.shape, generator=gen) - 0.5).to(x.device)
    xq = ((xg / sc + u).round() - u) * sc
    return xq.view(S, D), D + ng * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--docs", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P, S, NQ = D // 2, args.seqlen, 64
    G_gqa = cfg.num_attention_heads // cfg.num_key_value_heads
    L, Hkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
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
            for nm in ("q", "k", "v"):
                hooks.append(getattr(model.model.layers[li].self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))
        for h in hooks: h.remove()
        stash.append({li: {nm: caps[li][nm][0].cpu() for nm in ("q", "k", "v")} for li in SAMPLE})
        torch.cuda.empty_cache()
        print(f"captured {os.path.basename(fp)}", flush=True)
    del model; torch.cuda.empty_cache()

    CFG = [("A: 块×通道(论文)", "blk", None),
           ("C: token×16通道组", "grp", 16),
           ("C: token×32通道组", "grp", 32),
           ("B: token 标量", "grp", 128)]
    agg = {c[0]: [] for c in CFG}; byt = {}
    gen = torch.Generator().manual_seed(7)
    for layers in stash:
        for li in SAMPLE:
            q_all = layers[li]["q"].to(DEV).view(S, cfg.num_attention_heads, D)
            k_all = layers[li]["k"].to(DEV).view(S, Hkv, D)
            v_all = layers[li]["v"].to(DEV).view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :]).contiguous()
                Vv = v_all[:, hk, :].float().contiguous()
                Qg = torch.stack([rot(q_all[:, hk * G_gqa + g, :])[qpos] for g in range(G_gqa)])
                p_ex = (torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                        ).masked_fill(~mask[None], -1e30).softmax(-1)
                y_ex = torch.einsum("gns,sd->gnd", p_ex, Vv)
                ynorm = y_ex.norm(dim=-1).clamp_min(1e-8)
                for name, kind, G in CFG:
                    if kind == "blk":
                        Kq, bk = q_block_channel(Krot, gen); Vq, bv = q_block_channel(Vv, gen)
                    else:
                        Kq, bk = q_token_group(Krot, gen, G); Vq, bv = q_token_group(Vv, gen, G)
                    byt[name] = bk + bv
                    p_c = (torch.einsum("gnd,sd->gns", Qg, Kq) / math.sqrt(D)
                           ).masked_fill(~mask[None], -1e30).softmax(-1)
                    y_c = torch.einsum("gns,sd->gnd", p_c, Vq)
                    agg[name].append(float(((y_c - y_ex).norm(dim=-1) / ynorm).mean()))
                    del Kq, Vq, p_c, y_c
                del Krot, Vv, Qg, p_ex, y_ex, ynorm
                torch.cuda.empty_cache()
            del q_all, k_all, v_all
            torch.cuda.empty_cache()
        print("doc done", flush=True)

    import statistics as st
    base = st.mean(agg[CFG[0][0]])
    print(f"\n=== P32 scale 粒度 vs 质量(Qwen2.5-7B, S={S}, {len(stash)}文档, 每6层, 8bit K+V) ===")
    print(f"{'方案':<22}{'相对输出误差':>14}{'vs 论文口径':>12}{'K+V字节/tok/head':>18}{'省%':>8}{'分页兼容':>10}")
    res = {}
    for name, kind, G in CFG:
        e = st.mean(agg[name]); b = byt[name]
        res[name] = {"rel_err": e, "bytes": b, "saving_pct": (1 - b / (D * 4)) * 100,
                     "ratio_vs_paper": e / base}
        print(f"{name:<22}{e:14.3e}{e/base:11.2f}×{b:18.1f}{(1-b/(D*4))*100:7.1f}%"
              f"{'否' if kind=='blk' else '是':>10}")
    json.dump({"model": os.path.basename(args.model), "S": S, "docs": len(stash), "results": res},
              open(os.path.join(OUT, f"p32_scale_granularity_S{S}.json"), "w"), indent=1, ensure_ascii=False)
    print("saved")


if __name__ == "__main__":
    main()
