"""P23(修复 P22 的 K-as-V 缺陷):真实 attention 输出误差 + 2×2 消融。

P22 的缺陷(红队第九轮指出):用 y = p(K)·K 计算"输出误差",把 K 当成了 V,
故那里的 1.7–1.8× 优势只是 **K 侧代理**,不能称 attention output error。

本文件计算真实输出:
    y     = softmax(Q·Kᵀ/√d) · V           (精确)
    ŷ     = softmax(Q·K̂ᵀ/√d) · V̂           (压缩)
并做 2×2 消融,拆开两个收益来源:
    (a) 量化器:RTN(确定性舍入,有偏) vs dither(减性抖动,无偏)
    (b) 离群:是否把 4 个 RoPE 对以 fp16 旁路存储(+16B/token/head)
四格:RTN / RTN+离群 / dither / dither+离群
K 与 V 同档处理(V 无 RoPE,离群按通道 scale 选)。

python p23_real_v_ablation.py [--seqlen 8192] [--docs 3]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
M_PAIRS = 4


def quant(x, bits, dither, outlier, gen, pair_outlier):
    """返回反量化后的张量。dither=减性抖动;outlier=旁路 fp16 通道数(0 表示不用)。
    pair_outlier=True 时按 RoPE 对选(K 侧),否则按单通道选(V 侧)。"""
    S, D = x.shape
    P = D // 2
    nb = S // BLK
    qm = 2 ** (bits - 1) - 1
    xb = x.view(nb, BLK, D)
    if dither:
        sc = (xb.abs().amax(1) / (qm - 0.5)).clamp_min(1e-8).half().float()
        u = (torch.rand(xb.shape, generator=gen) - 0.5).to(x.device)
        xq = ((xb / sc[:, None, :] + u).round() - u) * sc[:, None, :]
    else:
        sc = (xb.abs().amax(1) / qm).clamp_min(1e-8).half().float()
        xq = (xb / sc[:, None, :]).round().clamp(-qm, qm) * sc[:, None, :]
    if outlier:
        if pair_outlier:
            psc = sc[:, :P] ** 2 + sc[:, P:] ** 2
            op = psc.topk(outlier, dim=-1).indices
            oc = torch.cat([op, op + P], -1)                  # [nb, 2*outlier]
        else:
            oc = sc.topk(2 * outlier, dim=-1).indices          # 同字节数(2*outlier 个通道)
        bidx = torch.arange(nb, device=x.device)
        for m in range(oc.shape[1]):
            xq[bidx, :, oc[:, m]] = xb[bidx, :, oc[:, m]]
    return xq.view(S, D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--seqlen", type=int, default=8192)
    ap.add_argument("--docs", type=int, default=3)
    ap.add_argument("--bits", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"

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
    SAMPLE_LAYERS = list(range(0, L, 4))

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    # 阶段1:抓 q/k/v 到 CPU 后释放模型
    files = []
    for dom in ("natural", "code", "needle"):
        files += [(dom, f) for f in sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[:args.docs]]
    stash = []
    for dom, fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for li_ in SAMPLE_LAYERS:
            lc = {}; caps[li_] = lc
            for nm in ("q", "k", "v"):
                hooks.append(getattr(model.model.layers[li_].self_attn, nm + "_proj")
                             .register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))
        for h in hooks: h.remove()
        stash.append((dom, os.path.basename(fp),
                      {li_: {nm: caps[li_][nm][0].cpu() for nm in ("q", "k", "v")} for li_ in SAMPLE_LAYERS}))
        del caps
        torch.cuda.empty_cache()
        print(f"captured {dom}/{os.path.basename(fp)}", flush=True)
    del model
    torch.cuda.empty_cache()

    CONFIGS = [("RTN", False, 0), ("RTN+离群", False, M_PAIRS),
               ("dither", True, 0), ("dither+离群", True, M_PAIRS)]
    agg = {name: [] for name, _, _ in CONFIGS}
    gen = torch.Generator().manual_seed(1234)
    for dom, name, layers in stash:
        for li in SAMPLE_LAYERS:
            q_all = layers[li]["q"].to(DEV).view(S, cfg.num_attention_heads, D)
            k_all = layers[li]["k"].to(DEV).view(S, Hkv, D)
            v_all = layers[li]["v"].to(DEV).view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :]).contiguous()
                Vv = v_all[:, hk, :].float().contiguous()
                Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                p_ex = (torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                        ).masked_fill(~mask[None], -1e30).softmax(-1)
                y_ex = torch.einsum("gns,sd->gnd", p_ex, Vv)          # 真实 attention 输出
                ynorm = y_ex.norm(dim=-1).clamp_min(1e-8)
                for cname, dith, nout in CONFIGS:
                    Kq = quant(Krot, args.bits, dith, nout, gen, pair_outlier=True)
                    Vq = quant(Vv, args.bits, dith, nout, gen, pair_outlier=False)
                    p_c = (torch.einsum("gnd,sd->gns", Qg, Kq) / math.sqrt(D)
                           ).masked_fill(~mask[None], -1e30).softmax(-1)
                    y_c = torch.einsum("gns,sd->gnd", p_c, Vq)
                    agg[cname].append(float(((y_c - y_ex).norm(dim=-1) / ynorm).mean()))
                    del Kq, Vq, p_c, y_c
                del Krot, Vv, Qg, p_ex, y_ex, ynorm
                torch.cuda.empty_cache()
            del q_all, k_all, v_all
            torch.cuda.empty_cache()
        print(f"{dom}/{name} computed", flush=True)

    import statistics as st
    # 字节账(每 token 每 head,K+V 合计)
    def bytes_kv(nout):
        k = D + D * 2 / BLK + (2 * nout * 2) / BLK + 2 * nout * 2
        v = D + D * 2 / BLK + (2 * nout * 2) / BLK + 2 * nout * 2
        return k + v
    print(f"\n=== P23 真实 attention 输出误差 2×2 消融 "
          f"(Qwen2.5-7B, S={S}, {len(stash)}文档×3域, 每4层, {args.bits}bit K+V) ===")
    print(f"{'配置':<14} {'相对输出误差':>14} {'K+V 字节/tok/head':>18} {'vs fp16':>9}")
    res = {}
    for cname, _, nout in CONFIGS:
        e = st.mean(agg[cname])
        b = bytes_kv(nout)
        res[cname] = {"rel_err": e, "bytes": b, "saving_pct": (1 - b / (D * 4)) * 100}
        print(f"{cname:<14} {e:14.3e} {b:18.1f} {(1 - b/(D*4))*100:8.1f}%")
    print(f"\n拆解:")
    print(f"  抖动本身的增益(同字节): RTN {res['RTN']['rel_err']:.3e} → dither {res['dither']['rel_err']:.3e}"
          f"  = {res['RTN']['rel_err']/res['dither']['rel_err']:.2f}×")
    print(f"  离群本身的增益(同量化): RTN {res['RTN']['rel_err']:.3e} → RTN+离群 {res['RTN+离群']['rel_err']:.3e}"
          f"  = {res['RTN']['rel_err']/res['RTN+离群']['rel_err']:.2f}×")
    print(f"  两者叠加: RTN → dither+离群 = {res['RTN']['rel_err']/res['dither+离群']['rel_err']:.2f}×")
    json.dump({"model": os.path.basename(args.model), "S": S, "docs": len(stash),
               "bits": args.bits, "note": "真实V(非K代理);2x2消融", "results": res},
              open(os.path.join(OUT, f"p23_real_v_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
