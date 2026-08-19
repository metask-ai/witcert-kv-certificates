"""P38:长上下文覆盖率曲线(评审 B-4,TinyKG 10308(c))。

问题:引言以 128k 动机开篇,coverage 只测到 32k。本实验在 Qwen2.5-1.5B-Instruct
(4090 上唯一能在 128k 全量捕获激活的模型)上测 S ∈ {8k, 32k, 128k} 的
联合 K+V 步通过率,配置与 P17 主图一致(在线 block 定标、块内离群对 m=4、
8-bit K+V、τ_K=0.2、τ_V=0.05、δ_req=10⁻²、KV-head any-of-G)。

两点方法说明(诚实口径):
1. 128k 超出该模型原生窗口(32768),按厂商官方长上下文配置启用 YaRN
   (factor=4,rope_scaling yarn);8k/32k 用原生配置。结果 JSON 记录该差异。
2. 不再自行复现 RoPE:直接 hook 模型自身 rotary_emb 的 (cos, sin) 施加旋转,
   YaRN 与否都与模型前向逐位同源(消除 harness 复现偏差)。
3. 语料:域内文件按文件名序拼接到 ≥S token(128k 单文档不存在;拼接即长文档,
   与 needle 类基准的构造一致)。每域 1 条流,natural + needle 两域。

python p38_long_coverage.py [--seqlens 8192 32768 131072]
"""
import argparse, glob, json, math, os
import torch

OUT = os.path.join(os.path.dirname(__file__), "out")
DELTA = 1e-2
TAU_K = 0.2
TAU_V = 0.05
M_PAIRS = 4
BITS = 8
BLK = 256
NQ = 64


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--domains", nargs="*", default=["natural", "needle"])
    ap.add_argument("--seqlens", type=int, nargs="*", default=[8192, 32768, 131072])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda"
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    # 128k 下 transformers masking_utils 会经 vmap 物化 [S,S] mask(16 GiB)。本实验是
    # 单序列、无 padding 的纯因果场景:mask=None 时 sdpa_attention_forward 自动
    # is_causal=True,语义等价。故整体旁路 mask 构建。
    from transformers import masking_utils
    masking_utils.create_causal_mask = lambda *a, **k: None
    try:
        import transformers.models.qwen2.modeling_qwen2 as mq
        mq.create_causal_mask = lambda *a, **k: None
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(args.model)
    qmax = 2 ** (BITS - 1) - 1
    results = []

    # 语料流:域内拼接一次,足够所有 seqlen 复用
    streams = {}
    for dom in args.domains:
        text = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read()
                           for f in sorted(glob.glob(os.path.join(args.corpus, dom, "*"))))
        streams[dom] = tok(text, return_tensors="pt").input_ids
        print(f"{dom}: {streams[dom].shape[1]} tokens", flush=True)

    for S in args.seqlens:
        cfg = AutoConfig.from_pretrained(args.model)
        native = cfg.max_position_embeddings
        yarn = S > native
        if yarn:
            cfg.rope_scaling = {"rope_type": "yarn", "type": "yarn",
                                "factor": float(math.ceil(S / native)),
                                "original_max_position_embeddings": native}
            cfg.max_position_embeddings = S
        model = AutoModelForCausalLM.from_pretrained(
            args.model, config=cfg, dtype=torch.bfloat16,
            attn_implementation="sdpa").to(DEV).eval()   # 显式 sdpa:避免 128k 下物化 [S,S] mask
        c = model.config
        D = c.hidden_size // c.num_attention_heads
        L, Hkv = c.num_hidden_layers, c.num_key_value_heads
        G = c.num_attention_heads // Hkv
        SAMPLE = list(range(0, L, 4))
        pos = torch.arange(S, device=DEV)
        qpos = torch.linspace(64, S - 1, NQ).long().to(DEV)
        mask = pos[None, :] <= pos[qpos][:, None]
        NB = S // BLK
        gen = torch.Generator().manual_seed(0)

        for dom in args.domains:
            ids = streams[dom][:, :S]
            if ids.shape[1] < S:
                print(f"skip {dom}@{S}: 流不足"); continue
            caps, hooks, rope = {}, [], {}
            def mkc(store, nm):
                def h(m, i, o): store[nm] = o.detach().to("cpu", torch.float16)
                return h
            for li in SAMPLE:
                lc = {}; caps[li] = lc
                for nm in ("q", "k", "v"):
                    hooks.append(getattr(model.model.layers[li].self_attn, nm + "_proj")
                                 .register_forward_hook(mkc(lc, nm)))
            def hr(m, i, o):
                rope["cos"], rope["sin"] = o[0].detach().float(), o[1].detach().float()
            hooks.append(model.model.rotary_emb.register_forward_hook(hr))
            with torch.no_grad():
                model.model(ids.to(DEV), use_cache=False)
            for h in hooks:
                h.remove()
            cos = rope["cos"].view(S, D).to(DEV)     # [S, D](qwen2: [1,S,D])
            sin = rope["sin"].view(S, D).to(DEV)

            agg = {"jq": 0, "jkv": 0, "n": 0, "nkv": 0, "viol": 0,
                   "jq_t": 0, "jkv_t": 0, "viol_t": 0}
            for li in SAMPLE:
                lc = caps[li]
                q_all = lc["q"].view(S, c.num_attention_heads, D)
                k_all = lc["k"].view(S, Hkv, D)
                v_all = lc["v"].view(S, Hkv, D)
                for hk in range(Hkv):
                    kf = k_all[:, hk, :].to(DEV).float()
                    Krot = kf * cos + rotate_half(kf) * sin
                    Vv = v_all[:, hk, :].to(DEV).float()
                    Kb = Krot.view(NB, BLK, D)
                    sk = Kb.abs().amax(1) / (qmax - 0.5)
                    u = (torch.rand(Kb.shape, generator=gen) - 0.5).to(DEV)
                    Khat = ((Kb / sk[:, None, :].clamp_min(1e-8) + u).round() - u) * sk[:, None, :]
                    P = D // 2
                    psc = sk[:, :P] ** 2 + sk[:, P:] ** 2
                    op = psc.topk(M_PAIRS, dim=-1).indices
                    oc = torch.cat([op, op + P], -1)
                    bidx = torch.arange(NB, device=DEV)
                    for m in range(2 * M_PAIRS):
                        Khat[bidx, :, oc[:, m]] = Kb[bidx, :, oc[:, m]]
                    vark = (sk ** 2 / 12.0)
                    vark.scatter_(1, oc, 0.0)
                    Khat = Khat.view(S, D)
                    vark_t = vark[:, None, :].expand(NB, BLK, D).reshape(S, D)
                    skmax_t = sk[:, None, :].expand(NB, BLK, D).reshape(S, D)
                    Vb = Vv.view(NB, BLK, D)
                    sv = Vb.abs().amax(1) / (qmax - 0.5)
                    uv = (torch.rand(Vb.shape, generator=gen) - 0.5).to(DEV)
                    Vhat = (((Vb / sv[:, None, :].clamp_min(1e-8) + uv).round() - uv) * sv[:, None, :]).view(S, D)
                    rhov = (Vv - Vhat).norm(dim=-1)
                    qf = q_all[:, hk * G: hk * G + G, :].to(DEV).float()      # [S,G,D]
                    qr = qf * cos[:, None, :] + rotate_half(qf) * sin[:, None, :]
                    Qg = qr[qpos].permute(1, 0, 2).contiguous()                # [G,NQ,D]
                    ex = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                    aq = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                    p_ex = ex.masked_fill(~mask[None], -1e30).softmax(-1)
                    pq = aq.masked_fill(~mask[None], -1e30).softmax(-1)
                    tvK = 0.5 * (p_ex - pq).abs().sum(-1)
                    del ex, aq
                    bV = (pq * rhov[None, None, :]).sum(-1)
                    ynorm = (pq * Vv.norm(dim=-1)[None, None, :]).sum(-1).clamp_min(1e-8)
                    passV = (bV / ynorm) <= TAU_V
                    Vt = torch.einsum("gnd,sd->gns", Qg ** 2, vark_t) / D
                    Dt = torch.einsum("gnd,sd->gns", Qg.abs(), skmax_t / 2) / math.sqrt(D)
                    b_tanh = torch.tanh(Dt.masked_fill(~mask[None], 0).amax(-1))
                    del Dt
                    dloc = DELTA / (L * c.num_attention_heads * S)
                    lnf = math.log(2 * S / dloc)
                    ut = (2 * Vt * lnf).sqrt().masked_fill(~mask[None], 0)
                    del Vt
                    logEc = torch.logsumexp(pq.clamp_min(1e-30).log() + ut, dim=-1).clamp_min(0)
                    bK = torch.where(logEc < 0.34, 0.5 * torch.expm1(2 * logEc),
                                     torch.ones_like(logEc)).clamp(max=1)
                    joint = (bK <= TAU_K) & passV
                    agg["jq"] += int(joint.sum()); agg["n"] += joint.numel()
                    agg["jkv"] += int(joint.all(0).sum()); agg["nkv"] += joint.shape[1]
                    agg["viol"] += int((tvK > bK + 1e-6).sum())
                    joint_t = (b_tanh <= TAU_K) & passV
                    agg["jq_t"] += int(joint_t.sum())
                    agg["jkv_t"] += int(joint_t.all(0).sum())
                    agg["viol_t"] += int((tvK > b_tanh + 1e-6).sum())
                    del pq, p_ex, tvK, ut, logEc, bK, Krot, Khat, Qg, qr, qf
                    torch.cuda.empty_cache()
            rec = {"model": os.path.basename(args.model), "S": S, "domain": dom,
                   "yarn": yarn, "layers_sampled": len(SAMPLE),
                   "jkv": agg["jkv"] / max(agg["nkv"], 1),
                   "jq": agg["jq"] / max(agg["n"], 1),
                   "jkv_tanh": agg["jkv_t"] / max(agg["nkv"], 1),
                   "viol": agg["viol"], "viol_tanh": agg["viol_t"]}
            results.append(rec)
            print(f"S={S} {dom} yarn={yarn}: jkv={rec['jkv']:.3f} tanh={rec['jkv_tanh']:.3f} "
                  f"viol={rec['viol']}", flush=True)
            del caps
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()

    json.dump({"harness": "P38 长上下文覆盖率(P17 同配置,δ=1e-2,模型自身 cos/sin)",
               "results": results},
              open(os.path.join(OUT, "p38_long_coverage.json"), "w"), indent=1, ensure_ascii=False)
    print("saved -> experiments/out/p38_long_coverage.json")


if __name__ == "__main__":
    main()
