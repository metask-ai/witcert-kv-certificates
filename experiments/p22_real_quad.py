"""P22:真实模型激活上的四联报(替代 p21 的合成 K)+ 32k 长上下文扫描。
数据:Qwen2.5-7B 在三域真实文档上的 post-RoPE K 激活(逐层逐 KV 头),非合成随机张量。
指标:同 p21 四轴 + 真实注意力输出相对误差,按层/域聚合。
python p22_real_quad.py [--seqlen 8192] [--docs 3]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from kernels.witcert_quant import quant_triton, dequant_reference

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256
TAU = 0.2
DELTA_REQ = 1e-2


def rtn_quant(K, bits, blk=BLK):
    S, D = K.shape
    nb = S // blk
    qm = 2 ** (bits - 1) - 1
    Kb = K.view(nb, blk, D)
    sc = (Kb.abs().amax(1) / qm).clamp_min(1e-8).half().float()
    qi = (Kb / sc[:, None, :]).round().clamp(-qm, qm)
    return (qi * sc[:, None, :]).view(S, D), sc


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
    dloc = DELTA_REQ / (L * cfg.num_attention_heads * S)
    lnf = math.log(2 * S / dloc)

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    SAMPLE_LAYERS = list(range(0, L, 4))                 # 只 hook 采样层(32k 下省 4 倍激活内存)

    def capture(ids):
        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for li_ in SAMPLE_LAYERS:
            lc = {}; caps[li_] = lc
            layer = model.model.layers[li_]
            for nm in ("q", "k"):
                hooks.append(getattr(layer.self_attn, nm + "_proj").register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))          # base model:跳过 lm_head(避免 S×vocab logits OOM)
        for h in hooks: h.remove()
        return caps

    files = []
    for dom in ("natural", "code", "needle"):
        files += [(dom, f) for f in sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[:args.docs]]
    # 阶段1:抓激活到 CPU,然后释放模型(32k 下模型权重与计算峰值不能共存)
    stash = []
    for dom, fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(), return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        caps = capture(ids)
        stash.append((dom, os.path.basename(fp),
                      {li_: {"q": caps[li_]["q"][0].cpu(), "k": caps[li_]["k"][0].cpu()} for li_ in SAMPLE_LAYERS}))
        del caps
        torch.cuda.empty_cache()
        print(f"captured {dom}/{os.path.basename(fp)}", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"model released, {len(stash)} docs captured", flush=True)

    # 阶段2:逐文档逐层计算(GPU 只放当前层激活)
    agg = {k: {"err": [], "cov": [], "fb_num": 0, "fb_den": 0} for k in ("RTN8", "RTN4", "WIT")}
    ndoc = len(stash)
    for dom, name, layers in stash:
        for li in SAMPLE_LAYERS:
            q_all = layers[li]["q"].to(DEV).view(S, cfg.num_attention_heads, D)
            k_all = layers[li]["k"].to(DEV).view(S, Hkv, D)
            for hk in range(Hkv):
                Krot = rot(k_all[:, hk, :]).contiguous()
                Qg = torch.stack([rot(q_all[:, hk * G + g, :])[qpos] for g in range(G)])
                p_ex = (torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                        ).masked_fill(~mask[None], -1e30).softmax(-1)
                y_ex = torch.einsum("gns,sd->gnd", p_ex, Krot)
                del p_ex
                def eval_k(Khat, keep_p=False):
                    lg = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                    lg = lg.masked_fill(~mask[None], -1e30)
                    p = lg.softmax(-1); del lg
                    y = torch.einsum("gns,sd->gnd", p, Khat)
                    e = float(((y - y_ex).norm(-1) / y_ex.norm(-1).clamp_min(1e-8)).mean())
                    del y
                    if not keep_p:
                        del p; p = None
                    return e, p
                k8, _ = rtn_quant(Krot, 8); e8, _ = eval_k(k8); del k8
                k4, _ = rtn_quant(Krot, 4); e4, _ = eval_k(k4); del k4
                wq, wsc, woi, wov = quant_triton(Krot, 424242 + li, li, hk, 0xABCD1234)
                Kw = dequant_reference(wq, wsc, woi, wov, 424242 + li, li, hk, 0xABCD1234)
                ew, pw = eval_k(Kw, keep_p=True); del Kw
                nb = S // BLK
                var = (wsc.float() ** 2 / 12.0)
                for b in range(nb):
                    var[b, woi[b].long()] = 0.0
                var_t = var.repeat_interleave(BLK, 0)
                V = torch.zeros(pw.shape[0], pw.shape[1], device=pw.device)
                for s0 in range(0, S, 4096):
                    Vc = torch.einsum("gnd,sd->gns", Qg ** 2, var_t[s0:s0 + 4096]).div_(D)
                    V += (pw[:, :, s0:s0 + 4096] * Vc).sum(-1)
                    del Vc
                u = (2 * V * lnf).sqrt()
                cert = torch.where(u < 0.34, 0.5 * torch.expm1(2 * u), torch.ones_like(u)).clamp(max=1)
                passm = cert <= TAU
                agg["RTN8"]["err"].append(e8); agg["RTN4"]["err"].append(e4); agg["WIT"]["err"].append(ew)
                agg["WIT"]["cov"].append(float(passm.float().mean()))
                agg["WIT"]["fb_num"] += int((~passm.all(0)).sum()); agg["WIT"]["fb_den"] += passm.shape[1]
                del Krot, Qg, y_ex, pw, var_t, V, u, cert, passm
                torch.cuda.empty_cache()
            del q_all, k_all
            torch.cuda.empty_cache()
        print(f"{dom}/{name} computed", flush=True)

    import statistics as st
    M = 4
    bytes_map = {"fp16": D * 2, "RTN8": D + D * 2 / BLK, "RTN4": D * 0.5 + D * 2 / BLK,
                 "WIT": D + D * 2 / BLK + (2 * M * 2) / BLK + 2 * M * 2 + 8 / BLK}
    print(f"\n=== 真实激活四联报(Qwen2.5-7B, S={S}, {ndoc}文档x3域, 每4层采样, τ={TAU}, δ=1e-2) ===")
    print(f"{'方案':<12} {'覆盖率':>8} {'回退率':>8} {'B/tok/head':>11} {'省%':>7} {'相对输出误差':>14}")
    print(f"{'fp16':<12} {'—':>8} {'—':>8} {bytes_map['fp16']:11.1f} {'0.0%':>7} {'—':>14}")
    for k, name in (("RTN8", "RTN-INT8"), ("RTN4", "RTN-INT4"), ("WIT", "WitCert-INT8")):
        cov = f"{st.mean(agg[k]['cov']):.3f}" if agg[k]["cov"] else "无证书"
        fb = f"{agg[k]['fb_num']/max(agg[k]['fb_den'],1):.3f}" if agg[k]["fb_den"] else "—"
        sv = (1 - bytes_map[k] / (D * 2)) * 100
        print(f"{name:<12} {cov:>8} {fb:>8} {bytes_map[k]:11.1f} {sv:6.1f}% {st.mean(agg[k]['err']):14.3e}")
    json.dump({"model": os.path.basename(args.model), "S": S, "docs": ndoc, "tau": TAU,
               "coverage": st.mean(agg["WIT"]["cov"]) if agg["WIT"]["cov"] else None,
               "fallback": agg["WIT"]["fb_num"] / max(agg["WIT"]["fb_den"], 1),
               "rel_err": {k: st.mean(v["err"]) for k, v in agg.items() if v["err"]},
               "bytes": bytes_map},
              open(os.path.join(OUT, f"p22_real_quad_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
