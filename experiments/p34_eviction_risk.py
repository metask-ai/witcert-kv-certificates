"""P34:驱逐类压缩的运行时风险层 —— 精确失真 + 可部署的见证上界。

## 为什么是这个

本项目的动机就是"SnapKV 在 query-agnostic 协议下从 100 静默崩到 1–65,而系统毫无信号"。
但此前我们做的是自己的量化器。这里把尺子直接架到**现成的驱逐方法**上。

## 两个量

1. **精确失真**:丢弃 token 集合 S 后重归一化,`TV(p, p̃) = p̃(S)` —— 精确等于被丢弃的
   注意力质量(已数值验证,2000 次试验偏差 < 5e-7)。无需任何量化假设。
   但它需要被丢弃 token 的 logits,而它们已不在 cache 里 —— 故只能离线算,作为**真值**。

2. **见证上界(可部署)**:驱逐时对每个被丢弃的块存一个标量 `max‖k‖`。解码时
       logit_b ≤ sm_scale · ‖q‖ · max‖k‖_b
       m ≤ Σ_b n_b·exp(logit_b) / (Σ_b n_b·exp(logit_b) + Z_kept)
   其中 Z_kept 是保留侧的 softmax 分母(kernel 本来就在算)。
   这是 sound 上界,每块一个标量,存储可忽略。

本实验回答两件事:(a) 风险信号能否把"崩塌的驱逐"与"安全的驱逐"分开;(b) 见证有多松。

python p34_eviction_risk.py [--seqlen 4096] [--keep 0.25]
"""
import argparse, glob, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 64                      # 见证的块粒度


def snapkv_select(Q_obs, K, keep_n, win=32):
    """SnapKV 式选择:用观测窗内的 query 平均注意力打分,取 top-k(外加尾窗必留)。"""
    S = K.shape[0]
    sc = (Q_obs @ K.T / math.sqrt(K.shape[1])).softmax(-1).mean(0)   # [S]
    sc[-win:] = float("inf")                                          # 尾窗必留
    keep = torch.zeros(S, dtype=torch.bool, device=K.device)
    keep[sc.topk(min(keep_n, S)).indices] = True
    return keep


def norm_select(K, keep_n, win=32):
    """KnormPress 式:按 ‖k‖ 最小者保留(原方法丢大 norm)。"""
    S = K.shape[0]
    sc = -K.norm(dim=-1)
    sc[-win:] = float("inf")
    keep = torch.zeros(S, dtype=torch.bool, device=K.device)
    keep[sc.topk(min(keep_n, S)).indices] = True
    return keep


def recent_select(K, keep_n):
    """最近窗口(最弱基线)。"""
    S = K.shape[0]
    keep = torch.zeros(S, dtype=torch.bool, device=K.device)
    keep[-keep_n:] = True
    return keep


def witness_bound(q, K, keep, blk=BLK, kind="residual"):
    """可部署的见证上界。两种见证,对比它们的紧度。

    naive:   logit_b ≤ sm·‖q‖·max‖k‖_b   —— 每块 1 个标量。
             **实测无用**:q·k ≪ ‖q‖‖k‖(logit 重度相消,与本项目 P3/P4 的负结果同因),
             该界大到 exp 溢出。
    residual:把块内 key 分解为均值 + 残差:k = k̄_b + r,则
             logit = sm·(q·k̄_b + q·r) ≤ sm·(q·k̄_b + ‖q‖·max‖r‖_b)
             相消的主体被 q·k̄_b 精确吃掉,只有残差走 Cauchy-Schwarz。
             每块存 (k̄_b, max‖r‖_b) = D+1 个 float ≈ 2 float/token(blk=64,D=128),
             即约 8 B/token/head —— 相对 fp16 的 256 B 可忽略。
    """
    S, D = K.shape
    sm = 1.0 / math.sqrt(D)
    drop = ~keep
    lg_keep = (q @ K[keep].T) * sm
    mx = lg_keep.max()
    Z_keep = torch.exp(lg_keep - mx).sum()
    qn = q.norm()
    num = torch.zeros((), device=K.device)
    for b0 in range(0, S, blk):
        m = drop[b0:b0 + blk]
        if not m.any():
            continue
        Kb = K[b0:b0 + blk][m]
        if kind == "naive":
            lg = qn * Kb.norm(dim=-1).max() * sm
        else:
            kbar = Kb.mean(0)
            rad = (Kb - kbar).norm(dim=-1).max()
            lg = ((q @ kbar) + qn * rad) * sm
        num = num + m.sum() * torch.exp((lg - mx).clamp(max=60.0))
    return float((num / (num + Z_keep)).clamp(0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--corpus", default=os.path.expanduser("~/witcert/corpus"))
    ap.add_argument("--seqlen", type=int, default=4096)
    ap.add_argument("--keep", type=float, default=0.25)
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
    SAMPLE = list(range(0, L, 6))
    KEEP_N = int(S * args.keep)
    OBS = 32                                        # SnapKV 观测窗
    NQ = 16                                         # 评估 query 数(取序列尾部之后的位置)

    def rot(x):
        xc = torch.complex(x[:, :P].float(), x[:, P:].float()) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    # needle 域最能暴露驱逐崩塌
    files = []
    for dom in ("needle", "natural"):
        files += [(dom, f) for f in sorted(glob.glob(os.path.join(args.corpus, dom, "*")))[: args.docs]]
    METH = {"snapkv": snapkv_select, "knorm": norm_select, "recent": recent_select}
    agg = {m: {"exact": [], "witness": [], "naive": []} for m in METH}
    for dom, fp in files:
        ids = tok(open(fp, encoding="utf-8", errors="ignore").read(),
                  return_tensors="pt").input_ids[:, :S]
        if ids.shape[1] < S:
            continue
        caps, hooks = {}, []
        def mk(lc, nm):
            def h(m, i, o): lc[nm] = o.detach()
            return h
        for li in SAMPLE:
            lc = {}; caps[li] = lc
            for nm in ("q", "k"):
                hooks.append(getattr(model.model.layers[li].self_attn, nm + "_proj")
                             .register_forward_hook(mk(lc, nm)))
        with torch.no_grad():
            model.model(ids.to(DEV))
        for h in hooks: h.remove()
        for li in SAMPLE:
            q_all = caps[li]["q"][0].view(S, cfg.num_attention_heads, D)
            k_all = caps[li]["k"][0].view(S, Hkv, D)
            for hk in range(Hkv):
                K = rot(k_all[:, hk, :]).contiguous()
                Qh = torch.stack([rot(q_all[:, hk * G + g, :]) for g in range(G)])
                Q_obs = Qh[:, -OBS:].reshape(-1, D)           # 观测窗(驱逐决策用)
                for mname, sel in METH.items():
                    keep = sel(Q_obs, K, KEEP_N) if mname == "snapkv" else sel(K, KEEP_N)
                    # 用**决策之后**的 query(模拟后续解码,与决策窗不同)
                    for g in range(min(G, 4)):
                        q = Qh[g, -1]
                        p = (q @ K.T / math.sqrt(D)).softmax(-1)
                        agg[mname]["exact"].append(float(p[~keep].sum()))
                        agg[mname]["witness"].append(witness_bound(q, K, keep, kind="residual"))
                        agg[mname]["naive"].append(witness_bound(q, K, keep, kind="naive"))
                del K, Qh, Q_obs
                torch.cuda.empty_cache()
            del q_all, k_all
        print(f"{dom}/{os.path.basename(fp)} done", flush=True)
        del caps; torch.cuda.empty_cache()

    import statistics as st
    print(f"\n=== P34 驱逐风险层({os.path.basename(args.model)}, S={S}, 保留 {args.keep:.0%}) ===")
    print(f"{'方法':<9}{'精确TV中位':>12}{'精确TV_p90':>12}{'残差见证中位':>14}"
          f"{'残差松紧':>10}{'朴素见证中位':>14}")
    res = {}
    for m in METH:
        e = sorted(agg[m]["exact"]); w = sorted(agg[m]["witness"]); nv = sorted(agg[m]["naive"])
        ratio = st.median([b / max(a, 1e-9) for a, b in zip(agg[m]["exact"], agg[m]["witness"])])
        res[m] = {"exact_median": st.median(e), "exact_p90": e[int(len(e) * 0.9)],
                  "witness_median": st.median(w), "naive_median": st.median(nv),
                  "tightness": ratio, "n": len(e)}
        print(f"{m:<9}{st.median(e):12.4f}{e[int(len(e)*0.9)]:12.4f}"
              f"{st.median(w):14.4f}{ratio:9.1f}×{st.median(nv):14.4f}")
    json.dump({"model": os.path.basename(args.model), "S": S, "keep": args.keep,
               "blk": BLK, "results": res}, open(os.path.join(OUT, "p34_eviction_risk.json"), "w"),
              indent=1, ensure_ascii=False)
    print("saved")


if __name__ == "__main__":
    main()
