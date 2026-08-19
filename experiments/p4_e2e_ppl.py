"""P4 端到端:证书驱动的逐头频率选择预算分配 vs 均匀分配,同全局预算比 PPL。
选择的模拟 = 置零被丢频率对的 key 通道(数学上等价于选择估计器)。
python3 p4_e2e_ppl.py --keep-frac 0.5
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
from p0_premises import load_corpus

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(os.path.dirname(__file__), "out")


def calib_stats(model, cfg, calib_ids):
    """校准:逐(层,kv头,频率对)交叉能量 + 逐头 margin 敏感度代理(注意力熵)。"""
    from p0_premises import capture_qk
    qk = capture_qk(model, calib_ids)
    D = cfg.hidden_size // cfg.num_attention_heads
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    xe_all, sens = {}, {}
    theta = rope_freqs(D, cfg.rope_theta)
    S = calib_ids.shape[1]
    pos = torch.arange(S, dtype=torch.float32)
    for li, (q_r, k_r) in enumerate(qk):
        for hk in range(cfg.num_key_value_heads):
            kc = complexify(k_r[:, hk, :], D)
            qc = complexify(q_r[:, hk * G, :], D)
            xe = kc.abs().mean(0) * qc.abs().mean(0)
            xe_all[(li, hk)] = xe
            # margin 敏感度代理:尖峰头(低熵)对 logit 误差更敏感 → 1/熵
            qs = qc[-128:]
            rk = kc * torch.exp(1j * pos[:, None] * theta[None, :])
            rq = qs * torch.exp(1j * pos[-128:, None] * theta[None, :])
            lg = (rq @ rk.mH).real / math.sqrt(D)
            mask = pos[None, :] <= pos[-128:, None]
            att = lg.masked_fill(~mask, -1e30).softmax(-1)
            ent = float((-att.clamp_min(1e-12).log() * att).sum(-1).mean())
            sens[(li, hk)] = 1.0 / max(ent, 0.3)
    return xe_all, sens


def make_allocation(xe_all, sens, keep_frac, P, mode):
    """返回 {(li,hk): keep_set}。mode=uniform: 每头留 P*keep_frac;
    mode=cert: 全局预算按 '边际证书损失=敏感度x下一条频率能量' 贪心分配。"""
    heads = list(xe_all.keys())
    total = int(round(P * keep_frac)) * len(heads)
    if mode == "uniform":
        m = int(round(P * keep_frac))
        return {h: set(xe_all[h].topk(m).indices.tolist()) for h in heads}
    # cert 模式:每头按能量降序;边际收益 = sens * xe_sorted[下一个]
    order = {h: xe_all[h].sort(descending=True) for h in heads}
    kept = {h: 4 for h in heads}  # 每头保底4对,防塌
    budget = total - sum(kept.values())
    import heapq
    heap = [(-float(sens[h] * order[h].values[kept[h]]), h) for h in heads]
    heapq.heapify(heap)
    while budget > 0 and heap:
        _, h = heapq.heappop(heap)
        kept[h] += 1
        budget -= 1
        if kept[h] < P:
            heapq.heappush(heap, (-float(sens[h] * order[h].values[kept[h]]), h))
    return {h: set(order[h].indices[: kept[h]].tolist()) for h in heads}


def install_masks(model, cfg, alloc):
    """hook k_proj:按 (层,kv头) 置零被丢频率对(实部+虚部通道)。返回 remove 函数。"""
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    hooks = []
    for li, layer in enumerate(model.model.layers):
        mask = torch.ones(cfg.num_key_value_heads, D)
        for hk in range(cfg.num_key_value_heads):
            keep = alloc[(li, hk)]
            for j in range(P):
                if j not in keep:
                    mask[hk, j] = 0.0
                    mask[hk, j + P] = 0.0
        mask = mask.reshape(-1).to(model.device)

        def mk(m):
            def hook(mod, inp, out):
                return out * m
            return hook
        hooks.append(layer.self_attn.k_proj.register_forward_hook(mk(mask)))
    return lambda: [h.remove() for h in hooks]


@torch.no_grad()
def ppl(model, ids):
    out = model(ids.to(model.device), labels=ids.to(model.device))
    return float(torch.exp(out.loss))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--seqlen", type=int, default=2048)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    calib_ids, valid_ids = load_corpus(args.seqlen, tok)

    base = ppl(model, valid_ids)
    print(f"baseline PPL = {base:.3f}")
    xe_all, sens = calib_stats(model, cfg, calib_ids)
    res = {"baseline": base, "keep_frac": args.keep_frac}
    for mode in ("uniform", "cert"):
        alloc = make_allocation(xe_all, sens, args.keep_frac, P, mode)
        rm = install_masks(model, cfg, alloc)
        p = ppl(model, valid_ids)
        rm()
        res[mode] = p
        kept_tot = sum(len(v) for v in alloc.values())
        print(f"{mode:8s} keep={kept_tot}/{len(alloc)*P} PPL = {p:.3f} (Δ={p-base:+.3f})")
    with open(os.path.join(OUT, "p4_ppl.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
