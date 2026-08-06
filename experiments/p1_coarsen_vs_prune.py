"""P1 决定性对比:同预算下 RSC 粗化(max_w=8) vs 纯频率对选择(max_w=1, RAP式)。
校准窗建 plan,留出窗评测 TV 与 logit 误差。
python3 p1_coarsen_vs_prune.py --probe-layers 0 5 10 15 20 27
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import build_plan, approx_logits, exact_logits, rope_freqs, tv_bounds, complexify
from p0_premises import load_corpus, capture_qk

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(os.path.dirname(__file__), "out")


def eval_head(kc_c, qc_c, kc_v, qc_v, theta, D, r, max_w, L_eff):
    plan = build_plan(kc_c, qc_c, theta, r_budget=r, L_eff=max(L_eff, 1.0), max_w=max_w)
    S = kc_v.shape[0]
    N = 256
    k_pos = torch.arange(S, dtype=torch.float32)
    q_pos = k_pos[-N:]
    scale = 1 / math.sqrt(D)
    ex = exact_logits(kc_v, qc_v[-N:], theta, k_pos, q_pos, scale)
    ap = approx_logits(plan, kc_v, qc_v[-N:], k_pos, q_pos, scale)
    mask = k_pos[None, :] <= q_pos[:, None]
    tv, mb, tb = tv_bounds(ex, ap, mask)
    return {
        "r_used": plan.r,
        "dlogit": float((ap - ex).masked_select(mask).abs().mean()),
        "tv": float(tv.mean()),
        "margin_bound": float(mb.mean()),
        "tanh_bound": float(tb.mean()),
        "bound_holds": float((tv <= mb + 1e-4).float().mean()),
    }


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap_.add_argument("--seqlen", type=int, default=2048)
    ap_.add_argument("--probe-layers", type=int, nargs="*", default=[0, 5, 10, 15, 20, 27])
    ap_.add_argument("--budgets", type=int, nargs="*", default=[32, 16, 8])
    args = ap_.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)

    calib_ids, valid_ids = load_corpus(args.seqlen, tok)
    qk_c = capture_qk(model, calib_ids)
    qk_v = capture_qk(model, valid_ids)
    del model

    results = []
    for li in args.probe_layers:
        q_c, k_c = qk_c[li]
        q_v, k_v = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            kc_c = complexify(k_c[:, hk, :], D)
            kc_v = complexify(k_v[:, hk, :], D)
            # 用组内第一个 q 头(评测)与全组(校准)
            qc_c = complexify(q_c[:, hk * G:(hk + 1) * G, :], D).reshape(-1, D // 2)
            qc_v = complexify(q_v[:, hk * G, :], D)
            # L_eff 粗估:校准窗上的注意力距离(重用 p0 结果会更准,这里现算简版)
            L_eff = 128.0
            for r in args.budgets:
                for name, mw in (("coarsen", 8), ("prune", 1)):
                    m = eval_head(kc_c, qc_c, kc_v, qc_v, theta, D, r, mw, L_eff)
                    m.update(layer=li, kv_head=hk, budget=r, variant=name)
                    results.append(m)
            print(f"layer {li} head {hk} done", flush=True)

    with open(os.path.join(OUT, "p1_results.json"), "w") as f:
        json.dump(results, f, indent=1)

    # 聚合:同预算下两种方案的 TV 对比
    import statistics as st
    print("\nbudget | 变体     | mean TV | mean |Δlogit| | margin界/tanh界紧度 | 界成立率")
    for r in args.budgets:
        for name in ("coarsen", "prune"):
            rows = [x for x in results if x["budget"] == r and x["variant"] == name]
            tvm = st.mean(x["tv"] for x in rows)
            dlm = st.mean(x["dlogit"] for x in rows)
            gain = st.mean(x["tanh_bound"] / max(x["margin_bound"], 1e-9) for x in rows)
            hold = st.mean(x["bound_holds"] for x in rows)
            print(f"  {r:2d}   | {name:8s} | {tvm:.4f} | {dlm:.4f} | {gain:5.1f}x | {hold:.2f}")
    print("saved", os.path.join(OUT, "p1_results.json"))


if __name__ == "__main__":
    main()
