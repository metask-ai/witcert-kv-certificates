"""P3: v2(头部精确+分频带JL尾) vs 纯选择 vs v1粗化,同预算 oracle。
python3 p3_v2_oracle.py
"""
import json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import (build_plan, build_plan_v2, approx_logits, exact_logits,
                          rope_freqs, tv_bounds, complexify)
from p0_premises import load_corpus, capture_qk

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(os.path.dirname(__file__), "out")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)
    S = 2048
    calib_ids, valid_ids = load_corpus(S, tok)
    qk_c = capture_qk(model, calib_ids)
    qk_v = capture_qk(model, valid_ids)
    # 逐头 L_eff 从 p0 结果读
    with open(os.path.join(OUT, "p0_summary.json")) as f:
        p0 = {(h["layer"], h["kv_head"]): h["L_eff"] for h in json.load(f)["per_head"]}
    del model

    N = 256
    k_pos = torch.arange(S, dtype=torch.float32)
    q_pos = k_pos[-N:]
    mask = k_pos[None, :] <= q_pos[:, None]
    scale = 1 / math.sqrt(D)
    results = []
    for li in (0, 5, 10, 15, 20, 27):
        q_c, k_c = qk_c[li]
        q_v, k_v = qk_v[li]
        for hk in range(cfg.num_key_value_heads):
            kc_c = complexify(k_c[:, hk, :], D)
            kc_v = complexify(k_v[:, hk, :], D)
            qc_c = complexify(q_c[:, hk * G:(hk + 1) * G, :], D).reshape(-1, D // 2)
            qc_v = complexify(q_v[:, hk * G, :], D)
            L_eff = max(p0.get((li, hk), 128.0), 1.0)
            ex = exact_logits(kc_v, qc_v[-N:], theta, k_pos, q_pos, scale)
            for r in (32, 16):
                plans = {
                    "v2_jl": build_plan_v2(kc_c, qc_c, theta, r, L_eff, m_exact=min(8, r // 2)),
                    "prune": build_plan(kc_c, qc_c, theta, r, L_eff, max_w=1),
                    "v1_coarsen": build_plan(kc_c, qc_c, theta, r, L_eff, max_w=8),
                }
                for name, plan in plans.items():
                    ap = approx_logits(plan, kc_v, qc_v[-N:], k_pos, q_pos, scale)
                    tv, mb, tb = tv_bounds(ex, ap, mask)
                    results.append({
                        "layer": li, "kv_head": hk, "budget": r, "variant": name,
                        "r_used": int(plan.Wk.shape[0]),
                        "dlogit": float((ap - ex).masked_select(mask).abs().mean()),
                        "tv": float(tv.mean()), "margin_bound": float(mb.mean()),
                        "tanh_bound": float(tb.mean()),
                    })
            print(f"L{li}H{hk} done", flush=True)

    with open(os.path.join(OUT, "p3_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    import statistics as st
    print("\nbudget | 变体       | mean TV | med TV | mean|Δlogit|")
    for r in (32, 16):
        for name in ("v2_jl", "prune", "v1_coarsen"):
            rows = [x for x in results if x["budget"] == r and x["variant"] == name]
            print(f"  {r:2d}   | {name:10s} | {st.mean(x['tv'] for x in rows):.4f} "
                  f"| {st.median(x['tv'] for x in rows):.4f} "
                  f"| {st.mean(x['dlogit'] for x in rows):.4f}")


if __name__ == "__main__":
    main()
