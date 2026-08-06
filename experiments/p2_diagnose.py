"""P2 诊断:真实头上 logit 质量的逐频率结构。
Q1 逐样本 logit 贡献:|E_t[e^{iΔθ_j} k_j q̄_j]| vs E|k_j||q_j| 排序差多少(相位对齐效应)
Q2 离群结构:每头 top-4 频率对承载的逐样本贡献占比(massive values 假设)
Q3 逐样本 rank-1 可近似性:簇内 per-sample 残差 vs 均值谱残差
python3 p2_diagnose.py
"""
import json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs, complexify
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
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta)
    S = 2048
    calib_ids, _ = load_corpus(S, tok)
    qk = capture_qk(model, calib_ids)
    del model

    pos = torch.arange(S, dtype=torch.float32)
    report = []
    for li in (0, 5, 10, 15, 20, 27):
        q_r, k_r = qk[li]
        for hk in range(cfg.num_key_value_heads):
            kc = complexify(k_r[:, hk, :], D)
            qc = complexify(q_r[:, hk * G, :], D)
            # 取 128 个 query,因果窗内采样 key,算逐频率真实贡献 c_j = e^{iΔθ_j} k_j q̄_j
            qs_idx = torch.arange(S - 128, S)
            contrib = torch.zeros(P)
            contrib_signed = torch.zeros(P, dtype=torch.complex64)
            n = 0
            for qi in qs_idx:
                ks_idx = torch.randint(0, int(qi), (64,))
                dlt = (ks_idx.float() - float(qi))
                c = torch.exp(1j * dlt[:, None] * theta[None, :]) * kc[ks_idx] * qc[qi].conj()[None, :]
                contrib += c.abs().mean(0)
                contrib_signed += c.mean(0)
                n += 1
            contrib /= n; contrib_signed /= n
            # Q1: 能量代理排序 vs 逐样本贡献排序的重叠度(top-32)
            xe = kc.abs().mean(0) * qc.abs().mean(0)
            top_e = set(xe.topk(32).indices.tolist())
            top_c = set(contrib.topk(32).indices.tolist())
            overlap = len(top_e & top_c) / 32
            # Q2: top-4 / top-8 逐样本贡献占比
            cs = contrib.sort(descending=True).values
            t4 = float(cs[:4].sum() / cs.sum())
            t8 = float(cs[:8].sum() / cs.sum())
            # Q3: 逐样本簇内 rank-1 残差(宽4, 频率序),与均值谱残差对比
            ps_resid, mean_resid = [], []
            for c0 in range(0, P, 4):
                kC, qC = kc[:, c0:c0+4], qc[:, c0:c0+4]
                y = (qC.conj() * kC).sum(-1)                       # 逐样本 q^H k (同位置对角代理)
                M = qC.mH @ kC / kC.shape[0]
                U, Sv, Vh = torch.linalg.svd(M)
                w = Vh[0].conj(); v = U[:, 0]
                est = (kC @ w.conj()) * (qC.conj() @ v)
                alpha = (est.conj() * y).sum() / est.abs().pow(2).sum().clamp_min(1e-12)
                ps = (y - alpha * est).abs().pow(2).mean() / y.abs().pow(2).mean().clamp_min(1e-12)
                ps_resid.append(float(ps))
                mean_resid.append(float(Sv[1:].sum() / Sv.sum().clamp_min(1e-12)))
            report.append({
                "layer": li, "kv_head": hk, "rank_overlap_top32": overlap,
                "top4_frac": t4, "top8_frac": t8,
                "per_sample_resid_mean": sum(ps_resid)/len(ps_resid),
                "mean_spec_resid_mean": sum(mean_resid)/len(mean_resid),
            })
            print(f"L{li}H{hk}: overlap={overlap:.2f} top4={t4:.2f} top8={t8:.2f} "
                  f"ps_resid={report[-1]['per_sample_resid_mean']:.3f} "
                  f"mean_resid={report[-1]['mean_spec_resid_mean']:.3f}", flush=True)

    with open(os.path.join(OUT, "p2_diagnose.json"), "w") as f:
        json.dump(report, f, indent=1)
    import statistics as st
    print("\n汇总: overlap中位=", st.median(r["rank_overlap_top32"] for r in report),
          " top8中位=", round(st.median(r["top8_frac"] for r in report), 3),
          " 逐样本残差中位=", round(st.median(r["per_sample_resid_mean"] for r in report), 3),
          " 均值谱残差中位=", round(st.median(r["mean_spec_resid_mean"] for r in report), 3))


if __name__ == "__main__":
    main()
