"""P13.2(四审后):KV-head换页粒度 + 大规模seed + 分散query窗口 + 字节账单。GPU向量化。
- 逐query布尔pass保存(8bit档,tau集合);KV-head any-of-G换页率与字节流量
- query位置:64个均匀分散于[64,S)(非仅末尾)
- seeds: 默认200,每seed计请求级违约(subG+离群,8bit全层全头)
- 字节账单:payload精确值(8.5bits/压缩头等),scale/离群索引开销单列
python p13_2_paging.py --seeds 200
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rsc.operator import rope_freqs
from p0_premises import load_corpus, capture_qk

OUT = os.path.join(os.path.dirname(__file__), "out")
TAUS = [0.1, 0.2]
BANDS = 8
DELTA_REQ = 0.01
M_PAIRS = 4
BITS8 = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/witcert/models/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--seeds", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(DEV).eval()
    cfg = model.config
    D = cfg.hidden_size // cfg.num_attention_heads
    P = D // 2
    G = cfg.num_attention_heads // cfg.num_key_value_heads
    L = cfg.num_hidden_layers
    Hkv = cfg.num_key_value_heads
    theta = rope_freqs(D, cfg.rope_theta).to(DEV)
    _, valid_ids = load_corpus(args.seqlen, tok)
    qk_v = capture_qk(model, valid_ids)
    del model
    torch.cuda.empty_cache() if DEV == "cuda" else None

    S = args.seqlen
    NQ = 64
    qpos_idx = torch.linspace(64, S - 1, NQ).long().to(DEV)      # 分散窗口
    pos = torch.arange(S, dtype=torch.float32, device=DEV)
    delta_loc = DELTA_REQ / (L * cfg.num_attention_heads * S)
    ln_loc = math.log(2 * S / delta_loc)

    def rot(x):                                                   # [S,D]→post-RoPE实布局
        xc = torch.complex(x[:, :P], x[:, P:]) * torch.exp(1j * pos[:, None] * theta[None, :])
        return torch.cat([xc.real, xc.imag], -1)

    # 预旋转所有K/Q(GPU)
    K = [torch.stack([rot(k_r[:, h, :].to(DEV)) for h in range(Hkv)]) for _, k_r in qk_v]     # L×[Hkv,S,D]
    Q = [torch.stack([rot(q_r[:, h, :].to(DEV))[qpos_idx] for h in range(cfg.num_attention_heads)])
         for q_r, _ in qk_v]                                                                    # L×[Hq,NQ,D]
    mask = (pos[None, :] <= pos[qpos_idx][:, None])                                            # [NQ,S]

    def run_seed(sd, keep_bool):
        gen = torch.Generator(device="cpu").manual_seed(2000 + sd)
        viol = 0
        pass_bool = {}                                             # (li,hk,t)→[G,NQ] bool
        for li in range(L):
            for hk in range(Hkv):
                Krot = K[li][hk]
                amax = Krot.abs().amax(0).clamp_min(1e-8)
                s = amax / (2 ** (BITS8 - 1) - 1 - 0.5)
                u = (torch.rand(Krot.shape, generator=gen) - 0.5).to(DEV)
                Khat = ((Krot / s + u).round() - u) * s
                pair_score = s[:P] ** 2 + s[P:] ** 2
                op = pair_score.topk(M_PAIRS).indices
                out_ch = torch.cat([op, op + P])
                Khat[:, out_ch] = Krot[:, out_ch]
                var = s ** 2 / 12.0
                var[out_ch] = 0
                Qg = Q[li][hk * G:(hk + 1) * G]                    # [G,NQ,D]
                ex = torch.einsum("gnd,sd->gns", Qg, Krot) / math.sqrt(D)
                aq = torch.einsum("gnd,sd->gns", Qg, Khat) / math.sqrt(D)
                p = ex.masked_fill(~mask[None], -1e30).softmax(-1)
                pq = aq.masked_fill(~mask[None], -1e30).softmax(-1)
                tv = 0.5 * (p - pq).abs().sum(-1)                  # [G,NQ]
                V = (Qg ** 2 * var[None, None, :]).sum(-1) / D     # [G,NQ]
                uu = (2 * V * ln_loc).sqrt()
                b = torch.where(uu < 0.34, 0.5 * torch.expm1(2 * uu), torch.ones_like(uu)).clamp(max=1.0)
                viol += int((tv > b + 1e-6).sum())
                if keep_bool:
                    for t in TAUS:
                        pass_bool[(li, hk, t)] = (b <= t)
        return viol, pass_bool

    # seed0:完整布尔 → KV-head any-of-G 换页率
    v0, pb = run_seed(0, True)
    print("=== seed0 KV-head any-of-G 换页率(8bit+4离群对) ===")
    paging = {}
    for t in TAUS:
        fail_units = 0; total_units = 0
        for li in range(L):
            for hk in range(Hkv):
                pk = pb[(li, hk, t)]                               # [G,NQ]
                kv_fail = (~pk).any(0)                             # [NQ] 任一q头失败→该kv头该步换页
                fail_units += int(kv_fail.sum()); total_units += pk.shape[1]
        rate = fail_units / total_units
        qhead_pass = sum(float(pb[(li, hk, t)].float().mean()) for li in range(L) for hk in range(Hkv)) / (L * Hkv)
        # 字节流量:换页取回该kv头FP16 K(S×D×2B)——报每步每层均摊
        paging[t] = {"kv_head_paging_rate": rate, "qhead_pass_rate": qhead_pass}
        print(f"tau={t}: query-head通过率={qhead_pass:.3f}  KV-head换页率={rate:.3f} (any-of-{G})")
    # 字节账单(payload,精确)
    comp_bits = ((D - 2 * M_PAIRS) * BITS8 + 2 * M_PAIRS * 16) / D
    bill = {"compressed_head_bits_per_dim": comp_bits,
            "scale_overhead_bits_per_dim": 16 / S,                # per-channel fp16 scale摊薄(S步)
            "witness_note": "subG证书无需witness;PRNG元数据待kernel实测",
            "fp16_backing": "架构B需CPU侧全量FP16 K备份(字节=原始K)"}
    print(f"压缩头payload={comp_bits:.2f} bits/dim(8bit主体+{M_PAIRS}对FP16)")

    # 多seed请求级违约(限窄表述范围:单文本64分散位置全层全头8bit档)
    nv = 1 if v0 else 0
    for sd in range(1, args.seeds):
        v, _ = run_seed(sd, False)
        nv += 1 if v else 0
        if sd % 20 == 0:
            print(f"seed {sd}/{args.seeds}: 累计请求级违约 {nv}", flush=True)
    print(f"\n请求级违约: {nv}/{args.seeds} seeds (delta_req={DELTA_REQ}; 范围:单文本/64分散query位置/全层全头/8bit档)")
    meta = {"model": args.model, "S": S, "NQ": NQ, "qpos": "linspace(64,S-1,64)", "seeds": args.seeds,
            "delta_req": DELTA_REQ, "ln_loc": ln_loc, "m_pairs": M_PAIRS, "bits": BITS8,
            "paging": {str(k): v for k, v in paging.items()}, "bytes": bill, "req_viol": nv}
    json.dump(meta, open(os.path.join(OUT, f"p13_2_{os.path.basename(args.model)}_{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
