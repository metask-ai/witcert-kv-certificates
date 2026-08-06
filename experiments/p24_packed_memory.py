"""P24:packed cache 真实显存实测 —— 把"模拟量化质量"升级为真实系统节省。

回答红队问题:"评测把低比特反量化后放回 bf16 张量,运行时真实显存节省为零"。
本实验用真实 packed 存储(int8 payload + fp16 scale + int16 索引 + fp16 离群),
以 torch.cuda.memory_allocated 实测,并跑通"packed → attention kernel → 证书"全链路。

python p24_packed_memory.py [--S 32768]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton
from kernels.witcert_attn_tiled import attn_tiled
from kernels.packed_cache import PackedKVCache, measure_real_gpu_memory

OUT = os.path.join(os.path.dirname(__file__), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--nq", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, D, NQ = args.S, args.D, args.nq
    torch.manual_seed(0)

    print(f"=== P24 真实显存实测(S={S}, D={D},单 KV 头) ===")
    m_fp16 = measure_real_gpu_memory(S, D, "fp16")
    m_sim = measure_real_gpu_memory(S, D, "sim")
    m_packed = measure_real_gpu_memory(S, D, "packed")
    print(f"{'方案':<28} {'实测字节':>12} {'B/tok/head':>11} {'vs fp16':>9}")
    print(f"{'fp16 基线':<28} {m_fp16:12,} {m_fp16/S:11.2f} {'—':>9}")
    print(f"{'模拟口径(反量化回 bf16)':<28} {m_sim:12,} {m_sim/S:11.2f} {(1-m_sim/m_fp16)*100:8.1f}%")
    print(f"{'packed(真实存储)':<28} {m_packed:12,} {m_packed/S:11.2f} {(1-m_packed/m_fp16)*100:8.1f}%")

    # 全链路:量化 → packed → attention kernel + 证书
    K = (torch.randn(S, D, device="cuda") * 2).contiguous()
    Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()
    REQ, LAYER, HEAD, SEED = 424242, 5, 3, 0xABCD1234
    qi, sc, oi, ov = quant_triton(K, REQ, LAYER, HEAD, SEED)
    cache = PackedKVCache(S, D)
    cache.fill_from(qi, sc, oi, ov, SEED)
    nb = S // 256
    VM = torch.ones(nb, D, device="cuda")
    for b in range(nb):
        VM[b, cache.out_idx[b].long()] = 0.0
    DL = 1e-2 / (28 * 28 * S)
    o, cert = attn_tiled(Q, cache.payload, cache.scales.float(), VM,
                         cache.out_idx, cache.out_val, DL, REQ, LAYER, HEAD, cache.seed)
    torch.cuda.synchronize()
    print(f"\n全链路验证:packed → attention kernel → 证书")
    print(f"  证书中位 {float(cert.median()):.4f},最大 {float(cert.max()):.4f}")
    print(f"  τ=0.2 覆盖率 {float((cert <= 0.2).float().mean()):.3f}")

    # 与 fp16 精确输出对比(质量)
    from kernels.witcert_quant import dequant_reference
    Kh = dequant_reference(qi, sc, oi, ov, REQ, LAYER, HEAD, SEED)
    p_ex = (Q @ K.T / math.sqrt(D)).softmax(-1)
    y_ex = p_ex @ K
    rel = float(((o - y_ex).norm(dim=-1) / y_ex.norm(dim=-1)).mean())
    print(f"  相对输出误差(vs 未压缩) {rel:.3e}")

    # 长上下文外推
    print(f"\n不同上下文长度的真实 packed 节省(单 KV 头):")
    rows = []
    for s in (8192, 32768, 131072):
        c = PackedKVCache(s, D)
        b = c.bytes_used()
        f = PackedKVCache.fp16_bytes(s, D)
        rows.append({"S": s, "packed": b, "fp16": f, "saving_pct": (1 - b / f) * 100})
        print(f"  S={s:7d}: packed {b/1024/1024:7.2f} MB vs fp16 {f/1024/1024:7.2f} MB "
              f"→ 节省 {(1-b/f)*100:5.1f}%")
        del c
        torch.cuda.empty_cache()

    json.dump({"S": S, "D": D, "measured_bytes": {"fp16": m_fp16, "sim": m_sim, "packed": m_packed},
               "cert_median": float(cert.median()), "coverage_tau02": float((cert <= 0.2).float().mean()),
               "rel_err": rel, "by_length": rows},
              open(os.path.join(OUT, f"p24_packed_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
