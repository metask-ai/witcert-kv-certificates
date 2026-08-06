"""P19(M3验收#5/#8/#9):kernel 性能与开销分列 + 物理字节账。
分列四条:
  A fp16 baseline attention(Triton,同结构无量化)
  B INT8+dither反量化 attention(无证书)
  C INT8+dither+证书累加器(完整WitCert)
  D 证书-only增量 = C − B;PRNG增量 = B − B_nodither(dither关闭版)
物理字节账:int8 payload + fp16 scale/blk + 离群(idx int16 + val fp16) + seed,精确到字节。
python p19_kernel_bench.py [--S 8192] [--iters 50]
"""
import argparse, json, math, os, sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton
from kernels.witcert_attn import attn_with_cert, witcert_attn_kernel

OUT = os.path.join(os.path.dirname(__file__), "out")
MASK32 = 0xFFFFFFFF


@triton.jit
def attn_fp16_kernel(Q_ptr, K_ptr, O_ptr, S, n_q, sm_scale,
                     D: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= n_q:
        return
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + pid * D + offs_d).to(tl.float32)
    m_i = -float("inf"); l_i = 0.0
    acc = tl.zeros((D,), tl.float32)
    for nb in range(0, tl.cdiv(S, BLOCK_N)):
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = offs_n < S
        k = tl.load(K_ptr + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)
        s_ij = tl.where(nmask, tl.sum(q[None, :] * k, 1) * sm_scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s_ij, 0))
        alpha = tl.exp(m_i - m_new); p = tl.exp(s_ij - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * k, 0)
        m_i = m_new
    tl.store(O_ptr + pid * D + offs_d, acc / l_i)


@triton.jit
def attn_int8_nocert_kernel(Q_ptr, QI_ptr, SC_ptr, O_ptr, S, n_q, sm_scale, use_dither,
                            request_lo, request_hi, layer_id, kv_head, seed_lo, seed_hi,
                            D: tl.constexpr, BLK: tl.constexpr, BLOCK_N: tl.constexpr):
    TL_M0: tl.constexpr = 0xD2511F53
    TL_M1: tl.constexpr = 0xCD9E8D57
    TL_W0: tl.constexpr = 0x9E3779B9
    TL_W1: tl.constexpr = 0xBB67AE85
    MK: tl.constexpr = 0xFFFFFFFF
    pid = tl.program_id(0)
    if pid >= n_q:
        return
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + pid * D + offs_d).to(tl.float32)
    m_i = -float("inf"); l_i = 0.0
    acc = tl.zeros((D,), tl.float32)
    for nb in range(0, tl.cdiv(S, BLOCK_N)):
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = offs_n < S
        blk_id = offs_n // BLK
        qi = tl.load(QI_ptr + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0).to(tl.float32)
        sc = tl.load(SC_ptr + blk_id[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=1.0).to(tl.float32)
        u = tl.zeros((BLOCK_N, D), tl.float32)
        if use_dither == 1:
            zero = tl.zeros((BLOCK_N, D), tl.int64)
            c0 = zero + offs_n[:, None].to(tl.int64)
            c1 = zero + offs_d[None, :].to(tl.int64) + (kv_head * 1048576)
            c2 = zero + request_lo
            c3 = zero + (layer_id + request_hi * 65536)
            k0 = zero + seed_lo; k1 = zero + seed_hi
            for _ in tl.static_range(10):
                a0 = tl.zeros_like(c0) + TL_M0
                a1 = tl.zeros_like(c2) + TL_M1
                bl0 = c0 & 0xFFFF; bh0 = c0 >> 16
                p10 = a0 * bl0; p20 = a0 * bh0
                lf0 = p10 + ((p20 & 0xFFFF) << 16)
                hi0 = ((lf0 >> 32) + (p20 >> 16)) & MK; lo0 = lf0 & MK
                bl1 = c2 & 0xFFFF; bh1 = c2 >> 16
                p11 = a1 * bl1; p21 = a1 * bh1
                lf1 = p11 + ((p21 & 0xFFFF) << 16)
                hi1 = ((lf1 >> 32) + (p21 >> 16)) & MK; lo1 = lf1 & MK
                nc0 = (hi1 ^ c1 ^ k0) & MK; nc2 = (hi0 ^ c3 ^ k1) & MK
                c0, c1, c2, c3 = nc0, lo1, nc2, lo0
                k0 = (k0 + TL_W0) & MK; k1 = (k1 + TL_W1) & MK
            u = (c0.to(tl.float64) * (2.0 ** -32) - 0.5).to(tl.float32)
        k = (qi - u) * sc
        s_ij = tl.where(nmask, tl.sum(q[None, :] * k, 1) * sm_scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s_ij, 0))
        alpha = tl.exp(m_i - m_new); p = tl.exp(s_ij - m_new)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * k, 0)
        m_i = m_new
    tl.store(O_ptr + pid * D + offs_d, acc / l_i)


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(True); en = torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--nq", type=int, default=64)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, D, NQ = args.S, args.D, args.nq
    REQ, LAYER, HEAD, SEED = 424242, 5, 3, 0x1234ABCD5678
    DELTA_LOC = 1e-2 / (28 * 28 * S)
    K = (torch.randn(S, D, device="cuda") * 2).contiguous()
    Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()
    q_int, sc, oi, ov = quant_triton(K, REQ, LAYER, HEAD, SEED)
    o = torch.empty(NQ, D, device="cuda")
    scf = sc.float().contiguous()
    BN = 64

    tA = bench(lambda: attn_fp16_kernel[(NQ,)](Q, K, o, S, NQ, 1/math.sqrt(D), D=D, BLOCK_N=BN), args.iters)
    tB0 = bench(lambda: attn_int8_nocert_kernel[(NQ,)](
        Q, q_int, scf, o, S, NQ, 1/math.sqrt(D), 0,
        REQ & MASK32, (REQ >> 32) & MASK32, LAYER, HEAD, SEED & MASK32, (SEED >> 32) & MASK32,
        D=D, BLK=256, BLOCK_N=BN), args.iters)
    tB = bench(lambda: attn_int8_nocert_kernel[(NQ,)](
        Q, q_int, scf, o, S, NQ, 1/math.sqrt(D), 1,
        REQ & MASK32, (REQ >> 32) & MASK32, LAYER, HEAD, SEED & MASK32, (SEED >> 32) & MASK32,
        D=D, BLK=256, BLOCK_N=BN), args.iters)
    tC = bench(lambda: attn_with_cert(Q, q_int, sc, oi, ov, REQ, LAYER, HEAD, SEED, DELTA_LOC), args.iters)

    print(f"=== kernel 时延(S={S},nq={NQ},iters={args.iters}) ===")
    print(f"A fp16 attention          : {tA:.3f} ms")
    print(f"B0 int8无dither(反量化only): {tB0:.3f} ms  ({(tB0/tA-1)*100:+.1f}% vs A)")
    print(f"B  int8+dither重建         : {tB:.3f} ms  (PRNG增量 {(tB-tB0)/tA*100:+.1f}%)")
    print(f"C  完整WitCert(+证书+离群) : {tC:.3f} ms  (证书+离群增量 {(tC-tB)/tA*100:+.1f}%, 总计 {(tC/tA-1)*100:+.1f}%)")

    # 物理字节账(每 KV-head 每 token,含全部元数据)
    blk, M = 256, oi.shape[1] // 2
    payload = D * 1                                  # int8
    scale_b = (D * 2) / blk                          # fp16 scale per block 摊到token
    out_idx_b = (2 * M * 2) / blk                    # int16 索引 per block
    out_val_b = 2 * M * 2                            # fp16 离群值 per token
    seed_b = 8 / (blk * 1)                           # 每块一个seed(可全局共享,保守计)
    total = payload + scale_b + out_idx_b + out_val_b + seed_b
    print(f"\n=== 物理字节账(每token每KV-head,D={D}) ===")
    print(f"int8 payload {payload}B | scale {scale_b:.2f}B | 离群idx {out_idx_b:.2f}B | 离群val {out_val_b}B | seed {seed_b:.3f}B")
    print(f"合计 {total:.2f}B vs fp16 {D*2}B → 物理节省 {(1-total/(D*2))*100:.1f}%(K侧)")
    json.dump({"S": S, "D": D, "nq": NQ, "ms": {"A_fp16": tA, "B0_int8": tB0, "B_dither": tB, "C_full": tC},
               "bytes_per_token_per_head": {"payload": payload, "scale": scale_b, "out_idx": out_idx_b,
                                            "out_val": out_val_b, "seed": seed_b, "total": total,
                                            "fp16": D * 2, "saving_pct": (1 - total / (D * 2)) * 100}},
              open(os.path.join(OUT, f"p19_bench_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
