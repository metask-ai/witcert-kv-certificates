"""P21(M3验收#9 + SOTA同框架对标):四联报=覆盖率+回退率+吞吐+物理显存。

对标方案(全部同 Triton 框架、同数据、同 tile 参数,公平):
  fp16            : 未压缩基线
  RTN-INT8        : per-block 对称 RTN(KVQuant/KIVI 家族的基础形态,无证书)
  RTN-INT4        : per-block 对称 RTN 4bit(无证书)
  WitCert-INT8    : 抖动 INT8 + 离群对 + 运行时 subG 证书(本工作)
四轴:
  覆盖率  = 证书 <= tau 的 (query,step) 比例(仅 WitCert 有;基线无证书,记 n/a)
  回退率  = KV-head 粒度 any-of-G 失败率(仅 WitCert)
  吞吐    = kernel 时延(decode 形态,S 扫描)
  物理显存 = 每 token 每 KV-head 字节(含全部元数据)
另报质量代理:注意力输出相对误差 ‖Δy‖/‖y‖(所有方案可比,回答"无证书方案的实际误差")
python p21_quad_report.py [--S 32768]
"""
import argparse, json, math, os, sys
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton
from kernels.witcert_attn_tiled import attn_tiled

OUT = os.path.join(os.path.dirname(__file__), "out")
D = 128
BLK = 256
TAU = 0.2
G_GQA = 6


@triton.jit
def attn_fp16_t(Q_ptr, K_ptr, O_ptr, S, n_q, sm_scale,
                D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M); mmask = offs_m < n_q
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.).to(tl.float32)
    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32); l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for nb in range(0, tl.cdiv(S, BLOCK_N)):
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N); nmask = offs_n < S
        k = tl.load(K_ptr + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.).to(tl.float32)
        s = tl.where(nmask[None, :], tl.dot(q, tl.trans(k)) * sm_scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1)); alpha = tl.exp(m_i - m_new); p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, k); m_i = m_new
    tl.store(O_ptr + offs_m[:, None] * D + offs_d[None, :], acc / l_i[:, None], mask=mmask[:, None])


@triton.jit
def attn_rtn_t(Q_ptr, QI_ptr, SC_ptr, O_ptr, S, n_q, sm_scale,
               D: tl.constexpr, BLK_C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """RTN 反量化 attention(无 dither、无证书):KVQuant/KIVI 基础形态。"""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M); mmask = offs_m < n_q
    offs_d = tl.arange(0, D)
    q = tl.load(Q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.).to(tl.float32)
    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32); l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for nb in range(0, tl.cdiv(S, BLOCK_N)):
        offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N); nmask = offs_n < S
        blk_id = offs_n // BLK_C
        qi = tl.load(QI_ptr + offs_n[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0).to(tl.float32)
        sc = tl.load(SC_ptr + blk_id[:, None] * D + offs_d[None, :], mask=nmask[:, None], other=0.).to(tl.float32)
        k = qi * sc
        s = tl.where(nmask[None, :], tl.dot(q, tl.trans(k)) * sm_scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1)); alpha = tl.exp(m_i - m_new); p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p, k); m_i = m_new
    tl.store(O_ptr + offs_m[:, None] * D + offs_d[None, :], acc / l_i[:, None], mask=mmask[:, None])


def bench(fn, it=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(True); b = torch.cuda.Event(True); a.record()
    for _ in range(it):
        fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def rtn_quant(K, bits, blk=BLK):
    S, Dd = K.shape
    nb = S // blk
    qm = 2 ** (bits - 1) - 1
    Kb = K.view(nb, blk, Dd)
    sc = (Kb.abs().amax(1) / qm).clamp_min(1e-8).half().float()
    qi = (Kb / sc[:, None, :]).round().clamp(-qm, qm)
    return qi.reshape(S, Dd).to(torch.int8), sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--nq", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, NQ = args.S, args.nq
    nb = S // BLK
    BM, BN = 16, 32
    torch.manual_seed(0)
    K = (torch.randn(S, D, device="cuda") * 2).contiguous()
    Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()
    Kh = K.half()
    O = torch.empty(NQ, D, device="cuda")
    C = torch.empty(NQ, device="cuda")
    DL = 1e-2 / (28 * 28 * S)
    lnf = math.log(2 * S / DL)

    # 各方案数据
    qi8, sc8 = rtn_quant(K, 8)
    qi4, sc4 = rtn_quant(K, 4)
    wq, wsc_h, woi, wov = quant_triton(K, 424242, 5, 3, 0xABCD1234)
    wsc = wsc_h.float().contiguous()
    VM = torch.ones(nb, D, device="cuda")
    for b in range(nb):
        VM[b, woi[b].long()] = 0.0

    # 精确输出(质量代理基准)
    p_ex = (Q @ K.T / math.sqrt(D)).softmax(-1)
    y_ex = p_ex @ K

    def rel_err(Khat):
        p = (Q @ Khat.T / math.sqrt(D)).softmax(-1)
        y = p @ Khat
        return float(((y - y_ex).norm(dim=-1) / y_ex.norm(dim=-1)).mean())

    from kernels.witcert_quant import dequant_reference
    K_w = dequant_reference(wq, wsc_h, woi, wov, 424242, 5, 3, 0xABCD1234)
    errs = {"fp16": rel_err(Kh.float()),
            "RTN-INT8": rel_err((qi8.float().view(nb, BLK, D) * sc8[:, None, :]).view(S, D)),
            "RTN-INT4": rel_err((qi4.float().view(nb, BLK, D) * sc4[:, None, :]).view(S, D)),
            "WitCert-INT8": rel_err(K_w)}

    # 吞吐
    t_fp16 = bench(lambda: attn_fp16_t[(1,)](Q, Kh, O, S, NQ, 1 / math.sqrt(D), D=D, BLOCK_M=BM, BLOCK_N=BN,
                                             num_stages=1, num_warps=4))
    t_r8 = bench(lambda: attn_rtn_t[(1,)](Q, qi8, sc8, O, S, NQ, 1 / math.sqrt(D), D=D, BLK_C=BLK,
                                          BLOCK_M=BM, BLOCK_N=BN, num_stages=1, num_warps=4))
    t_r4 = bench(lambda: attn_rtn_t[(1,)](Q, qi4, sc4, O, S, NQ, 1 / math.sqrt(D), D=D, BLK_C=BLK,
                                          BLOCK_M=BM, BLOCK_N=BN, num_stages=1, num_warps=4))
    t_w = bench(lambda: attn_tiled(Q, wq, wsc, VM, woi, wov, DL,
                                   424242, 5, 3, 0xABCD1234, blk=BLK, block_m=BM, block_n=BN))

    # 覆盖率/回退率(WitCert)
    _, C = attn_tiled(Q, wq, wsc, VM, woi, wov, DL, 424242, 5, 3, 0xABCD1234,
                      blk=BLK, block_m=BM, block_n=BN)
    torch.cuda.synchronize()
    cov = float((C <= TAU).float().mean())
    grp = (C <= TAU).view(-1, 1).squeeze(-1)
    n_grp = NQ // G_GQA
    fb = float(1 - (grp[:n_grp * G_GQA].view(n_grp, G_GQA).all(1)).float().mean()) if n_grp else float("nan")

    # 物理显存(每token每KV-head字节)
    M = woi.shape[1] // 2
    bytes_map = {
        "fp16": D * 2,
        "RTN-INT8": D * 1 + D * 2 / BLK,
        "RTN-INT4": D * 0.5 + D * 2 / BLK,
        "WitCert-INT8": D * 1 + D * 2 / BLK + (2 * M * 2) / BLK + 2 * M * 2 + 8 / BLK,
    }
    lat = {"fp16": t_fp16, "RTN-INT8": t_r8, "RTN-INT4": t_r4, "WitCert-INT8": t_w}
    print(f"=== 四联报[修复版kernel](S={S}, nq={NQ}, tau={TAU}, δ_req=1e-2, 同Triton框架) ===")
    print(f"{'方案':<14} {'覆盖率':>8} {'回退率':>8} {'时延ms':>8} {'vs fp16':>8} {'B/tok/head':>11} {'省%':>6} {'相对误差':>9}")
    for k in ("fp16", "RTN-INT8", "RTN-INT4", "WitCert-INT8"):
        c = f"{cov:.3f}" if k == "WitCert-INT8" else "n/a"
        f_ = f"{fb:.3f}" if k == "WitCert-INT8" else "n/a"
        save = (1 - bytes_map[k] / (D * 2)) * 100
        print(f"{k:<14} {c:>8} {f_:>8} {lat[k]:8.3f} {lat[k]/t_fp16:7.2f}x {bytes_map[k]:11.2f} {save:5.1f}% {errs[k]:9.2e}")
    json.dump({"S": S, "nq": NQ, "tau": TAU, "coverage_witcert": cov, "fallback_witcert": fb,
               "latency_ms": lat, "bytes_per_tok_head": bytes_map, "rel_err": errs},
              open(os.path.join(OUT, f"p21_quad_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
