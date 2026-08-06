"""P31:离群预算扫描(**实机 kernel**),定位零回退操作点。

P29 是离线 torch 口径;本实验用生产 kernel(witcert_attn_tiled)在同一 S/τ 下重测,
四轴齐出:字节/节省率/覆盖率/时延。与 P29 的差异(如 m=4 覆盖率)源于 kernel 与离线
参考的 tile 化与 fp32 累加路径不同,两者都记录,不互相覆盖。

python p31_outlier_budget_kernel.py [--S 32768] [--nq 24]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton
from kernels.witcert_attn_tiled import attn_tiled

OUT = os.path.join(os.path.dirname(__file__), "out")
D, BLK, TAU = 128, 256, 0.2


def bench(fn, it=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(True); b = torch.cuda.Event(True); a.record()
    for _ in range(it):
        fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--nq", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, NQ, nb = args.S, args.nq, args.S // BLK
    torch.manual_seed(args.seed)
    K = (torch.randn(S, D, device="cuda") * 2).contiguous()
    Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()
    DL = 1e-2 / (28 * 28 * S)
    rows = []
    for m in (4, 8, 16):
        wq, wsc_h, woi, wov = quant_triton(K, 424242, 5, 3, 0xABCD1234, m_pairs=m)
        wsc = wsc_h.float().contiguous()
        VM = torch.ones(nb, D, device="cuda")
        for b in range(nb):
            VM[b, woi[b].long()] = 0.0
        _, C = attn_tiled(Q, wq, wsc, VM, woi, wov, DL, 424242, 5, 3, 0xABCD1234,
                          blk=BLK, block_m=16, block_n=32)
        torch.cuda.synchronize()
        t = bench(lambda: attn_tiled(Q, wq, wsc, VM, woi, wov, DL, 424242, 5, 3,
                                     0xABCD1234, blk=BLK, block_m=16, block_n=32))
        cov = float((C <= TAU).float().mean())
        byt = D * 1 + D * 2 / BLK + (2 * m * 2) / BLK + 2 * m * 2 + 8 / BLK
        rows.append({"m_pairs": m, "bytes_per_tok_head": byt,
                     "saving_pct": (1 - byt / (D * 2)) * 100, "coverage": cov,
                     "cert_median": float(C.median()), "cert_max": float(C.max()),
                     "latency_ms": t, "needs_fallback": cov < 1.0})
    print(f"=== P31 离群预算扫描(实机 kernel, S={S}, nq={NQ}, τ={TAU}, δ_req=1e-2) ===")
    print(f"{'m':>3} {'B/tok/head':>11} {'省%':>7} {'覆盖率':>8} {'证书中位':>10} "
          f"{'证书max':>10} {'时延ms':>8}  需fallback")
    for r in rows:
        print(f"{r['m_pairs']:3d} {r['bytes_per_tok_head']:11.1f} {r['saving_pct']:6.1f}% "
              f"{r['coverage']:8.3f} {r['cert_median']:10.4f} {r['cert_max']:10.4f} "
              f"{r['latency_ms']:8.3f}  {'是' if r['needs_fallback'] else '否'}")
    json.dump({"S": S, "nq": NQ, "tau": TAU, "delta_req": 1e-2, "rows": rows},
              open(os.path.join(OUT, f"p31_outlier_budget_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
