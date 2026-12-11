"""P27:块级选择性换页 —— 把整头换页(17.5 MB/步)降为按需换块。

洞察:证书 A = Σ_t p̃_t e^{u_t} 是**可分解**的。超阈时不必换回整个头的 fp16,
只需按"块对 A 的贡献"降序换回若干块(换回后该块 u=0 ⟹ e^{u}=1),
直到 A 落回阈值。这与 Runtime-Certified 的 block 级精度提升同构,但由**我们的证书**驱动。

本实验实测:达到同一 τ 所需的换页块数与流量,对比整头换页。
python p27_block_pagein.py [--S 32768] [--tau 0.2]
"""
import argparse, json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton, dequant_reference

OUT = os.path.join(os.path.dirname(__file__), "out")
BLK = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--tau", type=float, default=0.2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, D, H, T, TAU = args.S, args.D, args.heads, args.steps, args.tau
    nb = S // BLK
    torch.manual_seed(0)
    DL = 1e-2 / (28 * 28 * S)
    lnf = math.log(2 * S / DL)

    tot, fb_cases, blocks_needed, full_traffic, blk_traffic = 0, 0, [], 0, 0
    for h in range(H):
        K = (torch.randn(S, D, device="cuda") * 2).contiguous()
        qi, sc, oi, ov = quant_triton(K, 424242, 5, h, 0xABCD1234)
        Khat = dequant_reference(qi, sc, oi, ov, 424242, 5, h, 0xABCD1234)
        var = (sc.float() ** 2 / 12.0)
        for b in range(nb):
            var[b, oi[b].long()] = 0.0
        for step in range(T // H if T >= H else 1):
            Q = (torch.randn(1, D, device="cuda") * 1.5).contiguous()
            tot += 1
            pq = (Q @ Khat.T / math.sqrt(D)).softmax(-1)[0]         # [S]
            # 逐块:σ²_b(与 token 无关)与该块的 p̃ 质量
            sig2_b = (Q[0] ** 2 * var).sum(-1) / D                   # [nb]
            u_b = (2 * sig2_b * lnf).sqrt()
            mass_b = pq.view(nb, BLK).sum(-1)                        # [nb]
            A = float((mass_b * u_b.exp().clamp(max=1e30)).sum())
            cert = min(0.5 * (A * A - 1), 1.0)
            if cert <= TAU:
                continue
            fb_cases += 1
            full_traffic += S * D * 2
            # 按"换回该块能减少多少 A"降序:Δ_b = mass_b·(e^{u_b} − 1)
            gain = mass_b * (u_b.exp() - 1)
            order = torch.argsort(gain, descending=True)
            # Keep the selection order. Check each repair with its new weights.
            logits = (Q @ Khat.T)[0] / math.sqrt(D)
            radius_factor = u_b.exp()
            for k, idx in enumerate(order.tolist(), start=1):
                block = slice(idx * BLK, (idx + 1) * BLK)
                logits[block] = (Q @ K[block].T)[0] / math.sqrt(D)
                radius_factor[idx] = 1
                mass_b = logits.softmax(-1).view(nb, BLK).sum(-1)
                A_cur = float((mass_b * radius_factor).sum())
                if 0.5 * (A_cur * A_cur - 1) <= TAU:
                    break
            blocks_needed.append(k)
            blk_traffic += k * BLK * D * 2
        del K, qi, sc, oi, ov, Khat, var
        torch.cuda.empty_cache()

    import statistics as st
    print(f"=== P27 块级选择性换页(S={S}, {H} 头, τ={TAU}, 共 {tot} 次 head-step) ===")
    print(f"超阈次数: {fb_cases}/{tot} = {fb_cases/max(tot,1):.3f}")
    if blocks_needed:
        print(f"达到 τ 所需块数: 中位 {st.median(blocks_needed):.0f} / {nb} 块 "
              f"({st.median(blocks_needed)/nb*100:.1f}%),最大 {max(blocks_needed)}")
        print(f"换页流量对比:")
        print(f"  整头换页: {full_traffic/1024/1024:.1f} MB")
        print(f"  块级换页: {blk_traffic/1024/1024:.1f} MB  → **降低 {full_traffic/max(blk_traffic,1):.1f}×**")
        print(f"  每次超阈平均: 整头 {full_traffic/fb_cases/1024/1024:.2f} MB "
              f"vs 块级 {blk_traffic/fb_cases/1024/1024:.3f} MB")
    json.dump({"S": S, "heads": H, "tau": TAU, "total": tot, "fb_cases": fb_cases,
               "blocks_needed_median": st.median(blocks_needed) if blocks_needed else None,
               "nb": nb, "full_traffic_mb": full_traffic/1024/1024,
               "block_traffic_mb": blk_traffic/1024/1024,
               "reduction": full_traffic/max(blk_traffic,1)},
              open(os.path.join(OUT, f"p27_blockpagein_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
