"""P26:证书驱动的 fallback 实机验证 —— 把"观测"升级为"控制"。

架构 B(分层 cache,同 Runtime-Certified):
  GPU 常驻 packed(int8+元数据);CPU pinned 保留 fp16 原件。
  每 (KV头, 解码步) 算证书:
     cert <= tau  → 用 packed 结果(快路径)
     cert >  tau  → 换页 fp16 原件重算该头(慢路径,保证精确)
本实验实测:回退率、PCIe 换页流量、端到端时延、以及**回退后的误差是否真的归零**。

python p26_fallback.py [--S 32768] [--tau 0.2]
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_quant import quant_triton, dequant_reference
from kernels.witcert_attn_tiled import attn_tiled
from kernels.packed_cache import PackedKVCache

OUT = os.path.join(os.path.dirname(__file__), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=32768)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--heads", type=int, default=8, help="模拟的 KV 头数")
    ap.add_argument("--steps", type=int, default=32, help="解码步数")
    ap.add_argument("--tau", type=float, default=0.2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    S, D, H, T, TAU = args.S, args.D, args.heads, args.steps, args.tau
    torch.manual_seed(0)
    DL = 1e-2 / (28 * 28 * S)

    # 建立分层 cache:GPU packed + CPU pinned fp16 原件
    caches, cpu_backing, vms = [], [], []
    K_true = []
    for h in range(H):
        K = (torch.randn(S, D, device="cuda") * 2).contiguous()
        K_true.append(K)
        qi, sc, oi, ov = quant_triton(K, 424242, 5, h, 0xABCD1234)
        c = PackedKVCache(S, D)
        c.fill_from(qi, sc, oi, ov, 0xABCD1234)
        caches.append(c)
        cpu_backing.append(K.half().cpu().pin_memory())        # Tier-2:CPU pinned fp16
        nb = S // 256
        vm = torch.ones(nb, D, device="cuda")
        for b in range(nb):
            vm[b, oi[b].long()] = 0.0
        vms.append(vm)
    gpu_bytes = sum(c.bytes_used() for c in caches)
    cpu_bytes = sum(x.numel() * x.element_size() for x in cpu_backing)
    fp16_gpu = H * S * D * 2
    print(f"=== P26 证书驱动 fallback(S={S}, {H} 头, {T} 步, τ={TAU}) ===")
    print(f"GPU 常驻: packed {gpu_bytes/1024/1024:.1f} MB  vs  fp16 {fp16_gpu/1024/1024:.1f} MB "
          f"→ 节省 {(1-gpu_bytes/fp16_gpu)*100:.1f}%")
    print(f"CPU backing(Tier-2): {cpu_bytes/1024/1024:.1f} MB(fp16 原件,仅回退时换页)")

    # 解码循环
    n_fb, n_tot, pagein_bytes = 0, 0, 0
    err_fast, err_fb_before, err_fb_after = [], [], []
    t0 = time.time()
    for step in range(T):
        Q = (torch.randn(1, D, device="cuda") * 1.5).contiguous()
        for h in range(H):
            c = caches[h]
            o, cert = attn_tiled(Q, c.payload, c.scales.float(), vms[h],
                                 c.out_idx, c.out_val, DL, 424242, 5, h, c.seed,
                                 block_m=16, block_n=32)
            n_tot += 1
            # 精确参考
            p_ex = (Q @ K_true[h].T / math.sqrt(D)).softmax(-1)
            y_ex = p_ex @ K_true[h]
            rel = float(((o - y_ex).norm(dim=-1) / y_ex.norm(dim=-1)).mean())
            if float(cert[0]) > TAU:
                n_fb += 1
                err_fb_before.append(rel)
                # 换页:CPU fp16 → GPU,精确重算
                Kfp = cpu_backing[h].to("cuda", non_blocking=True).float()
                pagein_bytes += cpu_backing[h].numel() * 2
                p2 = (Q @ Kfp.T / math.sqrt(D)).softmax(-1)
                o2 = p2 @ Kfp
                err_fb_after.append(float(((o2 - y_ex).norm(dim=-1) / y_ex.norm(dim=-1)).mean()))
                del Kfp
            else:
                err_fast.append(rel)
    torch.cuda.synchronize()
    dt = time.time() - t0

    import statistics as st
    fb_rate = n_fb / n_tot
    print(f"\n回退统计:{n_fb}/{n_tot} = {fb_rate:.3f}")
    print(f"  快路径(证书通过)相对误差: 均值 {st.mean(err_fast) if err_fast else float('nan'):.3e}, "
          f"最大 {max(err_fast) if err_fast else float('nan'):.3e}")
    if err_fb_before:
        print(f"  回退前(压缩)误差: 均值 {st.mean(err_fb_before):.3e}")
        print(f"  回退后(fp16)误差: 均值 {st.mean(err_fb_after):.3e}  ← 应接近 0(精确重算)")
    print(f"换页流量: {pagein_bytes/1024/1024:.1f} MB / {T} 步 = "
          f"{pagein_bytes/1024/1024/T:.2f} MB/步")
    print(f"端到端(含换页): {dt:.2f}s,{dt/T*1000:.1f} ms/步")
    # 有效位宽(回退步按 fp16 计)
    comp_bits = gpu_bytes * 8 / (H * S * D)
    eff = fb_rate * 16 + (1 - fb_rate) * comp_bits
    print(f"\n门控有效位宽: {eff:.2f} bits/dim(快路径 {comp_bits:.2f} × {1-fb_rate:.3f} + "
          f"fp16 16 × {fb_rate:.3f})→ 相对 fp16 节省 {(1-eff/16)*100:.1f}%")
    json.dump({"S": S, "heads": H, "steps": T, "tau": TAU,
               "gpu_packed_mb": gpu_bytes/1024/1024, "gpu_fp16_mb": fp16_gpu/1024/1024,
               "cpu_backing_mb": cpu_bytes/1024/1024, "fallback_rate": fb_rate,
               "err_fast_mean": st.mean(err_fast) if err_fast else None,
               "err_fb_before": st.mean(err_fb_before) if err_fb_before else None,
               "err_fb_after": st.mean(err_fb_after) if err_fb_after else None,
               "pagein_mb_per_step": pagein_bytes/1024/1024/T,
               "ms_per_step": dt/T*1000, "effective_bits": eff},
              open(os.path.join(OUT, f"p26_fallback_S{S}.json"), "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    main()
