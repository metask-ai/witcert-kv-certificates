"""P20(M3验收#3/#7):CUDA graph 下的证书 kernel 覆盖与 seed 可复现性。
验证四点:
  G1 kernel 可被 CUDA graph 捕获并回放(证书路径不含 host 同步)
  G2 graph 回放的输出/证书与 eager 逐元素一致
  G3 seed 可复现:同 (seed, token 偏移) 在 graph 内外、不同回放次序下产出相同 dither
  G4 decode 循环下证书随 KV 长度增长的行为(每步都有证书,非只在 prefill)
python p20_graph_cert.py
"""
import json, math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kernels.witcert_attn_tiled import attn_tiled, witcert_attn_tiled
from kernels.witcert_quant import quant_triton

OUT = os.path.join(os.path.dirname(__file__), "out")
D = 128
BLK = 256


def main():
    os.makedirs(OUT, exist_ok=True)
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    S = 8192
    nb = S // BLK
    # 真实量化数据(而非随机scale):K~N(0,2),经写入kernel量化
    K_true = (torch.randn(S, D, device="cuda") * 2).contiguous()
    QI, SC_h, OI, OV = quant_triton(K_true, 424242, 5, 3, 0xABCD1234)
    SC = SC_h.float().contiguous()
    VM = torch.ones(nb, D, device="cuda")
    for b in range(nb):
        VM[b, OI[b].long()] = 0.0                      # 离群通道不入证书方差
    DL = 1e-2 / (28 * 28 * S)
    ln_f = math.log(2 * S / DL)
    SEED = 20260727
    BM, BN = 16, 32

    # 静态输入(graph 要求固定地址)
    Q_static = torch.randn(BM, D, device="cuda")
    O_static = torch.empty(BM, D, device="cuda")
    C_static = torch.empty(BM, device="cuda")

    def launch():
        witcert_attn_tiled[(1,)](
            Q_static, QI, SC, VM, O_static, C_static,
            S, BM, 1.0 / math.sqrt(D), ln_f, SEED, 1,
            D=D, BLK=BLK, BLOCK_M=BM, BLOCK_N=BN, num_stages=1, num_warps=4)

    # eager 参照
    launch(); torch.cuda.synchronize()
    o_eager = O_static.clone(); c_eager = C_static.clone()

    # G1 捕获
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            launch()
    torch.cuda.current_stream().wait_stream(s)
    O_static.zero_(); C_static.zero_()
    with torch.cuda.graph(g):
        launch()
    print("G1 CUDA graph 捕获成功(证书路径无 host 同步)")

    # G2 回放一致性
    O_static.zero_(); C_static.zero_()
    g.replay(); torch.cuda.synchronize()
    do = (O_static - o_eager).abs().max().item()
    dc = (C_static - c_eager).abs().max().item()
    print(f"G2 graph回放 vs eager: max|Δo|={do:.3e} max|Δcert|={dc:.3e}")
    assert do == 0.0 and dc == 0.0, "graph回放与eager不一致"

    # G3 seed 可复现:多次回放(不同次序/交错 eager)结果不变
    reps = []
    for i in range(5):
        if i % 2 == 0:
            launch(); torch.cuda.synchronize()      # 交错 eager 调用
        O_static.zero_(); C_static.zero_()
        g.replay(); torch.cuda.synchronize()
        reps.append((O_static.clone(), C_static.clone()))
    same = all(torch.equal(reps[0][0], r[0]) and torch.equal(reps[0][1], r[1]) for r in reps)
    print(f"G3 5次回放(交错eager)完全一致: {same}")
    assert same

    # G4 decode 循环:KV 长度增长,每步都有证书(graph 按长度分档,这里逐档捕获)
    prof = []
    for S_i in (1024, 2048, 4096, 8192):
        nb_i = S_i // BLK
        C_i = torch.empty(BM, device="cuda")
        O_i = torch.empty(BM, D, device="cuda")
        ln_i = math.log(2 * S_i / (1e-2 / (28 * 28 * S_i)))
        def launch_i():
            witcert_attn_tiled[(1,)](
                Q_static, QI[:S_i], SC[:nb_i], VM[:nb_i], O_i, C_i,
                S_i, BM, 1.0 / math.sqrt(D), ln_i, SEED, 1,
                D=D, BLK=BLK, BLOCK_M=BM, BLOCK_N=BN, num_stages=1, num_warps=4)
        launch_i(); torch.cuda.synchronize()
        gi = torch.cuda.CUDAGraph()
        si = torch.cuda.Stream(); si.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(si):
            launch_i()
        torch.cuda.current_stream().wait_stream(si)
        with torch.cuda.graph(gi):
            launch_i()
        gi.replay(); torch.cuda.synchronize()
        prof.append({"S": S_i, "cert_median": float(C_i.median()), "cert_max": float(C_i.max())})
        print(f"G4 S={S_i:5d}: graph内证书 中位={C_i.median():.4f} 最大={C_i.max():.4f}")

    json.dump({"graph_capture": True, "replay_exact": do == 0.0 and dc == 0.0,
               "reproducible_replays": bool(same), "decode_profile": prof},
              open(os.path.join(OUT, "p20_graph_cert.json"), "w"), indent=1)
    print("ALL GRAPH TESTS PASSED")


if __name__ == "__main__":
    main()
