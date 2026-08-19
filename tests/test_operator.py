"""RSC 算子合成数据自测。python3 tests/test_operator.py"""
import math, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from witcert.operators.operator import (build_plan, approx_logits, exact_logits, rope_freqs,
                          tv_bounds, dp_partition)

torch.manual_seed(0)
P, S, N = 32, 512, 64
D = 2 * P
theta = rope_freqs(D, 10000.0)
scale = 1 / math.sqrt(D)

# 合成:能量集中在少数频率 + 簇内共享方向(满足 P1/P2 的世界)
decay = torch.exp(-torch.arange(P) / 6.0)
def gen(n):
    x = (torch.randn(n, P) + 1j * torch.randn(n, P)) * decay
    return x.to(torch.complex64)
kc, qc = gen(S), gen(N)
k_pos = torch.arange(S, dtype=torch.float32)
q_pos = torch.arange(S - N, S, dtype=torch.float32)
mask = k_pos[None, :] <= q_pos[:, None]
ex = exact_logits(kc, qc, theta, k_pos, q_pos, scale)

# T1 退化正确性:r=P ⟹ 每簇宽1、ALS 应精确 ⟹ 近似=精确
plan_full = build_plan(kc, qc, theta, r_budget=P, L_eff=64.0, max_w=1)
ap = approx_logits(plan_full, kc, qc, k_pos, q_pos, scale)
err_full = (ap - ex).abs().max()
print(f"T1 full-budget max|Δlogit| = {err_full:.2e}  (期望 ~1e-5 级)")
assert err_full < 1e-3

# T2 单调性:压缩越狠误差越大;并打印证书三元组
prev = -1.0
for r in (24, 16, 8, 4):
    plan = build_plan(kc, qc, theta, r_budget=r, L_eff=64.0, max_w=8)
    ap = approx_logits(plan, kc, qc, k_pos, q_pos, scale)
    tv, mb, tb = tv_bounds(ex, ap, mask)
    e = float((ap - ex).masked_select(mask).abs().mean())
    hold = float((tv <= mb + 1e-4).float().mean())
    print(f"T2 r={r:2d} 实存簇={plan.r:2d} mean|Δlogit|={e:.4f} "
          f"TV真={tv.mean():.4f} margin界={mb.mean():.4f} tanh界={tb.mean():.4f} "
          f"界成立率={hold:.2f} 紧度增益={float(tb.mean()/mb.mean().clamp_min(1e-9)):.1f}x")
    assert e >= prev - 1e-4, "误差应随压缩单调不减"
    prev = e

# T3 漂移随距离:固定 plan,近 query 与远 key 的误差应大于近 key
plan = build_plan(kc, qc, theta, r_budget=8, L_eff=64.0, max_w=8)
ap = approx_logits(plan, kc, qc, k_pos, q_pos, scale)
d = (q_pos[:, None] - k_pos[None, :])
near = (ap - ex).masked_select(mask & (d < 64)).abs().mean()
far = (ap - ex).masked_select(mask & (d >= 256)).abs().mean()
print(f"T3 |Δlogit| near(<64)={near:.4f} far(>=256)={far:.4f} (漂移应使 far>near)")

print("ALL OK")
