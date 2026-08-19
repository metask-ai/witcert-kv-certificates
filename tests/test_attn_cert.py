"""M3阶段2验收:attention kernel 与参考实现一致 + 证书soundness(实测误差喂证书,验收#6)。"""
import math, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from witcert.kernels.witcert_quant import quant_triton, dequant_reference
from witcert.kernels.witcert_attn import attn_with_cert, attn_with_cert_reference

assert torch.cuda.is_available()
torch.manual_seed(1)
S, D, NQ = 1024, 128, 32
REQ, LAYER, HEAD, SEED = 987654321, 3, 1, 0xABCDEF0123
DELTA_LOC = 1e-2 / (28 * 28 * S)
K_true = (torch.randn(S, D, device="cuda") * 2).contiguous()
Q = (torch.randn(NQ, D, device="cuda") * 1.5).contiguous()

q_int, sc, oi, ov = quant_triton(K_true, REQ, LAYER, HEAD, SEED)
o_k, c_k = attn_with_cert(Q, q_int, sc, oi, ov, REQ, LAYER, HEAD, SEED, DELTA_LOC)
o_r, c_r = attn_with_cert_reference(Q, q_int, sc, oi, ov, REQ, LAYER, HEAD, SEED, DELTA_LOC)

do = (o_k - o_r).abs().max().item()
dc = (c_k - c_r).abs().max().item()
print(f"T1 kernel vs 参考: max|Δo|={do:.3e}  max|Δcert|={dc:.3e}")
assert do < 2e-3 and dc < 1e-4, "kernel与参考不一致"

# T2 证书soundness:实测真实TV(精确K vs 反量化K)必须 <= 证书
K_hat = dequant_reference(q_int, sc, oi, ov, REQ, LAYER, HEAD, SEED)
lg_e = Q @ K_true.T / math.sqrt(D)
lg_c = Q @ K_hat.T / math.sqrt(D)
tv = 0.5 * (lg_e.softmax(-1) - lg_c.softmax(-1)).abs().sum(-1)
viol = int((tv > c_k + 1e-6).sum())
print(f"T2 soundness(实测kernel误差): TV_max={tv.max():.4f} cert_min={c_k.min():.4f} 违约={viol}/{NQ}")
assert viol == 0

# T3 证书随注意力分布加权:与worst-case比较
sc_f = sc.float().repeat_interleave(256, 0)
Dw = (Q.abs() @ (sc_f / 2).T).amax(-1) / math.sqrt(D)
b_tanh = torch.tanh(Dw)
print(f"T3 同数据: subG cert中位={c_k.median():.4f}  worst-case tanh中位={b_tanh.median():.4f}")
print("ALL ATTN TESTS PASSED")
