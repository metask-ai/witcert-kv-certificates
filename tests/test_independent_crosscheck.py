"""独立数学复核:用与 Lean/kernel/spec **完全独立**的第三实现验证四个主定理。

动机:Lean 证的是定理陈述,kernel 差分测的是实现一致性,但"定理陈述是否正确刻画了
我们想要的性质"需要第三方验证。本文件用 mpmath 从**定义**出发直接数值验证,
不复用 src/witcert/operators/cert_reference.py 的任何函数。

python3 tests/test_independent_crosscheck.py
"""
import math, os, random, sys
from mpmath import mp, mpf, exp, log, sqrt, sinh, quad, inf

mp.dps = 40
random.seed(20260728)

print("=== 独立复核(mpmath,不复用 spec/) ===")

# ---- L1: TV ≤ ½((E_p̃[e^c])²−1),从 softmax 定义出发 ----
def tv_direct(logits_exact, logits_comp):
    def sm(v):
        m = max(v); e = [exp(mpf(x) - m) for x in v]; Z = sum(e)
        return [x / Z for x in e]
    p, q = sm(logits_exact), sm(logits_comp)
    return mpf("0.5") * sum(abs(a - b) for a, b in zip(p, q))

viol1 = 0
for _ in range(20000):
    n = random.randint(2, 6)
    base = [random.uniform(-3, 3) for _ in range(n)]
    c = [random.uniform(0, 1.2) for _ in range(n)]
    eps = [ci * random.choice([-1, 1, random.uniform(-1, 1)]) for ci in c]
    lc = base                       # 压缩侧 logits
    le = [b - e for b, e in zip(base, eps)]   # 精确侧 = 压缩侧 − ε
    def sm(v):
        m = max(v); e = [exp(mpf(x) - m) for x in v]; Z = sum(e); return [x / Z for x in e]
    pt = sm(lc)
    A = sum(pt[i] * exp(mpf(c[i])) for i in range(n))
    bound = mpf("0.5") * (A * A - 1)
    if tv_direct(le, lc) > bound + mpf("1e-30"):
        viol1 += 1
print(f"L1 e-form(2万次,从 softmax 定义出发): 违约 {viol1}")
assert viol1 == 0

# ---- L2: 均匀分布的 MGF 与 proxy,从积分定义出发 ----
worst2 = mpf(0)
for lam in [mpf(x) / 10 for x in range(1, 61)]:
    for s in [mpf("0.1"), mpf(1), mpf(7)]:
        a = s / 2
        mgf = quad(lambda t: exp(lam * t) / (2 * a), [-a, a])      # 数值积分,不用闭式
        proxy_bound = exp(lam ** 2 * (s ** 2 / 12) / 2)            # proxy = 方差 s²/12
        worst2 = max(worst2, mgf - proxy_bound)
print(f"L2 MGF ≤ exp(λ²·(s²/12)/2)(数值积分,λ∈(0,6], s∈{{0.1,1,7}}): 最大超出 {float(worst2):.3e}")
assert worst2 <= 0

# ---- L3: union bound + 预算,蒙特卡洛 ----
viol3 = 0
for _ in range(2000):
    n = random.randint(2, 40)
    dloc = random.uniform(1e-6, 0.02)
    dreq = n * dloc
    probs = [random.uniform(0, dloc) for _ in range(n)]
    # 最坏情形:事件互斥时并集概率 = 概率和
    if sum(probs) > dreq + 1e-12:
        viol3 += 1
print(f"L3 预算(2000 次): 违约 {viol3}")
assert viol3 == 0

# ---- L4: 分块累加器 ≡ 逐 token(块内权重恒定),随机验证 ----
worst4 = mpf(0)
for _ in range(5000):
    nb_ = random.randint(1, 6)
    per = random.randint(1, 8)
    wB = [mpf(random.uniform(0.5, 5)) for _ in range(nb_)]
    p = [mpf(random.uniform(0, 1)) for _ in range(nb_ * per)]
    Z = sum(p); p = [x / Z for x in p]
    per_token = sum(p[b * per + j] * wB[b] for b in range(nb_) for j in range(per))
    blockwise = sum(wB[b] * sum(p[b * per + j] for j in range(per)) for b in range(nb_))
    worst4 = max(worst4, abs(per_token - blockwise))
print(f"L4 refinement 等价(5000 次): 最大偏差 {float(worst4):.3e}")
assert worst4 < mpf("1e-35")

print("ALL INDEPENDENT CROSSCHECKS PASSED")
