"""形式化守卫层:属性测试 + 自动反例搜索。
覆盖两次真实事故的模式:(1)界的离散度形式;(2)先平均方差的聚合式。
任何新的"更便宜的等价形式"必须先过本文件。
python3 tests/test_formal_counterexamples.py
"""
import math, os, sys
# 重构后参考实现搬到了 src/witcert/operators/(2026-08-08 发现:本文件仍 import
# 旧的 `spec.` 路径,且不在 pre-commit 里 ⟹ **从没跑过**。装饰品守卫族的又一例:
# 守卫存在 ≠ 守卫在跑。修好导入并挂进 pre-commit。)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hypothesis import given, settings, strategies as st, HealthCheck
from mpmath import mpf, exp
from witcert.operators.cert_reference import (certificate, certificate_blockwise, certificate_UNSOUND_averaged,
                                 tv_bound_eform, mgf_uniform_gap, true_tv, u_token)

S_, DL_ = 8192, 1e-8
NB = 4


def _softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    Z = sum(e)
    return [v / Z for v in e]


# P1 mgf 引理:e^{x²/6} ≥ sinh(x)/x(L2 的核心不等式)
@given(st.floats(min_value=1e-6, max_value=40.0))
@settings(max_examples=400, deadline=None)
def test_mgf_lemma(x):
    assert mgf_uniform_gap(x) >= 0, f"sub-Gaussian proxy 引理在 x={x} 失效"


# P2 e-form soundness:任意 p̃、任意 |ε|≤c,真实 TV 不得超界
@given(st.lists(st.floats(0.0, 3.0), min_size=2, max_size=8),
       st.lists(st.floats(-1.0, 1.0), min_size=2, max_size=8),
       st.lists(st.floats(0.01, 10.0), min_size=2, max_size=8))
@settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.filter_too_much])
def test_eform_sound(c, sign, w):
    n = min(len(c), len(sign), len(w))
    c, sign, w = c[:n], sign[:n], w[:n]
    Zm = sum(mpf(x) for x in w)                                      # mpf 求和:保证 p̃ 精确归一化
    pt = [float(mpf(x) / Zm) for x in w]
    eps = [ci * (1 if s >= 0 else -1) for ci, s in zip(c, sign)]     # |ε|≤c 的极端取法
    ptm = [mpf(w[i]) / Zm for i in range(n)]                         # 全程 mpf,避免浮点残差假违约
    um = [ptm[i] * exp(-mpf(eps[i])) for i in range(n)]
    Um = sum(um)
    pm = [x / Um for x in um]
    assert true_tv(pm, ptm) <= tv_bound_eform(ptm, c) + mpf("1e-30")


# P3 refinement 等价:块内常数 u ⟹ 逐token式 == 分块式(kernel 实现的正是分块式)
@given(st.lists(st.floats(0.01, 5.0), min_size=NB, max_size=NB),
       st.lists(st.floats(0.001, 0.05), min_size=NB, max_size=NB))
@settings(max_examples=300, deadline=None)
def test_blockwise_refinement(weights, bvar):
    T = 64
    block_of = [t * NB // T for t in range(T)]
    Z = sum(weights[block_of[t]] for t in range(T))
    pt = [weights[block_of[t]] / Z for t in range(T)]
    var = [bvar[block_of[t]] for t in range(T)]
    a = certificate(pt, var, S_, DL_)
    b = certificate_blockwise(pt, block_of, bvar, S_, DL_)
    assert abs(a - b) < mpf("1e-25"), f"refinement 不等价: {a} vs {b}"


# P4 反例守卫:被撤回的聚合式必须在"注意力抑制高方差token"场景下被证伪
def test_averaged_form_is_unsound():
    worst = 0.0
    for k in range(3000):
        eps = -25.0 + 31.0 * k / 3000      # 必须覆盖强抑制区(ε≲−10):高方差token被噪声压低注意力
        pt = _softmax([0.0, eps])
        p = [0.5, 0.5]
        tv = float(true_tv(p, pt))
        bad = float(certificate_UNSOUND_averaged(pt, [0.0, 100.0 / 3], S_, DL_))
        good = float(certificate(pt, [0.0, 100.0 / 3], S_, DL_))
        assert tv <= good + 1e-12, "正确式失守"
        worst = max(worst, tv - bad)
    assert worst > 0, "反例失效:撤回的公式未被证伪(测试退化)"
    print(f"P4 撤回式最大越界 {worst:.4f};正确式全程成立")


# P5 单调性:方差增大,证书不得减小
@given(st.floats(0.001, 0.05), st.floats(0.0, 0.02))
@settings(max_examples=200, deadline=None)
def test_monotone(v, dv):
    pt = [0.3, 0.7]
    a = certificate(pt, [v, v], S_, DL_)
    b = certificate(pt, [v + dv, v + dv], S_, DL_)
    assert b >= a - mpf("1e-30")


if __name__ == "__main__":
    import traceback
    ok = True
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"{name}: PASS")
            except Exception:
                ok = False
                print(f"{name}: FAIL")
                traceback.print_exc()
    print("ALL FORMAL GUARD TESTS PASSED" if ok else "FAILURES PRESENT")
