# -*- coding: utf-8 -*-
"""契约演算:把各段的局部读数组合成**请求级**风险。

这是论文2 区别于"又测了几个模型"的地方 —— 组合律本身平凡(仿射复合 + union bound),
贡献在于**它能被运行时真正算出来**:平台从探针快照里读出各段系数,自动组合,
并如实标出每一项属于 certified / partially / empirical 哪一档。

    e_out ≤ a·e_in + b        局部契约,附失败概率 δ
    (a₂,b₂)∘(a₁,b₁) = (a₂a₁, a₂b₁+b₂)                        串联   (C1)
    δ_req ≤ Σ δ_i                                              预算   (C2)

**三档不是修辞,是可判定的**(见 Tier):
  certified   有 sound 上界且未饱和
  partial     上界只在可判定子集上成立(如 rank-prefix 仅对 margin>2ε 的行)
  empirical   只有观测,无上界

组合的档位取**最弱的一段** —— 链条只和最弱的一环一样强。这条规则让"端到端 certified"
这种话不可能被口头夸大:只要链上有一段是 empirical,组合结果就自动降级。
"""
from __future__ import annotations

from dataclasses import dataclass, field

CERTIFIED, PARTIAL, EMPIRICAL = "certified", "partial", "empirical"
_ORDER = {CERTIFIED: 2, PARTIAL: 1, EMPIRICAL: 0}


class MetricMismatch(TypeError):
    """跨度量组合。**这不是警告,是拒绝** —— 相加的两个数没有共同单位。"""


@dataclass(frozen=True)
class Metric:
    """一个「记忆对象 + 其上的误差度量」。

    为什么要它:原来的 `Contract` 只有 (a, b, δ) 三个浮点数,`compose()` 直接算
    `a₂·b₁ + b₂`,**察觉不到** b₁ 的单位是「KV 条目的相对残差」而 b₂ 的单位是
    「注意力分布的全变差」。三档 registry 也拦不住 —— 它判的是"这个指标属于哪一档",
    不是"这两段的度量能不能对接"。

    形式化对应:`formal/WitCert/Contract.lean` 的 `ErrMetric`。那边由 Lean 的类型
    检查器拒绝非法组合(`#check_failure`),这边由本类在运行时拒绝 —— 两层证据同一条纪律。
    """
    obj: str        # 记忆对象:kv_entry / latent / selector_score / attn_dist / recurrent_state
    unit: str       # 误差度量:rel_witness / l2 / linf / tv / prob_mass
    note: str = ""  # 该度量的口径(如"相对见证 = tight × rel,运行时可算")

    def __str__(self) -> str:
        return f"{self.obj}:{self.unit}"


@dataclass(frozen=True)
class Contract:
    """一段的局部契约 d_out(f x, f̂ x̂) ≤ a·d_in(x, x̂) + b,失败概率 δ。

    `m_in` / `m_out` **是必填的** —— 与探针的 (owner, layer, path) 三元组同理:
    可选的元数据等于没有元数据。没有度量类型,`compose()` 就只是浮点算术。
    """
    name: str
    a: float
    b: float
    m_in: Metric
    m_out: Metric
    delta: float = 0.0
    tier: str = EMPIRICAL
    source: str = ""            # 该系数是从哪个产物/度量来的 —— 数字必须可回溯
    caliber: str = ""           # 口径限制,引用时必须一并给出
    proof: str = ""             # 桥接契约必须给出它所依据的**已证**定理(Lean 名)
    #: 可选的**更紧非线性上界** e ↦ f(e),须满足 f(e) ≤ a·e + b 且自身有已证定理
    #: (tighter_proof)。三审 P0:逐层数字曾绕开链另行手算 —— 数字与类型/档位
    #: 走两条路等于没绑定;有了它,Chain.evaluate 产出的就是论文数字本身。
    tighter: object = None
    tighter_proof: str = ""

    def __post_init__(self):
        if self.a < 0 or self.b < 0 or not (0.0 <= self.delta <= 1.0):
            raise ValueError(f"{self.name}: 系数非法 a={self.a} b={self.b} δ={self.delta}")
        if self.tier not in _ORDER:
            raise ValueError(f"{self.name}: 档位须为 {tuple(_ORDER)}")

    @property
    def is_bridge(self) -> bool:
        """桥接:同一对象上换度量。它必须携带已证定理,否则就是凭空换单位。"""
        return self.m_in.obj == self.m_out.obj and self.m_in.unit != self.m_out.unit


def bridge(name: str, m_in: Metric, m_out: Metric, a: float, b: float,
           proof: str, tier: str = CERTIFIED, **kw) -> Contract:
    """构造一个**已证的**桥接契约。

    `proof` 不可为空:桥接是"把 A 度量的数换算成 B 度量"的许可证,没有定理支撑就不是
    换算而是偷换单位。形式化对应 `WitCert.Calculus.bridge_sound`。
    """
    if not proof:
        raise ValueError(f"{name}: 桥接必须给出已证定理(proof),否则就是凭空换单位")
    if m_in.obj != m_out.obj:
        raise ValueError(f"{name}: 桥接只换度量不换对象({m_in.obj} != {m_out.obj})")
    return Contract(name=name, a=a, b=b, m_in=m_in, m_out=m_out, tier=tier,
                    proof=proof, **kw)


@dataclass
class Chain:
    """一条记忆通路上的契约串联。顺序即数据流顺序。"""
    stages: list = field(default_factory=list)

    def then(self, c: Contract) -> "Chain":
        """接一段。**前段的输出度量必须等于本段的输入度量**,否则拒绝。

        这是 Lean 侧 `comp` 那条类型签名在运行时的对应物:那边的非法组合通不过
        类型检查(`#check_failure`),这边的直接抛 `MetricMismatch`。
        """
        if self.stages:
            prev = self.stages[-1].m_out
            if prev != c.m_in:
                raise MetricMismatch(
                    f"跨度量组合被拒绝:'{self.stages[-1].name}' 输出 {prev},"
                    f"而 '{c.name}' 输入 {c.m_in}。\n"
                    f"  a₂·b₁+b₂ 要求 b₁ 已经在 b₂ 的单位里 —— 这里没有,"
                    f"相加的两个数**没有共同单位**。\n"
                    f"  合法做法:先插入一个已证的桥接契约 bridge({prev} -> {c.m_in}, proof=...);"
                    f"桥接不存在时,请求级证书就**不该被生成**。")
        self.stages.append(c)
        return self

    def also(self, c: Contract) -> "Chain":
        """**并联**(三角不等式):独立误差源在**同一输出度量**上相加。

        串联(then)建模"误差穿过下一个算子";并联建模"另一条误差来源汇入同一输出"
        —— TV_total ≤ TV_store + TV_sel 是后者。类型规则:并联项的输出度量必须
        恰为链当前的输出度量(b 必须已在该单位里);它不作用于已有误差,故 a=1。
        三审 P0:此前把选择项写成串联段、把它的 m_in 硬标成链的度量 —— 建模错了,
        类型系统一修正标签就当场拒绝(拒得对)。
        """
        if not self.stages:
            raise ValueError("空链条不能并联")
        cur = self.stages[-1].m_out
        if c.m_out != cur:
            raise MetricMismatch(
                f"并联被拒绝:'{c.name}' 的输出度量 {c.m_out} ≠ 链当前输出 {cur}。"
                f"并联相加要求两项已在同一单位 —— 先桥接再并联。")
        self.stages.append(Contract(
            name=c.name + "[并联]", a=1.0, b=c.b, delta=c.delta, tier=c.tier,
            m_in=cur, m_out=cur, source=c.source, caliber=c.caliber, proof=c.proof))
        return self

    def compose(self) -> Contract:
        """(C1)(C2) 的实现。档位取最弱的一段 —— 链条只和最弱的一环一样强。"""
        if not self.stages:
            raise ValueError("空链条")
        a, b, d = 1.0, 0.0, 0.0
        for c in self.stages:
            a, b = c.a * a, c.a * b + c.b       # (a₂,b₂)∘(a₁,b₁)
            d += c.delta                        # union bound
        tier = min((c.tier for c in self.stages), key=lambda t: _ORDER[t])
        weakest = [c.name for c in self.stages if c.tier == tier]
        return Contract(
            name=" ∘ ".join(c.name for c in self.stages),
            a=a, b=b, delta=min(1.0, d), tier=tier,
            m_in=self.stages[0].m_in, m_out=self.stages[-1].m_out,
            source="composed",
            caliber=(f"档位由最弱段决定({tier}:{', '.join(weakest)});"
                     + " | ".join(c.caliber for c in self.stages if c.caliber)),
        )

    def evaluate(self, e_in: float = 0.0) -> dict:
        """给定入口误差,算出口界与逐段贡献 —— 用来回答'哪一段最吃亏'。

        有 tighter 的段用精确形(须 ≤ 仿射形,由测试锁);**论文引用的逐层数字
        必须来自本方法**,不得绕开链手算(三审 P0)。
        """
        out, e = [], e_in
        for c in self.stages:
            e_next = c.tighter(e) if c.tighter is not None else (c.a * e + c.b)
            out.append({"stage": c.name, "a": c.a, "b": c.b, "tier": c.tier,
                        "e_in": e, "e_out": e_next, "added": e_next - e,
                        "source": c.source})
            e = e_next
        total = self.compose()
        return {"e_in": e_in, "e_out": e, "bound": total.b + total.a * e_in,
                "tier": total.tier, "delta": total.delta,
                "dominant_stage": max(out, key=lambda s: s["added"])["stage"] if out else None,
                "per_stage": out}


# ---------------------------------------------------------------- 从快照建链

# ---------------------------------------------------------------- 度量常量
#: 存储侧:KV 条目上的**相对见证**(无量纲比值,= tight × rel,运行时可算)
M_KV_WITNESS = Metric("kv_entry", "rel_witness", "相对见证 = (W/‖Δ‖)·(‖Δ‖/‖x‖);运行时可算")
#: 存储侧入口:KV 条目上的绝对 ℓ2 残差
M_KV_L2 = Metric("kv_entry", "l2", "绝对 ℓ2 残差")
#: 选择侧:注意力分布上的**全变差**(概率质量)
M_ATTN_TV = Metric("attn_dist", "tv", "注意力分布的全变差,单位是概率质量")
#: **注意力 logit** 上的 ℓ∞ 扰动 —— scale·q·k 是注意力打分,不是选择器分数。
#: 三审(2026-07-31)发现旧名 selector_score 又是一处标签错误:论文以"类型防误组合"
#: 为贡献,而类型系统接受了人为贴错的标签 —— 对象必须拆到不能再混为止。
M_ATTN_LINF = Metric("attn_logit", "linf", "注意力打分 scale·q·k 的逐项扰动上界")
#: 选择器(索引器)logit 上的 ℓ∞ 扰动 —— 与注意力 logit 是不同网络算出的不同量
M_SEL_LINF = Metric("selector_logit", "linf", "索引器打分的逐项扰动上界")
#: 选择器分数 softmax 的质量 —— **不是**真实注意力质量(meters.topk_margin 的口径)
M_SEL_TV = Metric("selector_dist", "tv", "选择器 logits softmax 上的质量;与 attn_dist 需桥")


def v4_stages(attribution: dict, eta: str = "0.001") -> list:
    """按 p55 归因产物建 DeepSeek-V4-Flash 的基线链条。

    **基线场景压缩发生在池化之后**,故 a_pool 不在链上(math_spec §1.5 的结构纠正);
    链条是 存储 → 选择 → 读出。
    """
    st, sel = attribution["store_path"], attribution["select_path"]
    out = []
    # b_store 必须用**见证**而不是真实残差:运行时拿不到未压缩参照,`rel_int8` 算不出来。
    # 真实残差是事后描述,不是证书。相对见证 = (W/‖Δ‖)·(‖Δ‖/‖x‖) = tight × rel。
    # (2026-07-31:这个错误是被 A4 的三档 registry 当场抓出来的 —— registry 把
    #  rel_int8 判为 empirical,与链上标的 certified 冲突。)
    rel_wit = st["rel_int8_median"] * st["tight_int8_median"]
    out.append(Contract(
        name="U_store(压缩条目二次量化)",
        a=1.0, b=rel_wit, tier=CERTIFIED,
        m_in=M_KV_L2, m_out=M_KV_WITNESS,
        source="p55.store_path: rel_int8_median × tight_int8_median(相对见证)",
        caliber=(f"带范数见证的相对上界 {rel_wit:.4f}(= 真实残差 {st['rel_int8_median']:.4f}"
                 f" × 保守度 {st['tight_int8_median']:.2f}×);**运行时可算**,"
                 "不依赖未压缩参照;折成 TV 还需逐请求 q 范数"),
    ))
    b_s = (sel.get("b_S") or {}).get(eta)
    out.append(Contract(
        name="S(C4 页级 top-512)",
        a=1.0, b=b_s if b_s is not None else 0.0,
        m_in=M_ATTN_TV, m_out=M_ATTN_TV,
        tier=PARTIAL if b_s is not None else EMPIRICAL,
        source=f"p55.select_path.b_S[{eta}]",
        caliber=(f"Lemma S2:b_S=½(m_out+m_in),η={eta};加性不放大。"
                 f"严格集合认证率仅 {sel['cert_rate_set']:.4f},故档位为 partial"),
    ))
    return out


def v4_chain(attribution: dict, eta: str = "0.001") -> Chain:
    """按 p55 归因产物建 DeepSeek-V4-Flash 的基线链条。

    **这个函数现在会抛 MetricMismatch,而且那就是结论。**

    2026-07-31:给契约加上度量类型后,存储段与选择段被判为不可组合 ——
    存储段输出的是 `kv_entry:rel_witness`(KV 条目上的无量纲比值),
    选择段输入的是 `attn_dist:tv`(注意力分布上的概率质量)。
    原来的 `a₂·b₁+b₂` 把这两个数直接相加,得到的量**不属于任何一个度量**。

    在此之前论文只自述"不是 TV 界";那句话说轻了 —— 它不是"不是 TV 界",
    而是**没有单位**。要让这条链合法,必须先给出 selector→attention 的稳定性桥
    (`bridge(...)` 且带已证定理),而那个桥目前不存在。桥不存在时,
    请求级证书**不该被生成** —— 这正是类型检查器该起的作用。
    """
    ch = Chain()
    for c in v4_stages(attribution, eta):
        ch.then(c)            # 第二段在这里被拒绝
    return ch


def v4_bridged_chain(qn_per_layer: dict, wit_per_layer: dict) -> "Chain":
    """**桥接后的合法链(窗口存储项)**:存储见证 → 打分桥 → softmax 桥,全程同度量对接。

    覆盖范围必须说死(2026-07-31 二审收窄,两处都是一审的手工标签错误):

      1. 本链只覆盖**窗口条目**(swa 池)的分数扰动 —— q 与窗口 K 共享同一注意力
         (fused_qk_norm_rope_swa_store 同时产出两者),配对合法;被选中的**压缩页
         条目**自身的量化误差未见证,不在本链内(roadmap A6)。
      2. 选择段 **不再进链**:b_S 的 m_out/m_in 来自 softmax(索引 logits),度量是
         selector_dist:tv 而非 attn_dist:tv —— 一审我手写成了 attn_dist,恰好犯了
         类型系统防不住的那类错(标签本身标错)。selector→attention 的稳定性桥
         **尚不存在且不能由形式化凭空补出**,故选择项用 selection_contract() 单独报,
         与本链**不相加**。

    段与定理:
      ① 打分桥   e_score ≤ (scale·max‖q‖)·‖Δk‖        proof: score_bridge(Cauchy–Schwarz)
      ② softmax  TV ≤ e^{2ε₀}·e_score(前提 ε ≤ ε₀)    proof: softmax_tv_affine
    """
    eps_by_layer = {L: qn_per_layer[L] * wit_per_layer[L]
                    for L in qn_per_layer if L in wit_per_layer}
    if not eps_by_layer:
        raise ValueError("qnorm 与 witness 的层集合不相交 —— 两路探针没对齐")
    import math
    eps0 = max(eps_by_layer.values())
    a_q = max(qn_per_layer.values())
    ch = Chain()
    ch.then(Contract(
        name="B_score(打分桥,Cauchy–Schwarz)",
        a=a_q, b=0.0, tier=CERTIFIED,
        m_in=M_KV_L2, m_out=M_ATTN_LINF,
        proof="WitCert.Calculus.score_bridge",
        source="p75.qn: scale·‖q‖ 全层最大",
        caliber=(f"|Δscore| ≤ scale·‖q‖·‖Δk‖;a = 全层最大 scale·max‖q‖ = {a_q:.4f}。"
                 "**q 范数与 W 都是采样分布统计量而非逐请求上确界**;"
                 "只覆盖窗口条目的分数,压缩页条目未见证"),
    ))
    ch.then(Contract(
        name="B_tv(softmax 桥,e-form 实例化)",
        a=math.exp(2 * eps0), b=0.0, tier=PARTIAL,
        m_in=M_ATTN_LINF, m_out=M_ATTN_TV,
        tighter=lambda e: 0.5 * (math.exp(2 * e) - 1.0),
        tighter_proof="WitCert.Calculus.softmax_tv_bridge",
        source="tv_le_eform 的指数倾斜实例化 + 仿射松弛",
        caliber=(f"TV ≤ e^{{2ε₀}}·ε,前提 ε ≤ ε₀ = {eps0:.4g}(全层实测最大);"
                 "前提须运行时检查,故 partial。所界的是'窗口条目受扰、页条目视为精确'"
                 "这一对比对象上的 TV"),
    ))
    return ch


def selection_contract(b_S: float, cert_rate_set: float, eta: str = "0.001") -> Contract:
    """选择段契约 —— **selector_dist:tv 度量,不与窗口存储链相加**。

    m_out/m_in 来自 softmax(索引 logits)(meters.topk_margin),是选择器分数分布上的
    质量。要把它折到 attn_dist:tv,需要 selector→attention 的稳定性桥 —— 那是一条
    **经验桥**(选择器分数与真实注意力质量的相关性),不能由形式化凭空补出;
    桥不存在时,类型系统会拒绝把本契约接到注意力链上 —— 这正是它该做的事。
    """
    return Contract(
        name="S(C4 页级 top-512,Lemma S2)",
        a=1.0, b=b_S, tier=PARTIAL,
        m_in=M_SEL_TV, m_out=M_SEL_TV,
        proof="Lemma S2(math_spec §S2)",
        source=f"p55.select_path.b_S[{eta}]",
        caliber=(f"b_S=½(m_out+m_in),η={eta},**选择器分数 softmax 质量口径**;"
                 f"严格集合认证率仅 {cert_rate_set:.4f},故 partial。"
                 "折注意力质量需 selector→attention 经验桥(尚不存在)"),
    )


def empirical_selector_to_attn_bridge(rho: float, n_samples: int,
                                      measured_on: str, applied_to: str) -> Contract:
    """selector_dist:tv → attn_dist:tv 的**经验桥**。

    三审 P0:此前的 selection_contract_attn 自称"直接测量的注意力遗漏质量",
    实参却是 ρ_max × b_S —— 比例在**截断集**上测得,外推到**扰动换手集**。
    语义与实参不一致就是撒谎的温床。现在桥自己是一等对象,四件事必须显式携带:
    比例在哪测的 / 外推到哪 / 样本量 / ρ 取样本最大值(**不是总体置信上界**)。
    """
    if not measured_on or not applied_to:
        raise ValueError("经验桥必须写明:比例在哪个集合测得、外推到哪个集合")
    return Contract(
        name="B_sel→attn(经验桥)",
        a=rho, b=0.0, tier=EMPIRICAL,
        m_in=M_SEL_TV, m_out=M_ATTN_TV,
        proof="",           # 没有定理 —— 经验桥的凭据是校准数据,不是证明
        source=f"ρ = attn/sel 遗漏质量比,n={n_samples},取样本最大值",
        caliber=(f"测得于:{measured_on};外推到:{applied_to} —— 均质性假设。"
                 f"ρ 是 n={n_samples} 的**样本最大值,非总体置信上界**;empirical"),
    )


# ---------------------------------------------------------------- 请求级风险账本

#: 未知长度预算权重:w_i = 1/(i(i+1)),Σ_{i≥1} w_i = 1(望远镜和,初等可证)。
#: 与 GPT 建议的 6/(π²i²) 同为 1/i² 衰减,但**和恰为 1 且不需要 Basel 定理** ——
#: Lean 里一条望远镜引理就够(WitCert.Calculus.Ledger.budget_weights)。
def budget_weight(i: int) -> float:
    if i < 1:
        raise ValueError("事件序号从 1 起")
    return 1.0 / (i * (i + 1))


class RequestLedger:
    """请求级风险账本:P(请求内任一入账事件越界) ≤ δ_req,**未知长度也 sound**。

    三条铁律(与 GPT 讨论的第一档定义一致):
      1. **empirical 绝不入 certified 账本** —— 无法认证的对象只有两条路:
         局部回退(fallback,该事件确定不越界,δ=0)或整体降级(ledger 报 partial)。
      2. 确定性证书(margin > 2ε 之类,前提运行时判定)δ=0 入账;
         概率性证书按预算序列 δ_i = w_i·δ_req 入账,Σw_i ≤ 1 保证总账不超。
      3. 账本只保证"局部操作不越界",**不保证最终输出相同** —— 那需要层间传播
         或重置点,是显式的下一阶段(roadmap),不由措辞越权。

    形式化对应:WitCert.Calculus.Ledger(条件 union bound + 望远镜权重)。
    """

    def __init__(self, delta_req: float):
        if not (0.0 < delta_req < 1.0):
            raise ValueError("δ_req 须在 (0,1)")
        self.delta_req = delta_req
        self.n_certified = 0      # 证书通过,压缩路径,δ=0(确定性)或 δ_i(概率性)
        self.n_fallback = 0       # 证书不过/对象经验 → 局部精确读取,不入风险账
        self.n_prob = 0           # 概率性证书计数(决定 δ_i 序号)
        self.delta_spent = 0.0
        self.degraded = False     # 有 empirical 想入账又无法回退 → 整账降级
        self.assumptions = []     # 每个已消费概率证书的条件失败率依据(refinement 留痕)

    def certify_deterministic(self, ok: bool) -> str:
        """确定性证书(如 margin > 2ε):过 → 压缩路径;不过 → 回退。两条路都不花 δ。"""
        if ok:
            self.n_certified += 1
            return "certified"
        self.n_fallback += 1
        return "fallback"

    def certify_probabilistic(self, delta_cert: float, assumption: str = "") -> str:
        """概率性证书:按预算序列扣账。超预算 → 回退(不越界,只是少赚)。

        **输入校验是安全账本的一部分**(三审 P0:负 δ 会被接受并倒扣 delta_spent):
        δ 必须是 [0,1] 内的实数;`assumption` 记录该 δ 的**条件失败率依据**
        (Lean 侧对应 CertifiedEventStream 的假设名)—— 定理只保证"若 δ_i 真是
        条件失败率则总账不超",runtime 交来的 δ 凭什么有这个含义,必须逐事件留痕。
        """
        import math as _m
        if not isinstance(delta_cert, (int, float)) or _m.isnan(delta_cert) \
                or not (0.0 <= delta_cert <= 1.0):
            raise ValueError(f"δ_cert 非法:{delta_cert!r}(须在 [0,1],禁 NaN/负值)")
        self.n_prob += 1
        budget_i = budget_weight(self.n_prob) * self.delta_req
        if delta_cert <= budget_i:
            self.n_certified += 1
            self.delta_spent += delta_cert
            self.assumptions.append(assumption or "(未申明)")
            return "certified"
        self.n_fallback += 1
        return "fallback"

    def empirical_event(self, can_fallback: bool = True) -> str:
        """经验对象:**绝不入 certified 账本**。能回退就回退;不能回退整账降级。"""
        if can_fallback:
            self.n_fallback += 1
            return "fallback"
        self.degraded = True
        return "degraded"

    def report(self) -> dict:
        # **不变量硬断言**:0 ≤ Σδ ≤ δ_req。违反即实现有 bug,宁可当场炸,不出假账
        assert 0.0 <= self.delta_spent <= self.delta_req + 1e-15, \
            f"账本不变量被破坏:delta_spent={self.delta_spent}, δ_req={self.delta_req}"
        n = self.n_certified + self.n_fallback
        return {
            "delta_req": self.delta_req,
            "delta_spent": self.delta_spent,
            "n_events": n,
            "certified_coverage": self.n_certified / max(1, n),
            "fallback_rate": self.n_fallback / max(1, n),
            "verdict": ("degraded(有经验对象无法回退)" if self.degraded else
                        f"certified:P(任一入账事件越界) ≤ {self.delta_spent:.4g}"
                        f" ≤ δ_req={self.delta_req}"),
        }


class AVRequestLedger:
    """anytime-valid admission 账本(E12,p3 支柱 A;设计定案 TinyKG 11242)。

    与 RequestLedger 的对象差异(论文必须分列,勿混):
      · union 账本担保『任一入账事件越界』≤ δ_req,代价是 δ_i=w_i·δ_req
        逐事件二次衰减 —— 长请求下固定 δ_cert 的证书必然被挤到 fallback;
      · 本账本对『半径的条件失败率声明诚实』这一复合零假设做 anytime 检验:
        财富 M_t = Π g_i(每因子 E[g_i|F_{t-1}] ≤ 1,Lean 锚
        eprocess_factor_mean_le_one),Ville ⟹ P(sup M_t ≥ 1/δ_req) ≤ δ_req。
        admission 在财富未越线时持续开放,无逐事件衰减。

    因果序铁律(F_{t-1} 可测):`admit()` 只读**已入账**因子的财富;当步
    实现值经 `settle(g)` 事后入账 —— 先问后账,顺序由调用方保证,断言兜底。
    上膛纪律(纪律 10):首轮只作影子记账(决策仍由 union 账本出),
    `shadow=True` 默认;观察一轮后方可 shadow=False。
    """

    def __init__(self, delta_req: float, shadow: bool = True):
        if not (0.0 < delta_req < 1.0):
            raise ValueError("δ_req 须在 (0,1)")
        import math as _m
        self.delta_req = delta_req
        self.shadow = shadow
        self.log_wealth = 0.0
        self.sup_log_wealth = 0.0
        self.threshold = _m.log(1.0 / delta_req)
        self.n_admitted = 0
        self.n_refused = 0
        self._awaiting_settle = False

    def admit(self) -> str:
        """入场判定(F_{t-1} 可测:只看已结算财富)。"""
        assert not self._awaiting_settle, "上一事件未 settle —— 因果序违规"
        if self.sup_log_wealth < self.threshold:
            self.n_admitted += 1
            self._awaiting_settle = True
            return "admitted"
        self.n_refused += 1
        return "refused"

    def settle(self, g_factor: float) -> None:
        """事后结算:g_i > 0,E[g_i|F_{t-1}] ≤ 1 由证书构造保证(留痕在
        union 账本 assumptions;本账本不重复校验语义,只校验值域)。"""
        import math as _m
        assert self._awaiting_settle, "settle 无对应 admit —— 因果序违规"
        if not (isinstance(g_factor, (int, float)) and g_factor > 0.0
                and not _m.isnan(g_factor) and not _m.isinf(g_factor)):
            raise ValueError(f"g 因子非法:{g_factor!r}")
        self.log_wealth += _m.log(g_factor)
        self.sup_log_wealth = max(self.sup_log_wealth, self.log_wealth)
        self._awaiting_settle = False

    def report(self) -> dict:
        n = self.n_admitted + self.n_refused
        return {"delta_req": self.delta_req, "shadow": self.shadow,
                "log_wealth": self.log_wealth,
                "sup_log_wealth": self.sup_log_wealth,
                "threshold_ln_inv_delta": self.threshold,
                "crossed": self.sup_log_wealth >= self.threshold,
                "n_admitted": self.n_admitted, "n_refused": self.n_refused,
                "admission_rate": self.n_admitted / max(1, n),
                "semantics": "anytime 检验『半径条件失败率诚实』复合零假设;"
                             "越线=证据反对假设,admission 关闭 —— 与 union"
                             "账本的『任一事件越界』是不同失败事件,分列报告"}


class AVCumulativeLedger:
    """累计损失 anytime admission(E12 路线 b;Lean 锚 cumloss_admission)。

    保证对象(P0 纠偏后的正确者):P(∃t: Σ_{s≤t} L_s > B_t) ≤ δ_req ——
    **累计实现损失**任意时刻不超预算,自适应长度、随时停有效,无逐事件
    δ 切分。与 RequestLedger(逐事件越界 union)与 AVRequestLedger
    (模型诚实检验)是三种不同保证对象,报告分列。

    运行时同构:admit(a) 检查可预测账面
        cumM + m(a) + (ln(1/δ)+cumΨ+ψ(a))/λ ≤ B
    过 → 执行动作并 settle(L 实现);不过 → fallback(L=m=ψ=0,因子=1)。
    m/ψ 由证书机器提供(预抽均值项 + 条件 MGF 上界,McDiarmid/两点 MGF
    同源);λ 预注册。因果序断言同 AVRequestLedger。
    """

    def __init__(self, delta_req: float, budget: float, lam: float):
        import math as _m
        if not (0.0 < delta_req < 1.0):
            raise ValueError("δ_req 须在 (0,1)")
        if budget <= 0 or lam <= 0:
            raise ValueError("B、λ 须为正")
        self.delta_req, self.B, self.lam = delta_req, budget, lam
        self.log_inv_delta = _m.log(1.0 / delta_req)
        self.cum_m = 0.0          # Σ 已入账 m_s(可预测)
        self.cum_psi = 0.0        # Σ 已入账 ψ_s(可预测)
        self.cum_loss = 0.0       # Σ 实现 L_s(事后)
        self.n_admitted = 0
        self.n_fallback = 0
        self._pending = None      # (m, psi) 待 settle

    def charged_bound(self, m_next: float = 0.0, psi_next: float = 0.0) -> float:
        """账面上界:admit 判定用(F_{t-1} 可测,不含任何实现值)。"""
        return (self.cum_m + m_next
                + (self.log_inv_delta + self.cum_psi + psi_next) / self.lam)

    def admit(self, m_a: float, psi_a: float) -> str:
        assert self._pending is None, "上一动作未 settle —— 因果序违规"
        import math as _m
        for v, name in ((m_a, "m"), (psi_a, "ψ")):
            if not isinstance(v, (int, float)) or _m.isnan(v) or v < 0:
                raise ValueError(f"{name} 非法:{v!r}")
        if self.charged_bound(m_a, psi_a) <= self.B:
            self.cum_m += m_a
            self.cum_psi += psi_a
            self.n_admitted += 1
            self._pending = (m_a, psi_a)
            return "admitted"
        self.n_fallback += 1          # fallback:L=m=ψ=0,不动账
        return "fallback"

    def settle(self, loss_realized: float) -> None:
        import math as _m
        assert self._pending is not None, "settle 无对应 admit"
        if not isinstance(loss_realized, (int, float)) or _m.isnan(loss_realized) \
                or loss_realized < 0:
            raise ValueError(f"L 非法:{loss_realized!r}")
        self.cum_loss += loss_realized
        self._pending = None

    def report(self) -> dict:
        n = self.n_admitted + self.n_fallback
        return {"delta_req": self.delta_req, "budget": self.B, "lam": self.lam,
                "cum_loss_realized": self.cum_loss,
                "charged_bound": self.charged_bound(),
                "within_budget_realized": self.cum_loss <= self.B,
                "n_admitted": self.n_admitted, "n_fallback": self.n_fallback,
                "admission_rate": self.n_admitted / max(1, n),
                "semantics": "P(∃t: 累计实现损失 > B) ≤ δ_req(anytime;"
                             "Lean: cumloss_admission)——与逐事件 union、"
                             "模型诚实检验分列报告"}


def pool_contract(attribution: dict, path: str = "pool_attn", block: int = 4,
                  norm: str = "l2") -> Contract:
    """池化段契约(Lemma P1)—— **仅当误差发生在池化之前**才接进链条(math_spec §1.5)。

    两个口径都 sound,选哪个取决于你怎么定义"进入池化的误差":

      · `norm="l2"`  e_in := (Σ_j‖Δ_j‖²)^{1/2}(块内 ℓ2 聚合)
                     ⟹ a = ‖w‖₂ ≤ 1        —— 更紧,但要求按 ℓ2 聚合口径
      · `norm="linf"` e_in := max_j‖Δ_j‖
                     ⟹ a = 1               —— 平凡,但**不需要任何假设**

    两式都由 Σ_j w_j = 1、w ≥ 0 直接得到(前者 Cauchy–Schwarz,后者凸组合)。
    论文里两个都要报:只报 ℓ2 会让人误以为衰减是无条件的。
    """
    if norm not in ("l2", "linf"):
        raise ValueError("norm 须为 'l2' 或 'linf'")
    g = attribution["pool_path"][path][f"block{block}"]
    a = g["a_pool_median"] if norm == "l2" else 1.0
    m = M_KV_L2 if norm == "l2" else Metric("kv_entry", "linf", "块内 ℓ∞ 聚合")
    return Contract(
        name=f"U_pool({path}, block={block}, {norm})",
        a=a, b=0.0, tier=CERTIFIED, m_in=m, m_out=m,
        source=(f"p55.pool_path.{path}.block{block}.a_pool_median" if norm == "l2"
                else "Lemma P1(ℓ∞):凸组合,与数据无关"),
        caliber=(("Cauchy–Schwarz;e_in 必须按**块内 ℓ2 聚合**定义" if norm == "l2"
                  else "凸组合;e_in 按块内 ℓ∞ 定义,**无需任何假设**")
                 + "。**不属基线链条**:基线压缩在池化之后,进入池化的 x 是精确的"),
    )


# ------------------------------------------------------- 三档判定(A4:机器可判定)

# 度量键 -> (档位, 判据)。**每个键只能出现一次** —— 互斥性由 test 保证。
# 判据写的是"凭什么是这一档",而不是"我们觉得它是这一档"。
TIER_RULES = {
    # certified:存在 sound 上界,且该上界不是恒饱和的
    "wit_int8":   (CERTIFIED, "带范数见证 W=Σ_b‖Δ_b‖ ≥ ‖Δ‖(三角不等式),viol 恒 0"),
    "wit_int4":   (CERTIFIED, "同上"),
    "tight_int8": (CERTIFIED, "W/‖Δ‖ ≥ 1 的保守度,实测 3.6× 未饱和"),
    "tight_int4": (CERTIFIED, "同上"),
    "w_l2":       (CERTIFIED, "Lemma P1:‖w‖₂ 是池化误差传递系数的 sound 上界"),
    # partial:上界只在**可判定的子集**上成立
    "cert_r":     (PARTIAL, "rank-prefix:仅 margin>2ε 的行可认证,其余行无上界"),
    "cert":       (PARTIAL, "严格集合口径,同上且实测认证率仅 0.02%"),
    "sel_bS":     (PARTIAL, "Lemma S2 的 b_S 依赖具体扰动幅度 η,非对任意扰动成立"),
    "lost_mass":  (PARTIAL, "同上"),
    "gain_mass":  (PARTIAL, "同上"),
    # empirical:只有观测,无上界
    "top1_norm":  (EMPIRICAL, "集中度画像,不构成任何误差上界"),
    "entropy_n":  (EMPIRICAL, "同上"),
    "eff_frac":   (EMPIRICAL, "同上"),
    "a_t":        (EMPIRICAL, "收缩因子观测;逐通道递归界未证(论文3)"),
    "log_a":      (EMPIRICAL, "Σlog a_t 的累加量:长期稳定性的正确判据,但界本身未证(论文3)"),
    "margin":     (EMPIRICAL, "边界余量本身是观测量,认证由 cert_r 承担"),
    "x_norm":     (EMPIRICAL, "规模量,非界"),
    "score_abs":  (EMPIRICAL, "同上"),
    "beta":       (EMPIRICAL, "同上"),
    "true_int8":  (EMPIRICAL, "**真实**残差:需未压缩参照,运行时算不出,只能事后描述"),
    "true_int4":  (EMPIRICAL, "同上"),
    "rel_int8":   (EMPIRICAL, "真实残差的相对形式,同上 —— 作证书要用 wit 而非 true"),
    "rel_int4":   (EMPIRICAL, "同上"),
    "viol_int8":  (CERTIFIED, "实现自检计数(须恒 0),不是风险量但其为 0 是 sound 的前提"),
    "viol_int4":  (CERTIFIED, "同上"),
    "viol_pool":  (CERTIFIED, "同上(top1 ≥ 1/block 的不变量)"),
    "flip":       (EMPIRICAL, "实测翻转率,是观测不是界"),
    "flip_r":     (EMPIRICAL, "同上"),
    "flip_in_cert": (CERTIFIED, "认证内翻转须恒 0 —— 判据 sound 的直接证据"),
    "flip_in_cert_r": (CERTIFIED, "同上"),
    "a_hist":     (EMPIRICAL, "收缩因子直方图,观测"),
    "dt":         (EMPIRICAL, "门控中间量,观测"),
    "A":          (EMPIRICAL, "逐层参数,观测"),
    "dt_bias":    (EMPIRICAL, "同上"),
    "rows_trivial": (EMPIRICAL, "计数,非风险量"),
    "skipped_short": (EMPIRICAL, "同上"),
    "pool_skipped": (EMPIRICAL, "同上"),
    "rowlen_mismatch": (EMPIRICAL, "同上"),
    "block_mixed": (EMPIRICAL, "同上"),
    "bands_skipped_dim": (EMPIRICAL, "同上"),
}

#: 未登记即视为未定义 —— 由 tests 保证 meters 产出的每个键都在表里
UNREGISTERED = "unregistered"


def tier_of(metric: str):
    """给一个度量键判档。未登记的一律按 empirical 处理并注明 —— 宁可低估。"""
    for key, (tier, why) in TIER_RULES.items():
        if metric == key or metric.startswith(key + "_") or metric.endswith("_" + key):
            return tier, why
    return UNREGISTERED, "**未登记的度量**:新增 meter 后必须在 TIER_RULES 里登记档位并写明判据"


def tier_summary(snapshot: dict) -> dict:
    """对一份探针快照的所有度量标档,并给出整体档位(取最弱)。"""
    seen = {}
    for slot in snapshot.get("slots", {}).values():
        for k in slot:
            if k.startswith("_") or k in ("block", "rows"):
                continue
            t, why = tier_of(k)
            seen.setdefault(t, {})[k] = why
    if UNREGISTERED in seen:
        # 不许静默降级:未登记说明有人加了 meter 却没想清楚它是哪一档
        raise ValueError(f"存在未登记的度量,先在 TIER_RULES 登记:{sorted(seen[UNREGISTERED])}")
    overall = min(seen, key=lambda t: _ORDER[t]) if seen else EMPIRICAL
    return {"overall": overall,
            "by_tier": {t: sorted(seen.get(t, {})) for t in (CERTIFIED, PARTIAL, EMPIRICAL)},
            "why": {t: seen.get(t, {}) for t in seen},
            "note": "整体档位取最弱 —— 一份快照里只要有 empirical 项,就不能整体称 certified"}
