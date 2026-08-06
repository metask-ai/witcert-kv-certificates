# 定理陈述(由 Lean 编译产出)

**本文件由 `tools/lean_extract.py` 生成 —— 内容来自 `formal/Export.lean` 的 Lean 导出,
不是从源码抄的。** 类型是 elaborate 之后由 Lean 自带 pretty-printer 渲染的;
每条定理的公理依赖由 `collectAxioms` 机器给出。想在论文里写一个没证的定理,它编译不出来。

核心定理 4 条;另有支撑引理 16 条(多为零依赖层的 typeclass 样板,仅为公理审计完整性列出,对外表述不计入定理数)。

## Mathlib 层(ℝ / 测度论)

### `WitCert.A_blockwise_eq_perToken` **【L4: proof-kernel refinement (blockwise = per-token)】**

来源 `formal/WitCert/Refinement.lean:38`;公理依赖(Lean 给出):propext、Quot.sound、Classical.choice

```lean
∀ {ι : Type u_1} {β : Type u_2} [inst : Fintype ι] [inst_1 : DecidableEq β] (p : ι → ℝ) (blk : ι → β) (wB : β → ℝ)
  (B : Finset β), (∀ (t : ι), blk t ∈ B) → WitCert.A_blockwise p blk wB B = WitCert.A_perToken p fun t => wB (blk t)
```

### `WitCert.request_budget_sound` **【L3: request-level union budget】**

来源 `formal/WitCert/RequestBudget.lean:23`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ {Ω : Type u_1} [inst : MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) {n : ℕ} (E : Fin n → Set Ω)
  (δloc δreq : ENNReal), (∀ (i : Fin n), μ (E i) ≤ δloc) → ↑n * δloc ≤ δreq → μ (⋃ i, E i) ≤ δreq
```

### `WitCert.sinh_le_mul_exp_sq_div_six` **【L2 core: sub-Gaussian proxy of uniform dither】**

来源 `formal/WitCert/UniformDither.lean:57`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ (x : ℝ), 0 ≤ x → Real.sinh x ≤ x * Real.exp (x ^ 2 / 6)
```

### `WitCert.tv_le_eform` **【L1 main theorem: e-form TV bound for softmax perturbation】**

来源 `formal/WitCert/SoftmaxTV.lean:127`;公理依赖(Lean 给出):propext、Quot.sound、Classical.choice

```lean
∀ {ι : Type u_1} [inst : Fintype ι] (p ptilde ε c : ι → ℝ),
  (∀ (t : ι), 0 ≤ ptilde t) →
    ∑ t : ι, ptilde t = 1 →
      (∀ (t : ι), 0 ≤ c t) →
        (∀ (t : ι), |ε t| ≤ c t) →
          0 < WitCert.Znorm ptilde ε →
            (∀ (t : ι), p t = ptilde t * Real.exp (-ε t) / WitCert.Znorm ptilde ε) →
              WitCert.TV p ptilde ≤ 1 / 2 * (WitCert.Acert ptilde c ^ 2 - 1)
```

### `WitCert.Acert_ge_one`

来源 `formal/WitCert/SoftmaxTV.lean:34`;公理依赖(Lean 给出):propext、Quot.sound、Classical.choice

```lean
∀ {ι : Type u_1} [inst : Fintype ι] (p c : ι → ℝ),
  (∀ (t : ι), 0 ≤ p t) → ∑ t : ι, p t = 1 → (∀ (t : ι), 0 ≤ c t) → 1 ≤ WitCert.Acert p c
```

### `WitCert.Znorm_le_Acert`

来源 `formal/WitCert/SoftmaxTV.lean:82`;公理依赖(Lean 给出):propext、Quot.sound、Classical.choice

```lean
∀ {ι : Type u_1} [inst : Fintype ι] (ptilde ε c : ι → ℝ),
  (∀ (t : ι), 0 ≤ ptilde t) → (∀ (t : ι), -ε t ≤ c t) → WitCert.Znorm ptilde ε ≤ WitCert.Acert ptilde c
```

### `WitCert.deltaLocal_budget`

来源 `formal/WitCert/RequestBudget.lean:36`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ (δreq : ℝ) (L H T : ℕ), 0 < L * H * T → ↑(L * H * T) * WitCert.deltaLocal δreq L H T = δreq
```

### `WitCert.one_le_Acert_mul_Znorm`

来源 `formal/WitCert/SoftmaxTV.lean:52`;公理依赖(Lean 给出):propext、Quot.sound、Classical.choice

```lean
∀ {ι : Type u_1} [inst : Fintype ι] (ptilde ε c : ι → ℝ),
  (∀ (t : ι), 0 ≤ ptilde t) →
    ∑ t : ι, ptilde t = 1 → (∀ (t : ι), ε t ≤ c t) → 1 ≤ WitCert.Acert ptilde c * WitCert.Znorm ptilde ε
```

### `WitCert.pointwise_ratio_bound`

来源 `formal/WitCert/SoftmaxTV.lean:90`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ (a z A b : ℝ), 0 < z → 0 < b → 1 ≤ A → a ≤ b → 1 / b ≤ a → 1 ≤ A * z → z ≤ A → |a / z - 1| ≤ A * b - 1
```

### `WitCert.six_pow_mul_factorial_le`

来源 `formal/WitCert/UniformDither.lean:32`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ (n : ℕ), 6 ^ n * n.factorial ≤ (2 * n + 1).factorial
```

### `WitCert.uniformProxy_eq_variance`

来源 `formal/WitCert/UniformDither.lean:85`;公理依赖(Lean 给出):propext、Classical.choice、Quot.sound

```lean
∀ (s : ℝ), WitCert.uniformProxy s = s ^ 2 / 12
```

## 零依赖层(秒级 CI)

### `WitCert.blockwise_eq_perTokenGrouped`

来源 `formal/standalone/Refinement.lean:79`;公理依赖(Lean 给出):propext

```lean
∀ {α : Type} [D : WitCert.DistribSum α] (groups : List (α × List α)),
  WitCert.blockwise groups = WitCert.perTokenGrouped groups
```

### `WitCert.fact_two_step`

来源 `formal/standalone/Factorial.lean:25`;公理依赖(Lean 给出):propext、Quot.sound

```lean
∀ (k : Nat), WitCert.fact (2 * k + 3) = (2 * k + 2) * (2 * k + 3) * WitCert.fact (2 * k + 1)
```

### `WitCert.lsum_le_nsmul`

来源 `formal/standalone/Budget.lean:54`;公理依赖(Lean 给出):无(纯计算)

```lean
∀ {α : Type} [O : WitCert.OrdAdd α] (d : α) (xs : List α),
  (∀ (x : α), x ∈ xs → WitCert.OrdAdd.le x d) → WitCert.OrdAdd.le (WitCert.lsum xs) (WitCert.nsmul xs.length d)
```

### `WitCert.perToken_eq_mul_lsum`

来源 `formal/standalone/Refinement.lean:57`;公理依赖(Lean 给出):propext

```lean
∀ {α : Type} [D : WitCert.DistribSum α] (w : α) (ps : List α),
  WitCert.perToken w ps = WitCert.DistribSum.mul w (WitCert.lsum ps)
```

### `WitCert.psum_mono`

来源 `formal/standalone/EForm.lean:39`;公理依赖(Lean 给出):propext

```lean
∀ (l : List (Int × Int)), (∀ (x : Int × Int), x ∈ l → x.fst ≤ x.snd) → (WitCert.psum l).fst ≤ (WitCert.psum l).snd
```

### `WitCert.request_budget_compose`

来源 `formal/standalone/Budget.lean:69`;公理依赖(Lean 给出):无(纯计算)

```lean
∀ {α : Type} [O : WitCert.OrdAdd α] (Punion : α) (probs : List α) (δloc δreq : α),
  WitCert.OrdAdd.le Punion (WitCert.lsum probs) →
    (∀ (p : α), p ∈ probs → WitCert.OrdAdd.le p δloc) →
      WitCert.OrdAdd.le (WitCert.nsmul probs.length δloc) δreq → WitCert.OrdAdd.le Punion δreq
```

### `WitCert.six_mul_succ_le`

来源 `formal/standalone/Factorial.lean:16`;公理依赖(Lean 给出):propext、Quot.sound

```lean
∀ (k : Nat), 6 * (k + 1) ≤ (2 * k + 2) * (2 * k + 3)
```

### `WitCert.six_pow_mul_fact_le`

来源 `formal/standalone/Factorial.lean:42`;公理依赖(Lean 给出):propext、Quot.sound

```lean
∀ (k : Nat), 6 ^ k * WitCert.fact k ≤ WitCert.fact (2 * k + 1)
```

### `WitCert.sq_add_one_ge_two_mul`

来源 `formal/standalone/EForm.lean:14`;公理依赖(Lean 给出):propext、Quot.sound

```lean
∀ (x : Int), 2 * x ≤ x * x + 1
```
