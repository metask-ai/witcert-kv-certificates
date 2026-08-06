"""P25:RULER 结果的配对显著性检验(红队要求:单次运行不足以声称领先)。

kvpress 的 predictions.csv 含逐样本 (question, task, answer, predicted_answer)。
两个方案在同一批样本上跑,故可做**配对**检验:
  - 配对 bootstrap(10^4 次重采样):差值均值的 95% CI
  - McNemar 检验(逐样本 0/1 命中的配对二项检验)
python p25_significance.py --a <dirA> --b <dirB>
"""
import argparse, glob, json, math, os, random, sys
import csv


def string_match(pred, ans):
    """与 kvpress RULER 打分一致:答案(列表)中任一项出现在预测里即算命中。"""
    try:
        gold = eval(ans) if ans.strip().startswith('[') else [ans]
    except Exception:
        gold = [ans]
    p = (pred or "").lower()
    return 1.0 if any(str(g).lower() in p for g in gold) else 0.0


def load(d):
    f = os.path.join(d, "predictions.csv")
    rows = []
    with open(f, newline='', encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            rows.append((r["task"], r["question"], string_match(r["predicted_answer"], r["answer"])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="方案A结果目录")
    ap.add_argument("--b", required=True, help="方案B结果目录")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    ka = {(t, q): s for t, q, s in A}
    kb = {(t, q): s for t, q, s in B}
    common = sorted(set(ka) & set(kb))
    assert len(common) > 0, "无共同样本"
    da = [ka[k] for k in common]
    db = [kb[k] for k in common]
    n = len(common)
    ma, mb = sum(da) / n, sum(db) / n
    diff = [x - y for x, y in zip(da, db)]
    md = sum(diff) / n

    # 配对 bootstrap
    random.seed(0)
    boots = []
    for _ in range(args.boot):
        idx = [random.randrange(n) for _ in range(n)]
        boots.append(sum(diff[i] for i in idx) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot)]
    p_boot = 2 * min(sum(1 for b in boots if b <= 0), sum(1 for b in boots if b >= 0)) / args.boot

    # McNemar(A对B错 vs A错B对)
    b01 = sum(1 for x, y in zip(da, db) if x > y)   # A 对 B 错
    b10 = sum(1 for x, y in zip(da, db) if x < y)   # A 错 B 对
    if b01 + b10 > 0:
        chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
        p_mc = math.erfc(math.sqrt(chi2 / 2))        # 卡方(df=1)的双侧 p
    else:
        chi2, p_mc = 0.0, 1.0

    print(f"=== 配对显著性检验({n} 个配对样本) ===")
    print(f"{args.name_a}: {ma*100:.2f}   {args.name_b}: {mb*100:.2f}   差值: {md*100:+.2f} 分")
    print(f"配对 bootstrap 95% CI: [{lo*100:+.2f}, {hi*100:+.2f}]  (p≈{p_boot:.4f})")
    print(f"McNemar: {args.name_a}对/{args.name_b}错={b01}, 反向={b10}, χ²={chi2:.3f}, p={p_mc:.4f}")
    sig = "显著(95%)" if (lo > 0 or hi < 0) else "不显著(95% CI 跨零)"
    print(f"结论:{sig}")
    json.dump({"n": n, "mean_a": ma, "mean_b": mb, "diff": md,
               "ci95": [lo, hi], "p_bootstrap": p_boot,
               "mcnemar": {"b01": b01, "b10": b10, "chi2": chi2, "p": p_mc},
               "significant_95": bool(lo > 0 or hi < 0)},
              open(os.path.join(os.path.dirname(__file__), "out",
                                f"p25_sig_{args.name_a}_vs_{args.name_b}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
