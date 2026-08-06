# MLSys Artifact 说明(**已定:方案 B,半开**;2026-07-31 用户拍板)

核心程序资产(witness/certificate kernel 本体与 SGLang serving 补丁)**不随论文开源**
—— 项目既定规矩。artifact 覆盖以下内容,由 `tools/make_release.py` 按
`RELEASE.toml` 清单生成,三关(清单拷贝 / 泄露扫描与脱敏 / 复现入口自证)任一不过不出包:

## artifact 内容
- **数学**:Lean 4 全部定理(零 sorry,公理仅 propext/Classical.choice/Quot.sound),
  被撤回界的反例与 500,000 次对抗套件(回归守卫形式)
- **数字可回溯**:全部原始结果 JSON + canon 生成器 + 论文数字守卫
  (`python3 tools/make_canon.py && python3 tests/test_paper_claims.py` 一键校验:
  论文里每个数字都能追到 JSON,任何不符即红)
- **协议复现**:模拟量化协议的完整脚本(不依赖闭源 kernel),
  RULER/LongBench-E 评测协议与基线配置
- **论文正文对应声明**:系统路径(fused kernel、packed store、serving 接线)为
  闭源实现;论文对其的全部主张由上述守卫与原始 JSON 背书,
  重新执行系统路径需要闭源组件,如实写明,不假装可复现

## 不入包(核心资产)
`src/witcert/**`(尺子平台与算子)/ `integration/**`(serving 补丁)——
见 RELEASE.toml [exclude] 段,与本决定一致。

## 署名(camera-ready)
录用后作者区:**Fanzhe Wei, Li Liu**(2026-07-31 用户确认)。
投稿态保持匿名;main.tex 中已备注释掉的 camera-ready 作者块,录用后一次切换。

## 匿名注意
会议只收 PDF(已匿名)。**若 artifact 随投稿匿名提交**(AE 早于录用),
打包前须临时剥离:本文件"署名"段、main.tex 的 camera-ready 注释块 ——
`make_release.py` 的泄露扫描按词表扫,把两位作者名加进扫描词表即可兜底。
