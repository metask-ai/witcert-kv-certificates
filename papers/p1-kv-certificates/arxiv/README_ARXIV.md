# arXiv 提交包

## 状态
- `main.tex` — **arXiv release candidate** (2026-07-30):标题、完整英文摘要、各节正文全部译完并与 `../draft_zh_v1.0.md`(中文定稿,唯一真理源)逐数字对齐。含 §5.x 长 CoT、§6.3c 认证—回退闭环、§6.3d 块级换页、§6.3e 设计空间、§6.3f 端到端真实生成、§6.6 SGLang 集成、§7 四重独立实现交叉复核。作者为 Fanzhe Wei 与 Li Liu，单位均为 Metask Lab。
  - **改数字前必须先改中文稿**;本文件不得独立引入任何数字。
- `refs.bib` — 13 条核心文献。
- 编译:`pdflatex main && bibtex main && pdflatex main && pdflatex main`

## 提交时需选择
1. 分类:建议 primary `cs.LG`, cross-list `cs.DC`
2. 许可证:建议 CC BY 4.0

## 提交步骤(需你在 arXiv 账号下执行)
1. 上传已生成的 `witcert_arxiv_2026-07-30.tar.gz`
2. arxiv.org → Submit → 上传 → 摘要用 `../abstract_en.md` → 选分类 → 提交
3. 同步 `gh repo edit wayfind/witcert --visibility public`(论文已承诺开放)
