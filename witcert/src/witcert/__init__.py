# -*- coding: utf-8 -*-
"""witcert —— 可复用库:运行时尺子平台、算子、参考实现。

    probe/      注意力记忆的运行时可观测性平台(注入/度量/验收)
    kernels/    算子实现(packed cache、tiled attention、量化)
    operators/  参考实现与证书数学的独立实现(用于交叉校验)

实验脚本在 experiments/,论文在 papers/,形式化证明在 formal/。
布局约定见仓库根的 REPO_LAYOUT.md。
"""
__version__ = "0.2.0"
