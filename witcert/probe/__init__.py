# -*- coding: utf-8 -*-
"""witcert.probe —— 注意力记忆的运行时尺子,可插拔到任意 serving 栈。

四层,各司其职,新接架构只动最上面一层:

    sites.py    注入点声明(每架构:钩在哪、传什么、期望命中几次)
    extract.py  架构适配(取张量 + 造有效性掩码)
    meters.py   尺子数学(带范数见证 / top-k 边界 / 状态收缩)—— 与架构无关
    runtime.py  进程内状态与落盘 —— 强制 (owner, 层, 路径) 三重分键 + coverage

    inject.py   通用注入器(锚点精确匹配 + 命中数断言 + 语法自检 + 自动还原)
    verify.py   验收门(覆盖 -> 量纲 -> soundness,顺序固定,前一步不过后面作废)

用法:

    export PYTHONPATH=/path/to/rsc/src:$PYTHONPATH
    python -m witcert.probe.inject list
    python -m witcert.probe.inject apply dsv4-entry
    WITCERT_PROBE=1 WITCERT_PROBE_FILE=/tmp/wc.json python -m sglang.launch_server ...
    python -m witcert.probe.verify '/tmp/wc.json.rank*' --expect-layers 43
    python -m witcert.probe.inject revert --all

接新架构见 README.md 的三步清单。
"""

__all__ = ["meters", "runtime", "extract", "sites", "inject", "verify"]
__version__ = "0.1.0"
