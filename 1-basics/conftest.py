"""本地跑官方测试的平台补丁（仅 Windows 生效，对 Linux/macOS 完全无副作用）。

两件事，都是官方测试在 Windows 上的水土不服，与我们的实现无关：

1. `import resource`
   tests/test_tokenizer.py 在**模块顶层** `import resource`，而 resource 是 Unix-only
   的标准库模块，Windows 上的 CPython 根本没有。真正用到它的两个用例虽然写了
   skipif(not linux)，但 import 失败发生在收集阶段，skipif 来不及生效，整个文件会
   直接 collection error。这里把它换成一个最小 stub，那俩用例依然会被 skip 掉。

2. `open()` 的默认编码
   官方测试读 fixture 时用的是裸 `open(path)`（没有 encoding=），在中文 Windows 上
   默认走 cp936。而 gpt2_merges.txt 里是 GPT-2 b2u 的 `Ġ`/`Ċ`，其 UTF-8 字节
   `C4 A0` 会被 cp936 解成 `臓`，于是 `gpt2_byte_decoder['臓']` 抛 KeyError。
   这里在「默认编码不是 UTF-8」时，给所有文本模式的 open 补上 encoding="utf-8"。
   （官方测试所有 fixture 都是 UTF-8，二进制模式不受影响。）
"""

import builtins
import locale
import sys

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    import types

    _stub = types.ModuleType("resource")
    _stub.RLIMIT_AS = 0
    _stub.getrlimit = lambda which: (0, 0)
    _stub.setrlimit = lambda which, limits: None
    sys.modules["resource"] = _stub


def _is_utf8_default() -> bool:
    return locale.getpreferredencoding(False).lower().replace("-", "") in ("utf8", "cp65001")


if not _is_utf8_default():
    _real_open = builtins.open

    def _utf8_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, *args, **kwargs):
        if encoding is None and "b" not in mode:
            encoding = "utf-8"
        return _real_open(file, mode, buffering, encoding, errors, newline, *args, **kwargs)

    builtins.open = _utf8_open
