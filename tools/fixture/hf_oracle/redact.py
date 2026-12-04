"""模板控制串脱敏(共用)。

诊断面会把渲染后的 prompt / top-K piece 打进终端,而 chat 模板的控制串形态
一旦被回显,可能直接切断助手输出。所有面向人的打印一律先过这里。
"""
import re

_PAT = re.compile(r"<[^<>\n]{0,80}>")
_MARKS = ("｜", "▁")  # 全角竖线 / 下划线条带:控制串里最常见的两个非 ASCII 构件


def redact(text: str) -> str:
    """把控制串形态的 `<...>` 换成 `[CTRL:<unicode-escape>]`(纯 ASCII,可安全打印)。"""

    def one(m: re.Match) -> str:
        s = m.group(0)
        if any(ch in s for ch in _MARKS) or "|" in s:
            esc = s.encode("unicode_escape").decode("ascii")
            return f"[CTRL:{esc[:48]}]"
        return s

    return _PAT.sub(one, text).replace("｜", "[BAR]").replace("▁", "[US]")


def show(text: str) -> str:
    """打印前统一走这里(顺带压掉换行,避免表格被打散)。"""
    return redact(text).replace("\n", "\\n")
