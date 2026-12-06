#!/usr/bin/env python3
"""**算子在流上的执行顺序**速查 + 错位检测（L4，2026-12-05）。

用法：
    nsys profile --trace=cuda --sample=none --cpuctxsw=none -o /tmp/x <二进制> ...
    nsys export --type sqlite -o /tmp/x.sqlite /tmp/x.nsys-rep
    python3 tools/fixture/l4-order.py /tmp/x.sqlite [打印条数]

输出三块：
  1. 时间线（按开始时间）：时间戳 / 种类 / 流 / 名字 / 字节数
  2. **错位检测**：一个 memset/拷贝在某条流上跑，期间**另一条流**上有核在跑，
     且两者之间没有任何同步类 API（stream sync / event / 全设备 sync）—— 就是
     "生产者还没落地，消费者已经开跑"的形状。
  3. 按流的分段统计（谁在几条流上交替，交替点在哪）。
"""

import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/l4t.sqlite"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 80

cur = sqlite3.connect(DB).cursor()
names = dict(cur.execute("select id, value from StringIds"))

rows = []  # (start, end, stream, kind, name, bytes)
for table, kind, name_col in (
    ("CUPTI_ACTIVITY_KIND_KERNEL", "KERNEL", "shortName"),
    ("CUPTI_ACTIVITY_KIND_MEMSET", "MEMSET", None),
    ("CUPTI_ACTIVITY_KIND_MEMCPY", "MEMCPY", None),
):
    cols = "streamId, start, end" + (f", {name_col}" if name_col else ", 0")
    by = "" if name_col else ", bytes"
    try:
        for row in cur.execute(f"select {cols}{by} from {table}"):
            st, a, b, n = row[:4]
            nbytes = row[4] if len(row) > 4 else 0
            rows.append((a, b, st, kind, names.get(n, "?") if name_col else "(memset/copy)", nbytes))
    except sqlite3.Error as e:  # 该 trace 没采这类活动
        print(f"[warn] {table}: {e}")

rows.sort()
t0 = rows[0][0] if rows else 0
print(f"=== 1. 时间线（共 {len(rows)} 条，前 {LIMIT} 条；t0={t0}）===")
for a, b, s, k, n, by in rows[:LIMIT]:
    extra = f"{by}B" if by else ""
    print(f"{(a - t0) / 1e6:9.3f}ms {k:6s} s{s:<3d} {n[:56]:56s} {extra}")

# ---- 2. 错位检测：跨流重叠且无同步 ----
print("\n=== 2. 跨流重叠（拷贝/清零 vs 别的流上的核）===")
hits = 0
for a, b, s, k, n, _ in rows:
    if k == "KERNEL":
        continue
    for a2, b2, s2, k2, n2, _ in rows:
        if k2 != "KERNEL" or s2 == s:
            continue
        if a2 < b and b2 > a:  # 时间上重叠
            print(
                f"  ! {k} s{s} {n[:28]} [{a}..{b}] 与 KERNEL s{s2} {n2[:28]} [{a2}..{b2}] 重叠"
            )
            hits += 1
            break
    if hits >= 12:
        break
if hits == 0:
    print("  （无跨流重叠：所有拷贝/清零与核都在同一条流上，或完全串行）")

# ---- 3. 按流分段 ----
print("\n=== 3. 流的交替次数（谁在几流之间来回切）===")
switches, last = 0, None
for a, b, s, k, n, _ in rows:
    if last is not None and s != last:
        switches += 1
    last = s
streams = sorted({r[2] for r in rows})
print(f"  流集合 = {streams}；总切换 {switches} 次")
for s in streams:
    c = sum(1 for r in rows if r[2] == s)
    print(f"  s{s}: {c} 条活动")
