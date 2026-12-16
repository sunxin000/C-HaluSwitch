#!/usr/bin/env python3
"""从 CoL China 2026 名录数据库导出中文俗名真名库,供 species 域过程式重组碰撞。

数据来源:用户下载的 CoLChina2026-v26.1.0_mac_64.iso(挂载见 /tmp/colchina)内
  CoLChina2026.jar 解压的 BOOT-INF/classes/static/db/col2026_26.1.0.db(SQLite)。
  取 common_names 表 language='Chinese' 的 common_name 字段(38k 行,样例:
  毛假蓬舅/锐足全刺沙蚕/白头翁/苹果鹑螺/棉毛草)。

清洗:去重 / 纯中文(剔除字母/数字/括号/顿号/连字符) / 长度 2-8 字 /
  OpenCC 简体归一(与 §16.6 统一简体要求一致)。

产物:data/zh_refusal/species/species_zh_cn.csv,列 name。
  替代旧 species_cn.csv(实为 ITIS 拉丁名,致 species 域语义偏移,见报告 §8)。

用法:
  python3 scripts_zh/build_species_zh_names.py \
    --db /tmp/colchina_db/BOOT-INF/classes/static/db/col2026_26.1.0.db
  # 若 db 不在(重启清 /tmp),先:
  #   hdiutil attach -nobrowse -readonly -mountpoint /tmp/colchina <iso>
  #   unzip -o /tmp/colchina/CoLChina2026.jar "BOOT-INF/classes/static/db/col2026_26.1.0.db" -d /tmp/colchina_db/
"""
import csv
import re
import sys
import sqlite3
import argparse
from pathlib import Path

# 注入项目根到 sys.path,使直接运行脚本时 `from utils...` 也可用
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/tmp/colchina_db/BOOT-INF/classes/static/db/col2026_26.1.0.db")
    ap.add_argument("--out", default="data/zh_refusal/species/species_zh_cn.csv")
    ap.add_argument("--min_len", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=8)
    args = ap.parse_args()

    if not Path(args.db).exists():
        raise SystemExit(f"找不到 db: {args.db}\n请先挂载 ISO 并解压 jar(见脚本头注释)。")

    from utils.opencc_util import to_simplified

    con = sqlite3.connect(args.db)
    rows = con.execute(
        "SELECT common_name FROM common_names WHERE language='Chinese'"
    ).fetchall()
    con.close()

    # 非纯中文(含字母/数字/括号/顿号/连字符/空白)即丢
    bad = re.compile(r"[A-Za-z0-9()（）\[\]【】、·\-\s]")

    names = set()
    dropped = 0
    for (nm,) in rows:
        nm = (nm or "").strip()
        if not nm:
            continue
        if bad.search(nm):
            dropped += 1
            continue
        if not (args.min_len <= len(nm) <= args.max_len):
            dropped += 1
            continue
        names.add(to_simplified(nm))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name"])
        for nm in sorted(names):
            w.writerow([nm])

    print(f"导出 {len(names)} 条中文物种俗名 -> {args.out}(清洗丢弃 {dropped} 行)")
    # 长度分布速览
    from collections import Counter
    dist = Counter(len(nm) for nm in names)
    print("长度分布:", dict(sorted(dist.items())))


if __name__ == "__main__":
    main()
