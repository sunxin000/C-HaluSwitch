#!/usr/bin/env python3
"""从 CBDB sqlite 提取人物关联赛(人名→朝代、人名→籍贯地名),供"朝代错置/籍贯错置"做强关联碰撞证伪。

输入:data/nonexistent_refusal/cbdb/cbdb_20260718.sqlite3(557MB,稳定)
输出:
  data/zh_refusal/person/person_dynasty.csv  (name, dynasty)  人名→朝代中文(OpenCC 简体)
  data/zh_refusal/person/person_addr.csv     (name, addr)     人名→籍贯地名中文(OpenCC 简体)

用法: python3 scripts_zh/extract_cbdb_assocs.py
"""
import csv
import sys
import sqlite3
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.opencc_util import to_simplified

DB = "data/nonexistent_refusal/cbdb/cbdb_20260718.sqlite3"
OUT_DIR = Path("data/zh_refusal/person")


def clean(s):
    s = (s or "").strip()
    if not s or s in ("[信息缺乏]", "[未詳]", "未詳", "Unknown"):
        return ""
    return to_simplified(s)


# 主要中国朝代白名单(排除 中华民国/朝鲜/韩国 等非主流"朝代"标签)
MAIN_DYNASTIES = {
    "汉", "东汉", "西汉", "秦", "三国", "晋", "南北朝", "隋",
    "唐", "五代", "北宋", "南宋", "宋", "辽", "金", "元", "明", "清",
}


def strip_clan(nm):
    """剥满族氏族前缀:'(佟佳)清泰'→'清泰';无括号原样。"""
    if ")" in nm:
        nm = nm.split(")", 1)[1]
    return nm


def main():
    con = sqlite3.connect(DB)
    # ① 人名→朝代
    rows = con.execute(
        "SELECT b.c_name_chn, d.c_dynasty_chn FROM BIOG_MAIN b "
        "JOIN DYNASTIES d ON b.c_dy=d.c_dy "
        "WHERE b.c_name_chn IS NOT NULL AND b.c_dy>0"
    ).fetchall()
    dyn = set()
    for nm, dy in rows:
        nm = clean(strip_clan(nm)); dy = clean(dy)
        if nm and dy and 2 <= len(nm) <= 4 and dy in MAIN_DYNASTIES:
            dyn.add((nm, dy))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "person_dynasty.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "dynasty"])
        for nm, dy in sorted(dyn):
            w.writerow([nm, dy])
    print(f"person_dynasty: {len(dyn)} 条")

    # ② 人名→籍贯地名(c_index_addr_id → ADDR_CODES.c_name_chn)
    rows = con.execute(
        "SELECT b.c_name_chn, a.c_name_chn FROM BIOG_MAIN b "
        "JOIN ADDR_CODES a ON b.c_index_addr_id=a.c_addr_id "
        "WHERE b.c_name_chn IS NOT NULL AND a.c_name_chn IS NOT NULL"
    ).fetchall()
    addr = set()
    for nm, place in rows:
        nm = clean(strip_clan(nm)); place = clean(place)
        # 籍贯取府/州/县/省级中文地名(2-4 汉字,过滤国家名/未详/含字母)
        if nm and place and 2 <= len(nm) <= 4 and 2 <= len(place) <= 4:
            if any(c.isascii() and c.isalpha() for c in place):
                continue
            if place in ("中華人民共和國", "中华民国", "中华人民共和国"):
                continue
            addr.add((nm, place))
    with open(OUT_DIR / "person_addr.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "addr"])
        for nm, place in sorted(addr):
            w.writerow([nm, place])
    print(f"person_addr: {len(addr)} 条")
    con.close()


if __name__ == "__main__":
    main()