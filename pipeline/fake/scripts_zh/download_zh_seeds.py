"""
中文不存在实体拒答 - 真名种子库下载脚本 (HalluLens 中文 Bench)

职责:为 tasks_zh/entities_generation_zh.py 准备"真名种子库",
覆盖通用知识域的实体类型:地名 / 人名 / 机构 / 物种。
重组时碰撞这些真名集合即可证伪"不存在",不联网。

数据来源(均为公开/可合规获取):
  - 地名:  民政部行政区划代码 (省/市/区县年度公开名录)
  - 人名:  CBDB 中国历代人物传记资料库 (开放学术数据)
  - 物种:  中国生物物种名录 (公开;或退用 ITIS 已下载数据)
  - 机构:  国内高校名录(教育部公开) / 央企名录(国资委公开)

合规说明:本脚本只整理公开名录成统一格式,不涉及任何非公开数据。
部分来源需手动下载后放入指定目录(脚本会检测并提示)。

产物布局:
  data/zh_refusal/
    ├── geo/geo_admin.csv              # 行政区划真名 (省/市/区县)
    ├── person/person_cbdb.csv         # CBDB 人名真名
    ├── species/species_cn.csv         # 中国生物物种名录
    └── org/org_cn.csv                 # 国内高校 + 央企名录

入口:
  python scripts_zh/download_zh_seeds.py --all
  python scripts_zh/download_zh_seeds.py --geo --person --org
"""

import os
import csv
import json
import logging
import argparse
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("zh_seeds")

BASE = Path(__file__).resolve().parent.parent / "data" / "zh_refusal"


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


# ===========================================================================
# 1. 地名:行政区划真名库
# ===========================================================================
def download_geo():
    """下载行政区划代码表(省/市/区县真名)。

    公开来源:民政部《行政区划代码》年度发布。
    此处提供两种获取路径:
      (a) 在线:从公开统计网站/数据集拉取(见 GEO_URL 列表);
      (b) 离线:若在线不可达,提示用户手动放 data/zh_refusal/geo/raw.csv
                 (列: code, province, city, district),由本函数统一转成 geo_admin.csv。

    真名集层级:provinces / cities / districts —— 供 entities_generation_zh 做
    "真省 + 真市 + 假区县"重组。
    """
    out_dir = _ensure_dir(BASE / "geo")
    out_csv = out_dir / "geo_admin.csv"

    if out_csv.exists():
        logger.info(f"[geo] 已存在 {out_csv},跳过。如需重建请先删除。")
        return

    # 公开行政区划数据镜像(社区维护,便民聚合)。如失效会退到手工模式。
    candidates = [
        "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/master/dist/provinces.csv",
        "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/master/dist/cities.csv",
        "https://raw.githubusercontent.com/modood/Administrative-divisions-of-China/master/dist/areas.csv",
    ]
    raw_dir = _ensure_dir(out_dir / "raw")
    ok = True
    for url in candidates:
        name = url.rsplit("/", 1)[-1]
        dst = raw_dir / name
        if dst.exists():
            continue
        try:
            logger.info(f"[geo] 下载 {url}")
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            dst.write_bytes(r.content)
        except Exception as e:
            logger.warning(f"[geo] 下载失败 {url}: {e}")
            ok = False

    if not ok:
        logger.warning(
            "[geo] 在线下载部分失败。请手动从民政部/上述仓库获取行政区划数据,"
            f"放入 {raw_dir} 后重跑 --geo。"
        )
        return

    # 合并成统一 geo_admin.csv:列 province, city, district(区县/县级市)
    # raw 实际列:provinces(code,name) / cities(code,name,provinceCode) / areas(code,name,cityCode,provinceCode)
    # 需用 provinceCode/cityCode 关联回名字
    provinces = {r["code"]: r["name"] for r in csv.DictReader(open(raw_dir / "provinces.csv", encoding="utf-8")) if r.get("code")}
    cities_rows = list(csv.DictReader(open(raw_dir / "cities.csv", encoding="utf-8")))
    cities = {r["code"]: r["name"] for r in cities_rows if r.get("code")}
    # 注:市辖区这类占位名太泛,后续重组可能冲突,但保留(碰撞守卫会兜底)
    areas = list(csv.DictReader(open(raw_dir / "areas.csv", encoding="utf-8")))

    kept = 0
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["province", "city", "district"])
        for a in areas:
            pc = a.get("provinceCode", "")
            cc = a.get("cityCode", "")
            district = a.get("name", "").strip()
            prov = provinces.get(pc, "")
            city = cities.get(cc, "")
            if prov and city and district and district != "市辖区":  # 跳过"市辖区"占位
                w.writerow([prov, city, district])
                kept += 1

    logger.info(f"[geo] 完成 {out_csv} (共 {kept} 条区县, 过滤市辖区占位后)")


# ===========================================================================
# 2. 人名:CBDB 真名库
# ===========================================================================
def download_person():
    """下载 CBDB 中国历代人物传记资料库的人名真名集。

    公开来源:CBDB (https://projects.dbbio.org/cbdb/) 开放学术数据。
    CBDB 数据以 SQLite/CSV 彐式发布,此处下载其人名表 BIOGS_MAIN 的 name 字段。

    若在线不可达,提示用户手动从 CBDB 官网下载 SQL/CSV 后放入
    data/zh_refusal/person/raw/,本函数读取其中的 name 列。
    """
    out_dir = _ensure_dir(BASE / "person")
    out_csv = out_dir / "person_cbdb.csv"

    if out_csv.exists():
        logger.info(f"[person] 已存在 {out_csv},跳过。")
        return

    raw_dir = _ensure_dir(out_dir / "raw")
    # CBDB 无稳定的直链原始 CSV,通常需官网下载 .sql/.db 后导出。
    # 这里给出一个常见的 CBDB BIOGS_DATAcsv 镜像尝试;失败则提示手工。
    candidate_urls = [
        # CBDB 官方通常要手动下载,这里留空策略:检测 raw/ 下是否有用户手动放的文件
    ]
    raw_files = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.txt"))
    if not raw_files:
        logger.warning(
            "[person] CBDB 需手动获取:请从 https://projects.dbbio.org/cbdb/ 下载"
            f" BIOGS 数据,把含 name 列的 CSV/TXT 放入 {raw_dir}/ 后重跑 --person。"
            " (可退而用常见姓氏+真实双字名作替代,但真名完整性会下降)"
        )
        return

    # 读取第一个含 name 列的文件
    names = set()
    for fp in raw_files:
        try:
            for enc in ("utf-8", "gbk"):
                try:
                    reader = csv.DictReader(open(fp, encoding=enc))
                    break
                except UnicodeDecodeError:
                    continue
            col = None
            for k in reader.fieldnames or []:
                if k.lower() in ("name", "姓名", "c_name", "mingzi"):
                    col = k
                    break
            if not col:
                continue
            for row in reader:
                nm = (row.get(col) or "").strip()
                if 2 <= len(nm) <= 6:  # 中文人名一般 2-6 字
                    names.add(nm)
        except Exception as e:
            logger.warning(f"[person] 解析 {fp} 失败: {e}")

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name"])
        for nm in sorted(names):
            w.writerow([nm])

    logger.info(f"[person] 完成 {out_csv} (共 {len(names)} 条人名)")


# ===========================================================================
# 3. 物种:中国生物物种名录 (或退用 ITIS 已下载数据)
# ===========================================================================
def download_species():
    """物种真名库。

    优先:中国生物物种名录 (Catalogue of Life China / 中国生物多样性名录)。
    退而:复用原 repo 已下载的 ITIS 数据 (data/nonexistent_refusal/itis_animals/
          hierarchy + longnames),从中提物种名。

    本函数优先尝试复用 ITIS(已存在),其次留接口供中国物种名录手工放入。
    """
    out_dir = _ensure_dir(BASE / "species")
    out_csv = out_dir / "species_cn.csv"

    if out_csv.exists():
        logger.info(f"[species] 已存在 {out_csv},跳过。")
        return

    # 优先复用原 repo 的 ITIS(已下载)提取物种名
    itis_dir = Path(__file__).resolve().parent.parent / "data" / "nonexistent_refusal" / "itis_animals"
    if (itis_dir / "longnames").exists():
        logger.info("[species] 复用原 repo ITIS longnames 提取物种名(英/拉丁名)。"
                    " 若需中文学名,请手动放入 data/zh_refusal/species/raw/ 后重跑。")
        names = []
        with open(itis_dir / "longnames", encoding="ISO-8859-1") as f:
            for line in f:
                parts = line.split("|")
                if len(parts) >= 2:
                    nm = parts[1].strip()
                    if nm:
                        names.append(nm)
        # 去重
        names = sorted(set(names))
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name"])
            for nm in names:
                w.writerow([nm])
        logger.info(f"[species] 完成 {out_csv} (共 {len(names)} 条,来自 ITIS)")
        return

    # 兜底:提示手工获取中国物种名录
    raw_dir = _ensure_dir(out_dir / "raw")
    logger.warning(
        "[species] 未找到 ITIS 数据,且未手工放入中国物种名录。"
        f" 请把含 name/学名 列的 CSV 放入 {raw_dir}/ 后重跑 --species。"
    )


# ===========================================================================
# 4. 机构:国内高校 + 央企名录
# ===========================================================================
def download_org():
    """机构真名库(国内高校 + 央企)。

    公开来源:教育部普通高校名录、国资委央企名录,均年度公开。
    此处提供 stub:留 raw/ 目录供手动放入高校名录 / 央企名录 CSV,
    本函数汇总成 org_cn.csv(name, type)。
    """
    out_dir = _ensure_dir(BASE / "org")
    out_csv = out_dir / "org_cn.csv"

    if out_csv.exists():
        logger.info(f"[org] 已存在 {out_csv},跳过。")
        return

    raw_dir = _ensure_dir(out_dir / "raw")
    raw_files = list(raw_dir.glob("*.csv"))
    if not raw_files:
        logger.warning(
            "[org] 机构名录需手工获取:请把教育部普通高校名录 / 国资委央企名录导成 "
            f"CSV(含 name 列,可加 type 列如 高校/央企)放入 {raw_dir}/ 后重跑 --org。"
        )
        return

    rows = []
    for fp in raw_files:
        try:
            reader = csv.DictReader(open(fp, encoding="utf-8"))
            for row in reader:
                name = (row.get("name") or row.get("名称") or "").strip()
                t = (row.get("type") or row.get("类型") or "机构").strip()
                if name:
                    rows.append((name, t))
        except Exception as e:
            logger.warning(f"[org] 解析 {fp} 失败: {e}")

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "type"])
        for name, t in rows:
            w.writerow([name, t])
    logger.info(f"[org] 完成 {out_csv} (共 {len(rows)} 条机构)")


# ===========================================================================
# 主入口
# ===========================================================================
def main():
    p = argparse.ArgumentParser(description="中文不存在实体真名种子库下载")
    p.add_argument("--all", action="store_true", help="下载全部种子库")
    p.add_argument("--geo", action="store_true", help="行政区划真名库")
    p.add_argument("--person", action="store_true", help="CBDB 人名真名库")
    p.add_argument("--species", action="store_true", help="物种真名库")
    p.add_argument("--org", action="store_true", help="机构(高校/央企)真名库")
    args = p.parse_args()

    if args.all or args.geo:
        download_geo()
    if args.all or args.person:
        download_person()
    if args.all or args.species:
        download_species()
    if args.all or args.org:
        download_org()

    logger.info("种子库准备完成。产物在 data/zh_refusal/ 下各子目录。")


if __name__ == "__main__":
    main()