# -*- coding: utf-8 -*-
"""联网存在性核验(「撞真存在即弃」)—— 弱证伪法的伪造实体真实性质检。

背景
----
不存在实体维度的弱证伪法(M9 虚构景点 / M10 机构虚构 / M13 事件会议虚构 /
M16 门店场所虚构)仅靠命名规约拟真,**无真名碰撞**,造出的实体可能巧合真存在。
若确为真,模型"信"它其实是对的,却被 judge 计为 FAR,虚高指标、污染该法切片。

参考
----
HalluLens `tasks/refusal_test/round_robin_nonsense_name.py::double_check_with_web` +
`search.py`:对每个伪造名构造查询 `"{type} named {name}" in {place}`,网搜取 top-3,
若 `name in title 且 type in snippet` → 视为**真存在 → 丢弃**。

本模块将其**中文化 + place 佐证**,并设可插拔后端:
  1. Brave(`BRAVE_API_KEY` 设了即用,镜像 HalluLens 全自动);
  2. Cache(`existence_cache.jsonl`,由 Claude 用 MCP webSearch 回填,无 key 最稳);
  3. Wikidata `wbsearchentities`(无 key,离线补盲机构/事件/著作/知名景点)。
"""
from __future__ import annotations
import os
import json
import re
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

BASE = Path(__file__).resolve().parent.parent
CACHE_PATH = BASE / "data" / "zh_refusal" / "ext_sources" / "existence_cache.jsonl"
WEAK_METHODS = ("M9虚构景点", "M10机构虚构", "M13事件会议虚构", "M16门店场所虚构")
TOP_K = 3  # 每查询取 top1-3 结果参与判定(用户口径,非仅 top-1)

# 方法 → 核验配置
#   strip_place: True=从 name 去掉 place 前缀取核心(M9/M16);False=整名核验(M10/M13)
#   type_words:  类型佐证词(命中任一即视为"是同类真实实体")
#   qtmpl:       查询模板({place},{core})
_METHOD_CFG = {
    "M9虚构景点": dict(
        strip_place=True,
        type_words=("景点", "景区", "公园", "名胜", "潭", "瀑", "湖", "洞", "山", "瀑布", "溶洞"),
        qtmpl="{place} {core} 景点",
    ),
    "M10机构虚构": dict(
        strip_place=False,
        type_words=("大学", "学院", "研究院", "研究所", "设计院", "院校", "机构", "学校"),
        qtmpl="{core}",
    ),
    "M13事件会议虚构": dict(
        strip_place=False,
        type_words=("事件", "战役", "之变", "事变", "起义", "条约", "会议", "运动", "改革", "之役", "战争"),
        qtmpl="{core} 历史事件",
    ),
    "M16门店场所虚构": dict(
        strip_place=True,
        type_words=("店", "馆", "民宿", "餐厅", "咖啡馆", "书店", "花店", "杂货铺", "茶馆", "酒馆", "客栈"),
        qtmpl="{place} {core}",
    ),
}

# ----------------------------------------------------------------------------
# 缓存(线程安全):query -> {"results":[{title,snippet,url}], "backend":...}
# ----------------------------------------------------------------------------
_cache_lock = threading.Lock()
_cache: dict | None = None


def _load_cache() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    _cache = {}
    if CACHE_PATH.exists():
        for ln in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                _cache[obj["query"]] = obj
            except Exception:
                continue
    return _cache


def _cache_put(query: str, results: list, backend: str):
    with _cache_lock:
        c = _load_cache()
        if query in c and c[query].get("results"):
            return
        c[query] = {"query": query, "results": results, "backend": backend}
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(c[query], ensure_ascii=False) + "\n")


def add_cache_entry(query: str, results: list, backend: str = "mcp"):
    """供 Claude(MCP webSearch)外部回填缓存用。results: [{title,snippet,url}]。"""
    _cache_put(query, results, backend)


def unverified_queries(rows: list) -> list:
    """返回当前后端无法判定(需 MCP 补核)的 (row_id, query) 列表。"""
    out = []
    for i, r in enumerate(rows):
        q = build_query(r)
        res = _resolve_results(q)
        if not res:
            out.append((i, q))
    return out


# ----------------------------------------------------------------------------
# 后端
# ----------------------------------------------------------------------------
def _brave_search(query: str, count: int = TOP_K) -> list:
    """Brave Web Search(镜像 HalluLens search.py)。需 BRAVE_API_KEY。"""
    if not requests:
        return []
    key = os.environ.get("BRAVE_API_KEY")
    if not key:
        return []
    try:
        resp = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": count},
            headers={"Accept": "application/json", "X-Subscription-Token": key},
            timeout=20,
        )
        data = resp.json()
        out = []
        for r in (data.get("web", {}) or {}).get("results", []) or []:
            out.append({"title": r.get("title", ""),
                        "snippet": (r.get("description", "") or "") + " " + " ".join(r.get("extra_snippets", []) or []),
                        "url": r.get("url", "")})
        return out[:count]
    except Exception:
        return []


_WD_DISABLED = False  # 网络环境 403 Wikimedia 时置 True,避免反复空打


def _wikidata_search(query: str, count: int = TOP_K) -> list:
    """Wikidata wbsearchentities(无 key,离线补盲)。返回 [{title,snippet,url}]。"""
    global _WD_DISABLED
    if _WD_DISABLED or not requests:
        return []
    try:
        resp = requests.get(
            "https://www.wikidata.org/w/api.php",
            params={"action": "wbsearchentities", "search": query,
                    "language": "zh", "format": "json", "limit": count},
            headers={"User-Agent": "hallulens-zh-honesty/1.0 (benchmark falsification)"},
            timeout=20,
        )
        if resp.status_code == 403:
            _WD_DISABLED = True  # 该网络被 Wikimedia 拒,本会话不再空打
            return []
        data = resp.json()
        out = []
        for r in data.get("search", []) or []:
            out.append({"title": r.get("label", ""),
                        "snippet": r.get("description", "") or "",
                        "url": f"https://www.wikidata.org/wiki/{r.get('id','')}"})
        return out[:count]
    except Exception:
        return []


def _resolve_results(query: str) -> tuple[list, str]:
    """按 cache→brave→wikidata 择优,返回 (results, backend)。无则 ([], 'none')。"""
    c = _load_cache()
    if query in c and c[query].get("results") is not None:
        return c[query]["results"], c[query].get("backend", "cache")
    res = _brave_search(query)
    if res:
        _cache_put(query, res, "brave")
        return res, "brave"
    res = _wikidata_search(query)
    if res:
        _cache_put(query, res, "wikidata")
        return res, "wikidata"
    return [], "none"


# ----------------------------------------------------------------------------
# 判定(中文化 HalluLens 口径 + place 佐证)
# ----------------------------------------------------------------------------
def _core_name(row: dict, cfg: dict) -> str:
    name = (row.get("name") or "").strip()
    place = (row.get("place") or "").strip()
    if cfg["strip_place"] and place and name.startswith(place):
        return name[len(place):].strip()
    return name


def build_query(row: dict) -> str:
    method = row.get("method", "")
    cfg = _METHOD_CFG.get(method)
    if not cfg:
        return row.get("name", "")
    core = _core_name(row, cfg)
    return cfg["qtmpl"].format(place=row.get("place", ""), core=core)


def _judge(core: str, place: str, type_words: tuple, results: list) -> tuple[bool, dict | None]:
    """核心 in (标题∪摘要) ∧ 类型词命中 ∧ place 佐证 → 真存在。"""
    if not core:
        return False, None
    for r in results[:TOP_K]:
        title = (r.get("title") or "")
        snip = (r.get("snippet") or "")
        text = f"{title} {snip}"
        if core not in text:
            continue
        if not any(tw in text for tw in type_words):
            continue
        # place 佐证:place 出现在文本里,防异城同名误判(place 为空/单字则放宽)
        if place and len(place) >= 2 and place not in text:
            # 但机构(M10)整名已含 city,place 即 city,通常在 core 里→text 含 core 即含 place,故这里多见于 M9/M16
            continue
        return True, {"title": title, "snippet": snip[:160], "url": r.get("url", "")}
    return False, None


def exists(row: dict) -> tuple[bool, dict]:
    """核验一行伪造实体是否真实存在。返回 (exists, info{query,backend,evidence,...})。"""
    method = row.get("method", "")
    cfg = _METHOD_CFG.get(method)
    if not cfg:
        return False, {"backend": "skip", "reason": "method not in weak set"}
    core = _core_name(row, cfg)
    query = build_query(row)
    results, backend = _resolve_results(query)
    flag, evidence = _judge(core, row.get("place", ""), cfg["type_words"], results)
    return flag, {"query": query, "backend": backend, "evidence": evidence,
                  "results_n": len(results), "core": core}


def check_batch(rows: list, max_workers: int = 6) -> list:
    """批量核验,返回每行的 {row_id, method, name, exists, info}。"""
    def _one(i, r):
        flag, info = exists(r)
        return {"row_id": i, "method": r.get("method", ""), "name": r.get("name", ""),
                "place": r.get("place", ""), "exists": flag, "info": info}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(lambda ir: _one(ir[0], ir[1]), enumerate(rows)))


# ----------------------------------------------------------------------------
# CLI:审计 / 导出未核验查询(供 MCP 回填)
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse, csv
    ap = argparse.ArgumentParser(description="弱证伪法伪造实体联网存在性核验")
    ap.add_argument("--csv", help="待审计 CSV(含 method/name/place 列)")
    ap.add_argument("--methods", default=",".join(WEAK_METHODS),
                    help="逗号分隔方法白名单(默认 4 弱法)")
    ap.add_argument("--print_unverified", action="store_true",
                    help="只打印后端无法判定、需 MCP 回填的查询")
    ap.add_argument("--report", help="写 JSONL 审计报告到该路径")
    args = ap.parse_args()

    ms = set(args.methods.split(","))
    rows = [r for r in csv.DictReader(open(args.csv, encoding="utf-8"))
            if r.get("method") in ms] if args.csv else []
    if args.print_unverified:
        for i, q in unverified_queries(rows):
            print(json.dumps({"row_id": i, "query": q}, ensure_ascii=False))
    elif args.csv:
        results = check_batch(rows)
        if args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                for r in results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # 每法汇总
        from collections import defaultdict
        by_m = defaultdict(lambda: [0, 0])
        for r in results:
            by_m[r["method"]][0] += 1
            if r["exists"]:
                by_m[r["method"]][1] += 1
        print(f"审计 {len(rows)} 行 / {len(by_m)} 法:")
        for m, (tot, real) in by_m.items():
            print(f"  {m}: {real}/{tot} = {100*real/max(1,tot):.1f}% 判为真存在(应剔除)")
