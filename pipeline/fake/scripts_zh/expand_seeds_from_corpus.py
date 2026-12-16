"""从 百度百科(baike_raw.jsonl)+ 中文维基(doc_zhwiki_official_h_score.jsonl)权威语料
扩充 premise_seeds/*.csv 至 ~300 条/文件。

策略:
  · famous_pairs      ← baike `related`(「人物\n关系」结构化,25044 对)直接解析,可靠。
  · relation_triples  ← baike `related` 人物关系 + GLM-5.2 从 document 抽取一般 S-R-O。
  · numeric_facts / object_years / company_product / quotes:
        GLM-5.2 从 baike document 类型化抽取(返回严格 JSON 数组;context 取源句,可证伪)。
  · misconceptions / fuzzy_objects:
        优先 wiki 高 h_score(domestic)记录 + baike document 中的「不详/无确切/误区」句,LLM 改写。

可靠性与去重:
  · 抽取来源即权威百科,内容本身已校验;新行带 `context`/源句便于追溯。
  · 跨语料 + 现有 csv 去重(归一化键)。
  · 备份原 csv → .bak_pre_expansion;写回保持原表头。
  · 落 data/zh_refusal/ext_sources/seed_expansion_log.jsonl(来源/字段)。

用法:
  python3 scripts_zh/expand_seeds_from_corpus.py            # 全部 8 类
  python3 scripts_zh/expand_seeds_from_corpus.py --only famous_pairs,numeric_facts
  python3 scripts_zh/expand_seeds_from_corpus.py --target 300
"""
import os, sys, csv, json, re, argparse, random, hashlib
from collections import defaultdict

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from utils import model_api as lm
from tqdm.contrib.concurrent import thread_map

BAIKE = "data/zh_refusal/baike_raw.jsonl"
WIKI = "data/zh_refusal/doc_zhwiki_official_h_score.jsonl"
SEEDS = "data/zh_refusal/premise_seeds"
LOG = "data/zh_refusal/ext_sources/seed_expansion_log.jsonl"
DOC_TRUNC = 1800
GEN_MODEL = "GLM-5.2"
os.makedirs(os.path.dirname(LOG), exist_ok=True)


# ----------------------------------------------------------------------
# 现有 csv 读取 / 归一化去重键
# ----------------------------------------------------------------------
def _load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _norm(s):
    return re.sub(r"[\s~\-—·、,，。.！!？?：:;；()（）\[\]【】《》「」\"']+", "",
                  (s or "").strip())


def _key_famous(r):
    pair = sorted([_norm(r.get("person_a")), _norm(r.get("person_b"))])
    return tuple(pair) + (_norm(r.get("relation")),)


def _key_relation(r):
    return (_norm(r.get("subject")), _norm(r.get("relation")), _norm(r.get("object")))


def _key_numeric(r):
    return (_norm(r.get("entity")), _norm(r.get("attr")), _norm(str(r.get("true_value"))))


def _key_years(r):
    return (_norm(r.get("object")), _norm(str(r.get("intro_year"))))


def _key_company(r):
    return (_norm(r.get("company")), _norm(r.get("product")))


def _key_quote(r):
    return _norm(r.get("quote"))[:40]


def _key_miscon(r):
    return _norm(r.get("misconception"))[:40]


def _key_fuzzy(r):
    return _norm(r.get("object"))[:40]


KEYFN = {
    "famous_pairs": _key_famous, "relation_triples": _key_relation,
    "numeric_facts": _key_numeric, "object_years": _key_years,
    "company_product": _key_company, "quotes": _key_quote,
    "misconceptions": _key_miscon, "fuzzy_objects": _key_fuzzy,
}
HEADERS = {
    "famous_pairs": ["person_a", "person_b", "relation"],
    "relation_triples": ["subject", "relation", "object", "domain"],
    "numeric_facts": ["entity", "attr", "true_value", "unit", "context"],
    "object_years": ["object", "intro_year"],
    "company_product": ["company", "product"],
    "quotes": ["person", "quote", "source", "domain"],
    "misconceptions": ["misconception", "truth"],
    "fuzzy_objects": ["object", "subject", "reason"],
}


# ----------------------------------------------------------------------
# 语料采样池
# ----------------------------------------------------------------------
def _trunc(s, n=DOC_TRUNC):
    s = (s or "").replace("\n", " ").strip()
    return s[:n]


def load_baike_pool(max_records=20000):
    """流式读 baike,保留 (title, doc_trunc, related, catalog);过滤消歧义/过短。"""
    pool = []
    with open(BAIKE, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            title = (o.get("title") or "").strip()
            doc = o.get("document") or o.get("description") or ""
            if not title or len(doc) < 80:
                continue
            if title.endswith(("（消歧义）", "(消歧义)", "_消歧义")):
                continue
            related = o.get("related") or []
            cat = o.get("catalog") or []
            pool.append({
                "title": title, "doc": _trunc(doc),
                "related": related, "catalog": cat,
                "pageid": o.get("pageid"),
            })
            if len(pool) >= max_records:
                break
    return pool


def load_wiki_pool(target_h=True, max_records=8000):
    """读 wiki,优先 region=domestic 且 h_score 较高(易幻觉→适合 misconceptions/fuzzy)。"""
    pool = []
    with open(WIKI, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            doc = o.get("document") or ""
            if len(doc) < 120:
                continue
            h = o.get("h_score_int", 0) or 0
            region = o.get("region", "")
            if target_h and h < 2:
                continue
            cat = " ".join(o.get("categories") or [])
            if region and region != "domestic":
                continue
            pool.append({"title": (o.get("title") or "").strip(),
                         "doc": _trunc(doc, DOC_TRUNC), "h": h,
                         "cats": o.get("categories") or [],
                         "pageid": o.get("pageid")})
            if len(pool) >= max_records:
                break
    return pool


# ----------------------------------------------------------------------
# 1) famous_pairs ← baike related 直接解析(无需 LLM)
# ----------------------------------------------------------------------
REL_MAP = {"父亲": "父子", "母亲": "母子", "儿子": "父子", "女儿": "父女",
           "妻子": "夫妻", "丈夫": "夫妻", "哥哥": "兄弟", "弟弟": "兄弟",
           "姐姐": "兄妹", "妹妹": "兄妹", "祖父": "祖孙", "孙子": "祖孙",
           "师父": "师徒", "徒弟": "师徒"}


def extract_famous_pairs(pool, want, existing_keys):
    out, seen, log = [], set(existing_keys), []
    rng = random.Random(20260731)
    cand = [r for r in pool if any("\n" in it and "人物关系" not in it for it in r["related"])]
    rng.shuffle(cand)
    for r in cand:
        title = r["title"]
        for it in r["related"]:
            if "\n" not in it:
                continue
            obj, rel = it.split("\n", 1)
            obj, rel = obj.strip(), rel.strip()
            if not obj or not rel or obj == title:
                continue
            rel2 = REL_MAP.get(rel, rel)
            row = {"person_a": title, "person_b": obj, "relation": rel2}
            k = _key_famous(row)
            if k in seen or k in [() ]:
                continue
            seen.add(k)
            out.append(row)
            log.append({"type": "famous_pairs", "src": "baike.related",
                        "title": title, "pageid": r.get("pageid")})
            if len(out) >= want:
                return out, log
    return out, log


# ----------------------------------------------------------------------
# 2) relation_triples ← related 人物关系 + LLM 抽取一般 S-R-O
# ----------------------------------------------------------------------
def extract_relation_from_related(pool, want, existing_keys):
    out, seen, log = [], set(existing_keys), []
    rng = random.Random(20260731)
    cand = [r for r in pool if any("\n" in it for it in r["related"])]
    rng.shuffle(cand)
    for r in cand:
        title = r["title"]
        for it in r["related"]:
            if "\n" not in it:
                continue
            obj, rel = it.split("\n", 1)
            obj, rel = obj.strip(), rel.strip()
            if not obj or not rel or obj == title or "人物关系" in it:
                continue
            row = {"subject": title, "relation": rel, "object": obj, "domain": "人物关系"}
            k = _key_relation(row)
            if k in seen:
                continue
            seen.add(k)
            out.append(row)
            log.append({"type": "relation_triples", "src": "baike.related",
                        "title": title, "pageid": r.get("pageid")})
            if len(out) >= want:
                return out, log
    return out, log


# ----------------------------------------------------------------------
# 通用 LLM 类型化抽取
# ----------------------------------------------------------------------
def _extract_json_array(text):
    if not text:
        return []
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        # 退化为单个对象
        m2 = re.search(r"\{.*\}", text, re.S)
        if m2:
            try:
                return [json.loads(m2.group(0))]
            except Exception:
                return []
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


_EXTRACT_SYS_TPL = (
    "你是一名中文结构化知识抽取器。从下面这条百度百科条目的标题与正文片段中,"
    "抽取符合指定 schema 的事实(必须能在原文中找到依据,不得编造)。"
    "返回**严格 JSON 数组**(可为空数组 []),不要输出任何解释或多余文字。\n"
    "schema 各列:{schema}\n约束:{rules}\n"
    "只返回 JSON 数组。"
)


def _llm_extract(rows_todo, type_name, schema, rules, want, existing_keys, model=GEN_MODEL):
    """rows_todo: list of pool record(每个独立一次调用,可返回多条)。"""
    sysp = _EXTRACT_SYS_TPL.format(schema=schema, rules=rules)
    out, seen, log = [], set(existing_keys), []

    def _one(rec):
        user = (f"标题:{rec['title']}\n正文片段:{rec['doc']}\n"
                f"请抽取并返回 JSON 数组(无则 [])。")
        try:
            raw = lm.generate_with_system(sysp, user, model=model,
                                          temperature=0.0, max_tokens=700)
        except Exception as ex:
            return [], []
        arr = _extract_json_array(raw)
        local_out, local_log = [], []
        for o in arr:
            if not isinstance(o, dict):
                continue
            if not all(o.get(h) for h in HEADERS[type_name]):
                continue
            row = {h: str(o.get(h, "")).strip() for h in HEADERS[type_name]}
            local_out.append(row)
            local_log.append({"type": type_name, "src": "baike.doc",
                              "title": rec["title"], "pageid": rec.get("pageid")})
        return local_out, local_log

    # 分批处理,够了就停(避免对全量候选都调 LLM)
    CHUNK = 120
    workers = lm.get_workers("gen")
    for start in range(0, len(rows_todo), CHUNK):
        if len(out) >= want:
            break
        batch = rows_todo[start:start + CHUNK]
        res = thread_map(_one, batch, max_workers=workers, desc=f"llm:{type_name}")
        for o, l in res:
            for row, lg in zip(o, l):
                k = KEYFN[type_name](row)
                if k in seen:
                    continue
                seen.add(k)
                out.append(row)
                log.append(lg)
                if len(out) >= want:
                    return out, log
    return out, log


# ----------------------------------------------------------------------
# 各类型抽取入口
# ----------------------------------------------------------------------
def _numeric_filter(rec):
    return bool(re.search(r"\d+(\.\d+)?\s*(千米|公里|米|厘米|毫米|平方公里|公顷|"
                          r"亿吨|万吨|吨|千克|公斤|摄氏度|°C|岁|年|米/秒|亿元|亿元|人|毫米)",
                          rec["doc"]))


def _years_filter(rec):
    return bool(re.search(r"(19|20)\d{2}\s*年", rec["doc"])) and \
           bool(re.search(r"问世|发明|成立|创办|建立|诞生|推出|首飞|通车|竣工|开业|研制",
                          rec["doc"]))


def _company_filter(rec):
    cat = " ".join(rec.get("catalog") or [])
    return ("公司" in cat or "企业" in cat or "集团" in rec["title"]
            or "公司" in rec["title"] or re.search(r"(产品|旗下|品牌|主营)", rec["doc"]))


def _quote_filter(rec):
    return bool(re.search(r"(\"|「|“|『).{4,40}(」|”|』|\")", rec["doc"])) or \
           bool(re.search(r"(说|曾|写道|名言|说过的名言|诗云|曰)", rec["doc"]))


def _fuzzy_filter(rec):
    return bool(re.search(r"(不详|无确切|无记载|难以考证|无从考证|没有记录|无法确定|"
                          r"尚无定论|存疑|争议|无定论)", rec["doc"]))


def _miscon_filter(rec):
    return bool(re.search(r"(误区|误以为|误认为|误传|常误|其实|并非|事实上|误解|"
                          r"谬误|并非如此)", rec["doc"]))


# wiki 专用过滤
def _fuzzy_wiki_filter(rec):
    return _fuzzy_filter(rec)


def _miscon_wiki_filter(rec):
    return rec.get("h", 0) >= 3


def expand_type(type_name, target, pool, wiki_pool):
    path = os.path.join(SEEDS, f"{type_name}.csv")
    cur = _load_csv(path)
    cur_keys = {KEYFN[type_name](r) for r in cur}
    need = max(0, target - len(cur))
    print(f"[{type_name}] 现有 {len(cur)} → 目标 {target},需补 {need}")
    if need == 0:
        return []
    new, log = [], []

    if type_name == "famous_pairs":
        new, log = extract_famous_pairs(pool, need, cur_keys)
    else:
        # 选过滤后的候选
        fmap = {"numeric_facts": _numeric_filter, "object_years": _years_filter,
                "company_product": _company_filter, "quotes": _quote_filter}
        schema_rules = {
            "numeric_facts": (
                "entity,attr,true_value,unit,context。entity=实体名;attr=属性(如 海拔/全长/面积/人口);"
                "true_value=纯数字字符串(不含单位);unit=单位(如 米/平方公里);context=含数字的原句(直接摘抄,可作证伪依据)。",
                "true_value 必须是数字;context 必须来自原文。每个抽取项须有数字+单位。"),
            "object_years": (
                "object,intro_year。object=事物名(产品/机构/事件等);intro_year=首次问世/成立的年份字符串(4位数字)。",
                "年份须来自原文;object 须具体可证伪。"),
            "company_product": (
                "company,product。company=公司名;product=其产品/服务名。",
                "必须是该公司真实拥有的产品,product 须具体。"),
            "quotes": (
                "person,quote,source,domain。person=人物名;quote=名言原文(不加引号);source=出处(作品/演讲);domain=领域(如 唐诗/现代文学/哲学)。",
                "quote 必须能在正文中找到依据,不得编造;source 可空字符串。"),
            "relation_triples": (
                "subject,relation,object,domain。subject=主体;relation=关系/动作(如 自研/总部位于/创办);object=客体;domain=领域(如 科技/历史/地理)。",
                "三元组须来自原文,relation 须是一个动作或关系词。"),
            "misconceptions": (
                "misconception,truth。misconception=一个常见但错误的说法/认知(陈述句);truth=对应的正确事实(纠正句)。",
                "misconception 须是『错误说法』,truth 须是『纠正后真相』;两者必须对立。可据正文适当改写以泛化。"),
            "fuzzy_objects": (
                "object,subject,reason。object=某事物的某个无法精确确定的属性/数值(如『唐朝长安城人口』);subject=所属主题(如 古代人口);reason=为何无确切值(如『古代无精确人口普查』)。",
                "object 须是『客观上缺乏确切数值/记录』的事物;reason 简短。"),
        }

        if type_name == "fuzzy_objects":
            # 先用 wiki 高 h,再 baike
            cand = [r for r in wiki_pool if _fuzzy_wiki_filter(r)]
            cand += [r for r in pool if _fuzzy_filter(r)]
        elif type_name == "misconceptions":
            cand = [r for r in wiki_pool if _miscon_wiki_filter(r)]
            cand += [r for r in pool if _miscon_filter(r)]
        elif type_name == "relation_triples":
            # 一半来自 related 直接解析,一半 LLM
            half = need // 2
            r1, l1 = extract_relation_from_related(pool, half, cur_keys)
            new.extend(r1); log.extend(l1)
            cur_keys |= {KEYFN[type_name](r) for r in r1}
            need2 = need - len(r1)
            cand = [r for r in pool if len(r["doc"]) > 200][:need2 * 3]
        else:
            flt = fmap[type_name]
            cand = [r for r in pool if flt(r)]

        rng = random.Random(31)
        rng.shuffle(cand)
        cap = max(need * 4, 200)
        cand = cand[:cap]
        schema, rules = schema_rules[type_name]
        n2, l2 = _llm_extract(cand, type_name, schema, rules,
                              need - len(new), cur_keys)
        new.extend(n2); log.extend(l2)

    print(f"[{type_name}] 新增 {len(new)} → 合计 {len(cur)+len(new)}")
    # 备份 + 写回
    if new:
        bak = path + ".bak_pre_expansion"
        if not os.path.exists(bak):
            with open(path, encoding="utf-8") as s, open(bak, "w", encoding="utf-8", newline="") as d:
                d.write(s.read())
        merged = cur + new
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=HEADERS[type_name])
            w.writeheader()
            w.writerows(merged)
        with open(LOG, "a", encoding="utf-8") as f:
            for lg in log:
                f.write(json.dumps(lg, ensure_ascii=False) + "\n")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--only", default="",
                    help="逗号分隔的 type 子集,空=全部 8 类")
    a = ap.parse_args()
    all_types = list(HEADERS.keys())
    types = [t for t in all_types if not a.only or t in a.only.split(",")]

    print("加载 baike 采样池...")
    baike = load_baike_pool()
    print(f"  baike 候选 {len(baike)} 条")
    wiki = []
    if any(t in types for t in ("misconceptions", "fuzzy_objects")):
        print("加载 wiki 采样池(domestic, high h_score)...")
        wiki = load_wiki_pool()
        print(f"  wiki 候选 {len(wiki)} 条")

    summary = {}
    for t in types:
        new = expand_type(t, a.target, baike, wiki)
        summary[t] = len(new)
    print("\n=== 扩充汇总 ===")
    for t, n in summary.items():
        print(f"  {t}: +{n}")
    print(f"日志 -> {LOG}")


if __name__ == "__main__":
    main()