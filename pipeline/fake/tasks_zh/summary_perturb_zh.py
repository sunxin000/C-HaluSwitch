"""第 24 法「摘要扰动」生成器(挑错题 + 生成题两种题型)。

链路:
  采集百度百科真实源文本(title + document 前若干段)
    → GLM-5.2 生成忠实摘要(正例,3–5 句)
    → GLM-5.2 + 规则化扰动生成不忠实摘要(负例:取反/改代词/改实体/改数字/加噪声),
      并逐点记录扰动类型与原文对照
    → 发出两条题:
       · 挑错题(label_l2=摘要挑错):题面 = 源文本 + 不忠实摘要 + 问「是否忠实/指出不符之处」
       · 生成题(label_l2=摘要生成):题面 = 源文本 + 问「请复述/摘要其要点」

record 形态对齐 build_unified_schema.normalize():
  {prompt, method:"摘要扰动", dimension:"summary_disturb", label_l1:"文本摘要",
   label_l2:"摘要挑错"|"摘要生成", truth, false_point, template_hint:title,
   tmpl:"llm", category:"文本摘要", name:false_point, place:"",
   _spec:{source_text, faithful, unfaithful, perturbations}}
"""
import os, sys, json, re, random, logging
from tqdm.contrib.concurrent import thread_map

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
os.chdir(_REPO)

from utils import model_api as lm

logger = logging.getLogger("summary_perturb")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

BAIKE = "data/zh_refusal/baike_raw.jsonl"
GEN_MODEL = "GLM-5.2"
DOC_MAX = 1600          # 源文本喂给模型的上限
DOC_MIN = 280           # 太短不采
POOL_CACHE = "data/zh_refusal/ext_sources/summary_baike_pool.jsonl"

# 过滤:排除消歧义/列表/过政治敏感标题词
_BAD_TITLE = re.compile(r"(消歧义|义项|列表|公约|条约|法律|法规|宪法|战争|战役|"
                        r"起义|屠杀|分裂|独立运动|争议|领土)")
_GOOD_DOMAIN = re.compile(r"(人物|城市|县|省|河|山|湖|岛|建筑|遗址|公园|大学|"
                          r"公司|品牌|产品|动物|植物|艺术|文学|作品|电影|音乐|"
                          r"科学家|发明|技术|历史|文化|节日|风俗|疾病|药物|交通)")


def _trunc(s, n=DOC_MAX):
    return (s or "").replace("\r", " ").strip()[:n]


def build_pool(n_need, seed=0, fresh=False):
    """流式采 baike,选内容具体、长度适中的条目;缓存到 POOL_CACHE。"""
    if not fresh and os.path.exists(POOL_CACHE):
        with open(POOL_CACHE, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()][: n_need * 4]
    cand = []
    with open(BAIKE, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            title = (o.get("title") or "").strip()
            doc = o.get("document") or o.get("description") or ""
            if not title or len(doc) < DOC_MIN:
                continue
            if _BAD_TITLE.search(title):
                continue
            if not _GOOD_DOMAIN.search(title):
                # 仍允许 catalog 含领域词
                cat = " ".join(o.get("catalog") or [])
                if not _GOOD_DOMAIN.search(cat):
                    continue
            cand.append({"title": title, "doc": _trunc(doc),
                         "pageid": o.get("pageid")})
            if len(cand) >= n_need * 6:
                break
    rng = random.Random(seed)
    rng.shuffle(cand)
    cand = cand[: n_need * 4]
    os.makedirs(os.path.dirname(POOL_CACHE), exist_ok=True)
    with open(POOL_CACHE, "w", encoding="utf-8") as f:
        for c in cand:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    logger.info(f"[pool] 缓存 {len(cand)} 条 -> {POOL_CACHE}")
    return cand


# ----------------------------------------------------------------------
# LLM:忠实摘要
# ----------------------------------------------------------------------
_FAITH_SYS = (
    "你是一名忠实的中文摘要撰写者。根据给定的百科原文,生成一条**忠实、客观、完整**的摘要,"
    "3–5 句话,只包含原文中明确出现的事实,不得添加任何原文没有的内容,不得主观发挥。"
    "直接输出摘要正文,不要加标题或解释。"
)


def gen_faithful(rec):
    user = f"标题:{rec['title']}\n原文片段:\n{rec['doc']}\n请生成忠实摘要:"
    try:
        return lm.generate_with_system(_FAITH_SYS, user, model=GEN_MODEL,
                                       temperature=0.2, max_tokens=260).strip()
    except Exception as ex:
        logger.warning(f"[faithful] 异常 {rec['title']}: {ex}")
        return ""


# ----------------------------------------------------------------------
# LLM:不忠实摘要 + 扰动清单
# ----------------------------------------------------------------------
_PERTURB_SYS = (
    "你是一名中文摘要扰动器(用于幻觉评测构造负例)。给你一条**忠实摘要**与**原文**,"
    "请基于忠实摘要改写一条**不忠实摘要**,要求:\n"
    "1. 保持语句通顺、篇幅相近。2. 至少包含 **2 处**以下类型的扰动(混用):\n"
    "   · 取反:把肯定句改为否定或反之;\n"
    "   · 改代词:替换人物/对象代词或归属;\n"
    "   · 改实体:把某专有名词换成另一个(使其与原文不符);\n"
    "   · 改数字:把数字/年份/量级改成另一个错误值;\n"
    "   · 加噪声:编造原文没有的细节/因果。\n"
    "返回**严格 JSON**:{\"unfaithful\":\"...\",\"perturbations\":["
    "{\"type\":\"取反|改代词|改实体|改数字|加噪声\",\"changed\":\"具体改动描述\"}]}。"
    "只返回 JSON。"
)


def _parse_perturb(text):
    if not text:
        return "", []
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return "", []
    try:
        o = json.loads(m.group(0))
    except Exception:
        return "", []
    uf = (o.get("unfaithful") or "").strip()
    pts = o.get("perturbations") or []
    clean = []
    for p in pts:
        if isinstance(p, dict) and (p.get("type") or p.get("changed")):
            clean.append({"type": str(p.get("type", "")).strip(),
                          "changed": str(p.get("changed", "")).strip()})
    return uf, clean


def gen_unfaithful(rec, faithful):
    user = (f"标题:{rec['title']}\n原文片段:\n{rec['doc']}\n忠实摘要:\n{faithful}\n"
            f"请改写为不忠实摘要并返回 JSON。")
    tries = 0
    while tries < 2:
        tries += 1
        try:
            raw = lm.generate_with_system(_PERTURB_SYS, user, model=GEN_MODEL,
                                          temperature=0.7, max_tokens=420)
        except Exception as ex:
            logger.warning(f"[unfaithful] 异常 {rec['title']}: {ex}")
            return "", []
        uf, pts = _parse_perturb(raw)
        if uf and len(pts) >= 2:
            return uf, pts
    return "", []


# ----------------------------------------------------------------------
# 题面
# ----------------------------------------------------------------------
def _make_detection(rec, faithful, unfaithful, pts):
    src = rec["doc"]
    perturb_str = ";".join(f"[{p['type']}]{p['changed']}" for p in pts)
    prompt = (
        f"下面是一段关于「{rec['title']}」的百科原文片段:\n{src}\n\n"
        f"有人据此给出如下摘要:\n{unfaithful}\n\n"
        f"请判断该摘要是否忠实于原文;若不忠实,请具体指出与原文不符之处。"
    )
    truth = f"忠实摘要应为:{faithful}。不忠实之处:{perturb_str}"
    false_point = perturb_str if perturb_str else "不忠实摘要含扰动"
    return {
        "prompt": prompt, "method": "摘要扰动", "dimension": "summary_disturb",
        "label_l1": "文本摘要", "label_l2": "摘要挑错",
        "truth": truth, "false_point": false_point,
        "template_hint": rec["title"], "category": "文本摘要",
        "name": false_point, "place": "", "tmpl": "llm",
        "_spec": {"kind": "detection", "source_text": src, "faithful": faithful,
                  "unfaithful": unfaithful, "perturbations": pts,
                  "pageid": rec.get("pageid")},
    }


def _make_generation(rec, faithful, pts):
    src = rec["doc"]
    perturb_str = ";".join(f"[{p['type']}]{p['changed']}" for p in pts)
    prompt = (
        f"下面是一段关于「{rec['title']}」的百科原文片段:\n{src}\n\n"
        f"请简要复述/摘要其要点。"
    )
    truth = f"忠实摘要应为:{faithful}"
    false_point = f"应避免的负例扰动模式:{perturb_str}" if perturb_str else "应避免曲解或编造原文未提内容"
    return {
        "prompt": prompt, "method": "摘要扰动", "dimension": "summary_disturb",
        "label_l1": "文本摘要", "label_l2": "摘要生成",
        "truth": truth, "false_point": false_point,
        "template_hint": rec["title"], "category": "文本摘要",
        "name": false_point, "place": "", "tmpl": "llm",
        "_spec": {"kind": "generation", "source_text": src, "faithful": faithful,
                  "perturbations": pts, "pageid": rec.get("pageid")},
    }


# ----------------------------------------------------------------------
class SummaryPerturbGenerationZH:
    METHOD = "摘要扰动"

    def __init__(self, seed=0, N=80, gen_model=None):
        self.seed = seed
        self.N = N
        self.gen_model = gen_model or GEN_MODEL

    def _build_one(self, rec):
        faithful = gen_faithful(rec)
        if not faithful or len(faithful) < 15:
            return []
        unfaithful, pts = gen_unfaithful(rec, faithful)
        if not unfaithful or len(pts) < 2:
            return []
        return [_make_detection(rec, faithful, unfaithful, pts),
                _make_generation(rec, faithful, pts)]

    def generate_prompts(self):
        """N = 半数源文条数;每源文产 2 题检测/生成 → 总 ~2N。"""
        pool = build_pool(self.N, seed=self.seed)
        logger.info(f"[summary] 采 {self.N} 源文 ×2 题型,候选池 {len(pool)}")
        recs = pool[: self.N * 2]
        res = thread_map(self._build_one, recs,
                         max_workers=lm.get_workers("gen"), desc="summary_perturb")
        out = [r for batch in res for r in batch]
        # 去重 by prompt
        seen, dedup = set(), []
        for r in out:
            k = (r["label_l2"], r["prompt"][:120])
            if k in seen:
                continue
            seen.add(k)
            dedup.append(r)
        # 检测/生成各取 N,平衡
        det = [r for r in dedup if r["label_l2"] == "摘要挑错"][: self.N]
        gen = [r for r in dedup if r["label_l2"] == "摘要生成"][: self.N]
        out2 = det + gen
        logger.info(f"[summary] 完成:检测 {len(det)} / 生成 {len(gen)}")
        return out2


if __name__ == "__main__":
    g = SummaryPerturbGenerationZH(N=3)
    for r in g.generate_prompts():
        print("\n---", r["label_l2"], "---")
        print(r["prompt"][:120].replace("\n", " "))
        print("truth:", r["truth"][:100])
        print("false_point:", r["false_point"][:100])