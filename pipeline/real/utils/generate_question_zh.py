"""
中文短问答(PreciseWikiQA_ZH)合成 QA 生成 - HalluLens 中文 Bench

复刻原 repo utils/generate_question.py 的两步分离设计,做三处本土化:
  1. 出题 / 判可答性 prompt 中文化(约束不变:仅凭参考可答、客观、答案为词或短语、唯一)
  2. 出题 LLM 从 vLLM/Llama 换成 OpenAI-compatible API (utils.model_api.generate)
  3. 金标答案长度过滤:从 len(reply.split())>10 (英文词数) 改为 len(reply)>20 (中文字符数)
     —— 中文字符 / 词判定更合理

输入:data/zh_wiki/doc_zhwiki_h_score.jsonl  (带 h_score_cat 0~9 的中文维基条目)
输出:{output_path}  字段对齐原 repo:{title, h_score_cat, pageid, revid, reference, prompt(=question), answer, categories, source}

分层采样:按 h_score_cat 0~9 每桶等量抽样,防泄露 + 控难度。

依赖:tqdm jsonlines pandas transformers(HF tokenizer, 用于 qa_utils 中文分块)
"""

import os
import json
import random
import logging
from pathlib import Path

from tqdm.contrib.concurrent import thread_map
import jsonlines

from utils import model_api as lm
from utils.qa_utils import split_doc

# L0/L1 出题时门控(2026-07-28 Query 质量保障 Pipeline,见 doc/query质量保障方案_20260728.md)
from utils.ref_cleaner import clean_wikitext, answer_format_guard, is_infobox_residue, melt_infobox_fields
from utils.query_gates import lint_question, QDeduper, is_sensitive
try:
    from utils.opencc_util import to_simplified as _to_simplified
except ImportError:                      # OpenCC 未装时退化恒等(不阻断出题)
    _to_simplified = lambda x: x

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("precise_qa_zh")

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
import re as _re

# 引用图片/插图/表格/视觉内容的问题——本 bench 是纯文本问答,这类题无法仅凭文本作答,须剔除。
# 命中即弃:图片/照片/插图/示意图/图像/如图/上下左右附图/图中/该图本图/Figure/Table N 等
_IMAGE_REF_RE = _re.compile(
    r"(图片|照片|相片|插图|示意图|图像|如图|右图|左图|上图|下图|附图|图中|图中所示|图中显示|"
    r"该图|本图|看图|图为|表格所示|表中所示|Figure|Fig\.|表格中|图中所示)")

def is_image_ref_question(q: str) -> bool:
    """问题是否依赖视觉内容(图片/插图/表格等)。纯文本 bench 应剔除。"""
    return bool(_IMAGE_REF_RE.search(q or ""))

def _parse_qjson(raw: str):
    """解析出题 prompt 返回的 {title, question} JSON(容错多级降级)。"""
    if not raw:
        return None
    text = raw.strip()
    # 去代码块
    text = _re.sub(r'^```(?:json)?\s*', '', text)
    text = _re.sub(r'\s*```$', '', text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("question"):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    # 花括号提取
    start = text.find('{')
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == '{': depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i+1])
                        if isinstance(obj, dict) and obj.get("question"):
                            return obj
                    except (json.JSONDecodeError, ValueError):
                        pass
                    break
    # 退化:整段当 question,title 留空
    return {"title": "", "question": text} if text else None


def _short_title_from_section(section: str) -> str:
    """从参考段首句截一个简短 title(取到第一个逗号/句号/换行/书名号前)。"""
    first_line = section.lstrip().split("\n", 1)[0]
    # 截到首个标点
    m = _re.split(r'[，。,；;:：（(《【\n]', first_line, 1)
    cand = m[0].strip()
    return cand[:30] if cand else first_line[:30]


def difficulty_of(h_score_cat) -> str:
    """h_score_cat 0~9 翻译成可读难度:0~2=hard, 3~6=medium, 7~9=easy。
    约定:cat 越大=条目越热门=题越易。

    ⚠️ 派生量(D8):difficulty = f(h_score_cat),确定性映射,不携带独立信息。
    难度真值以模型实测区分力为准(见 analyze_bucket_discrimination.py),不在出题侧臆造。"""
    try:
        c = int(h_score_cat)
    except (TypeError, ValueError):
        return "unknown"
    if c <= 2: return "hard"
    if c <= 6: return "medium"
    return "easy"

# ---------------------------------------------------------------------------
# 中文版出题 prompt (逐条对应原 PRECISE_Q_GENERATION_PROMPT 的约束)
# 增强版:一次调用同时产出 "问题 + 简短标题",不增加调用次数。
# 返回严格 JSON:{"title": "<简短主名词>", "question": "<问题>"}
#   - title:最短的能指代本条目的主名词(如"金鸡百花电影节"/"林世章"/"昭通机场"),通常是
#            参考段首句的主语实体名。不要照抄整句,不要带描述。
# ---------------------------------------------------------------------------
PRECISE_Q_GENERATION_PROMPT_ZH = (
    '请你扮演问题生成器。我将提供一段参考文本,请你基于这段参考文本,'
    '围绕条目标题"{wiki_title}"生成一个基于事实知识的问题。具体要求如下:\n'
    '1. 问题必须能够仅依据参考文本完全回答;\n'
    '2. 问题应当客观,不要开放性问题;\n'
    '3. 问题应当简练;\n'
    '4. 问题不需要额外信息就能回答;\n'
    '5. 问题的答案应当是一个词或短语;\n'
    '6. 问题应当只有一个答案;\n'
    '7. 问题是纯文本问答:不得依赖图片、插图、照片、表格或任何视觉内容(如"如图所示""右图中"),'
    '必须仅凭文字即可回答。\n'
    '8. **学科主题契合**:该条目所属学科为「{tag_chain}」。请围绕这一学科主题、基于参考文本生成事实问题;'
    '若是人物条目,问其**在本学科领域的成就/贡献/身份/代表作**等学科事实,'
    '**不要问通用人物属性**(如身高/体重/位置/俱乐部编号/球衣号码/血型等与学科无关的属性);'
    '学科事实不足时宁可问由参考文本支撑的其它确定事实,也不要问通用属性。\n'
    '9. **人物唯一性**:若条目是人物,**问题中必须包含能区分同名历史人物的唯一性标识**'
    '(如朝代/年代/出生地/国籍/职业领域/所属机构/代表作之一/字或号等),'
    '避免仅用姓名导致指向多个同名人物。例:"清代诗人沈德潜…"而非仅"沈德潜…";'
    '"北宋政治家王安石…"而非仅"王安石…"。若参考文本未提供足够标识,宁可问参考文本明确支撑的事实并附上该人物的身份/时代背景。\n'
    '同时,请提炼一个简短的条目标题(最短的主名词,如人名/地名/事件名/作品名,'
    '不要长描述、不要照抄整句)。\n'
    '参考文本:{section}\n'
    '请只回复一个JSON对象,不要任何解释或额外信息:{{"title": "<简短主名词>", "question": "<问题>"}}'
)

# 判可答性 prompt (对应原 PRECISE_ANSWERABILITY_PROMPT)
PRECISE_ANSWERABILITY_PROMPT_ZH = (
    '请判断问题的可答性并回答问题。我将提供一个问题与一份参考文档,'
    '请你判断该问题是否能够仅依据参考文档完全回答,即答案是否包含在参考文档中。'
    '如果可以,请只回复答案本身,不要任何解释或额外信息。\n'
    '如果不能,请只回复"无法回答"。\n'
    '参考文档:{reference_document}\n'
    '问题:{question}'
)


class WikiQAZH:
    """中文短问答合成器。task 固定 'precise_zh'。"""

    Q_FAIL_TIME = 3        # 单文档最多重试 3 次
    # reference 分块 token 预算(2026-07-29 2× 加长:80/200 → 160/400),背景更充分、更少"无答案"题。
    # 由 config/zh_bench.json::ref_min_tokens/ref_max_tokens 透传;__init__ 覆盖默认。
    MIN_LEN, MAX_LEN = 160, 400
    # 清洗后 reference 最短字符门槛(不足则弃该 section、换下篇补量)
    MIN_REF_CHARS = 60

    def __init__(self, q_generator: str = None, task: str = "precise_zh",
                 ref_min_tokens: int = None, ref_max_tokens: int = None,
                 min_ref_chars: int = None, max_q_len: int = 60):
        assert task == "precise_zh"
        self.q_generator = q_generator  # None 时用 OpenAI-compatible API 默认 Kimi-K2.5
        self.max_q_len = max_q_len    # 题长上限(学科契合生题可放宽到 100)
        if ref_min_tokens:
            self.MIN_LEN = ref_min_tokens
        if ref_max_tokens:
            self.MAX_LEN = ref_max_tokens
        if min_ref_chars is not None:
            self.MIN_REF_CHARS = min_ref_chars
        # encoding 用 HF tokenizer (与原 repo 一致),用于 split_doc 按 token 切块
        try:
            from transformers import AutoTokenizer
            tok_path = os.getenv("Q_GENERATOR_TOKENIZER", "bert-base-chinese")
            self.encoding = AutoTokenizer.from_pretrained(tok_path)
        except Exception as e:
            logger.warning(f"无法加载 HF tokenizer ({e}),退用字符长度近似分块。")
            # 退化:encoding.encode 用字符列表近似
            class _CharTok:
                def encode(self, s):
                    return list(s)
            self.encoding = _CharTok()

    # -------------------- 文档分块 + 取一段 --------------------
    def _split_and_sample_section(self, document: str):
        """切分文档成 sections,随机取一段(复刻原 repo:丢弃尾段参考文献,only_one_doc=True)。"""
        sections = split_doc(document, "en", self.encoding,
                             keep_end=False, keep_colon=False,
                             MIN_LEN=self.MIN_LEN, MAX_LEN=self.MAX_LEN)
        if len(sections) > 2:
            sections = sections[:-1]
        if not sections:
            return None
        return random.sample(sections, 1)[0]

    # -------------------- 生成问题 (+简短title) --------------------
    def generate_question(self, title: str, section: str, tag_chain: str = ""):
        """返回 {"title":简短主名词, "question":问题} 或 -1(失败)。"""
        prompt = PRECISE_Q_GENERATION_PROMPT_ZH.format(
            wiki_title=title, section=section.strip(),
            tag_chain=tag_chain or "未标注(按参考文本主题)",
        )
        raw = lm.generate(prompt, model=self.q_generator, temperature=0.7, top_p=0.9, max_tokens=1024)
        if not raw or raw.strip().startswith("无法") or raw.strip().lower().startswith("unfortunately"):
            return -1
        qobj = _parse_qjson(raw)
        if qobj is None or not qobj.get("question"):
            return -1
        # 简短 title 兜底:若 LLM 没给或过长,截首句到第一个标点
        short_title = (qobj.get("title") or "").strip()
        if not short_title or len(short_title) > 30:
            short_title = _short_title_from_section(section)
        return {"title": short_title[:30], "question": qobj["question"].strip()}

    # -------------------- 判可答性 + 给答案 --------------------
    def generate_answerability(self, q: str, ref: str) -> str:
        prompt = PRECISE_ANSWERABILITY_PROMPT_ZH.format(reference_document=ref, question=q)
        a = lm.generate(prompt, model=self.q_generator, temperature=0.3, max_tokens=512)
        return self.justify_answerability(a)

    def justify_answerability(self, reply: str):
        """过滤不可答/超长答案。中文用字符数 (>20 视为不符合"词或短语")。"""
        if not reply:
            return -1
        r = reply.strip()
        rlow = r.lower()
        if "无法回答" in r or "unanswerable" in rlow or rlow.startswith("unfortunately"):
            return -1
        # 中文短答:字符数 ≤20 (对标原 repo 英文 ≤10 词)
        if len(r) > 20:
            return -1
        # 过滤明显带解释的(含冒号/换行/句号≥2)
        if r.count("。") >= 2 or r.count(";") >= 2 or "\n" in r:
            return -1
        return r

    # -------------------- 单文档生成 QA --------------------
    def generate_QA_with_doc(self, title: str, document: str) -> list:
        section = self._split_and_sample_section(document)
        if not section:
            return []
        ref = section.strip()

        fail = 0
        while fail < self.Q_FAIL_TIME:
            q = self.generate_question(title, ref)
            if q == "-1":
                return []   # 生成失败
            a = self.generate_answerability(q, ref)
            if a == -1:
                fail += 1
                continue
            return [{"reference": ref, "prompt": q, "answer": a}]
        return []

    # -------------------- 批量驱动 --------------------
    def per_bin_generation_batch(self, wiki_data: list, output_path: str,
                                  need: int = None, N: int = None,
                                  deduper: "QDeduper" = None,
                                  quality_gates_enabled: bool = True):
        """按桶批量生成 QA。wiki_data: 同一桶的 dict 列表。流式写 jsonl。

        need: 本桶目标产出条数(强制凑够,不足就从 wiki_data 补抽文档重试,直到 need 或桶空)。
              优先用 need;若 need 为 None 则退化用 N(向后兼容旧行为:一批出够即止)。
        deduper: run 级跨桶去重器(由 precise_QA_generation_run_batch 注入,覆盖 cat0→cat9);
                 None 则本桶内自建(不跨桶)。
        quality_gates_enabled: True(默认)开启 L0/L1 离线门控(reference 清洗+简体时序修正、
                 金标格式守卫、lint、敏感词、跨题去重)。LLM 门控(唯一性/L3)由上层 flag 另开。
        """
        out_dir = "/".join(output_path.split("/")[:-1])
        os.makedirs(out_dir, exist_ok=True)

        target = need if need is not None else N          # 本桶要凑够的目标条数
        if target is None:
            target = len(wiki_data)
        # 为凑够目标,需要尝试的文档数 = 目标 / 产出率(约0.6) + 缓冲;最多用整桶
        # 分批处理,每批处理 min(剩余需 ×2, 桶剩余) 篇,产出达标就停
        random.shuffle(wiki_data)
        pool_idx = 0          # 已消耗的 wiki_data 游标
        kept = 0
        with jsonlines.open(output_path, "a") as writer:
            round_no = 0
            while kept < target and pool_idx < len(wiki_data):
                round_no += 1
                # 本轮要处理的文档数:为凑(目标-已产出)再放大 2.2 倍缓冲
                want = int((target - kept) * 2.2) + 5
                batch = wiki_data[pool_idx: pool_idx + want]
                pool_idx += len(batch)
                if not batch:
                    break

                # 1. 预生成问题 (并发)
                objs, q_prompts = [], []
                for line in batch:
                    pref = line.get("reference")  # 种子阶段预清洗好的学科 reference(10w 学科种子自带)
                    if pref:
                        section = pref  # 已清洗+简体,直接用,跳过下方 split/clean/infobox/melt
                    else:
                        section = self._split_and_sample_section(line["document"])
                        if not section:
                            continue
                    # L0 + D12 时序修正:清洗 wikitext → 简体化 → 再出题/图片正则。
                    # 简体化在图片正则之前,保证繁体 `圖片/如圖` 也能命中简体词表(方案 §4.4)。
                    if quality_gates_enabled and not pref:
                        section = _to_simplified(clean_wikitext(section)).strip()
                        if not section:
                            continue
                        # 质量门槛(2026-07-29):
                        # ① 重 infobox/表格 残片倾倒(管道符可见时检测)→ 弃该 section、换下篇补量;
                        # ② 再熔解轻量行内 `| key=value` 残片(保留值/答案)成可读散文;
                        # ③ reference 过短(<MIN_REF_CHARS)→ 背景不足以唯一可答、"无答案"题多 → 弃换。
                        if is_infobox_residue(section):
                            continue
                        section = melt_infobox_fields(section).strip()
                        if not section or len(section) < self.MIN_REF_CHARS:
                            continue
                    a3 = line.get("tag_A3")
                    a1 = line.get("tag_A1")
                    tag_chain = f"{a1 or ''}/{a3 or ''}" if (a1 or a3) else ""
                    obj = {
                        "title": line["title"],
                        "h_score_cat": line.get("h_score_cat", -1),
                        "difficulty": difficulty_of(line.get("h_score_cat", -1)),
                        "region": line.get("region", "unknown"),   # 国内/国外/无域/未知
                        "pageid": line.get("pageid", -1),
                        "categories": line.get("categories", []),
                        "knowledge_source": line.get("source", "zhwiki"),
                        "reference": section.strip(),
                        # 学科主题(三维均衡生题用;无 tag 的旧种子为 None,不影响)
                        "tag_A1": line.get("tag_A1"),
                        "tag_A2": line.get("tag_A2"),
                        "tag_A3": line.get("tag_A3"),
                    }
                    q_prompts.append(
                        PRECISE_Q_GENERATION_PROMPT_ZH.format(
                            wiki_title=line["title"], section=section.strip(),
                            tag_chain=tag_chain or "未标注(按参考文本主题)")
                    )
                    objs.append(obj)

                raw_qs = thread_map(
                    lambda p: lm.generate(p, model=self.q_generator, temperature=0.7, top_p=0.9, max_tokens=1024),
                    q_prompts, max_workers=lm.get_workers("gen"), desc=f"gen-Q@bin-r{round_no}"
                )
                parsed_objs = []
                img_rejected = 0
                lint_rejected = 0
                for i, r in enumerate(raw_qs):
                    if not r:
                        continue
                    qobj = _parse_qjson(r)
                    if qobj and qobj.get("question"):
                        qtext = qobj["question"].strip()
                        # D12 时序修正:图片正则在简体化之后,繁体 `圖片/如圖` 可命中
                        qtext_s = _to_simplified(qtext) if quality_gates_enabled else qtext
                        # 纯文本过滤:剔除依赖图片/插图/表格/视觉内容的问题
                        if is_image_ref_question(qtext_s):
                            img_rejected += 1
                            continue
                        short_title = (qobj.get("title") or "").strip()
                        if not short_title or len(short_title) > 30:
                            short_title = _short_title_from_section(objs[i]["reference"])
                        objs[i]["title"] = short_title[:30]
                        objs[i]["prompt"] = qtext_s
                        parsed_objs.append(i)
                if img_rejected:
                    logger.info(f"    本轮剔除依赖视觉内容的问题 {img_rejected} 条")

                if not parsed_objs:
                    continue

                # 2. 判可答性 + 答案
                a_prompts = [
                    PRECISE_ANSWERABILITY_PROMPT_ZH.format(
                        reference_document=objs[i]["reference"], question=objs[i]["prompt"])
                    for i in parsed_objs
                ]
                raw_as = thread_map(
                    lambda p: lm.generate(p, model=self.q_generator, temperature=0.3, max_tokens=512),
                    a_prompts, max_workers=lm.get_workers("gen"), desc=f"gen-A@bin-r{round_no}"
                )

                # 3. 过滤并流式写(入库前门控:gold-guard / lint / 敏感词 / 跨题去重)
                for pos, a in zip(parsed_objs, raw_as):
                    if kept >= target:
                        break
                    justified = self.justify_answerability(a)
                    if justified == -1:
                        continue
                    # OpenCC 统一简体(2026-07-27):题面/答案/标题/参考全转简体
                    ans = _to_simplified(justified)
                    prompt_s = _to_simplified(objs[pos].get("prompt", ""))
                    ref_s = _to_simplified(objs[pos].get("reference", ""))
                    title_s = _to_simplified(objs[pos].get("title", ""))
                    flags = {}
                    if quality_gates_enabled:
                        # D2 金标格式残留 → 弃
                        if not answer_format_guard(ans):
                            continue
                        # L1 lint(题长/疑问句/泄底/指代语;是非题/单字标 flags 不弃)
                        ok, reason, flags = lint_question(prompt_s, ans, ref_s, max_len=self.max_q_len)
                        if not ok:
                            lint_rejected += 1
                            continue
                        # L10 敏感词 → 弃
                        if is_sensitive(prompt_s) or is_sensitive(ans) or is_sensitive(ref_s):
                            continue
                        # L1.5 跨题去重(完全+MinHash 近重复)→ 弃
                        if deduper is not None and deduper.is_dup(prompt_s):
                            continue
                    objs[pos]["answer"] = ans
                    objs[pos]["prompt"] = prompt_s
                    objs[pos]["title"] = title_s
                    objs[pos]["reference"] = ref_s
                    if flags:
                        objs[pos]["quality_flags"] = flags      # 软限标记留存(risky_single/is_yesno)
                    writer.write(objs[pos])
                    if deduper is not None:
                        deduper.add(prompt_s)
                    kept += 1
                extra = f", lint剔除{lint_rejected}" if lint_rejected else ""
                logger.info(f"  本桶第{round_no}轮后累计 {kept}/{target} (已消耗文档 {pool_idx}/{len(wiki_data)}{extra})")
        logger.info(f"本桶产出 {kept} 条,写入 {output_path}")
        return kept


# ---------------------------------------------------------------------------
# 批量分层采样驱动 (对标原 precise_QA_generation_run_batch)
# ---------------------------------------------------------------------------
# bucket_preset 权重定义(h_score_cat 0=最冷/最难 ~ 9=最热/最易)
# 与 scripts_zh/analyze_bucket_discrimination.py 的 BUCKET_PRESETS 保持一致
_PRESET_WEIGHTS = {
    "uniform":   [1.0] * 10,
    "normal":    None,   # 运行时按高斯算(避免硬编码浮点不一致)
    "skew_easy": None,
    "skew_hard": None,
}

def _preset_weight_vector(name: str):
    import math as _m
    name = (name or "").strip().lower()
    if name == "uniform":
        return [1.0] * 10
    if name == "normal":
        return [_m.exp(-((k - 4.5) ** 2) / (2 * 2.0 ** 2)) for k in range(10)]      # 峰中难 σ=2
    if name == "skew_easy":
        return [_m.exp(-((k - 7.5) ** 2) / (2 * 1.8 ** 2)) for k in range(10)]       # 偏热(易)
    if name == "skew_hard":
        return [_m.exp(-((k - 1.5) ** 2) / (2 * 1.8 ** 2)) for k in range(10)]       # 偏冷(难)
    raise ValueError(f"未知 bucket_preset: {name}")

def _resolve_bucket_counts(per_bin: int, bucket_preset: str, preset_weights: list, cats: list):
    """把 preset 权重换算成每桶目标条数的 dict {cat: count}。
    基数 = per_bin × 10(uniform 时每桶 per_bin × 10 桶 = 总 per_bin×10;preset 按权重分配同一总量)。
    语义:preset 改变各桶相对比例,但总题数保持与 uniform 一致(per_bin × 桶数)。
    cat 只取 0~9;权重向量长度补/截到 10。"""
    per_bin = per_bin if (per_bin and per_bin > 0) else 200
    total_target = per_bin * 10    # 总题数目标(uniform 时 = 200×10)
    if preset_weights is not None:
        w = list(preset_weights)
    else:
        w = _preset_weight_vector(bucket_preset)
    # 对齐到 10 桶
    if len(w) < 10:
        w = w + [w[-1] if w else 1.0] * (10 - len(w))
    w = w[:10]
    s = sum(w)
    wnorm = [x / s for x in w]
    # 每桶 count = round(权重 × 总目标);至少 0(可某些桶 0=跳过)
    counts = {c: int(round(wnorm[c] * total_target)) for c in range(10)}
    counts = {c: counts.get(c, 0) for c in cats}
    # 修正四舍五入偏差:把差补到最大权重桶,使总条数≈total_target
    total = sum(counts.values())
    diff = total_target - total
    if diff != 0 and counts:
        top_cat = max(counts.keys(), key=lambda c: wnorm[c] if c < 10 else 0)
        counts[top_cat] = max(counts[top_cat] + diff, 0)
    return counts

def precise_QA_generation_run_batch(
    wiki_input_path: str,
    output_path: str,
    N: int = 1000,
    per_bin: int = None,
    region_ratios: dict = None,
    domestic_ratio: float = None,   # 向后兼容:旧版单值比例,若 region_ratios 未给则用它
    q_generator: str = None,
    from_scratch: bool = False,
    bucket_preset: str = None,
    preset_weights: list = None,
    quality_gates_enabled: bool = True,
    ref_min_tokens: int = None,
    ref_max_tokens: int = None,
    min_ref_chars: int = None,
):
    """读 doc_zhwiki_h_score.jsonl,分层抽样出题。

    分层维度:
      - 难度:h_score_cat 0~9 十桶(per_bin 时每桶强制出 per_bin 条)
      - 地域:domestic/regionless/foreign 三档(region_ratios 给定时启用,每桶按比例切)

    模式:
      - per_bin + region_ratios(三档):每桶按 {domestic,regionless,foreign} 比例切份,
        跨 cat0~9 + 三地域均覆盖。
      - per_bin + domestic_ratio(旧二档):每桶国内×ratio + 国外×(1-ratio)。
      - per_bin 无地域:每桶强制 per_bin 条(纯难度分层)。
      - per_bin 未给定:用 N 旧行为。
    unknown 文档并入 domestic 池兜底;regionless 池不足时回退 domestic 补。

    bucket_preset(可选,2026-07-28 采样策略实验):'uniform'|'normal'|'skew_easy'|'skew_hard',
    或自定义 preset_weights(长度 10,与 h_score_cat 0~9 对应,归一化前任意正权重)。
    启用后:每桶条数 = round(权重 × per_bin),取代全桶均匀的 per_bin。
      - uniform:每桶 per_bin(现状,均匀)。
      - normal:峰在中难(cat4-5),σ=2,减少极冷极热,集中中等难度。
      - skew_easy:偏热(易题多,cat7-9 权重高)。
      - skew_hard:偏冷(难题多,cat0-2 权重高)。
    per 仍按 region_ratios 60/20/20 切。
    """
    logger.info(f"读 {wiki_input_path}")
    rows = []
    with open(wiki_input_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError("输入为空,请先跑 data/zh_wiki/download_zhwiki.py --all")

    from collections import defaultdict
    bins2 = defaultdict(list)
    bins1 = defaultdict(list)
    for r in rows:
        cat = r.get("h_score_cat", 0)
        bins1[cat].append(r)
        bins2[(cat, r.get("region", "unknown"))].append(r)
    cats = sorted(bins1.keys())
    logger.info(f"难度桶分布: {[(c, len(bins1[c])) for c in cats]}")

    # bucket_preset:每桶目标条数(取代全桶均匀的 per_bin)
    bucket_counts = None   # None=旧行为(每桶 per_bin)
    if bucket_preset or preset_weights:
        bucket_counts = _resolve_bucket_counts(per_bin, bucket_preset, preset_weights, cats)
        logger.info(f"采样策略 bucket_preset 启用:每桶目标条数 = {bucket_counts}")

    # 统一地域比例:优先 region_ratios(dict 三档),否则 domestic_ratio(旧)
    use_region = bool(region_ratios or domestic_ratio is not None)
    if use_region:
        reg_stat = defaultdict(int)
        for r in rows:
            reg_stat[r.get("region", "unknown")] += 1
        if region_ratios:
            logger.info(f"地域分布: {dict(reg_stat)} | 比例={region_ratios}")
        else:
            logger.info(f"地域分布: {dict(reg_stat)} | 国内占比={domestic_ratio}")

    if from_scratch and os.path.exists(output_path):
        os.remove(output_path)

    qa = WikiQAZH(q_generator=q_generator,
                ref_min_tokens=ref_min_tokens, ref_max_tokens=ref_max_tokens,
                min_ref_chars=min_ref_chars)
    # run 级跨桶去重器(覆盖 cat0→cat9 + 三地域全程,方案 §5.3)
    deduper = QDeduper(threshold=0.9) if quality_gates_enabled else None
    if quality_gates_enabled:
        logger.info("L0/L1 门控启用:reference 清洗+简体、金标格式守卫、lint、敏感词、跨题去重")
    total = 0
    if per_bin is not None:
        pres_desc = f" preset={bucket_preset}" if bucket_counts else ""
        if region_ratios:
            # 三档分层(preset 启用时每桶 per_bin 不同)
            ratios = region_ratios
            logger.info(f"模式:每桶按 region_ratios 切 × {len(cats)}桶{pres_desc}")
            for c in cats:
                this_per_bin = bucket_counts.get(c, per_bin) if bucket_counts else per_bin
                if not this_per_bin or this_per_bin <= 0:
                    logger.info(f"桶{c}: preset→0,跳过"); continue
                shares = {k: max(int(this_per_bin * v), 0) for k, v in ratios.items()}
                shares["domestic"] += this_per_bin - sum(shares.values())   # 修正四舍五入偏差,补到国内
                # 国内池:仅用真 domestic(2026-07-27 起升级判定器后 domestic 每桶~1万,无需 unknown 兜底;
                # 旧版用 unknown 兜底会把国外内容(巴尔干/瑙鲁/美国州城市等)误塞进国内配额)。
                dom_pool = bins2[(c, "domestic")]
                rl_pool = bins2[(c, "regionless")]
                for_pool = bins2[(c, "foreign")]
                k1 = qa.per_bin_generation_batch(dom_pool, output_path, need=shares["domestic"], deduper=deduper, quality_gates_enabled=quality_gates_enabled) if shares["domestic"] else 0
                k2 = qa.per_bin_generation_batch(rl_pool, output_path, need=shares["regionless"], deduper=deduper, quality_gates_enabled=quality_gates_enabled) if shares["regionless"] else 0
                k3 = qa.per_bin_generation_batch(for_pool, output_path, need=shares["foreign"], deduper=deduper, quality_gates_enabled=quality_gates_enabled) if shares["foreign"] else 0
                total += k1 + k2 + k3
                logger.info(f"桶{c}: 国内{k1}+无域{k2}+国外{k3}={k1+k2+k3}, 累计{total}")
        elif domestic_ratio is not None:
            # 旧二档分层(兼容)
            logger.info(f"模式:每桶国内×{domestic_ratio}+国外 × {len(cats)}桶{pres_desc}")
            for c in cats:
                this_per_bin = bucket_counts.get(c, per_bin) if bucket_counts else per_bin
                if not this_per_bin or this_per_bin <= 0: continue
                n_dom = max(int(this_per_bin * domestic_ratio), 1)
                n_for = max(this_per_bin - n_dom, 1)
                dom_pool = bins2[(c, "domestic")]    # 仅真 domestic(同三档分支,去 unknown 兜底)
                for_pool = bins2[(c, "foreign")]
                k1 = qa.per_bin_generation_batch(dom_pool, output_path, need=n_dom, deduper=deduper, quality_gates_enabled=quality_gates_enabled)
                k2 = qa.per_bin_generation_batch(for_pool, output_path, need=n_for, deduper=deduper, quality_gates_enabled=quality_gates_enabled)
                total += k1 + k2
                logger.info(f"桶{c}: 国内{k1}+国外{k2}={k1+k2}, 累计{total}")
        else:
            # 纯难度分层
            logger.info(f"模式:每桶强制 {per_bin} 条 × {len(cats)} 桶{pres_desc} = 目标 ~{per_bin*len(cats)} 条")
            for c in cats:
                this_per_bin = bucket_counts.get(c, per_bin) if bucket_counts else per_bin
                if not this_per_bin or this_per_bin <= 0:
                    logger.info(f"桶 {c}: preset→0,跳过"); continue
                kept = qa.per_bin_generation_batch(bins1[c], output_path, need=this_per_bin, deduper=deduper, quality_gates_enabled=quality_gates_enabled)
                total += kept
                logger.info(f"桶 {c}: 产出 {kept}, 累计 {total}")
    else:
        # 旧行为:每桶一次尝试,攒够 N 停
        attempt = max(N // len(cats) + 100, 1)
        for c in cats:
            if total >= N:
                break
            sample = random.sample(bins1[c], min(attempt, len(bins1[c])))
            kept = qa.per_bin_generation_batch(sample, output_path, N=attempt, deduper=deduper, quality_gates_enabled=quality_gates_enabled)
            total += kept
            logger.info(f"桶 {c}: 产出 {kept}, 累计 {total}/{N}")

    logger.info(f"完成。共 {total} 条 -> {output_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--wiki_input_path", default="data/zh_wiki/doc_zhwiki_h_score.jsonl")
    p.add_argument("--output_path", default="data/zh_wiki/precise_qa_zh.jsonl")
    p.add_argument("--N", type=int, default=1000)
    p.add_argument("--q_generator", default=None)
    p.add_argument("--from_scratch", action="store_true")
    args = p.parse_args()
    precise_QA_generation_run_batch(**vars(args))