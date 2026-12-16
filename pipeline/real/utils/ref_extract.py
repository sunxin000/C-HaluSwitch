# -*- coding: utf-8 -*-
"""
段落级 reference 抽取器(2026-08-06 重做)。

目标:从一篇 wiki document 抽出「一段完整、可生题」的 reference ——
  - 完整段,不掐头去尾(按自然段/句末边界取,绝不在句中断);
  - 不含 infobox/表格/列表/Category 等结构残片或乱码;
  - 有事实锚点(年份/数量/定义谓词),保证题目有答案;
  - 指代残缺段(段首是「他/她/其/该/同年…」且缺主语)→ 带前段首句补主语;
  - 长度 [min_chars, max_chars](默认 120~800)。

设计(输入经简体源,故文本已是简体;仍对输出 html.unescape 兜底):
  1. clean_wikitext 整篇(模板/表格标记/Category/内链/外链已清)→ html.unescape →
  2. 按双换行(段落边界)切块,逐块判 prose 性:
     - 列表/碎片块(多短行、几乎无句末标点)→弃;            ← 剔 filmography/infobox 值残片
     - 结构残片(is_infobox_residue / 乱码)→弃;
     - prose 密度不足(len/句末 > 阈)→弃;
  3. 合格 prose 段:超 max 仅在句末截断(不超则整段留);不足 min 则与相邻 prose 段顺序拼接(每段仍完整,非硬切);
  4. 指代段补前段首句;
  5. 在 ≥min_overlap(若给 a3_kws)的候选中按 (overlap, fact_score, 长度居中) 选最佳。

供:
  - select_seeds_100k.py 学科门控 / 通用 reference 抽取(替代旧 seed_has_discipline_section)
  - 任何需从 wiki document 取 reference 段的下游。
"""
import re
import html

from .ref_cleaner import clean_wikitext, is_infobox_residue

# 句末标点(中英文)+ 散文锚点
_SENT_END_RE = {
    "zh": re.compile(r"[。！？；]"),
    "en": re.compile(r"[.!?;]"),
}
# 指代词起首(段首出现 → 单独抽出会语义残缺,需带前段首句)
_ANAPHORA_PREFIX = {
    "zh": ("他", "她", "它", "其", "该", "此", "同年", "此人", "该人",
           "前者", "后者", "这", "那"),
    "en": ("He ", "She ", "It ", "They ", "This ", "That ", "These ", "Those ",
           "The ", "His ", "Her ", "Their ", "Its "),  # 英文指代/定冠词起首(空格避免误命中专名)
}
# 事实/定义谓词(出现在段内 → 可生「谁是/生于/担任…」类有答案题)
_FACT_PRED_RE = {
    "zh": re.compile(
        r"是|为|生于|出生|出生於|卒于|逝世|去世|毕业于|毕业|就读|担任|曾任|现任|"
        r"位于|位于|成立|创立|创办|获得|获|荣获|原名|又名|叫做|称为|被称为|"
        r"当选|任|生于|字|号|国籍|籍贯|首都|省会|面积|人口|海拔|长度|建于|"
        r"发布|推出|发行|出版|首演|上映|播出"
    ),
    "en": re.compile(
        r"\b(is|was|were|are)\b|\bborn\b|\bdied\b|\bgraduated\b|\bserved\b|\bfounded\b|"
        r"\bestablished\b|\blocated\b|\bpublished\b|\bknown for\b|\bauhor of\b|\bauthor of\b|"
        r"\belected\b|\bappointed\b|\bawarded\b|\bwon\b|\binvented\b|\bdiscovered\b|"
        r"\bopened\b|\breleased\b|\bnationality\b|\bcapital\b|\bpopulation\b|\barea\b|"
        r"\bpresident of\b|\bmember of\b|\bdirector of\b|\bprofessor\b|\bchef\b|\bactor\b|"
        r"\bsinger\b|\bwriter\b|\bbecame\b|\bnamed\b|\bcalled\b|\breleased\b|\bdebuted\b",
        re.IGNORECASE,
    ),
}
_YEAR_RE = re.compile(r"\d{3,4}\s*年|\b(18|19|20|21)\d{2}\b")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# 乱码/结构残留(清洗后理论上已无,作兜底)
_GARBAGE_RE = re.compile(
    r"\{\{|\}\}"            # 模板碎片
    r"|<ref|</ref>|</?[a-z]+>"   # ref/标签
    r"|thumb\b|px\b"         # 图片残留
    r"|^https?://|\shttps?://"   # 裸/内联 URL
    r"|&#x[0-9a-f]+;"        # 未解实体
    r"|@@+|\|\|"             # 异常符号
    , re.IGNORECASE,
)
# 非「中日韩+拉丁+数字+常用标点空白」占比过高 → 乱码
_NON_CJK_RE = re.compile(r"[^一-鿿A-Za-z0-9\s，。！？；：、（）()《》「」“”‘’·\-—~/\.%+!?;,'\"`]")
# 列表/碎片行(行首 wiki 列表标记残留极少,改看短行)
_RE_WS = re.compile(r"[ \t　]+")
_RE_MULTI_NL = re.compile(r"\n{3,}")


def _is_list_fragments(block: str, lang: str = "zh") -> bool:
    """块是否为列表/infobox 值碎片(多短行、几乎无句末)。例:filmography、`6 4 185` 残片。"""
    lines = [l.strip() for l in block.split("\n") if l.strip()]
    if len(lines) < 3:
        return False
    short_thr = 24 if lang == "zh" else 40  # 英文行更长,短行阈值放宽
    short = sum(1 for l in lines if len(l) <= short_thr)
    sent_end = len(_SENT_END_RE[lang].findall(block))
    return (short / len(lines) >= 0.6) and sent_end <= 1


def _is_garbage(para: str) -> bool:
    if not para:
        return True
    if _GARBAGE_RE.search(para):
        return True
    non_cjk = len(_NON_CJK_RE.findall(para))
    if non_cjk / max(len(para), 1) > 0.25:
        return True
    return False


def _prose_ok(para: str, lang: str = "zh", max_len_per_sent: int = None) -> bool:
    """散文性:必须有句末标点,且 len/句末 ≤ 阈(否则是碎片堆砌)。"""
    ends = len(_SENT_END_RE[lang].findall(para))
    if ends == 0:
        return False
    thr = max_len_per_sent or (90 if lang == "zh" else 220)  # 英文句/段更长
    return len(para) / ends <= thr


def _fact_score(para: str, lang: str = "zh") -> int:
    """事实锚点数:年份 + 数字 + 定义谓词命中(越多越可生有答案题)。"""
    s = 0
    s += min(len(_YEAR_RE.findall(para)), 6)
    s += min(len(_NUM_RE.findall(para)), 8)
    s += min(len(_FACT_PRED_RE[lang].findall(para)), 6)
    return s


def _truncate_at_sentence(para: str, max_chars: int, min_chars: int, lang: str = "zh") -> str:
    """仅在句末标点处截断到 ≤ max_chars(绝不句中断)。截后 < min → 返回 None(即放弃此段)。"""
    best = -1
    for m in _SENT_END_RE[lang].finditer(para):
        if m.end() <= max_chars:
            best = m.end()
        else:
            break
    if best >= min_chars:
        return para[:best]
    return None


def _split_paragraphs(clean: str, lang: str = "zh"):
    """clean 文本 → prose 段列表(已剔列表/残片/乱码/非prose),保留各自文本。"""
    blocks = [b for b in re.split(r"\n\s*\n+", clean) if b and b.strip()]
    paras = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if _is_list_fragments(b, lang):
            continue
        para = _RE_WS.sub(" ", b).strip()
        if is_infobox_residue(para) or _is_garbage(para):
            continue
        if not _prose_ok(para, lang):
            continue
        paras.append(para)
    return paras


def _starts_anaphora(para: str, lang: str = "zh") -> bool:
    p = para.lstrip()
    if lang == "zh":
        return p.startswith(_ANAPHORA_PREFIX["zh"])
    # 英文:起首词(case-insensitive)在指代前缀集里
    head = p[:12].lower()
    return any(head.startswith(pf.lower()) for pf in _ANAPHORA_PREFIX["en"])


def _first_sentence(text: str, lang: str = "zh") -> str:
    """取首个完整句(含句末标点)。无句末 → 取全文。"""
    m = _SENT_END_RE[lang].search(text)
    if m:
        return text[: m.end()].strip()
    return text.strip()


def extract_reference(document, a3_kws=None, min_chars=120, max_chars=800,
                      min_overlap=1, carry_first_sentence=True, language="zh"):
    """从 document 抽最佳 reference 段。返回 (ok, ref)。

    language: "zh"(默认,中文正则集) / "en"(英文:句末 .!?;/指代 He-She/英文事实谓词)。
    a3_kws 给定(学科门控)→ 要求选段命中 ≥ min_overlap 个关键词;为 None(通用)→ 不要求 overlap。
    """
    if not document:
        return False, None
    clean = html.unescape(clean_wikitext(document))
    clean = _RE_MULTI_NL.sub("\n\n", clean).strip()
    paras = _split_paragraphs(clean, language)
    if not paras:
        return False, None

    kws = a3_kws or set()
    mid = (min_chars + max_chars) / 2

    candidates = []  # (overlap, fact, len_closeness, text, origin_idx)
    i = 0
    while i < len(paras):
        start = i
        buf = paras[i]
        j = i
        while len(buf) < min_chars and j + 1 < len(paras):
            j += 1
            buf = buf + " " + paras[j]
        i = j + 1
        if len(buf) < min_chars:
            continue
        if len(buf) > max_chars:
            t = _truncate_at_sentence(buf, max_chars, min_chars, language)
            if not t:
                continue
            buf = t
        ov = sum(1 for k in kws if k and k in buf)
        candidates.append((ov, _fact_score(buf, language), abs(len(buf) - mid), buf, start))

    if not candidates:
        return False, None

    if kws:
        ok_cands = [c for c in candidates if c[0] >= min_overlap]
        if not ok_cands:
            return False, None
        candidates = ok_cands

    candidates.sort(key=lambda c: (-c[0], -c[1], c[2]))
    best = candidates[0]
    ref = best[3]
    origin_idx = best[4]

    if carry_first_sentence and _starts_anaphora(ref, language) and origin_idx > 0:
        prev = paras[origin_idx - 1]
        head = _first_sentence(prev, language)
        if head and not _starts_anaphora(head, language):
            new_ref = head + " " + ref
            if len(new_ref) > max_chars:
                t = _truncate_at_sentence(new_ref, max_chars, min_chars, language)
                if t:
                    new_ref = t
                else:
                    new_ref = ref
            ref = new_ref
    return True, ref


# 供 select_seeds_100k.py / select_seeds_en.py 抽样质检:返回所有候选段(无截断/A3 过滤),用于人看
def list_prose_paragraphs(document, min_chars=60, language="zh"):
    if not document:
        return []
    clean = html.unescape(clean_wikitext(document))
    clean = _RE_MULTI_NL.sub("\n\n", clean).strip()
    return [p for p in _split_paragraphs(clean, language) if len(p) >= min_chars]