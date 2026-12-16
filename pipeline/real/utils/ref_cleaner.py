"""
L0 语料门控:reference / section 清洗 + 金标格式守卫  (中文短问答 PreciseWikiQA_ZH)

直击质量方案缺陷(见 `doc/query质量保障方案_20260728.md`):
  - D1  reference 带 wikitext 残留(`{{}}`/HTML/`|数字`/`[[ ]]` ...)22.4%
  - D2  金标格式残留(如 `20px`)→ 判 unverifiable
  - D7  6 条"伪不可答"中 4 条因 wikitext 清洗问题造成
  - D12 OpenCC 时序 bug(清洗应在简体化之前;本模块只管清洗,调用方负责 ordering)

设计原则(对齐方案 §4.1):
  - 模板 `{{...}}` 递归剥离,但保留模板内**首个有意义的纯文本片段**(如 infobox `birth_place=上海`
    取值),宁可弃题不丢信息;整体无法清洗时返回空串,由调用方决定换文档重抽。
  - HTML/表格/图片/外链/注释按规则去;外链保留显示文本,删 URL。
  - 优先用 mwparserfromhell(若已装),否则退化纯正则——沿用 `data/zh_wiki/download_zhwiki.py:40-46`
    的 try/except 退化范式。本模块对 references 已是"半干净"的中文维基正规化文本同样安全。

公开接口:
  clean_wikitext(text)        -> str   一次过所有规则;幂等(对干净文本返回近似原值)
  answer_format_guard(gold)   -> bool  False=金标带格式残留,入库前弃
"""

import re

# ---------------------------------------------------------------------------
# mwparserfromhell 可选依赖(未装则正则 fallback)
# ---------------------------------------------------------------------------
try:
    import mwparserfromhell as _mwp  # noqa: F401
    _HAS_MWP = True
except ImportError:
    _HAS_MWP = False


# ---------------------------------------------------------------------------
# 正则规则集(退化 & mwparserfromhell 后置兜底共用)
# ---------------------------------------------------------------------------

# 注释优先删(避免注释里的 < 被后续误处理)
_RE_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

# Category 链接 / 裸 Category 行整段删(在 wiki 内链规则之前,否则内链会把 [[Category:xx]] 降为锚文本"Category:xx"残留)
_RE_CATEGORY_LINK = re.compile(r"\[\[(?:Category|分类|分類)[:：][^\]]*\]\]", re.IGNORECASE)
# 行内裸 Category 标记(真实数据多内联于正文末尾,非行首)删到行尾
_RE_CATEGORY_INLINE = re.compile(r"[ \t]*(?:Category|分类|分類)[:：][^\n]*", re.IGNORECASE)

# 行首 wiki 列表标记 * / # / ; :去前缀保留正文(纯标记行去前缀后空 → 后续空白合并删)
_RE_LIST_PREFIX = re.compile(r"(?m)^[ \t]*[*#;]+\s*")

# HTML:成对标签整体取其纯文本内容(ref 系删除内容、其余取内容)
_RE_REF = re.compile(r"<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_RE_REF_SELF = re.compile(r"<ref[^>]*/\s*>", re.IGNORECASE)        # <ref />
_RE_HTML_STRIP = re.compile(r"</?(?:ref|gallery|math|source|code|pre|table|tr|td|th|caption|small|sup|sub|big|center|font|span|div|p|br|hr|b|i|s|u|em|strong|ul|ol|li|dl|dt|dd)\b[^>]*>",
                            re.IGNORECASE)
_RE_OTHER_TAG = re.compile(r"<[^>]+>")                              # 兜底剩余裸标签保留少用

# 图片/媒体链接整段删([[File:..]]/[[Image:..]]/[[媒体:..]],含 caption)
_RE_FILE_LINK = re.compile(r"\[\[(?:File|Image|文件|图像|媒[体體]|图):\s*[^\]]*\]\]",
                           re.IGNORECASE)

# 外链 [http://... 显示文本] → 保留显示文本;纯裸 URL 删
_RE_EXT_LINK = re.compile(r"\[https?://\S*\s+([^\]]*)\]")
_RE_BARE_URL = re.compile(r"(?:https?://|ftp://)\S+")

# 表格行 {| / |} / |- 删;|键=值 取值段保留为短句(仅当值段含中文/数字时)
_RE_TABLE_OPEN = re.compile(r"\{\|")
_RE_TABLE_CLOSE = re.compile(r"\|\}")
_RE_TABLE_ROW = re.compile(r"\|-")
# | 开头的单元格:把"|值" 拿出来,"键=值"只留值
_RE_TABLE_CELL = re.compile(r"(?m)^\s*\|(?![\}-])(.*)$")

# 模板 {{...}} 递归剥离,但先尝试抽首个有义片段
_RE_TEMPLATE_OUTER = re.compile(r"\{\{[^{}]*\}\}")                  # 最内层(无嵌套)
_RE_BRACE_ORPHAN = re.compile(r"[{}]{1,2}")                         # 残留孤儿 { } {{ }}

# wiki 内链 [[xx|显示]] → 显示;[[xx]] → xx
_RE_WIKI_LINK = re.compile(r"\[\[([^\]|]*)\|?\s*([^\]]*)\]\]")

# 连续空白/换行合并
_RE_WS = re.compile(r"[ \t]+")
_RE_MULTINL = re.compile(r"\n{3,}")
_RE_TRIM_PUNCT_WS = re.compile(r"\s+([,。;；:、])")


def _extract_template_payload(inner: str) -> str:
    """从模板{{...}}内部抽首个有意义的纯文本片段。
    模板常见形如 `Infobox person|birth_place=上海|name=张三|...`:
      - 取第一个 `|` 后不含 `=` 的段(纯文本 caption/描述)→ 失败再退到 `键=值` 的首个值。
      - 全是结构化无文本时返回 ''(由调用方整段弃)。
    """
    if not inner:
        return ""
    parts = [p.strip() for p in inner.split("|") if p.strip()]
    # parts[0] 是模板名(如 Infobox person / Cite web),必跳
    body_parts = parts[1:] if parts else []
    # 1) 首个"无等号+含中文/字母数字"的段(纯文本描述/caption)
    for p in body_parts:
        if "=" not in p and re.search(r"[一-鿿A-Za-z0-9]", p):
            if len(p) <= 64:
                return p
    # 2) 首个 键=值 的值(取等号右侧),值需含中文/字母数字
    for p in body_parts:
        if "=" in p:
            val = p.split("=", 1)[1].strip()
            if val and re.search(r"[一-鿿A-Za-z0-9]", val):
                return val
    return ""


def _strip_templates(text: str) -> str:
    """递归剥 {{...}},每剥一层尝试保留首个有义片段,直到无最内层模板。"""
    # 用 mwparserfromhell 解析模板更稳(若可用)
    if _HAS_MWP:
        try:
            code = _mwp.parse(text)
            for tpl in code.filter_templates():
                inner = str(tpl)[2:-2]  # 去首尾 {{ }}
                payload = _extract_template_payload(inner)
                try:
                    code.replace(tpl, payload)
                except Exception:
                    code.remove(tpl)
            text = str(code)
        except Exception:
            pass  # 退化到正则
    # 正则递归剥最内层(无论 mwparserfromhell 是否跑过,都兜一遍孤儿)
    guard = 0
    while _RE_TEMPLATE_OUTER.search(text):
        def _repl(m):
            return _extract_template_payload(m.group(0)[2:-2])
        text = _RE_TEMPLATE_OUTER.sub(_repl, text)
        guard += 1
        if guard > 20:
            break
    # 残留孤儿花括号
    text = _RE_BRACE_ORPHAN.sub("", text)
    return text


def clean_wikitext(text: str) -> str:
    """对一段 wiki 文本做一次全规则清洗。幂等;对已干净文本近似返回原值。

    处理顺序(关键:注释→HTML→图片链接→外链→表格→模板→内链→空白修剪)。
    """
    if not text:
        return ""
    s = text

    # 1. 注释
    s = _RE_COMMENT.sub("", s)

    # 1.5 Category(链接 + 内联裸标记)必须在 wiki 内链规则之前剥,否则内链会把 [[Category:xx]] 降为残留锚文本
    s = _RE_CATEGORY_LINK.sub("", s)
    s = _RE_CATEGORY_INLINE.sub("", s)

    # 2. HTML
    s = _RE_REF.sub("", s)
    s = _RE_REF_SELF.sub("", s)
    s = _RE_HTML_STRIP.sub("", s)
    s = _RE_OTHER_TAG.sub("", s)

    # 3. 图片/媒体链接整段删
    s = _RE_FILE_LINK.sub("", s)

    # 4. 外链:保留显示文本,删 URL;裸 URL 删
    s = _RE_EXT_LINK.sub(lambda m: m.group(1).strip(), s)
    s = _RE_BARE_URL.sub("", s)

    # 5. 表格:先删 {|/|}/|-,再处理 |单元格
    s = _RE_TABLE_OPEN.sub("", s)
    s = _RE_TABLE_CLOSE.sub("", s)
    s = _RE_TABLE_ROW.sub("", s)
    # |单元格:|= 开头是表头样式 → 删;|键=值 → 留值;|纯文本 → 留文本
    def _cell(m):
        body = m.group(1).strip()
        if body.startswith("="):
            return ""
        if "=" in body:
            val = body.split("=", 1)[1].strip()
            return " " + val if re.search(r"[一-鿿A-Za-z0-9]", val) else ""
        return " " + body if re.search(r"[一-鿿A-Za-z0-9]", body) else ""
    s = _RE_TABLE_CELL.sub(_cell, s)

    # 5.5 行首 wiki 列表标记 `*`/`#`/`;` 去前缀保留正文。
    # 注意:不做"整行 |key=value 删除"——会把 flat infobox 倾倒(如 `|height=..|position=后卫|..`)
    # 连同答案值一起删成空串,并让 is_infobox_residue 失去检测信号。`|key=value` 留给 melt_infobox_fields
    # 统一熔解(保留值/答案);重残片整段判断与拒绝由 is_infobox_residue(熔解前)负责。
    s = _RE_LIST_PREFIX.sub("", s)

    # 6. 模板(递归,保留首个有义片段)
    s = _strip_templates(s)

    # 7. wiki 内链 [[xx|显示]] → 显示;[[xx]] → xx
    s = _RE_WIKI_LINK.sub(lambda m: (m.group(2).strip() or m.group(1).strip()), s)
    # 残留单层 [ ] 方括号(非外链残留)清掉
    s = s.replace("[[", "").replace("]]", "")

    # 8. 空白修剪
    s = _RE_WS.sub(" ", s)
    s = _RE_MULTINL.sub("\n\n", s)
    s = _RE_TRIM_PUNCT_WS.sub(r"\1", s)
    s = "\n".join(line.strip() for line in s.split("\n")).strip()
    return s


# ---------------------------------------------------------------------------
# infobox / 表格残片整段检测(生题时拒绝)
# ---------------------------------------------------------------------------
# 命中模式:
#   (a) 扁平 infobox 倾倒,如
#       "广东省广州市越秀区 | nationality = | country = | height = | position = 中场
#        | currentclub = 上海绿地申花 | clubnumber = 15 | youthyears1 ="
#   (b) 表格统计行倾倒,如
#       '"left"|特里斯蒂纳 | 38 | 10 | 10 | 18 | 45 | 67 | -22 | 30 | 15. "left"|都灵 | 38 | 9 | 12 | 17 | 46 | 69 | -23 | 30 | 18.'
#       —— 纯 |值|值|值 的表格单元格(可能无 key=),单元格多为短数字/单词。
# 共性:管道符多、几无句末标点(散文锚点)。
_PIPE_FIELD = re.compile(r"\|\s*[^|=\s]{1,20}\s*=")          # | key= 形态的字段计数
_SENT_END = re.compile(r"[。！？；]")                          # 散文句末锚点


def is_infobox_residue(text: str, threshold: float = 0.4) -> bool:
    """判定整段 reference 是否为 infobox/表格 倾倒结构(无法生成好题)→ 生题时应整段拒绝。

    启发式(任一命中即 True):
      ① infobox 键值倾倒:管道符 ≥3 且 键值字段(| key=)≥2 且 句末标点 ≤1;
      ② 或 管道字段密度 = 字段数·8 / 字符数 ≥ threshold(字段密集到不成散文);
      ③ 表格统计行倾倒:管道符 ≥4 且 句末标点 ≤1 且 `|` 分隔的单元格 ≥4 且
         其中短单元格(≤8 字符)占比 ≥0.5(纯 |值|值| 的数字/单词表,可能无 key=)。
    对正常中文散文段落(无管道,或有完整句号)返回 False。

    注意:须在 melt_infobox_fields **之前**调用(管道符可见时才能检测)。
    """
    if not text:
        return False
    t = text.strip()
    pipe_count = t.count("|")
    field_count = len(_PIPE_FIELD.findall(t))
    sent_end = len(_SENT_END.findall(t))
    # ① infobox 键值倾倒
    if pipe_count >= 3 and field_count >= 2 and sent_end <= 1:
        return True
    # ② 字段密度
    if field_count > 0:
        density = (field_count * 8) / max(len(t), 1)
        if density >= threshold and sent_end <= 1:
            return True
    # ③ 表格统计行倾倒(纯 |值|值|,可能无 key=)
    if pipe_count >= 4 and sent_end <= 1:
        cells = [c.strip() for c in t.split("|") if c.strip()]
        if len(cells) >= 4:
            short = sum(1 for c in cells if len(c) <= 8)
            if short / len(cells) >= 0.5:
                return True
    return False


# 行内/行首 `| key = value` 残片熔解:去 | + 字段名 + =,保留值(事实答案多在值里,不丢内容)。
# 仅当 `|` 后紧跟短键(0~24 非管道/非等号/非换行字符)再跟 `=` 时熔解;纯 `|` 分隔(无 =)不动。
_RE_INFOBOX_INLINE = re.compile(r"\|[^|=\n]{0,24}=\s*")


def melt_infobox_fields(text: str) -> str:
    """把 `| key = value` 残片熔解为 ` value`:丢弃字段标签、保留值(prose 答案在值里)。

    使用顺序:先 is_infobox_residue 检测重残片(管道符可见)→ 整段弃;再本函数熔解轻量行内残片。
    熔解后归并连续空白。对已干净文本近似幂等(无 `| key=` 则原样返回)。
    """
    if not text:
        return text
    s = _RE_INFOBOX_INLINE.sub(" ", text)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s


# ---------------------------------------------------------------------------
# 金标格式守卫(D2)
# ---------------------------------------------------------------------------

# 命中即弃:格式残留特征(px单位 / 命名空间前缀 / 模板碎片 / 标签 / 图片 / 裸URL / Lua按钮痕迹)。
# 注意:不拦"纯数字"——年份/序号/数量是合法金标(如 "1955"/"3"),只拦带明显格式残留的。
_BAD_GOLD_RE = re.compile(
    r"\d+\s*px"                                   # 20px / 200px(单位残留)
    r"|^(?:file|image|category|文件|分类|图像):"  # 命名空间前缀
    r"|\{\{|\}\}"                                 # 模板碎片
    r"|<ref|</|thumb\b|\[\[(?:file|image)"         # 标签 / 图片
    r"|^\[?https?://"                              # 裸 URL
    r"|^[A-Za-z]{2,}\d",                           # 按钮/Lua 痕迹(e.g. button1, px2)
    re.IGNORECASE,
)

# 年份/年号白名单:纯"数字+年"或单字年号属合法金标,不应被"纯数字/单字"误杀
_OK_GOLD_RE = re.compile(r"^\d{1,4}\s*年$|^[一二三四五六七八九十百千两]+$")


def answer_format_guard(gold: str) -> bool:
    """金标答案格式守卫。True=干净可入库;False=带格式残留,弃。

    D2:如 `20px` / `1958` 纯数字(非年份) / `file:xxx` / 模板碎片 → 拒。
    合法年份如 `1958年`、年号 `甲午` 走白名单放行。
    """
    if not gold:
        return False
    g = gold.strip()
    if _OK_GOLD_RE.match(g):
        return True
    return not _BAD_GOLD_RE.search(g)


# ---------------------------------------------------------------------------
# 自检入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    samples = [
        "{{Infobox person|birth_place=上海|name=张三}} <ref>xxx</ref> [[File:a.jpg|thumb|示意图]] 他生于上海。",
        "1954年及1958年",
        "20px",
        "1958",
        "1958年",
        "[[中华人民共和国|中国]]的首都是[[北京]]。",
        "|出生地=上海\n|-\n|1950年",
        # 新增:Category 行残留(原 L2 残留主因之一)
        "毕春景，男，武警少将。 Category:中国人物 Category:武警",
        # 新增:* bullet 列表
        "*娱乐业、服务业自隋唐以来就是扬州的支柱产业。\n*扬州八怪便是其中之一。",
        # 新增:用户给出的扁平 infobox 倾倒实例(整段应判 is_infobox_residue=True)
        "广东省广州市越秀区 | nationality = | country = | height = | position = 中场 | currentclub = 上海绿地申花 | clubnumber = 15 | youthyears1 =",
        # 正常散文段落(应判 is_infobox_residue=False)
        "唐·乔伊特，新西兰男子田径运动员。他曾代表新西兰参加1950年和1954年大英帝国运动会田径比赛，获得一枚金牌。",
        # 新增:表格统计行倾倒(纯 |值|值|,无 key=)
        '"left"|特里斯蒂纳 | 38 | 10 | 10 | 18 | 45 | 67 | -22 | 30 | 15. "left"|都灵 | 38 | 9 | 12 | 17 | 46 | 69 | -23 | 30 | 18.',
        # 含一句完整散文 + 一个内联字段(应判 False:只 1 管道、有句号)
        "毕春景，男，武警少将。 | 服务 = 自2019年出任武警黑龙江省总队政委。",
    ]
    for s in samples:
        print(repr(s), "->", repr(clean_wikitext(s)),
              "| guard:", answer_format_guard(s),
              "| infobox_residue:", is_infobox_residue(s))