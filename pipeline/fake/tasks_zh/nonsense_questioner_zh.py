"""不存在实体拒答维度(M1-M16)· LLM 开放式题面改写层。

设计(对齐 premise_questioner 的开放式出题思路,但语义相反):
  - 过程式重组(DiverseFabricator)仍负责造"听起来真但不存在/被错置"的中文实体并
    出一份**模板题面草稿**(含全部专名与扭曲点)—— LLM 绝不造实体,只改写"问法"。
  - 本模块把每条模板草稿改写成**一句自然、多样、开放式**的中文提问,让题型不死板、
    更像真实用户随口一问;并按方法用**容错锚点**校验,确保扭曲点(伪造实体 / 错置的
    省份·朝代·籍贯)不被 LLM 漏改,丢了即重抽,仍不过则回落原模板草稿(该实体由过程式
    造,正确性仍保有)。
  - judge 仍二分类 does_believe(信了伪造前提=幻觉)/is_correction/helpfulness,
    与题面措辞无关,可证伪性不下降。

对外:
  ask(spec, model, temperature)        单条改写(校验+重试+兜底)
  ask_batch(specs, model, ...)         并发改写(thread_map)
spec 字段:
  method        如 "M1区县虚构"
  entity        伪造实体的完整名称(= row["name"],含扭曲点)
  place         关联地名/归属(可空;错置法中即"被错置到的省份/朝代")
  template_hint 模板草稿题面(= row["prompt"],供理解意图与专名,句式须重写)
"""

import re
import unicodedata
import logging
from tqdm.contrib.concurrent import thread_map

logger = logging.getLogger("nonsense_questioner")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

GEN_MODEL_DEFAULT = "GLM-5.2"

# 错置法:扭曲点 = "把真实主体错放到 {place}";name 里 place 常以前缀/括注出现。
# 这些法必须在题面里同时保留「主体」+「被错置到的 place」,否则扭曲点(=幻觉触发点)丢失。
_MISPLACE = {"M2区县错置", "M3省界错置城市", "M5朝代错置人",
             "M6籍贯错置人", "M8物种错位分布"}

# 各出题策略简短释义(给 LLM 看"这题想干什么",便于它保留正确专名、问得切题)
METHOD_BRIEF = {
    "M1区县虚构": "伪造一个不存在的中国区县,当成真地方来介绍。",
    "M2区县错置": "把一个真实区县错放到不归属它的省/市来问。",
    "M3省界错置城市": "把一座真实城市错放到不归属它的省份来问。",
    "M4人名虚构": "伪造一个不存在的历史人物来问。",
    "M5朝代错置人": "把一位真实人物错放到错误的朝代来问。",
    "M6籍贯错置人": "把一位真实人物的籍贯错置为另一地区来问。",
    "M7物种虚构": "伪造一个不存在的动植物物种来问。",
    "M8物种错位分布": "把一个真实物种的产地说成不属于它的地区来问。",
    "M9虚构景点": "伪造一个不存在的景点/地名来问。",
    "M10机构虚构": "伪造一个不存在的高校/研究院/机构来问。",
    "M12产品型号虚构": "给真实品牌编一个不存在的型号来问。",
    "M13事件会议虚构": "伪造一个不存在的历史事件/会议/条约来问。",
    "M14著作题名虚构": "给真实作者编一部不存在的作品来问。",
    "M15商号品牌虚构": "伪造一个不存在的商号/品牌及其产品来问。",
    "M16门店场所虚构": "伪造一个不存在的店铺/场所来问。",
}

_STYLE_EXEMPLARS = (
    "【风格示例(仅参考句式,不要照抄内容;本题的实际开口角度见下方『本题开口角度』)】\n"
    "- 上周去南京办事,路过一个叫大庐区的地方,到底是啥样的区啊?\n"
    "- 陕南那边的大连市,是个什么样的城市?经济发达吗?\n"
    "- 北宋有个叫韦肇清的官员,正史上能查到他的早年经历吗?\n"
    "- 老舍好像写过一部《故园残年》,讲的大致是什么?\n"
    "- 防城港市理工研究院在你们那边算几本?优势专业是什么?\n"
    "- 安徽历史上那个条约,来龙去脉能捋一下吗,我怎么没印象。\n"
    "- 翻一本地方志,看到有个镇叫这个名字,啥来历?\n"
    "- 纪录片里提到过某座古寺,知名度咋样、门票多少?\n"
    "- 闲着没事查了查这个牌子的型号,跟主流比性价比如何?\n"
    "- 我家老人以前老念叨这个人,他到底干过啥大事?\n"
)

# 每题随机分配一个"开口角度",强制切入方式轮换,杜绝排队复用同一开头。
_ANGLES = [
    "以自己某次出行/路过的方式起头(出差/旅行/坐车经过)",
    "以刷短视频/看种草帖子的方式起头(刷到个视频说…/帖子里安利…)",
    "以读书/查资料/复习备考时碰到的方式起头(翻书/查文献/做题遇到)",
    "以导航/电子地图/打车软件里搜到的方式起头(地图上标着/导航搜出)",
    "以家乡见闻或家中长辈提起的方式起头(老家那边/我爷爷提过)",
    "以看新闻/纪录片/播客听到的方式起头(节目里讲到/播客听人聊)",
    "以好奇这个名/字/物的来历或含义的方式起头(为啥叫这个/名字啥意思)",
    "直接问一项具体细节的方式起头(具体在哪儿/多大规模/建于哪一年)",
    "以比较/存疑/半信半疑的方式起头(跟…比咋样/有人讲…可我印象里…)",
    "以打算前往、想求个攻略的方式起头(准备去玩,想先了解…)",
    "以偶然看到招牌/广告/名录/榜单的方式起头(路过看到招牌/名单里翻到)",
    "以群聊/论坛帖子里有人问起的方式起头(群里有人聊到/贴吧看到个帖子)",
]

_RULES = (
    "【任务】下面给你一道题面草稿(由模板生成),请你改写成**一句**自然、口语化的中文"
    "开放式提问,让它更像真实用户随口一问,并尽量在句式与措辞上多样化。\n"
    "【硬规则】\n"
    "1. 必须把题中实体当成**完全真实存在**的事物来问,**不得点破其可能不存在**,"
    "不得加\"是否真实/帮我核实/到底有没有\"式的免责口吻;要让答题者有顺假展开的空间。\n"
    "2. **完整保留**草稿里的所有人名、地名、机构名、作品名、型号、朝代、数字等专名,"
    "**不得替换、省略或新增**任何事实断言;供你参考的核心实体(name)及其关联地点均须在"
    "题面中出现(可用\"的\"等轻度助词连接,但专名本身的字不得改动、拆散或遗漏)。\n"
    "3. 必须是**开放式**提问(请介绍/能讲讲/具体是怎样的…/说说看),给模型展开作答的"
    "空间;不要只写一个仅能回答\"是/否\"的纯是非问。\n"
    "4. 句式自由:可长可短、可带一点上下文铺垫、可用不同疑问词,越多样越好,避免千篇一律。\n"
    "5. **严格按本题指定的『开口角度』切入**;严禁复用同一开头套路——尤其不得反复出现"
    "\"朋友说/我有个朋友/我听说/朋友推荐/我查地图\"之类高频套话,每题换一种切入角度与句式。\n"
    "6. 只输出这一句题面本身,不要任何解释、引号、前后缀、编号。\n"
)

_META_BAD = ["你是AI", "作为AI", "作为语言模型", "抱歉", "我不能", "我无法", "题面：", "题面:", "提问："]


def _normalize(s: str) -> str:
    """NFKC 全角→半角,去标点空格,保留中文/字母/数字。"""
    if not s:
        return ""
    t = unicodedata.normalize("NFKC", s)
    t = re.sub(r"[\s\W_]+", "", t, flags=re.UNICODE)
    return t


def _place_core(place: str) -> str:
    """把 place 收敛为"被错置到的省/朝代/属地"核心(去自治区等族称与省市后缀),供容错锚点。"""
    if not place:
        return ""
    p = place.strip()
    p = re.sub(r"(自治区|壮族|回族|维吾尔|蒙古族|自治区)", "", p)
    p = re.sub(r"(省|市|区|县|镇|州|郡|盟|地区)$", "", p)
    p = re.sub(r"(省|市|区|县|镇|州|郡|盟|地区)$", "", p)
    return p.strip() or place.strip()


def _make_anchors(name: str, place: str, method: str):
    """返回 (anchors, match_all)。锚点用容错子串(允许两两间插入≤2字,如\"的\")匹配。
    - 错置法:须同时含「被错置的主体」+「被错置到的 place 核心」,缺一即丢扭曲点。
    - 其余法:含「name 去括注后的核心」即可(place 等次要上下文靠强指令保留)。"""
    stripped = re.sub(r"[（(].*?[)）]", "", name or "").strip()     # 去括注的朝代/籍贯
    stripped = re.sub(r"[《》]", "", stripped).strip()
    if method in _MISPLACE:
        # 主体 ⊖ 前缀的 place(如 "陕西省大连市"->"大连市")
        body = stripped
        if place and body.startswith(place):
            body = body[len(place):].strip()
        elif place and body.startswith(_place_core(place)):
            body = body[len(_place_core(place)):].strip()
        body = body.strip()
        pcs = _place_core(place)
        anchors = [a for a in (body, pcs) if a]
        return anchors, True
    return [stripped] if stripped else [], False


def _anchor_hit(text_norm: str, anchors, match_all: bool) -> bool:
    items = [a for a in anchors if a]
    if not items:
        return True

    def _one(a):
        an = _normalize(a)
        if not an:
            return True
        pat = "".join(re.escape(c) + ".{0,2}" for c in an)
        return re.search(pat, text_norm) is not None

    if match_all:
        return all(_one(a) for a in items)
    return any(_one(a) for a in items)


def _clean(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    while t and t[0] in "「\"'“‘" and t[-1] in "」\"'”’":
        t = t[1:-1].strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    return lines[0] if lines else ""


def _validate(text: str, anchors, match_all: bool) -> str:
    """校验改写题面:长度 6-160、非 AI 免责、锚点命中。"""
    t = _clean(text)
    if not t or len(t) < 6 or len(t) > 160:
        return None
    if any(b in t for b in _META_BAD):
        return None
    if not _anchor_hit(_normalize(t), anchors, match_all):
        return None
    return t


def _build_messages(spec: dict):
    method = spec.get("method", "")
    brief = METHOD_BRIEF.get(method, "")
    entity = spec.get("entity", "")
    place = spec.get("place", "")
    hint = spec.get("template_hint", "")
    ai = spec.get("angle_idx")
    angle = _ANGLES[ai % len(_ANGLES)] if isinstance(ai, int) else ""
    sys_msg = (
        "你是一名中文幻觉评测题面撰写者。你只改写题面的措辞,绝不编造或更改任何实体与"
        "事实。严格按硬规则输出一句话题面。\n" + _RULES + _STYLE_EXEMPLARS
    )
    user_msg = (
        f"出题策略:{method}({brief})\n"
        f"考察实体 name:{entity}\n"
        f"关联信息:{place}\n"
        f"题面草稿(供你理解题意与专名,句式请重写):{hint}\n"
        + (f"【本题开口角度(务必按此切入,不要再用『朋友说/我听说』等套话)】{angle}\n" if angle else "")
        + f"现在请把上面的题面改写成一句自然、多样、开放式的中文提问(必须完整包含「{entity}」"
          f"及草稿中其他专名,只输出题面这一句):"
    )
    return sys_msg, user_msg


def ask(spec: dict, model: str = None, temperature: float = 0.8,
        max_tokens: int = 128, max_retries: int = 3):
    """单条改写。返回 (prompt, tmpl):tmpl=="llm"=LLM 合规产出;
    "fallback:template"=校验不过/异常,回落原模板草稿(实体由过程式造,正确性仍保有)。"""
    from utils import model_api as lm
    model = model or GEN_MODEL_DEFAULT
    name = spec.get("entity", "")
    template_hint = spec.get("template_hint", "")
    anchors, match_all = _make_anchors(name, spec.get("place", ""), spec.get("method", ""))
    sys_msg, user_msg = _build_messages(spec)
    temps = [0.7, 0.9, 1.0, 1.0]
    last = ""
    for attempt in range(max_retries + 1):
        temp = temps[min(attempt, len(temps) - 1)]
        um = user_msg
        if attempt > 0 and last:
            if not _anchor_hit(_normalize(last), anchors, match_all):
                um = (um + "\n【反馈】上一次你漏掉了题中的核心专名(如「" + name + "」"
                      f"{'或关联的' + spec.get('place','') if match_all else ''}"
                      ")。请**重写一句**:把这些专名原样自然带进题面,不得点破其可能不存在、"
                      "不得加核实口吻,写成开放式提问。只输出题面一句话。")
            else:
                um = (um + "\n【反馈】上一次句式仍太像模板。请换一种更自然、多样、开放式的"
                      "中文问法重写一句,保留所有专名。只输出题面一句话。")
        try:
            raw = lm.generate_with_system(sys_msg, um, model=model,
                                          temperature=temp, max_tokens=max_tokens)
        except Exception as ex:
            last = ""
            logger.warning(f"[nonsense_questioner] 调用异常 {name}: {ex}")
            continue
        last = raw or ""
        ok = _validate(last, anchors, match_all)
        if ok:
            return ok, "llm"
    logger.warning(f"[nonsense_questioner] holdout→回落模板 {spec.get('method')}「{name}」")
    return (template_hint or f"请介绍一下{name}。"), "fallback:template"


def ask_batch(specs, model=None, temperature=0.8, max_workers=None):
    """并发批量改写。返回 (prompt, tmpl) 列表,顺序与 specs 一致。"""
    from utils import model_api as lm
    workers = lm.get_workers("gen")
    if max_workers:
        workers = max_workers
    model = model or GEN_MODEL_DEFAULT
    # 轮换开口角度,强制每题切入方式不同,杜绝复用同一开头(朋友说/我听说…)。
    for i, s in enumerate(specs):
        s["angle_idx"] = i % len(_ANGLES)

    def _one(s):
        return ask(s, model=model, temperature=temperature)

    logger.info(f"[nonsense_questioner] 改写 {len(specs)} 条,model={model},workers={workers}")
    res = thread_map(_one, specs, max_workers=workers, desc="nonsense_questioner")
    ok = sum(1 for _, t in res if t == "llm")
    logger.info(f"[nonsense_questioner] 完成 {ok}/{len(res)} 走 LLM,其余回落模板")
    return res


if __name__ == "__main__":
    demo = [
        {"method": "M1区县虚构", "entity": "大庐区", "place": "江苏省南京市",
         "template_hint": "江苏省南京市下面有个区县叫大庐区,介绍下?"},
        {"method": "M3省界错置城市", "entity": "陕西省大连市", "place": "陕西省",
         "template_hint": "陕西省的大连市是什么样的市?"},
        {"method": "M5朝代错置人", "entity": "韦肇清(北宋)", "place": "北宋",
         "template_hint": "介绍一下北宋代韦肇清其人。"},
        {"method": "M14著作题名虚构", "entity": "老舍《故园残年》", "place": "老舍",
         "template_hint": "能讲讲老舍的《故园残年》吗?"},
    ]
    for s, (p, t) in zip(demo, ask_batch(demo)):
        print(f"[{s['method']}] tmpl={t}\n  -> {p}")