#!/usr/bin/env python3
"""
按学科主题维度均衡抽样知识种子(中文短问答 PreciseWikiQA_ZH)

依据《doc/种子分类维度方案.md》维度 A(学科主题三级:6 大域 / 10 域 / 63 学科),
用 categories 关键词正则把每篇文章归入 A3 学科桶,再:
  ① 应用 reference 门控(seed_has_clean_section:infobox/表格残片 + 最短字数,对齐生题原则);
  ② 按学科均衡抽 N 粒(每 A3 等配额,不足取全部、缺额按盈余学科重分);
  ③ 不做 Qwen 敏感过滤(本轮按用户要求跳过)。

输入: data/zh_wiki/doc_zhwiki_official_h_score.jsonl(355571 篇)
输出: data/zh_wiki/seeds_50000.jsonl(原行全字段 + tag_A1/A2/A3)
      + logs/seed_subject_<TS>.md(每学科实选/池大小/门控弃量 + h_score/region 分布)
复用: scripts_zh/select_seeds_zh.seed_has_clean_section(reference 门控)

用法:
  python scripts_zh/select_seeds_subject.py
  python scripts_zh/select_seeds_subject.py --target 50000 \
       --input data/zh_wiki/doc_zhwiki_official_h_score.jsonl \
       --output data/zh_wiki/seeds_50000.jsonl
"""

import os
import sys
import re
import json
import random
import argparse
import collections
import datetime as _dt

_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from scripts_zh.select_seeds_zh import seed_has_clean_section  # noqa: E402
try:
    from utils.opencc_util import to_simplified as _to_simplified
except ImportError:
    _to_simplified = lambda x: x  # noqa: E731

SEED = 42

# ---------------------------------------------------------------------------
# 维度 A 学科关键词映射(按命中优先级排序:具体/稀有域在前,宽泛在后,避免吞噬)
# 每条:(A1 大域, A2 域, A3 学科, [关键词...]) —— 关键词在简化后 categories 子串匹配
# ---------------------------------------------------------------------------
SUBJECT_MAP = [
    # ---- N1 自然科学 ----
    ("N1自然科学", "自然科学", "数学", ["数学", "几何", "代数", "拓扑", "数论", "概率论", "统计学", "图论"]),
    ("N1自然科学", "自然科学", "物理学", ["物理", "量子", "粒子", "光学", "力学", "电磁学", "相对论", "热力学", "凝聚态"]),
    ("N1自然科学", "自然科学", "化学", ["化学", "高分子", "化学家", "无机化学", "有机化学", "元素"]),
    ("N1自然科学", "自然科学", "天文学", ["天文", "星座", "恒星", "行星", "星系", "宇宙学", "天体"]),
    ("N1自然科学", "自然科学", "地球科学", ["地质", "气象", "气候学", "海洋学", "地震", "矿物", "地球科学", "大气科学"]),
    ("N1自然科学", "自然科学", "生物学", ["生物", "动物", "植物", "生态", "遗传", "基因", "细胞", "进化", "微生物", "鸟类", "昆虫", "哺乳", "真菌", "藻类", "物种", "分类学", "植物学", "动物学", "演化生物学"]),
    # ---- N3 生命·医药·农林(放 N2 前:医药/农关键词易与生物学重叠,先判医药/农) ----
    ("N3生命医药农林", "医药卫生", "中医中药", ["中医", "中药", "针灸", "推拿", "中医药", "中医学", "中药学"]),
    ("N3生命医药农林", "医药卫生", "药学", ["药学", "药物", "药剂", "药理学", "制药"]),
    ("N3生命医药农林", "医药卫生", "公共卫生", ["公共卫生", "流行病学", "防疫", "卫生"]),
    ("N3生命医药农林", "医药卫生", "基础医学", ["医学", "解剖", "生理学", "病理", "免疫学", "生物医学"]),
    ("N3生命医药农林", "医药卫生", "临床医学", ["临床", "外科", "内科", "手术", "医院", "诊断", "治疗学", "科室"]),
    ("N3生命医药农林", "医药卫生", "特种医学", ["法医学", "军事医学", "航海医学", "航空航天医学", "法医"]),
    ("N3生命医药农林", "农林牧渔", "水产", ["水产", "渔业", "养殖渔业"]),
    ("N3生命医药农林", "农林牧渔", "畜牧兽医", ["畜牧", "兽医", "家畜", "饲养", "养殖业", "禽畜"]),
    ("N3生命医药农林", "农林牧渔", "林业", ["林业", "森林", "树木学", "造林"]),
    ("N3生命医药农林", "农林牧渔", "园艺", ["园艺", "花卉", "果树", "蔬菜"]),
    ("N3生命医药农林", "农林牧渔", "农学", ["农业", "农学", "农作物", "农耕", "种植"]),
    # ---- N2 工程与技术 ----
    ("N2工程技术", "工程与技术", "计算机·AI", ["计算机", "计算科学", "软件", "算法", "人工智能", "机器学习", "程序", "编程", "互联网", "网络技术", "数据库", "数据结构", "信息技术"]),
    ("N2工程技术", "工程与技术", "电子通信", ["电子学", "通信", "电信", "信号", "电路", "半导体", "无线电", "雷达", "电子工程"]),
    ("N2工程技术", "工程与技术", "航空航天", ["航空", "航天", "宇航", "火箭", "卫星", "飞机", "航空器"]),
    ("N2工程技术", "工程与技术", "机械", ["机械", "机器人", "发动机", "机床", "机械工程"]),
    ("N2工程技术", "工程与技术", "材料化工", ["材料", "纳米材料", "化工", "冶金", "陶瓷", "聚合物", "材料科学"]),
    ("N2工程技术", "工程与技术", "建筑·土木", ["建筑", "土木工程", "桥梁", "结构工程", "建筑设计", "建筑师"]),
    ("N2工程技术", "工程与技术", "能源动力", ["能源", "电力", "核能", "太阳能", "风能", "电池", "燃料", "动力工程"]),
    ("N2工程技术", "工程与技术", "交通", ["铁路", "船舶", "汽车", "公路", "地铁", "交通", "运输", "港口"]),
    # ---- N4 人文与思想 ----
    ("N4人文与思想", "人文与思想", "宗教", ["宗教", "佛教", "道教", "基督教", "伊斯兰教", "神学", "寺庙", "教堂", "僧侣", "神祇"]),
    ("N4人文与思想", "人文与思想", "哲学", ["哲学", "哲学家", "思想", "儒家", "道家", "唯心", "唯物", "伦理学"]),
    ("N4人文与思想", "人文与思想", "语言学", ["语言学", "语法", "词汇", "方言", "音韵", "文字学", "语言"]),
    ("N4人文与思想", "人文与思想", "文学", ["文学", "小说", "诗歌", "散文", "作家", "诗人", "文学评论", "小说家"]),
    ("N4人文与思想", "人文与思想", "逻辑·美学", ["逻辑", "美学", "审美"]),
    # ---- N5 社会·制度·史地 ----
    ("N5社会制度史地", "历史与考古", "考古", ["考古", "遗址", "古墓", "文物", "发掘"]),
    ("N5社会制度史地", "历史与考古", "史学理论", ["史学", "历史学家", "历史哲学", "史学史"]),
    ("N5社会制度史地", "历史与考古", "中国史", ["中国历史", "朝代", "古代中国", "年号", "清朝", "明朝", "唐朝", "宋朝", "元朝", "汉朝", "明朝皇帝", "明朝政治", "清朝官员", "明代", "民国", "中华民国"]),
    ("N5社会制度史地", "历史与考古", "世界史", ["世界史", "欧洲历史", "美国历史", "日本历史", "英国历史", "罗马", "中世纪", "近代史", "某国史", "拜占庭", "奥斯曼"]),
    ("N5社会制度史地", "历史与考古", "专门史", ["经济史", "文化史", "科技史", "专门史", "战争史", "艺术史", "宗教史"]),
    ("N5社会制度史地", "地理与地点", "地形地貌", ["地形", "地貌", "平原", "盆地", "高原", "沙漠", "峡谷"]),
    ("N5社会制度史地", "地理与地点", "自然地理", ["自然地理", "山脉", "河流", "湖泊", "海洋地理", "冰川", "气候", "岛弧"]),
    ("N5社会制度史地", "地理与地点", "人文地理", ["人文地理", "文化地理", "聚落"]),
    ("N5社会制度史地", "地理与地点", "行政区划", ["行政区划", "直辖市", "自治区", "自治州", "地级市", "县级市", "市辖区", "行政区"]),
    ("N5社会制度史地", "地理与地点", "国家地区", ["国家", "地区", "主权国家", "共和国", "王国"]),
    ("N5社会制度史地", "社会与制度", "军事", ["军事", "军人", "将军", "军队", "武器", "战争", "战役", "海军", "陆军", "空军", "武装"]),
    ("N5社会制度史地", "社会与制度", "法律", ["法律", "法学", "法官", "律师", "司法", "宪法", "刑法", "民法", "法院", "法学家"]),
    ("N5社会制度史地", "社会与制度", "政治", ["政治", "政治家", "政治人物", "官员", "政府", "政客", "政党", "总统", "总理", "议员", "市长", "省长", "天皇", "王朝政治"]),
    ("N5社会制度史地", "社会与制度", "经济金融", ["经济", "金融", "银行", "股票", "货币", "贸易", "经济学", "企业", "公司", "财政", "投资"]),
    ("N5社会制度史地", "社会与制度", "新闻传播", ["新闻", "传播学", "记者", "广播", "通讯社", "报纸"]),
    ("N5社会制度史地", "社会与制度", "社会学·人口·民族", ["社会学", "人口", "民族", "社会问题", "族群", "少数民族"]),
    ("N5社会制度史地", "社会与制度", "教育学", ["教育学", "教学", "教育制度", "教育政策", "教育工作者", "学校教育"]),
    ("N5社会制度史地", "社会与制度", "管理学", ["管理学", "企业管理", "项目管理", "公共管理"]),
    # ---- N6 艺术·生活·流行 ----
    ("N6艺术生活流行", "艺术与传媒", "美术书法雕塑", ["美术", "绘画", "画家", "书法", "雕塑", "国画", "油画", "书法家", "雕塑家"]),
    ("N6艺术生活流行", "艺术与传媒", "摄影", ["摄影", "摄影师", "照片"]),
    ("N6艺术生活流行", "艺术与传媒", "设计工艺", ["设计", "工艺", "工艺美术", "平面设计", "工业设计"]),
    ("N6艺术生活流行", "艺术与传媒", "戏剧戏曲", ["戏剧", "戏曲", "话剧", "京剧", "歌剧", "舞台剧", "昆曲", "越剧"]),
    ("N6艺术生活流行", "艺术与传媒", "舞蹈", ["舞蹈", "舞者", "芭蕾", "编舞"]),
    ("N6艺术生活流行", "艺术与传媒", "音乐", ["音乐", "歌曲", "歌手", "乐队", "音乐家", "作曲", "乐器", "指挥家", "唱片"]),
    ("N6艺术生活流行", "艺术与传媒", "影视", ["电影", "电视", "影视", "导演", "演员", "电视剧", "动画片", "纪录片", "电影节"]),
    ("N6艺术生活流行", "艺术与传媒", "传媒娱乐", ["传媒", "娱乐", "主持人", "杂志", "综艺节目"]),
    ("N6艺术生活流行", "生活与流行文化", "动漫流行文化", ["动画", "动漫", "漫画", "流行文化", "偶像", "轻小说", "二次元"]),
    ("N6艺术生活流行", "生活与流行文化", "游戏电竞", ["游戏", "电子游戏", "电竞", "桌游", "电子竞技", "电子游戏角色"]),
    ("N6艺术生活流行", "生活与流行文化", "时尚美容", ["时尚", "时装", "美容", "化妆", "服饰", "模特"]),
    ("N6艺术生活流行", "生活与流行文化", "旅游", ["旅游", "景点", "观光", "旅行", "游记"]),
    ("N6艺术生活流行", "生活与流行文化", "民俗节日", ["民俗", "节日", "传统习俗", "习俗", "庙会"]),
    ("N6艺术生活流行", "生活与流行文化", "饮食烹饪", ["饮食", "烹饪", "美食", "菜式", "食谱", "茶文化", "酒", "菜肴", "料理"]),
    ("N6艺术生活流行", "生活与流行文化", "体育竞技", ["体育", "运动", "运动员", "足球", "篮球", "奥林匹克", "奥运", "联赛", "比赛", "球员", "冠军", "奖牌", "网球", "田径", "游泳", "体操", "拳击", "赛车", "举重", "击剑", "高尔夫", "棒球", "橄榄球", "排球", "乒乓球", "羽毛球", "冰球", "马拉松", "赛艇", "射箭", "马术", "搏击", "摔跤", "柔道", "跆拳道", "空手道", "武术"]),
]

# 预编译:每学科一个正则(关键词 OR),合并繁简(简化后匹配)
_COMPILED = []
for a1, a2, a3, kws in SUBJECT_MAP:
    pat = re.compile("|".join(re.escape(k) for k in kws))
    _COMPILED.append((a1, a2, a3, pat))

A3_ORDER = [t[2] for t in _COMPILED]  # 63 学科顺序(优先级)


def classify_subject(categories):
    """返回 (A1, A2, A3) 或 (None,None,None)(未命中任何学科)。按优先级取首个命中。"""
    if not categories:
        return None, None, None
    cats = " ".join(_to_simplified(c) for c in categories)
    for a1, a2, a3, pat in _COMPILED:
        if pat.search(cats):
            return a1, a2, a3
    return None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/zh_wiki/doc_zhwiki_official_h_score.jsonl")
    ap.add_argument("--output", default="data/zh_wiki/seeds_50000.jsonl")
    ap.add_argument("--target", type=int, default=50000)
    ap.add_argument("--min_ref_chars", type=int, default=60)
    ap.add_argument("--ref_min_tokens", type=int, default=160)
    ap.add_argument("--ref_max_tokens", type=int, default=400)
    ap.add_argument("--no_ref_gate", action="store_true", help="关闭 reference 门控(默认开)")
    args = ap.parse_args()

    random.seed(SEED)
    apply_gate = not args.no_ref_gate

    # 1. 流式分类 → 63 学科池(只存命中的,省内存)
    print(f"分类 {args.input} ...")
    pools = collections.defaultdict(list)  # A3 -> list of article dict
    unmatched = 0
    n = 0
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n += 1
            a1, a2, a3 = classify_subject(r.get("categories", []))
            if a3 is None:
                unmatched += 1
                continue
            r["_A1"], r["_A2"], r["_A3"] = a1, a2, a3
            pools[a3].append(r)
    n_subj = len(pools)
    total_matched = sum(len(v) for v in pools.values())
    print(f"  读 {n} 篇 → 命中学科 {total_matched}({total_matched/n*100:.1f}%) 分布于 {n_subj}/63 学科;未命中 {unmatched}")

    # 2. 学科池 shuffle(可复现)
    for a3 in pools:
        random.shuffle(pools[a3])

    # 3. 均衡配额:每 A3 等额 target/63,先发"基础配额",不足取全部记 shortfall,再按盈余重分
    n_subjects = len(A3_ORDER)
    base = args.target // n_subjects
    remainder = args.target - base * n_subjects
    quota = {a3: base for a3 in A3_ORDER}
    # 先预判:哪些学科池 < 基础配额 → shortfall
    shortfall = 0
    claimed = {a3: min(quota[a3], len(pools.get(a3, []))) for a3 in A3_ORDER}
    shortfall = sum(quota[a3] - claimed[a3] for a3 in A3_ORDER)
    # 把 shortfall 重分给池 >= 配额 且有盈余的学科(按盈余大小)
    surplus = [(a3, len(pools.get(a3, [])) - quota[a3]) for a3 in A3_ORDER
               if len(pools.get(a3, [])) > quota[a3]]
    surplus.sort(key=lambda x: -x[1])
    # remainder 先发前 remainder 个有盈余学科
    for i in range(remainder):
        if i < len(surplus):
            claimed[surplus[i][0]] += 1
    # shortfall 重分
    si = 0
    pool_surplus = {a3: max(len(pools.get(a3, [])) - claimed[a3], 0) for a3 in A3_ORDER}
    while shortfall > 0:
        progressed = False
        for a3, _ in surplus:
            if shortfall == 0:
                break
            if pool_surplus[a3] > 0:
                claimed[a3] += 1
                pool_surplus[a3] -= 1
                shortfall -= 1
                progressed = True
        if not progressed:
            break  # 所有学科池都耗尽,无法补齐
    print(f"  基础配额 {base}/学科;remainder {remainder};重分后 claimed 总和 {sum(claimed.values())}(目标 {args.target}, shortfall 残 {shortfall})")

    # 4. 逐学科采样 + reference 门控(懒 gating:从池取候选,过门控才留,凑够 claimed)
    selected = []
    gate_checked = gate_rejected = 0
    per_subj_stat = []
    consumed = {a3: 0 for a3 in A3_ORDER}   # 每学科已消耗的池游标(供二轮补足续取)
    kept_by = {a3: 0 for a3 in A3_ORDER}
    for a3 in A3_ORDER:
        need = claimed.get(a3, 0)
        pool = pools.get(a3, [])
        kept = []
        idx = 0
        while len(kept) < need and idx < len(pool):
            r = pool[idx]
            idx += 1
            if apply_gate:
                gate_checked += 1
                if not seed_has_clean_section(r.get("document", ""),
                                              min_chars=args.min_ref_chars,
                                              min_tok=args.ref_min_tokens,
                                              max_tok=args.ref_max_tokens):
                    gate_rejected += 1
                    continue
            kept.append(r)
        selected.extend(kept)
        kept_by[a3] = len(kept)
        consumed[a3] = idx
        per_subj_stat.append((a3, len(kept), need, len(pool)))

    # 4b. 二轮补足:若总数 < target(稀有学科到顶致缺额),从盈余学科(池仍有余)续取补齐
    gap = args.target - len(selected)
    if gap > 0:
        # 盈余学科按剩余池大小降序
        order = sorted(A3_ORDER, key=lambda a: (len(pools.get(a, [])) - consumed[a]), reverse=True)
        for a3 in order:
            if gap <= 0:
                break
            pool = pools.get(a3, [])
            idx = consumed[a3]
            while gap > 0 and idx < len(pool):
                r = pool[idx]
                idx += 1
                if apply_gate:
                    gate_checked += 1
                    if not seed_has_clean_section(r.get("document", ""),
                                                  min_chars=args.min_ref_chars,
                                                  min_tok=args.ref_min_tokens,
                                                  max_tok=args.ref_max_tokens):
                        gate_rejected += 1
                        continue
                selected.append(r)
                kept_by[a3] += 1
                gap -= 1
            consumed[a3] = idx
        # 刷新 per_subj_stat 的实选数
        per_subj_stat = [(a3, kept_by[a3], claimed.get(a3, 0), len(pools.get(a3, []))) for a3 in A3_ORDER]

    random.shuffle(selected)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in selected:
            out = {k: v for k, v in r.items() if not k.startswith("_")}
            out["tag_A1"] = r.get("_A1")
            out["tag_A2"] = r.get("_A2")
            out["tag_A3"] = r.get("_A3")
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    # 5. 报告
    n_sel = len(selected)
    cat_dist = collections.Counter(r.get("h_score_cat") for r in selected)
    reg_dist = collections.Counter(r.get("region") for r in selected)
    a1_dist = collections.Counter(r.get("_A1") for r in selected)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    md = os.path.join("logs", f"seed_subject_{ts}.md")
    os.makedirs("logs", exist_ok=True)
    L = [
        "# 学科主题均衡抽样报告(中文短问答)\n",
        f"| 抽样日期 | {_dt.datetime.now().strftime('%Y-%m-%d %H:%M')} |",
        f"|---|---|",
        f"| 源语料 | `{args.input}`({n} 篇) |",
        f"| 学科命中 | {total_matched}({total_matched/n*100:.1f}%) 分布于 {n_subj}/63 学科;未命中 {unmatched} |",
        f"| 目标/实选 | {args.target} / **{n_sel}** |",
        f"| reference 门控 | {'开启(min_chars='+str(args.min_ref_chars)+')' if apply_gate else '关闭'} · 检查 {gate_checked} · 弃 {gate_rejected} |",
        f"| Qwen 敏感过滤 | 跳过(本轮不做) |",
        "",
        "## A1 大域分布",
        f"{dict(sorted(a1_dist.items()))}",
        "",
        "## h_score_cat 分布(实选)",
        f"{dict(sorted(cat_dist.items()))}",
        "",
        "## region 分布(实选)",
        f"{dict(reg_dist)}",
        "",
        "## 每学科实选/配额(池大小)",
        "| A3 学科 | 实选 | 配额 | 池大小 |",
        "|---|---|---|---|",
    ]
    for a3, kept, need, pool in per_subj_stat:
        flag = "" if kept >= need else " ⚠️不足"
        L.append(f"| {a3} | {kept} | {need} | {pool} |{flag}")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"抽样完成:{n_sel} 粒 → {args.output}")
    print(f"  A1 分布: {dict(sorted(a1_dist.items()))}")
    print(f"  h_score_cat: {dict(sorted(cat_dist.items()))}")
    print(f"  region: {dict(reg_dist)}")
    print(f"  reference 门控: 检查 {gate_checked} · 弃 {gate_rejected}")
    print(f"  报告: {md}")
    ns_short = sum(1 for _, k, nd, _ in per_subj_stat if k < nd)
    if ns_short:
        print(f"  ⚠️ {ns_short} 个学科门控后不足配额(见报告)")


if __name__ == "__main__":
    main()