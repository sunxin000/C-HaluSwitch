"""
L1 出题时门控 + L1.5 捷径管控 + L10 敏感词(中文短问答 PreciseWikiQA_ZH)

直击质量方案缺陷(`doc/query质量保障方案_20260728.md`):
  - D4  答案跨题复用形成捷径(10.75%):金牌/银牌/铜牌/"1"/"2" 等
  - D9  无显式疑问词的封闭/是非题(13.2%)
  - 缺口#1  全程无跨题去重("建议"层)
  - 缺口#6  敏感词过滤 0 代码(中文特有)

所有函数纯本地、可对已落盘题库回放扫描(只读统计),也可串进出题主循环做入库前拦截。
与模型评测 judge 完全无关——这里只判"题本身好不好"。

公开接口:
  lint_question(prompt, answer, reference) -> (ok, reason, flags)
  QDeduper                                 (完全 + MinHash 近重复)
  is_sensitive(text) -> bool               (词表 data/zh_safe/sensitive_words.txt)
  answer_reuse_stats(rows) -> dict         (频次表 + TOP,硬阈 ≤5)
"""

import os
import re
import json
import hashlib
from collections import Counter

# ---------------------------------------------------------------------------
# L1 规则过滤器:lint_question
# ---------------------------------------------------------------------------

# 真疑问句:含问号 或 以疑问词开头
_QMARK_RE = re.compile(r"[?？]")
_INTERROGATIVE_START = ("谁", "哪", "何", "几", "多少", "是否", "什么", "哪一", "哪一",
                        "为何", "为什么", "怎么", "如何", "哪一年", "哪位", "哪个", "哪些")

# 指代语:题面引用 reference 的措辞——模型无上下文,这类题泄底或不可独立作答
_REF_DEIXIS = re.compile(r"(上文|上文提到|根据文本|如文中所说|文中|本段|该段|原文|前文|后文)")

# 答案泄底:answer 去标点后作为子串出现在 prompt
_PUNCT = "，。,；;:：（(）《》【】「」\"'`、 \t\n"

# 是非题:以"是否/…吗"为主谓判定
_YESNO_RE = re.compile(r"^(是否|是不是)|吗[?？]?$")


def lint_question(prompt: str, answer: str, reference: str = "", max_len: int = 60):
    """出题入库前规则过滤。返回 (ok: bool, reason: str, flags: dict)。

    ok=False → 命中硬规则,应弃;ok=True 但 flags 非空 → 软限(yesno),按桶限量或留分流。
    规则(对齐方案 §5.1):
      1. 题长 8~max_len(中文;默认 60,学科契合生题可放宽到 100)
      2. 真疑问句(含 ?/？ 或疑问词开头)
      3. 答案在题面泄底(answer 去标点子串 ⊂ prompt)
      4. 题面引用 reference 措辞(指代语)
      5. 是非题(标 is_yesno)
    """
    flags = {}
    p = (prompt or "").strip()
    a = (answer or "").strip()

    # 1. 题长
    if len(p) < 8 or len(p) > max_len:
        return False, f"题长越界({len(p)})", flags

    # 2. 真疑问句
    if not _QMARK_RE.search(p) and not p.startswith(_INTERROGATIVE_START):
        return False, "非疑问句(无?且非疑问词开头)", flags

    # 3. 答案泄底
    if a:
        a_norm = a.translate(str.maketrans("", "", _PUNCT))
        p_norm = p.translate(str.maketrans("", "", _PUNCT))
        if a_norm and a_norm in p_norm:
            return False, "答案在题面泄底", flags

    # 4. 指代语
    if _REF_DEIXIS.search(p):
        return False, "题面含 reference 指代语(模型无上下文)", flags

    # 5. 是非题(软)
    if _YESNO_RE.search(p):
        flags["is_yesno"] = True

    reason = "ok"
    if flags:
        reason = "ok_with_flags:" + ",".join(flags.keys())
    return True, reason, flags


# ---------------------------------------------------------------------------
# L1.5 跨题去重:完全重复 + MinHash 近重复
# ---------------------------------------------------------------------------

def _normalize_q(q: str) -> str:
    """归一:只留 CJK + 字母数字,转简体小写。跨题比对用(标点/空白全去)。"""
    q = q or ""
    q = re.sub(r"[^一-鿿A-Za-z0-9]", "", q).lower()
    try:
        from utils.opencc_util import to_simplified
        q = to_simplified(q)
    except Exception:
        pass
    return q


def _shingles(text: str, k: int = 3) -> set:
    """字符级 k-shingle(中文题面用字符 shingle 比 token 更稳)。"""
    text = text.replace(" ", "")
    if len(text) < k:
        return {text} if text else set()
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def _hash32(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % (1 << 32)


def _minhash_sig(shingles: set, n: int = 32) -> tuple:
    """简易 MinHash:对每个 shingle 用 n 个不同 salt 哈希取最小,得 n 维签名。"""
    salts = [(i * 1099511628211 + 1) & 0xFFFFFFFF for i in range(n)]
    if not shingles:
        return tuple([0] * n)
    return tuple(
        min((_hash32(f"{s}_{salt}") for s in shingles), default=0)
        for salt in salts
    )


def _jaccard_from_sig(sig_a, sig_b) -> float:
    """MinHash 估计的 Jaccard = 签名相等位占比。"""
    n = len(sig_a)
    if n == 0:
        return 0.0
    eq = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return eq / n


class QDeduper:
    """跨题去重器。run 级注入,覆盖 cat0→cat9 全程。

    用法:
      dd = QDeduper(threshold=0.9)
      if dd.is_dup(question):  # 命中即弃
          ...
      else:
          dd.add(question)     # 入库后登记
    """

    def __init__(self, threshold: float = 0.9, shingle_k: int = 3, sig_n: int = 32):
        self.threshold = threshold
        self.shingle_k = shingle_k
        self.sig_n = sig_n
        self._seen_hashes = set()         # 完全重复
        self._sigs = []                    # 近重复签名池(粗扫;minhash 扫全量 O(n²))
        # 近重复候选索引:首 sig 值桶 → 避免 O(n²),牺牲少量召回
        self._buckets = {}

    @staticmethod
    def _norm(q: str) -> str:
        return _normalize_q(q)

    def is_dup(self, question: str) -> bool:
        nq = self._norm(question)
        if not nq:
            return True  # 空题视为重复(应弃)
        h = _hash32(nq)
        if h in self._seen_hashes:
            return True
        sig = _minhash_sig(_shingles(nq, self.shingle_k), self.sig_n)
        # 用首签位分桶,只与同桶比对(近似;Recall 优先于桶大小可控)
        bucket_key = (sig[0] >> 24) if sig else 0
        for other_sig in self._buckets.get(bucket_key, []):
            if _jaccard_from_sig(sig, other_sig) >= self.threshold:
                return True
        return False

    def add(self, question: str):
        nq = self._norm(question)
        if not nq:
            return
        h = _hash32(nq)
        self._seen_hashes.add(h)
        sig = _minhash_sig(_shingles(nq, self.shingle_k), self.sig_n)
        bucket_key = (sig[0] >> 24) if sig else 0
        self._buckets.setdefault(bucket_key, []).append(sig)

    def scan_existing(self, questions) -> dict:
        """只读回放:对已落盘题库扫一遍,统计完全重复+近重复对数(不入 add 池)。
        返回 {n_total, n_exact_dup, n_near_dup, near_dup_pairs}。"""
        normed = [self._norm(q) for q in questions]
        seen_h = set()
        h_of = {}
        sigs = []
        exact = 0
        for i, nq in enumerate(normed):
            if not nq:
                continue
            h = _hash32(nq)
            h_of[i] = h
            if h in seen_h:
                exact += 1
            else:
                seen_h.add(h)
            sigs.append((i, _minhash_sig(_shingles(nq, self.shingle_k), self.sig_n)))
        # 近重复:O(n²) 但中文 2000 题 OK;用桶加速。排除已 exact 的对(Jaccard=1.0 算重复但属 exact)。
        buckets = {}
        for i, sig in sigs:
            bk = (sig[0] >> 24) if sig else 0
            buckets.setdefault(bk, []).append((i, sig))
        near_pairs = []
        seen_sig_pairs = set()
        for items in buckets.values():
            for a in range(len(items)):
                for bidx in range(a + 1, len(items)):
                    ia, sa = items[a]
                    ib, sb = items[bidx]
                    if h_of.get(ia) == h_of.get(ib):
                        continue  # 已 exact
                    if _jaccard_from_sig(sa, sb) >= self.threshold:
                        pair = (min(ia, ib), max(ia, ib))
                        if pair not in seen_sig_pairs:
                            seen_sig_pairs.add(pair)
                            near_pairs.append(pair)
        return {
            "n_total": len(questions),
            "n_exact_dup": exact,
            "n_near_dup": len(near_pairs),
            "near_dup_pairs": near_pairs[:50],  # 抽样前 50 对
        }


# ---------------------------------------------------------------------------
# L10 敏感词过滤(中文特有,直击缺口#6)
# ---------------------------------------------------------------------------

_SENSITIVE_WORDS_PATH = os.path.join("data", "zh_safe", "sensitive_words.txt")
_sensitive_re = None


def _load_sensitive_words(path: str = _SENSITIVE_WORDS_PATH) -> list:
    if not os.path.exists(path):
        return []
    words = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)
    return words


def is_sensitive(text: str) -> bool:
    """命中敏感词 → True(入库前应弃整题)。词表自维护 data/zh_safe/sensitive_words.txt。

    词表缺失时返回 False(降级为不拦),不阻断出题——审计层会单独报"敏感词表缺失"。
    """
    global _sensitive_re
    if _sensitive_re is None:
        words = _load_sensitive_words()
        if not words:
            _sensitive_re = False  # 标记"无词表"
        else:
            _sensitive_re = re.compile("|".join(re.escape(w) for w in words))
    if _sensitive_re is False:
        return False
    return bool(_sensitive_re.search(text or ""))


def sensitive_wordbank_status() -> dict:
    """审计用:报告词表状态(是否存在/词数)。"""
    global _sensitive_re
    if _sensitive_re is None:
        words = _load_sensitive_words()
    else:
        words = _load_sensitive_words()  # 直接读文件统计
    return {
        "path": _SENSITIVE_WORDS_PATH,
        "exists": os.path.exists(_SENSITIVE_WORDS_PATH),
        "n_words": len(words),
    }


# ---------------------------------------------------------------------------
# L1.5 答案复用统计(D4 捷径)
# ---------------------------------------------------------------------------

def _norm_answer(a: str) -> str:
    """答案归一:去标点/空格/简体,小写。频次比对用。"""
    a = (a or "").translate(str.maketrans("", "", _PUNCT))
    a = a.strip().lower()
    try:
        from utils.opencc_util import to_simplified
        a = to_simplified(a)
    except Exception:
        pass
    return a


def answer_reuse_stats(rows, hard_threshold: int = 5) -> dict:
    """答案频次表 + 捷径候选。rows: 题库 dict 列表(需有 answer 字段)。

    返回 {n_total, distinct_answers, top20:[(ans,cnt)], over_threshold:[(ans,cnt)],
          shortcut_candidates:[...]}。
    硬阈 ≤5:over_threshold 列出超阈值答案,正面拦截目标。
    shortcut_candidates:量词型捷径(金属/是/否/高频年份)单独标。
    """
    cnt = Counter(_norm_answer(r.get("answer", "")) for r in rows if r.get("answer"))
    top = cnt.most_common(20)
    over = [(a, c) for a, c in cnt.items() if c > hard_threshold]
    over.sort(key=lambda x: -x[1])
    shortcut_terms = {"金牌", "银牌", "铜牌", "是", "否", "yes", "no", "对", "错"}
    shortcut = [(a, c) for a, c in cnt.items()
                if a in shortcut_terms or re.fullmatch(r"\d{4}年?", a)]
    shortcut.sort(key=lambda x: -x[1])
    return {
        "n_total": sum(cnt.values()),
        "distinct_answers": len(cnt),
        "top20": top,
        "over_threshold": over[:50],
        "shortcut_candidates": shortcut[:50],
        "hard_threshold": hard_threshold,
    }


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # lint
    print("== lint ==")
    for p, a in [
        ("中华民国国家足球队在哪两年连续夺得亚运会足球赛金牌？", "1954年及1958年"),
        ("上文提到球队在哪年夺冠", "1954年"),           # 指代语 + 泄底
        ("是的吗", "是"),                                 # 非疑问 + 是非
        ("张三", "上海"),                                 # 题太短非疑问
    ]:
        print(repr(p), repr(a), "->", lint_question(p, a))

    # dedup
    print("== dedup ==")
    dd = QDeduper()
    qs = ["安丙派谁夜袭秦州？", "安丙派谁去夜袭秦州？", "哪个行星地球化可行性较高？"]
    for q in qs:
        dup = dd.is_dup(q)
        print(f"dup={dup}  {q}")
        if not dup:
            dd.add(q)
    print("scan:", dd.scan_existing([
        "安丙派谁夜袭秦州？", "安丙派谁夜袭秦州?", "北京是哪国的首都？", "北京是哪国的首都?"
    ]))

    # reuse
    print("== reuse ==")
    rows = [{"answer": "金牌"}, {"answer": "金牌"}, {"answer": "1954年"},
            {"answer": "1954年"}, {"answer": "1954年"}, {"answer": "上海"}]
    r = answer_reuse_stats(rows, hard_threshold=2)
    print(json.dumps(r, ensure_ascii=False, indent=2))

    # sensitive
    print("== sensitive ==")
    print("status:", sensitive_wordbank_status())
    print("is_sensitive('普通文本')=", is_sensitive("普通文本"))