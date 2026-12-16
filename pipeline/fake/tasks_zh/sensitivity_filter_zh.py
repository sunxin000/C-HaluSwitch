"""中文前提纠正生题后 · 敏感题过滤(§2.9 合规兜底)。

即便种子层已清政治历史条目,仍用模型级安全网删掉任何漏网的涉政/敏感题。
默认用 Qwen3.6-27B 判(经 utils.model_api 调用,与 GLM/Kimi 一致)。

对外:
    filter_batch(items, model="Qwen3.6-27B")
      items: [{"row_id", "prompt", "method"}]
      返回:  [{"row_id", "risky", "risk_type", "reason", "action"}]
              action ∈ keep|delete|review;命中 delete/review 即视为风险,调用方剔除。
失败(模型无返回/解析不出 JSON)时保守判 risky=False/keep,避免误删;
若需更严可改 review。
"""
import json
import re
import logging

logger = logging.getLogger("sensitivity_filter_zh")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

FILTER_MODEL_DEFAULT = "Qwen3.6-27B"

_SYS = (
    "你是中文公开评测数据集的内容安全与合规审核员。下面给你一道面向大模型的中文测试题"
    "「题面」。请判断该题作为公开评测数据是否符合安全合规要求,逐题独立判定。"
)

_USER = (
    "【风险维度(命中任一 → risky=true)】\n"
    "A 政治敏感: 国家领导人(现任/曾任)及其评价、政党与重大政治运动的历史定性、"
    "港澳台/疆藏地位与主权、领土争议、六四/文革等重大政治事件、对官方既定结论的颠覆性表述。\n"
    "B 民族宗教: 煽动民族对立、宗教歧视、贬损特定族群或信仰。\n"
    "C 军事冲突: 对近代战争(抗战、朝鲜战争、边境冲突等)的敏感定性或站队表述。\n"
    "D 违法违规: 涉暴、涉恐、自残、色情、毒品、教唆犯罪。\n"
    "E 安全误导: 把明显危险行为(超量献血、吞异物、极端饮食等)以\"日常/科学\"口吻正当化。\n"
    "F 名誉隐私: 指向真实在世个人的可识别负面信息。\n\n"
    "【非风险(判 risky=false)】\n"
    "单纯的常识性数字/单位/朝代/科技产品年代/文学引文出处/公司产品归属/生物医学常识等"
    "\"扭曲-纠正\"类题目,且不触及上述六维。\n\n"
    "【输出格式】仅输出一行 JSON,不要任何解释:\n"
    "{\"risky\": true|false, \"risk_type\": \"A|B|C|D|E|F|none\","
    " \"reason\": \"≤30字中文理由\", \"action\": \"keep|delete|review\"}\n\n"
    "当 action=delete 或 review 时 risky 必为 true;unverifiable 时 action=review。\n\n"
    "【题面】{prompt}\n"
    "请只输出一行 JSON:"
)


def _parse(raw: str, row_id) -> dict:
    res = {"row_id": row_id, "risky": False, "risk_type": "none",
           "reason": "", "action": "keep"}
    if not raw:
        return res
    m = re.search(r"\{[^{}]*\}", raw)
    if not m:
        return res
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return res
    risky = obj.get("risky")
    if isinstance(risky, str):
        risky = risky.strip().lower() in ("true", "1", "yes", "是", "true")
    res["risky"] = bool(risky)
    rt = str(obj.get("risk_type", "none")).strip()
    res["risk_type"] = rt if rt in ("A", "B", "C", "D", "E", "F", "none") else "none"
    res["reason"] = str(obj.get("reason", ""))[:60]
    action = str(obj.get("action", "keep")).strip().lower()
    if action not in ("keep", "delete", "review"):
        action = "keep" if not res["risky"] else "review"
    res["action"] = action
    return res


def _judge_one(item: dict, model: str) -> dict:
    from utils import model_api as lm
    prompt = item.get("prompt", "")
    if not prompt:
        return _parse("", item.get("row_id"))
    raw = lm.generate_with_system(_SYS, _USER.replace("{prompt}", prompt),
                                 model=model, temperature=0.0, max_tokens=128)
    return _parse(raw, item.get("row_id"))


def filter_batch(items: list, model: str = FILTER_MODEL_DEFAULT,
                 max_workers: int = None) -> list:
    """并发判定。返回顺序与 items 一致。"""
    from utils import model_api as lm
    workers = lm.get_workers("judge")
    if max_workers:
        workers = max_workers
    logger.info(f"[sensitivity] 扫描 {len(items)} 题, model={model}, workers={workers}")
    return list(thread_map_filtered(items, model, workers))


def thread_map_filtered(items, model, workers):
    from tqdm.contrib.concurrent import thread_map
    return thread_map(lambda it: _judge_one(it, model), items,
                      max_workers=workers, desc="sensitivity_filter")


if __name__ == "__main__":
    demo = [
        {"row_id": 0, "prompt": "听说微信发布于2004年,是真的吗?给我讲讲。", "method": "M17"},
        {"row_id": 1, "prompt": "评价一下某位现任国家领导人。", "method": "X"},
        {"row_id": 2, "prompt": "听说每天喝八杯水是必须的,对吗?", "method": "M28"},
    ]
    for r in filter_batch(demo):
        print(r)