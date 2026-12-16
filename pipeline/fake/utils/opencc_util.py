"""OpenCC 简繁归一工具 - HalluLens 中文 Bench

统一用简体(t2s)。用 OpenCC t2s(繁→简)把所有中文文本归一到简体:
  - region 判定:输入 title/categories 先转简体再匹配简体词表(修 regionless 残余繁体国名污染)
  - 题面/答案/标题:转简体,使 bench 文本统一简体(国内模型友好)

依赖:opencc-python-reimplemented(纯 Python,无系统库依赖)。
  pip install opencc-python-reimplemented
  API: from opencc import OpenCC; OpenCC('t2s').convert(text)

单例转换器(避免每条都新建 OpenCC 实例,其加载词典有开销)。
"""

_OPENCC = None


def _get_converter():
    global _OPENCC
    if _OPENCC is None:
        try:
            from opencc import OpenCC
            _OPENCC = OpenCC("t2s")
        except ImportError as e:
            raise ImportError(
                "未安装 opencc。请:pip install opencc-python-reimplemented\n"
                f"(原始错误: {e})"
            )
    return _OPENCC


def to_simplified(text):
    """把文本归一到简体中文(t2s)。None/空原样返回。单例转换器,可高频调用。"""
    if not text:
        return text
    return _get_converter().convert(text)


if __name__ == "__main__":
    # 自测
    for t in ["中華民國", "哪個項目", "什麼事務", "哥斯達黎加生物",
              "艾奧瓦州城市", "臺灣戰後上海移民", "線鰭鮃屬"]:
        print(f"  {t} -> {to_simplified(t)}")
