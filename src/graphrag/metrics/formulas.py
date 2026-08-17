"""指标公式库：披露值定位（lookup）与推导指标分解（ratio/sum/compare）。

背景：指标表只收录财报里真实出现的行标签。"profit margin" 这类推导
指标表里不存在——但 segment profit、segment revenue 都在，公式库
让核查器能把 margin 分解为 ratio(profit, revenue)；
"weighted-average discount rate" 这类披露值不可推导，公式库提供
别名归一 + 章节提示（养老金假设表），指导定位而非计算。

数据文件：config/metric_formulas.json（可用环境变量/参数覆盖）。
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

_DEFAULT_PATH = Path("config/metric_formulas.json")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("-", " ")).strip()


class MetricFormulas:
    """公式库加载与匹配。"""

    def __init__(self, path: Optional[str] = None) -> None:
        p = Path(path) if path else _DEFAULT_PATH
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        self.formulas: List[Dict] = data.get("formulas", [])

    @classmethod
    def load_if_exists(cls, metrics_path: Optional[str] = None,
                       path: Optional[str] = None) -> Optional["MetricFormulas"]:
        p = Path(path) if path else _DEFAULT_PATH
        return cls(str(p)) if p.exists() else None

    def match(self, keywords: str) -> Optional[Dict]:
        """按指标关键词匹配公式条目。

        双向子串匹配（"metlife's profit margin" 命中 "profit margin"），
        命中多条时取名字最长者（最具体的优先）。"""
        kw = _norm(keywords)
        if not kw:
            return None
        best = None
        for f in self.formulas:
            names = [f["name"]] + list(f.get("aliases") or [])
            for n in names:
                nn = _norm(n)
                if nn and (nn in kw or kw in nn):
                    if best is None or len(nn) > len(_norm(best[0]["name"])):
                        best = (f, nn)
                    break
        return best[0] if best else None
