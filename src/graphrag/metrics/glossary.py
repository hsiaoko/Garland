"""指标词表（glossary）：把申报文件里真实存在的指标写法提供给 Int/Plan。

产物由 `scripts/build_glossary.py` 从指标表统计生成（glossary.json），
按 ticker 存高频指标名 + 数据年份范围。Plan 构造数值子目标时
metric_keywords 应**逐字抄用词表里的名字**，避免连字符/近义词偏差
导致指标表查不到或错配（如 "grant-date fair value" vs 表内
"grant date fair value per share"）。
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

# 相关性打分时的通用词（不携带指标语义）
_QUERY_STOP = {
    "what", "which", "when", "where", "whom", "whose", "does", "from",
    "that", "this", "with", "into", "over", "under", "about", "would",
    "could", "should", "there", "their", "between", "during", "company",
    "companies", "serves", "chief", "executive", "officer", "filing",
    "filings", "compared", "compare", "change", "changed", "total",
}


class MetricGlossary:
    """glossary.json 的加载与查询。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        with open(self.path, encoding="utf-8") as f:
            self._data: Dict[str, dict] = json.load(f)

    @classmethod
    def load_if_exists(cls, metrics_path: str) -> Optional["MetricGlossary"]:
        """约定位置（指标表同目录 glossary.json）存在则加载，否则返回 None。"""
        candidate = Path(metrics_path).with_name("glossary.json")
        return cls(str(candidate)) if candidate.exists() else None

    def terms(self, ticker: str, limit: int = 100) -> List[str]:
        """某 ticker 的高频指标名（按出现次数降序）。"""
        entry = self._data.get(str(ticker).upper())
        if not entry:
            return []
        return list(entry["terms"].keys())[:limit]

    def years(self, ticker: str) -> Optional[List[int]]:
        """某 ticker 的数据年份范围 [min, max]，未知为 None。"""
        entry = self._data.get(str(ticker).upper())
        return entry.get("years") if entry else None

    def vocab_for(self, tickers: List[str], query: Optional[str] = None,
                  limit: int = 60, head: int = 20) -> str:
        """给 LLM prompt 用的紧凑词表块；无数据的 ticker 跳过。

        query 给定时做相关性过滤：先保留频次最高的 head 个常用名
        （revenue 等上下文），再按"与问题共享内容词"补满 limit——
        低频但切题的名字（如 grant date fair value per share）
        不会被高频泛名挤出词表。"""
        qwords: set = set()
        if query:
            qwords = {w for w in re.findall(r"[a-z0-9]+", query.lower())
                      if len(w) >= 4 and w not in _QUERY_STOP}
        blocks = []
        for tk in tickers:
            entry = self._data.get(str(tk).upper())
            if not entry:
                continue
            terms = entry["terms"]  # name -> count，已按 count 降序
            if qwords:
                picked = list(terms)[:head]
                related = sorted(
                    (t for t in terms if t not in picked
                     and qwords & set(t.split())),
                    key=lambda t: -terms[t],
                )
                picked += related[: max(0, limit - len(picked))]
            else:
                picked = list(terms)[:limit]
            if not picked:
                continue
            years = entry.get("years")
            yr = f" (data years {years[0]}-{years[1]})" if years else ""
            blocks.append(f"[{str(tk).upper()}]{yr}: " + "; ".join(picked))
        return "\n".join(blocks)
