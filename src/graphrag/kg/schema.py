"""图谱元信息（schema）：Neo4j apoc.meta.stats 风格的全局统计 + 类型化 motif。

产物由 `scripts/build_graph_meta.py` 生成（outputs/graph_meta.json），
包含节点/边计数、实体类型与关系频次、年份/ticker 范围、属性键，
以及 (entity_type)-[:relationship]->(target_type) 共现 motif 榜。

用途（论文 2.5.2 的"先验引导"）：把图谱的 schema 先验注入 AGQ 各阶段——
- Int/Plan：知道数据边界（哪些 ticker、哪些年份、有哪些关系可用）；
- Ind：motif 榜是假设图模式的"菜单"，LLM 不再凭空造关系名；
- Ver：LLM 写的关系短语归一化到真实关系名（"impacted by" → "impacted_by"）。
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

_DEFAULT_PATH = Path("outputs/graph_meta.json")


class GraphMeta:
    """graph_meta.json 的加载与查询。"""

    def __init__(self, path: str = str(_DEFAULT_PATH)) -> None:
        self.path = Path(path)
        with open(self.path, encoding="utf-8") as f:
            self._data: Dict = json.load(f)

    @classmethod
    def load_if_exists(cls, path: Optional[str] = None) -> Optional["GraphMeta"]:
        p = Path(path) if path else _DEFAULT_PATH
        return cls(str(p)) if p.exists() else None

    # ---- 基础统计 ----

    @property
    def relationships(self) -> Dict[str, int]:
        return self._data.get("relationships", {})

    @property
    def entity_types(self) -> Dict[str, int]:
        return self._data.get("entity_types", {})

    @property
    def motifs(self) -> List[dict]:
        return self._data.get("motifs", [])

    def years_span(self) -> Optional[str]:
        years = self._data.get("years") or []
        return f"{years[0]}-{years[-1]}" if years else None

    # ---- 关系名归一化 ----

    def canonicalize_relation(self, name: str) -> str:
        """把 LLM 写的关系短语归一到 KG 真实关系名。

        机械归一化（小写、空格/连字符→下划线）后命中词表才替换；
        否则原样返回（匹配不到会判 UNKNOWN，诚实缺失）。"""
        canon = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
        return canon if canon in self.relationships else str(name)

    def relation_known(self, name: str) -> bool:
        canon = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
        return canon in self.relationships

    # ---- prompt 文本块 ----

    @staticmethod
    def _fmt_count(n: int) -> str:
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n / 1_000:.0f}k"
        return str(n)

    def dataset_context(self) -> str:
        """数据集边界的一句话摘要（Int 用）。"""
        span = self.years_span() or "unknown years"
        n_tickers = len(self._data.get("tickers") or [])
        return (f"enterprise KG of S&P 500 10-K filings, years {span}, "
                f"{n_tickers} tickers (each company's filings keyed by its ticker)")

    def schema_block(self, type_limit: int = 10, motif_limit: int = 15) -> str:
        """Neo4j 风格 schema 摘要（Plan 用）：节点标签 + 类型化 motif 榜。"""
        types = "; ".join(
            f"{t} ({self._fmt_count(n)})"
            for t, n in list(self.entity_types.items())[:type_limit]
        )
        motifs = "\n".join(
            f"  ({m['entity_type']})-[:{m['relationship']}]->({m['target_type']}) "
            f"x{self._fmt_count(m['count'])}"
            for m in self.motifs[:motif_limit]
        )
        return (f"Node labels: {types}\n"
                f"Relationship motifs (entity_type)-[:rel]->(target_type):\n{motifs}")

    def motif_menu(self, limit: int = 15) -> str:
        """Ind 的假设 motif 菜单（比 schema_block 更紧凑，只列 motif）。"""
        return "\n".join(
            f"  ({m['entity_type']})-[:{m['relationship']}]->({m['target_type']}) "
            f"x{self._fmt_count(m['count'])}"
            for m in self.motifs[:limit]
        ) or "  (unavailable)"
