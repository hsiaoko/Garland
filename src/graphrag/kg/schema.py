"""图谱元信息（schema）：Neo4j apoc.meta.stats 风格的全局统计 + 类型化 motif。

产物由 `scripts/build_graph_meta.py` 生成：
- outputs/graph_meta.json —— 节点/边计数、类型与关系频次、年份/ticker 范围、
  属性键、top-200 (entity_type)-[:relationship]->(target_type) motif 榜（前端用）；
- outputs/graph_schema.json —— 全量 motif 计数索引（meta graph，推理管线用）。

用途（论文 2.5.2 的"先验引导"）：把图谱的 schema 先验注入 AGQ 各阶段——
- Int/Plan：知道数据边界（哪些 ticker、哪些年份、有哪些关系可用）；
- Ind：motif 榜 + 类型路径菜单是假设图模式的"菜单"，LLM 不再凭空造关系名，
  也不在类型层面的死胡同（如 REGULATORY_REQUIREMENT 无出边到 FIN_METRIC）
  上浪费验证轮次；
- Ver：LLM 写的关系短语归一化到真实关系名（"impacted by" → "impacted_by"）。
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_DEFAULT_PATH = Path("outputs/graph_meta.json")
_SCHEMA_PATH = Path("outputs/graph_schema.json")

# 2-hop 菜单的中间节点类型白名单上限：取实体类型计数榜前 N 个
# （target_type 长尾近万种、未归一，不能当类型系统用；主语侧类型干净）
_COARSE_TYPE_LIMIT = 30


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

    # ---- meta graph 路由（全量 motif 索引上的类型路径菜单）----

    def _motif_index(self) -> Tuple[Dict, Dict, bool]:
        """加载全量 motif 索引，建 (src_type) / (src_type, dst_type) 两个倒排。

        返回 (_by_src, _by_pair, full)：full=False 表示全量索引缺失、
        退化到 graph_meta.json 的 top-200（菜单会标注 partial）。
        """
        if getattr(self, "_mi_cache", None) is not None:
            return self._mi_cache
        rows: List[Tuple[str, str, str, int]] = []
        full = False
        if _SCHEMA_PATH.exists():
            with open(_SCHEMA_PATH, encoding="utf-8") as f:
                rows = [tuple(r) for r in json.load(f).get("motifs", [])]
            full = True
        else:
            rows = [(m["entity_type"], m["relationship"], m["target_type"],
                     m["count"]) for m in self.motifs]
        by_src: Dict[str, List[Tuple[str, str, int]]] = {}
        by_pair: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
        for et, rel, tt, n in rows:
            by_src.setdefault(et, []).append((rel, tt, n))
            by_pair.setdefault((et, tt), []).append((rel, n))
        for lst in by_src.values():
            lst.sort(key=lambda r: -r[2])
        for lst in by_pair.values():
            lst.sort(key=lambda r: -r[1])
        self._mi_cache = (by_src, by_pair, full)
        return self._mi_cache

    def type_path_menu(self, src_type: str, dst_type: Optional[str] = None,
                       hop1_limit: int = 12, hop2_limit: int = 6,
                       dead_end_limit: int = 4) -> str:
        """锚定类型对之间的类型路径菜单（Ind 的 meta graph 约束）。

        1-hop：两类型间真实存在的关系及全图计数；
        2-hop：经粗粒度中间类型的真实链（按瓶颈计数排序）；
        dead ends：src 有边连入但该中间类型没有任何指向 dst_type 的出边
        ——链式 motif 走这里注定零匹配，菜单显式列出以防 Ind 重蹈。
        dst_type 为 None 时只给 1-hop（从 src_type 出发的热点关系）。
        """
        by_src, by_pair, full = self._motif_index()
        if src_type not in by_src:
            return ""
        lines: List[str] = []
        if dst_type:
            head = (f"Type paths ({src_type})->({dst_type}) "
                    f"(full-KG instance counts"
                    f"{'' if full else ', PARTIAL top-200 index'}):")
            hop1 = by_pair.get((src_type, dst_type), [])
            if hop1:
                lines.append(head)
                lines.append("  1-hop relationships that EXIST for this pair:")
                for rel, n in hop1[:hop1_limit]:
                    lines.append(f"    {rel}  x{self._fmt_count(n)}")
            # 2-hop：中间类型限粗粒度白名单，计数取两跳瓶颈（min）
            coarse = set(list(self.entity_types)[:_COARSE_TYPE_LIMIT])
            paths = []
            dead: List[Tuple[str, str, int]] = []
            for rel1, mid, c1 in by_src[src_type]:
                if mid not in coarse or mid in (src_type, dst_type):
                    continue
                hop2 = by_pair.get((mid, dst_type))
                if hop2:
                    for rel2, c2 in hop2[:2]:
                        paths.append((min(c1, c2), rel1, mid, rel2))
                else:
                    dead.append((rel1, mid, c1))
            if paths:
                if not lines:
                    lines.append(head)
                lines.append("  2-hop chains that EXIST "
                             "(bottleneck count = min of the two hops):")
                seen = set()
                shown = 0
                for score, rel1, mid, rel2 in sorted(paths, key=lambda p: -p[0]):
                    key = (rel1, mid, rel2)
                    if key in seen:
                        continue
                    seen.add(key)
                    lines.append(f"    -[:{rel1}]->({mid})-[:{rel2}]->  "
                                 f"x{self._fmt_count(score)}")
                    shown += 1
                    if shown >= hop2_limit:
                        break
            if dead:
                if not lines:
                    lines.append(head)
                lines.append("  DEAD ENDS (do NOT route chains through these — "
                             "they have NO outgoing edges to "
                             f"{dst_type} in the KG):")
                for rel1, mid, c1 in dead[:dead_end_limit]:
                    lines.append(f"    ({src_type})-[:{rel1}]->({mid})  "
                                 f"x{self._fmt_count(c1)} inbound, 0 outbound")
            if not hop1 and not paths:
                lines.append(f"  NO known type path ({src_type})->({dst_type})"
                             f" — prefer single-edge chunk_text carriers")
        else:
            lines.append(f"Hot relationships FROM {src_type} "
                         f"(full-KG instance counts"
                         f"{'' if full else ', PARTIAL top-200 index'}):")
            for rel, tt, n in by_src[src_type][:hop1_limit]:
                lines.append(f"    -[:{rel}]->({tt})  x{self._fmt_count(n)}")
        return "\n".join(lines)
