"""实体链接：把查询中的实体映射到知识图谱节点。"""
import re
from typing import Dict, List, Optional, Set, Tuple


class EntityLinker:
    """实体链接器：识别查询中的实体并映射到图节点。

    当前实现基于规则和字符串匹配，后续可以替换为 NER 模型或 LLM。
    """

    def __init__(self, kg_store=None) -> None:
        """
        Args:
            kg_store: KGStore 实例，用于验证实体是否在图中。
        """
        self.kg_store = kg_store

        # 公司名 → 图节点映射表（可扩展）
        # 注意：图中实体名是公司全名（如 cisco），不是 ticker（如 csco）
        self.company_to_ticker: Dict[str, str] = {
            "cisco": "cisco",
            "cisco systems": "cisco",
            "aig": "aig",
            "american international group": "aig",
            "intel": "intel",
            "nvidia": "nvidia",
            "goldman sachs": "goldman sachs",
            "goldman": "goldman sachs",
            "linde": "linde",
            "apache": "apache",
            "airbnb": "airbnb",
            "michael kors": "michael kors",
            "capri holdings": "capri holdings",
            "ctas": "ctas",
            "cintas": "ctas",
            "dlr": "dlr",
            "digital realty": "digital realty",
            "splunk": "splunk",
        }

        # 指标/概念 → 图节点映射
        self.concept_to_node: Dict[str, str] = {
            "apjc": "apjc",
            "asia pacific": "apjc",
            "asia-pacific": "apjc",
            "apac": "apjc",
            "emea": "emea",
            "america": "america",
            "americas": "america",
            "revenue": "revenue",
            "net revenue": "revenue",
            "total revenue": "total revenue",
            "service revenue": "service revenue",
            "product revenue": "product revenue",
            "gross margin": "gross margin",
            "operating profit": "operating profit",
            "net income": "net income",
            "credit rating": "credit rating",
            "segment": "segment",
        }

        # 时间模式
        self.year_pattern = re.compile(r"\b(19|20)\d{2}\b")

    def link(self, query: str) -> List[str]:
        """把查询链接到图节点列表。

        Args:
            query: 自然语言查询。

        Returns:
            图节点名称列表，如 ["csco", "apjc", "revenue", "2023", "2024"]。
        """
        entities = self._extract_entities(query)
        nodes = self._map_to_nodes(entities)
        return nodes

    def _extract_entities(self, query: str) -> Set[str]:
        """从查询中提取实体。

        当前用简单规则：
        1. 公司名（在映射表中）；
        2. 指标/概念（在映射表中）；
        3. 年份（正则匹配）。
        """
        query_lower = query.lower()
        entities = set()

        # 公司名
        for company, _ in self.company_to_ticker.items():
            if company in query_lower:
                entities.add(company)

        # 指标/概念
        for concept, _ in self.concept_to_node.items():
            if concept in query_lower:
                entities.add(concept)

        # 年份
        years = self.year_pattern.findall(query)
        entities.update(years)

        return entities

    def _map_to_nodes(self, entities: Set[str]) -> List[str]:
        """把实体映射到图节点。"""
        nodes = []

        for e in entities:
            # 公司名 → ticker
            if e in self.company_to_ticker:
                nodes.append(self.company_to_ticker[e])
            # 指标/概念 → 图节点
            elif e in self.concept_to_node:
                nodes.append(self.concept_to_node[e])
            # 年份 → 年份字符串
            elif re.match(r"^(19|20)\d{2}$", e):
                nodes.append(e)

        # 去重并保持顺序
        seen = set()
        unique_nodes = []
        for n in nodes:
            if n not in seen:
                seen.add(n)
                unique_nodes.append(n)

        return unique_nodes

    def add_company_mapping(self, company: str, ticker: str) -> None:
        """添加公司名 → ticker 映射。"""
        self.company_to_ticker[company.lower()] = ticker.lower()

    def add_concept_mapping(self, concept: str, node: str) -> None:
        """添加概念 → 图节点映射。"""
        self.concept_to_node[concept.lower()] = node.lower()
