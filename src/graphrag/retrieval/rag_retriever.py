"""融合检索：把语义检索和图检索结合起来。"""
from typing import Dict, List

from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.semantic_search import SemanticSearcher


class RAGRetriever:
    """GraphRAG 检索器：先语义召回，再图扩展，最后整理上下文。"""

    def __init__(
        self,
        semantic_searcher: SemanticSearcher,
        graph_searcher: GraphSearcher,
        vector_top_k: int = 10,
        graph_hop_depth: int = 2,
        max_context_triplets: int = 50,
    ) -> None:
        self.semantic_searcher = semantic_searcher
        self.graph_searcher = graph_searcher
        self.vector_top_k = vector_top_k
        self.graph_hop_depth = graph_hop_depth
        self.max_context_triplets = max_context_triplets

    def retrieve(self, query: str) -> List[Dict]:
        """给定问题，返回用于生成的上下文三元组。

        流程：
            1. 语义召回：用问题向量召回 top-k 相关三元组；
            2. 提取实体：从召回的三元组中收集头/尾实体；
            3. 图扩展：从实体出发做多跳图遍历；
            4. 去重排序：合并结果，按 (entity, relation, target) 去重。

        Args:
            query: 自然语言问题。

        Returns:
            上下文三元组列表，每条包含 entity、relation、target、metadata。
        """
        # 1. 语义召回
        raw_vector_results = self.semantic_searcher.search(
            query, top_k=self.vector_top_k
        )

        # FAISS metadata 不再存 chunk_text，从图边属性补全
        for triplet in raw_vector_results:
            metadata = self.graph_searcher.store.get_edge_metadata(
                triplet.get("entity", ""), triplet.get("target", "")
            )
            if metadata:
                triplet["chunk_text"] = metadata.get("chunk_text", "")
                # 把 source_file / page_id / year / ticker 等也补齐
                for key in ("source_file", "page_id", "chunk_id", "year", "ticker"):
                    if key not in triplet and key in metadata:
                        triplet[key] = metadata[key]

        # 标记来源：语义召回
        for triplet in raw_vector_results:
            triplet["source"] = "vector"

        # 统一字段名：parquet 中的 relationship 统一为 relation
        vector_results = [
            self._normalize_triplet(t) for t in raw_vector_results
        ]

        # 2. 提取种子实体
        seed_entities = set()
        for triplet in vector_results:
            entity = triplet.get("entity")
            target = triplet.get("target")
            if entity:
                seed_entities.add(entity)
            if target:
                seed_entities.add(target)

        seed_entities = list(seed_entities)

        # 3. 图扩展
        graph_results = []
        if self.graph_hop_depth > 0 and seed_entities:
            graph_results = self.graph_searcher.expand_from_entities(
                entities=seed_entities,
                depth=self.graph_hop_depth,
                max_nodes=self.max_context_triplets * 2,
            )
            # 标记来源：图扩展
            for triplet in graph_results:
                triplet["source"] = "graph"

        # 4. 合并并去重
        all_triplets = vector_results + graph_results
        ranked_triplets = self._deduplicate_and_rank(all_triplets, query)

        return ranked_triplets[: self.max_context_triplets]

    def _normalize_triplet(self, triplet: Dict) -> Dict:
        """把原始三元组的字段名归一化为 'entity'、'relation'、'target'。

        parquet 中的关系列名是 'relationship'，这里统一改为 'relation'，
        保证下游代码（图扩展、生成等）使用一致的字段名。
        """
        normalized = dict(triplet)
        if "relationship" in normalized and "relation" not in normalized:
            normalized["relation"] = normalized.pop("relationship")
        return normalized

    def _deduplicate_and_rank(
        self, triplets: List[Dict], query: str
    ) -> List[Dict]:
        """对检索到的三元组去重并按相关性简单排序。

        目前先按 (entity, relation, target) 去重；
        保留语义召回结果在前，图扩展结果在后；
        若同一三元组同时来自 vector 和 graph，则标记为 "vector+graph"。
        后续可以加入更复杂的排序，如基于 PageRank 或问题相似度。
        """
        seen = {}
        ranked = []

        for triplet in triplets:
            key = (
                triplet.get("entity", ""),
                triplet.get("relation", ""),
                triplet.get("target", ""),
            )
            if key in seen:
                # 同一个三元组同时来自 vector 和 graph
                existing = seen[key]
                existing_source = existing.get("source", "")
                triplet_source = triplet.get("source", "")
                if existing_source and triplet_source and existing_source != triplet_source:
                    if "vector" in existing_source and "graph" in existing_source:
                        pass
                    else:
                        existing["source"] = "vector+graph"
                continue
            seen[key] = triplet
            ranked.append(triplet)

        return ranked
