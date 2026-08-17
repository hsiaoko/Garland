"""融合检索：把语义检索和图检索结合起来。"""
from typing import Dict, List, Optional

from graphrag.retrieval.entity_linker import EntityLinker
from graphrag.retrieval.graph_entity_search import GraphEntitySearcher
from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.reranker import Reranker
from graphrag.retrieval.semantic_search import SemanticSearcher


class RAGRetriever:
    """GraphRAG 检索器：先语义召回，再图扩展，最后整理上下文。

    Args:
        mode: 检索模式。
            - ``vector_only``: 只用向量索引召回，不做图扩展（纯 RAG）；
            - ``hybrid``: 向量召回 + 图扩展（完整 GraphRAG）；
            - ``entity_link``: 只用实体链接 + 图遍历（不做向量召回）；
            - ``hybrid_entity``: 向量召回 + 实体链接图遍历。
    """

    def __init__(
        self,
        semantic_searcher: SemanticSearcher,
        graph_searcher: GraphSearcher,
        vector_top_k: int = 10,
        graph_hop_depth: int = 2,
        max_context_triplets: int = 50,
        mode: str = "hybrid",
        entity_linker: Optional[EntityLinker] = None,
        graph_entity_searcher: Optional[GraphEntitySearcher] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        if mode not in ("vector_only", "hybrid", "entity_link", "hybrid_entity"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        self.semantic_searcher = semantic_searcher
        self.graph_searcher = graph_searcher
        self.vector_top_k = vector_top_k
        self.graph_hop_depth = graph_hop_depth
        self.max_context_triplets = max_context_triplets
        self.mode = mode
        self.entity_linker = entity_linker or EntityLinker(graph_searcher.store)
        self.graph_entity_searcher = graph_entity_searcher or GraphEntitySearcher(
            graph_searcher.store
        )
        self.reranker = reranker

    def retrieve(self, query: str) -> List[Dict]:
        """给定问题，返回用于生成的上下文三元组。

        流程根据 mode 不同：
            - vector_only: 只做语义召回；
            - hybrid: 语义召回 + 图扩展；
            - entity_link: 实体链接 + 图遍历；
            - hybrid_entity: 语义召回 + 实体链接图遍历。

        Args:
            query: 自然语言问题。

        Returns:
            上下文三元组列表，每条包含 entity、relation、target、metadata。
        """
        vector_results = []
        graph_results = []

        # 1. 语义召回（vector_only / hybrid / hybrid_entity 模式）
        if self.mode in ("vector_only", "hybrid", "hybrid_entity"):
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
                    for key in ("source_file", "page_id", "chunk_id", "year", "ticker"):
                        if key not in triplet and key in metadata:
                            triplet[key] = metadata[key]
            for triplet in raw_vector_results:
                triplet["source"] = "vector"
            vector_results = [
                self._normalize_triplet(t) for t in raw_vector_results
            ]

        # 2. 实体链接图遍历（entity_link / hybrid_entity 模式）
        if self.mode in ("entity_link", "hybrid_entity"):
            seed_nodes = self.entity_linker.link(query)
            if seed_nodes:
                graph_results = self.graph_entity_searcher.search(
                    seed_nodes=seed_nodes,
                    required_nodes=seed_nodes,
                    depth=1,
                    max_results=self.max_context_triplets * 2,
                )
                for triplet in graph_results:
                    triplet["source"] = "entity_link"

        # 3. 图扩展（hybrid 模式才执行）
        if self.mode == "hybrid" and self.graph_hop_depth > 0:
            seed_entities = set()
            for triplet in vector_results:
                entity = triplet.get("entity")
                target = triplet.get("target")
                if entity:
                    seed_entities.add(entity)
                if target:
                    seed_entities.add(target)
            seed_entities = list(seed_entities)
            if seed_entities:
                graph_results = self.graph_searcher.expand_from_entities(
                    entities=seed_entities,
                    depth=self.graph_hop_depth,
                    max_nodes=self.max_context_triplets * 2,
                )
                for triplet in graph_results:
                    triplet["source"] = "graph"

        # 4. 合并并去重
        all_triplets = vector_results + graph_results
        ranked_triplets = self._deduplicate_and_rank(all_triplets, query)

        # hybrid_entity 模式：用 reranker 或相关性排序进一步优化
        if self.mode == "hybrid_entity":
            if self.reranker is not None:
                ranked_triplets = self._rerank_with_cross_encoder(ranked_triplets, query)
            else:
                ranked_triplets = self._rank_by_relevance(ranked_triplets, query)

        return ranked_triplets[: self.max_context_triplets]

    def _rerank_with_cross_encoder(self, triplets: List[Dict], query: str) -> List[Dict]:
        """用 cross-encoder 对三元组重排序。"""
        if not triplets:
            return triplets

        # 用 chunk_text 作为重排序的文档；如果没有 chunk_text，用 entity + target
        documents = []
        for t in triplets:
            doc = t.get("chunk_text", "")
            if not doc:
                doc = f"{t.get('entity', '')} {t.get('relation', '')} {t.get('target', '')}"
            documents.append(doc)

        # 计算分数并重排序
        ranked_indices = self.reranker.rerank(query, documents, top_k=len(triplets))
        reranked = [triplets[idx] for idx, score in ranked_indices]

        # 把分数加到三元组中，方便后续分析
        for i, (idx, score) in enumerate(ranked_indices):
            reranked[i]["rerank_score"] = score

        return reranked

    def _rank_by_relevance(self, triplets: List[Dict], query: str) -> List[Dict]:
        """按相关性排序三元组。

        优先级：
        1. 同时来自 vector 和 entity_link 的三元组（两个来源都认可）；
        2. chunk_text 较长的三元组（信息更丰富）；
        3. 包含数字/具体事实的三元组。
        """
        query_lower = query.lower()
        query_terms = set(query_lower.split())

        def score(triplet: Dict) -> float:
            s = 0.0

            # 来源加分
            source = triplet.get("source", "")
            if "vector+entity_link" in source or "vector+graph" in source:
                s += 10.0
            elif "entity_link" in source:
                s += 5.0
            elif "vector" in source:
                s += 3.0

            # chunk_text 长度加分（信息更丰富）
            chunk_text = triplet.get("chunk_text", "")
            s += min(len(chunk_text) / 1000.0, 5.0)

            # 数字/具体事实加分
            import re
            numbers = re.findall(r"\d+\.?\d*", chunk_text)
            s += min(len(numbers), 5.0)

            # 查询词匹配加分
            text = f"{triplet.get('entity', '')} {triplet.get('target', '')} {chunk_text}".lower()
            matched = sum(1 for term in query_terms if term in text)
            s += matched * 2.0

            return s

        return sorted(triplets, key=score, reverse=True)

    def _normalize_triplet(self, triplet: Dict) -> Dict:
        """把原始三元组的字段名归一化为 'entity'、'relation'、'target'。"""
        normalized = dict(triplet)
        if "relationship" in normalized and "relation" not in normalized:
            normalized["relation"] = normalized.pop("relationship")
        return normalized

    def _deduplicate_and_rank(
        self, triplets: List[Dict], query: str
    ) -> List[Dict]:
        """对检索到的三元组去重并按相关性简单排序。"""
        seen = {}
        ranked = []

        for triplet in triplets:
            key = (
                triplet.get("entity", ""),
                triplet.get("relation", ""),
                triplet.get("target", ""),
            )
            if key in seen:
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
