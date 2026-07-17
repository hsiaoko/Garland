"""语义检索：用问题向量召回相关的三元组/上下文。"""
from typing import Dict, List

from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex


class SemanticSearcher:
    """基于向量索引的语义检索器。"""

    def __init__(self, embedder: Embedder, index: VectorIndex) -> None:
        self.embedder = embedder
        self.index = index

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """用自然语言问题召回 top-k 相关三元组。

        Args:
            query: 自然语言问题。
            top_k: 返回的结果数。

        Returns:
            元数据字典列表，每个字典对应一条三元组。
        """
        query_vector = self.embedder.encode([query])
        results = self.index.search(query_vector, top_k=top_k)
        return results[0]

    def batch_search(self, queries: List[str], top_k: int = 10) -> List[List[Dict]]:
        """批量检索。

        Args:
            queries: 问题列表。
            top_k: 每个问题返回的结果数。

        Returns:
            长度为 len(queries) 的列表，每个元素是 top-k 个元数据字典。
        """
        query_vectors = self.embedder.encode(queries)
        return self.index.search(query_vectors, top_k=top_k)
