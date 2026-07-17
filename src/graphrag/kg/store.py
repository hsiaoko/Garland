"""知识图谱存储入口。

KGStore 本身保持高级接口不变，底层通过 backend 参数切换：
- networkx：本地 NetworkX 实现，便于调试；
- matrixgraph：MatrixGraph 适配器，用于大规模/加速拓扑计算。
"""
from typing import Any, Dict, List, Optional, Tuple

from graphrag.kg.backends.base import GraphBackend
from graphrag.kg.backends.networkx_backend import NetworkXBackend


class KGStore:
    """知识图谱存储。"""

    def __init__(self, backend: Optional[GraphBackend] = None) -> None:
        """
        Args:
            backend: 图后端实例。None 时默认使用 NetworkXBackend。
        """
        self.backend = backend or NetworkXBackend()

    def add_triplet(
        self,
        entity: str,
        relation: str,
        target: str,
        entity_type: Optional[str] = None,
        target_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加一条三元组。"""
        self.backend.add_triplet(entity, relation, target, entity_type, target_type, metadata)

    def get_neighbors(
        self, node: str, direction: str = "both", relation: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        """获取邻居。"""
        return self.backend.get_neighbors(node, direction, relation)

    def multi_hop_neighbors(
        self,
        nodes: List[str],
        depth: int,
        max_nodes: Optional[int] = None,
        relation: Optional[str] = None,
    ) -> List[Tuple[List[str], Dict[str, Any]]]:
        """多跳邻居。"""
        return self.backend.multi_hop_neighbors(nodes, depth, max_nodes, relation)

    def bfs(self, source: str, max_depth: int = 3) -> Dict[str, int]:
        """BFS。"""
        return self.backend.bfs(source, max_depth)

    def pagerank(self, top_k: int = 100) -> List[Tuple[str, float]]:
        """PageRank。"""
        return self.backend.pagerank(top_k)

    def wcc(self) -> Dict[str, int]:
        """弱连通分量。"""
        return self.backend.wcc()

    def subgraph_pattern_match(
        self, pattern_edges: List[Tuple[str, str, str]], limit: int = 100
    ) -> List[List[Tuple[str, str, str]]]:
        """子图模式匹配。"""
        return self.backend.subgraph_pattern_match(pattern_edges, limit)

    def save(self, path: str) -> None:
        """保存图。"""
        self.backend.save(path)

    def load(self, path: str) -> None:
        """加载图。"""
        self.backend.load(path)

    def stats(self) -> Dict[str, int]:
        """统计。"""
        return self.backend.stats()

    def export_for_external(self, path: str, fmt: str = "edgelist") -> None:
        """导出为外部格式。"""
        self.backend.export_for_external(path, fmt)
