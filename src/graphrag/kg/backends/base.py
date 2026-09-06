"""图计算后端抽象接口。

GraphRAG 里涉及两类图操作：
1. 图存储/管理：add_triplet、查邻居、保存/加载等；
2. 纯拓扑计算：BFS、PageRank、WCC、subgraph pattern matching 等。

这个接口把两者统一抽象，底层可以是 NetworkX（本地验证）
或 MatrixGraph（C++/CUDA 高性能计算）。
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class GraphBackend(ABC):
    """图后端抽象接口。"""

    @abstractmethod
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
        ...

    @abstractmethod
    def get_neighbors(
        self, node: str, direction: str = "both", relation: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        """获取某节点的邻居。

        Returns:
            (neighbor_node, relation, direction) 列表，
            direction 为 'out' 或 'in'。
        """
        ...

    @abstractmethod
    def has_node(self, name: str) -> bool:
        """判断图中是否存在指定名称的节点。"""
        ...

    @abstractmethod
    def find_node(self, name: str) -> Optional[str]:
        """根据名称查找节点。

        先精确匹配，再尝试大小写/空格归一化后的模糊匹配。
        返回图中实际存在的节点名，找不到返回 None。
        """
        ...

    @abstractmethod
    def get_edge_metadata(
        self, entity: str, target: str, relation: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """获取指定边 (entity -> target) 的元数据。

        relation 为 None 时返回主关系记录；指定时返回该关系自己的记录
        （多重图：同一对节点间可能有多种关系）。"""
        ...

    @abstractmethod
    def multi_hop_neighbors(
        self,
        nodes: List[str],
        depth: int,
        max_nodes: Optional[int] = None,
        relation: Optional[str] = None,
    ) -> List[Tuple[List[str], Dict[str, Any]]]:
        """从多个种子节点出发，收集多跳路径。

        Returns:
            路径列表，每条路径为 (node_sequence, edge_metadata)。
        """
        ...

    # ---------- 纯拓扑计算（主要由 MatrixGraph 加速）----------

    @abstractmethod
    def bfs(self, source: str, max_depth: int = 3) -> Dict[str, int]:
        """从 source 出发做 BFS，返回节点到距离的映射。"""
        ...

    @abstractmethod
    def pagerank(self, top_k: int = 100) -> List[Tuple[str, float]]:
        """计算 PageRank，返回 top-k 节点及其分数。"""
        ...

    @abstractmethod
    def wcc(self) -> Dict[str, int]:
        """弱连通分量，返回节点到组件 ID 的映射。"""
        ...

    @abstractmethod
    def subgraph_pattern_match(
        self, pattern_edges: List[Tuple[str, str, str]], limit: int = 100
    ) -> List[List[Tuple[str, str, str]]]:
        """子图模式匹配（如给定关系链，找所有匹配路径）。"""
        ...

    # ---------- 持久化 ----------

    @abstractmethod
    def save(self, path: str) -> None:
        """保存图。"""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """加载图。"""
        ...

    @abstractmethod
    def stats(self) -> Dict[str, int]:
        """返回节点数、边数、关系类型数等统计。"""
        ...

    @abstractmethod
    def export_for_external(self, path: str, fmt: str = "edgelist") -> None:
        """导出为 MatrixGraph 等外部工具可读的格式。

        Args:
            path: 导出路径。
            fmt: 导出格式，如 'edgelist'、'csr'、'csv'。
        """
        ...
