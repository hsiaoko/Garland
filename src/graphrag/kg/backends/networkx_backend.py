"""基于 NetworkX 的 GraphBackend 实现。"""
import pickle
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from graphrag.kg.backends.base import GraphBackend


class NetworkXBackend(GraphBackend):
    """NetworkX 实现，适合本地快速验证和小规模实验。"""

    def __init__(self) -> None:
        self.graph = nx.MultiDiGraph()

    def add_triplet(
        self,
        entity: str,
        relation: str,
        target: str,
        entity_type: Optional[str] = None,
        target_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加三元组：entity -(relation)-> target。"""
        metadata = metadata or {}

        # 添加节点和节点类型
        if not self.graph.has_node(entity):
            self.graph.add_node(entity, entity_type=entity_type)
        elif entity_type is not None:
            # 如果节点已存在但类型为空，补充类型
            if self.graph.nodes[entity].get("entity_type") is None:
                self.graph.nodes[entity]["entity_type"] = entity_type

        if not self.graph.has_node(target):
            self.graph.add_node(target, entity_type=target_type)
        elif target_type is not None:
            if self.graph.nodes[target].get("entity_type") is None:
                self.graph.nodes[target]["entity_type"] = target_type

        # 添加边（MultiDiGraph 支持同一对节点间的多条边）
        edge_data = {"relation": relation, **metadata}
        self.graph.add_edge(entity, target, **edge_data)

    def get_neighbors(
        self, node: str, direction: str = "both", relation: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        """获取某节点的邻居。

        Args:
            node: 中心节点。
            direction: 'out'、'in' 或 'both'。
            relation: 只返回指定关系的邻居，None 表示不过滤。

        Returns:
            (neighbor, relation, edge_direction) 列表，
            edge_direction 为 'out' 或 'in'。
        """
        if node not in self.graph:
            return []

        results = []
        if direction in ("out", "both"):
            for _, nbr, data in self.graph.out_edges(node, data=True):
                rel = data.get("relation", "")
                if relation is None or rel == relation:
                    results.append((nbr, rel, "out"))

        if direction in ("in", "both"):
            for nbr, _, data in self.graph.in_edges(node, data=True):
                rel = data.get("relation", "")
                if relation is None or rel == relation:
                    results.append((nbr, rel, "in"))

        return results

    def multi_hop_neighbors(
        self,
        nodes: List[str],
        depth: int,
        max_nodes: Optional[int] = None,
        relation: Optional[str] = None,
    ) -> List[Tuple[List[str], Dict[str, Any]]]:
        """从多个种子节点出发，收集多跳路径。

        Args:
            nodes: 种子节点列表。
            depth: 最大跳数。
            max_nodes: 最多访问多少节点，None 表示不限制。
            relation: 只沿指定关系遍历，None 表示不限制。

        Returns:
            路径列表，每条路径为 (node_sequence, edge_metadata_dict)。
            node_sequence 包含起点到终点的所有节点；
            edge_metadata_dict 包含最后一条边的 relation 等元数据。
        """
        if depth <= 0:
            return [([n], {}) for n in nodes]

        results = []
        visited = set()
        queue = deque()

        for start in nodes:
            if start in self.graph:
                queue.append((start, [start], None))
                visited.add(start)

        while queue:
            current, path, _ = queue.popleft()

            # 如果已经达到最大深度，不再扩展，但记录当前路径
            if len(path) - 1 >= depth:
                continue

            for nbr, rel, direction in self.get_neighbors(current, "out", relation):
                if max_nodes is not None and len(visited) >= max_nodes:
                    break

                edge_data = {}
                if current in self.graph and nbr in self.graph[current]:
                    # MultiDiGraph 可能有多个边，取第一个匹配的
                    for _, data in self.graph[current][nbr].items():
                        if relation is None or data.get("relation") == relation:
                            edge_data = dict(data)
                            break

                new_path = path + [nbr]
                results.append((new_path, edge_data))

                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, new_path, edge_data))

        return results

    def bfs(self, source: str, max_depth: int = 3) -> Dict[str, int]:
        """从 source 出发做 BFS，返回节点到距离的映射。"""
        if source not in self.graph:
            return {}

        distances = {source: 0}
        queue = deque([source])

        while queue:
            node = queue.popleft()
            if distances[node] >= max_depth:
                continue
            for nbr, _, _ in self.get_neighbors(node, "out"):
                if nbr not in distances:
                    distances[nbr] = distances[node] + 1
                    queue.append(nbr)

        return distances

    def pagerank(self, top_k: int = 100) -> List[Tuple[str, float]]:
        """计算 PageRank，返回 top-k 节点及其分数。"""
        if self.graph.number_of_nodes() == 0:
            return []

        pr = nx.pagerank(self.graph)
        sorted_pr = sorted(pr.items(), key=lambda x: x[1], reverse=True)
        return sorted_pr[:top_k]

    def wcc(self) -> Dict[str, int]:
        """弱连通分量，返回节点到组件 ID 的映射。"""
        components = {}
        for comp_id, nodes in enumerate(nx.weakly_connected_components(self.graph)):
            for node in nodes:
                components[node] = comp_id
        return components

    def subgraph_pattern_match(
        self, pattern_edges: List[Tuple[str, str, str]], limit: int = 100
    ) -> List[List[Tuple[str, str, str]]]:
        """子图模式匹配。

        目前按关系链做 DFS 枚举。pattern_edges 中每个元素为
        (entity_var, relation, target_var)，其中变量名只是占位符，
        实际匹配时只检查关系是否满足。

        例如：[("a", "Has_Stake_In", "b"), ("b", "Discloses", "c")]
        表示找所有满足 x -(Has_Stake_In)-> y -(Discloses)-> z 的路径。

        Returns:
            匹配路径列表，每条路径为 [(entity, relation, target), ...]。
        """
        if not pattern_edges:
            return []

        results = []

        def dfs(current_node: str, pattern_idx: int, path: List[Tuple[str, str, str]]):
            if len(results) >= limit:
                return
            if pattern_idx >= len(pattern_edges):
                results.append(path[:])
                return

            _, expected_relation, _ = pattern_edges[pattern_idx]
            for nbr, rel, _ in self.get_neighbors(current_node, "out", expected_relation):
                path.append((current_node, rel, nbr))
                dfs(nbr, pattern_idx + 1, path)
                path.pop()

        # 从图中任意节点出发尝试匹配第一条边
        for node in self.graph.nodes():
            dfs(node, 0, [])
            if len(results) >= limit:
                break

        return results

    def save(self, path: str) -> None:
        """保存图为 pickle 文件。"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, path: str) -> None:
        """从 pickle 文件加载图。"""
        with open(path, "rb") as f:
            self.graph = pickle.load(f)

    def stats(self) -> Dict[str, int]:
        """返回图统计信息。"""
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_unique_relations": len(
                {data.get("relation", "") for _, _, data in self.graph.edges(data=True)}
            ),
        }

    def export_for_external(self, path: str, fmt: str = "edgelist") -> None:
        """导出为外部图引擎可读的格式。

        Args:
            path: 导出路径。
            fmt: 'edgelist' 输出 CSV 边列表；'gexf' 输出 GEXF 格式。
        """
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "edgelist":
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("entity\trelation\ttarget\n")
                for src, dst, data in self.graph.edges(data=True):
                    rel = data.get("relation", "")
                    f.write(f"{src}\t{rel}\t{dst}\n")
        elif fmt == "gexf":
            nx.write_gexf(self.graph, output_path)
        else:
            raise ValueError(f"Unsupported export format: {fmt}")
