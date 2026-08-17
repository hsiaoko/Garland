"""基于实体链接的图检索：从实体节点出发做多约束图遍历。"""
from typing import Any, Dict, List, Optional, Set

from graphrag.kg.store import KGStore


class GraphEntitySearcher:
    """图实体检索器：从实体节点出发，遍历邻居并做多约束过滤。"""

    def __init__(self, store: KGStore) -> None:
        """
        Args:
            store: KGStore 实例，提供图遍历能力。
        """
        self.store = store

    def search(
        self,
        seed_nodes: List[str],
        required_nodes: Optional[List[str]] = None,
        depth: int = 1,
        max_results: int = 50,
    ) -> List[Dict[str, Any]]:
        """从种子节点出发做图遍历，返回满足约束的三元组。

        Args:
            seed_nodes: 种子节点列表（如 ["csco", "apjc"]）。
            required_nodes: 必须同时出现在三元组中的节点（如 ["csco", "apjc", "revenue"]）。
                如果为 None，则默认使用 seed_nodes。
            depth: 遍历深度（1 表示直接邻居）。
            max_results: 最大返回结果数。

        Returns:
            三元组字典列表，每条包含 entity、relation、target、metadata。
        """
        if required_nodes is None:
            required_nodes = seed_nodes

        # 1. 收集候选三元组
        candidates = self._collect_candidates(seed_nodes, depth)

        # 2. 多约束过滤
        filtered = self._filter_by_constraints(candidates, required_nodes)

        # 3. 去重并限制数量
        return self._deduplicate(filtered)[:max_results]

    def _collect_candidates(
        self, seed_nodes: List[str], depth: int
    ) -> List[Dict[str, Any]]:
        """从种子节点出发收集候选三元组。"""
        candidates = []
        seen_edges: Set[tuple] = set()

        for node in seed_nodes:
            if not self.store.has_node(node):
                continue

            # 获取出边邻居
            out_neighbors = self.store.get_neighbors(node, direction="out")
            for neighbor, relation, direction in out_neighbors:
                edge_key = (node, relation, neighbor)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    metadata = self.store.get_edge_metadata(node, neighbor) or {}
                    candidates.append({
                        "entity": node,
                        "relation": relation,
                        "target": neighbor,
                        **metadata,
                    })

            # 获取入边邻居
            in_neighbors = self.store.get_neighbors(node, direction="in")
            for neighbor, relation, direction in in_neighbors:
                edge_key = (neighbor, relation, node)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    metadata = self.store.get_edge_metadata(neighbor, node) or {}
                    candidates.append({
                        "entity": neighbor,
                        "relation": relation,
                        "target": node,
                        **metadata,
                    })

        return candidates

    def _filter_by_constraints(
        self, candidates: List[Dict[str, Any]], required_nodes: List[str]
    ) -> List[Dict[str, Any]]:
        """过滤：三元组必须同时包含所有 required_nodes。"""
        if not required_nodes:
            return candidates

        filtered = []
        required_lower = [n.lower() for n in required_nodes]

        for triplet in candidates:
            text = f"{triplet.get('entity', '')} {triplet.get('target', '')}".lower()
            # 检查是否包含所有必需节点
            if all(node in text for node in required_lower):
                filtered.append(triplet)

        return filtered

    def _deduplicate(self, triplets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """按 (entity, relation, target) 去重。"""
        seen = set()
        unique = []
        for t in triplets:
            key = (
                t.get("entity", ""),
                t.get("relation", ""),
                t.get("target", ""),
            )
            if key not in seen:
                seen.add(key)
                unique.append(t)
        return unique
