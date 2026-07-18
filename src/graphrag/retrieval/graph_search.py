"""图检索：从种子实体出发做多跳图扩展。"""
from typing import Dict, List, Optional

from graphrag.kg.store import KGStore


class GraphSearcher:
    """基于 KGStore 的图检索器。"""

    def __init__(self, store: KGStore) -> None:
        self.store = store

    def expand_from_entities(
        self,
        entities: List[str],
        depth: int = 2,
        max_nodes: int = 100,
    ) -> List[Dict]:
        """从给定实体出发，扩展多跳子图。

        Args:
            entities: 种子实体列表。
            depth: 最大扩展跳数。
            max_nodes: 最多访问多少节点。

        Returns:
            子图中的三元组列表，每条包含 entity、relation、target 和 metadata。
        """
        if not entities:
            return []

        # 用 KGStore 的 multi_hop_neighbors 做多跳遍历
        paths = self.store.multi_hop_neighbors(
            nodes=entities,
            depth=depth,
            max_nodes=max_nodes,
        )

        # 把路径转换为三元组列表
        triplets = []
        for path, _ in paths:
            if len(path) < 2:
                continue

            # 路径中的每对相邻节点构成一条边
            for i in range(len(path) - 1):
                entity = path[i]
                target = path[i + 1]

                # 从 KGStore 直接读取这条边的 metadata
                edge_data = self.store.get_edge_metadata(entity, target)
                if edge_data is None:
                    continue

                triplets.append(
                    {
                        "entity": entity,
                        "relation": edge_data.get("relationship", ""),
                        "target": target,
                        "metadata": edge_data,
                    }
                )

        return triplets

    def find_entity_by_name(self, name: str) -> Optional[str]:
        """根据名称在图中查找实体节点（允许大小写/空格差异）。

        Args:
            name: 实体名。

        Returns:
            图中实际存在的实体名，找不到返回 None。
        """
        return self.store.find_node(name)
