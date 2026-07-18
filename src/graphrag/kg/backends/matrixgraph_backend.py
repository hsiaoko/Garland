"""MatrixGraph 后端适配器。

MatrixGraph 是 third_party/MatrixGraph 下的 C++/CUDA 图计算库，
提供 GPU 加速的 WCC、PageRank、BFS 等算法。

本后端继承 ``CSRBackend``，复用其 ImmutableCSR + Attributes 建图和本地遍历能力；
对重计算任务在 MatrixGraph 编译完成时调用 GPU 二进制，否则自动回退到 Python CSR 实现。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from graphrag.kg.backends.csr_backend import CSRBackend
from graphrag.kg.matrixgraph_runner import MatrixGraphRunner


class MatrixGraphBackend(CSRBackend):
    """MatrixGraph 适配器：内部 CSR，外部 GPU 加速。"""

    def __init__(
        self,
        matrixgraph_root: str = "third_party/MatrixGraph",
        binary_dir: Optional[str] = None,
        use_matrixgraph: bool = True,
    ) -> None:
        """
        Args:
            matrixgraph_root: MatrixGraph 仓库根目录。
            binary_dir: 存放 graphrag_*_exec 的目录；默认使用 ``bin/``。
            use_matrixgraph: 是否尝试调用 MatrixGraph；False 时完全等价于
                ``CSRBackend``。
        """
        super().__init__()
        self.runner = MatrixGraphRunner(
            matrixgraph_root=matrixgraph_root, binary_dir=binary_dir
        )
        self.use_matrixgraph = use_matrixgraph and self.runner.is_available()

    # ------------------------------------------------------------------
    # 重计算：优先 MatrixGraph，失败/禁用时回退 Python CSR
    # ------------------------------------------------------------------
    def bfs(self, source: str, max_depth: int = 3) -> Dict[str, int]:
        """BFS：优先调用 MatrixGraph GPU 实现。"""
        self._ensure_finalized()
        if not self.use_matrixgraph:
            return super().bfs(source, max_depth=max_depth)

        source_id = self.name_to_id.get(source)
        if source_id is None:
            return {}

        source_local_id = self.csr.global_id_to_local_id(source_id)
        result = self.runner.run_bfs(
            self.csr, source_local_id, max_depth=max_depth
        )
        levels = result["levels"]

        return {
            self.id_to_name[self.csr.local_id_to_global_id(int(lid))]: int(
                levels[lid]
            )
            for lid in range(self.csr.num_vertices)
            if levels[lid] != 0xFFFFFFFF
        }

    def pagerank(self, top_k: int = 100) -> List[Tuple[str, float]]:
        """PageRank：优先调用 MatrixGraph GPU 实现。"""
        self._ensure_finalized()
        if not self.use_matrixgraph:
            return super().pagerank(top_k=top_k)

        result = self.runner.run_pagerank(self.csr)
        scores = result["scores"]
        top_idx = np.argsort(-scores)[:top_k]
        return [
            (
                self.id_to_name[self.csr.local_id_to_global_id(int(i))],
                float(scores[i]),
            )
            for i in top_idx
        ]

    def wcc(self) -> Dict[str, int]:
        """弱连通分量：优先调用 MatrixGraph GPU 实现。"""
        self._ensure_finalized()
        if not self.use_matrixgraph:
            return super().wcc()

        result = self.runner.run_wcc(self.csr)
        labels = result["labels"]
        return {
            self.id_to_name[self.csr.local_id_to_global_id(int(lid))]: int(labels[lid])
            for lid in range(self.csr.num_vertices)
        }

    def expand(
        self,
        entity_names: List[str],
        k: int = 2,
        max_degree: int = 10,
    ) -> List[Dict[str, Any]]:
        """GraphRAG 检索算子：从种子实体出发做 k-hop 扩展，返回三元组信息。

        Returns:
            三元组字典列表，每个字典包含 ``entity``、``relation``、``target``、
            ``edge_index`` 以及 ``edge_attributes`` 里的其它字段（如
            ``chunk_text``、``source_file`` 等）。
        """
        self._ensure_finalized()

        if not self.use_matrixgraph:
            # 回退到 Python CSR 的多跳邻居遍历
            results = []
            for path, meta in self.multi_hop_neighbors(
                entity_names, depth=k, max_nodes=max_degree
            ):
                if len(path) < 2:
                    continue
                src, dst = path[-2], path[-1]
                record = {"entity": src, "target": dst, **meta}
                results.append(record)
            return results

        result = self.runner.expand_from_entities(
            self.csr, entity_names, self.name_to_id, k=k, max_degree=max_degree
        )
        edge_indices = result["edge_indices"].astype(int)

        records = []
        for eidx in edge_indices:
            record = {
                name: self._get_edge_attr_value(name, eidx)
                for name in self.edge_attributes.list_attributes()
            }
            record["edge_index"] = int(eidx)
            records.append(record)
        return records

    # ------------------------------------------------------------------
    # 导出/持久化
    # ------------------------------------------------------------------
    def export_for_external(
        self, path: str, fmt: str = "matrixgraph"
    ) -> None:
        """导出为外部工具可读格式。

        Args:
            path: 输出路径。
            fmt: ``matrixgraph`` 输出 MatrixGraph CSR 目录；
                ``edgelist`` 输出 CSV 边列表。
        """
        self._ensure_finalized()
        if fmt == "matrixgraph":
            self.runner.export_csr(self.csr, path)
        else:
            super().export_for_external(path, fmt=fmt)

    def stats(self) -> Dict[str, Any]:
        """图统计，附加 MatrixGraph 可用性信息。"""
        base = super().stats()
        base["matrixgraph_available"] = self.runner.is_available()
        base["matrixgraph_enabled"] = self.use_matrixgraph
        return base
