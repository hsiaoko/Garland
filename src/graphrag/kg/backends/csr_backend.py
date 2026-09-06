"""基于 ImmutableCSR + Attributes 的纯 Python 图后端。

不依赖 NetworkX，也不强制要求 third_party/MatrixGraph 编译；
所有拓扑遍历（邻居、多跳、BFS、PageRank、WCC、模式匹配）都直接基于 CSR 实现。
后续如需 GPU 加速，可在此基础上扩展或替换为 MatrixGraphBackend。
"""
import pickle
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from graphrag.kg.backends.base import GraphBackend
from graphrag.kg.converters.dataframe_converter import (
    build_edge_attributes,
    build_node_attributes,
    df_to_immutable_csr,
    encode_entities,
)
from graphrag.kg.formats.attributes import Attributes, ValueType
from graphrag.kg.formats.immutable_csr import ImmutableCSR


class CSRBackend(GraphBackend):
    """CSR/Attributes 后端。

    建图阶段先暂存三元组，finalize() 时统一构建 ImmutableCSR + Attributes。
    查询阶段直接基于 CSR 数组做遍历。
    """

    def __init__(self) -> None:
        # 增量三元组缓冲区
        self._triplets: List[Dict[str, Any]] = []
        self._finalized = False

        # 构建好的静态图视图
        self.csr: Optional[ImmutableCSR] = None
        self.node_attributes: Optional[Attributes] = None
        self.edge_attributes: Optional[Attributes] = None
        self.name_to_id: Dict[str, int] = {}
        self.id_to_name: Dict[int, str] = {}

        # 辅助查询结构
        self._edge_index_by_names: Dict[Tuple[str, str], int] = {}

    # ---------- 建图 ----------

    def add_triplet(
        self,
        entity: str,
        relation: str,
        target: str,
        entity_type: Optional[str] = None,
        target_type: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """添加一条三元组到增量缓冲区。"""
        metadata = metadata or {}
        record = {
            "entity": entity,
            "relationship": relation,
            "target": target,
            "entity_type": entity_type or "",
            "target_type": target_type or "",
            **metadata,
        }
        self._triplets.append(record)
        self._finalized = False

    def finalize(self) -> None:
        """把缓冲区里的三元组统一构建为 CSR + Attributes。"""
        if self._finalized:
            return

        if not self._triplets:
            self._build_empty()
            return

        df = pd.DataFrame(self._triplets)

        # 保证核心列存在
        for col in ("entity", "relationship", "target", "entity_type", "target_type"):
            if col not in df.columns:
                df[col] = ""

        self.name_to_id, self.id_to_name = encode_entities(df)
        self.csr, _, _ = df_to_immutable_csr(df)
        self.node_attributes = build_node_attributes(
            df, self.id_to_name, self.name_to_id
        )
        self.edge_attributes = build_edge_attributes(
            df, self.name_to_id, self.csr
        )
        self._build_edge_lookups()
        self._finalized = True

    def _build_empty(self) -> None:
        """构建空图。"""
        self.csr = ImmutableCSR()
        self.csr.build_from_edgelist([])
        self.node_attributes = Attributes(entity_id=0)
        self.edge_attributes = Attributes(entity_id=1)
        self.name_to_id = {}
        self.id_to_name = {}
        self._edge_index_by_names = {}
        self._finalized = True

    def _ensure_finalized(self) -> None:
        """任何查询前确保已经构建。"""
        if not self._finalized:
            self.finalize()

    def _build_edge_lookups(self) -> None:
        """构建 (entity_name, target_name) -> 边索引 的映射。"""
        self._edge_index_by_names = {}
        if self.csr is None or self.edge_attributes is None:
            return
        for eidx in range(self.csr.num_outgoing_edges):
            s_gid = self.edge_attributes.get_int("src_global_id", eidx)
            t_gid = self.edge_attributes.get_int("dst_global_id", eidx)
            s_name = self.id_to_name[s_gid]
            t_name = self.id_to_name[t_gid]
            self._edge_index_by_names[(s_name, t_name)] = eidx

    # ---------- 节点/边查询 ----------

    def has_node(self, name: str) -> bool:
        """判断节点是否存在。"""
        self._ensure_finalized()
        return name in self.name_to_id

    def find_node(self, name: str) -> Optional[str]:
        """查找节点：先精确匹配，再忽略大小写/空格，最后子串匹配。"""
        self._ensure_finalized()
        if name in self.name_to_id:
            return name

        name_lower = name.lower().strip()
        for node in self.name_to_id:
            if node.lower().strip() == name_lower:
                return node

        candidates = [
            node for node in self.name_to_id if name_lower in node.lower()
        ]
        if candidates:
            return min(candidates, key=len)
        return None

    def get_edge_metadata(self, entity: str, target: str,
                          relation: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """获取指定有向边的元数据。

        relation 为 None 时返回主关系（首条）记录，与原行为一致；
        指定 relation 且它命中 alt_relations 多关系保全列时，返回该关系
        自己的 chunk_text/year/source_file/page_id（对齐取值）。"""
        self._ensure_finalized()
        eidx = self._edge_index_by_names.get((entity, target))
        if eidx is None:
            return None
        base = {
            name: self._get_edge_attr_value(name, eidx)
            for name in self.edge_attributes.list_attributes()
            if not name.startswith("alt_")
        }
        if relation is None:
            return base
        alt_attr = self.edge_attributes.get_attribute("alt_relations")
        if alt_attr is None or relation == base.get("relationship"):
            return base
        alts = [str(a) for a in self.edge_attributes.get_list(
            "alt_relations", eidx)]
        if relation not in alts:
            return None  # 该对之间没有这个关系——诚实缺失
        i = alts.index(relation)
        rec = dict(base)
        rec["relationship"] = relation
        for alt_col, key in (("alt_chunk_texts", "chunk_text"),
                             ("alt_source_files", "source_file"),
                             ("alt_page_ids", "page_id"),
                             ("alt_years", "year")):
            if self.edge_attributes.get_attribute(alt_col) is not None:
                vals = self.edge_attributes.get_list(alt_col, eidx)
                if i < len(vals):
                    rec[key] = vals[i]
        return rec

    def _get_edge_attr_value(self, attr_name: str, eidx: int) -> Any:
        """按属性类型读取边属性值。"""
        attr = self.edge_attributes.get_attribute(attr_name)
        if attr is None:
            return None
        vt = attr.value_type
        if vt == ValueType.kString:
            return self.edge_attributes.get_string(attr_name, eidx)
        if vt == ValueType.kInt:
            return self.edge_attributes.get_int(attr_name, eidx)
        if vt == ValueType.kFloat64:
            return self.edge_attributes.get_float(attr_name, eidx)
        if vt == ValueType.kBool:
            return self.edge_attributes.get_bool(attr_name, eidx)
        return self.edge_attributes.get_list(attr_name, eidx)

    def get_neighbors(
        self, node: str, direction: str = "both", relation: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        """获取邻居节点。

        Returns:
            (neighbor_name, relation, direction) 列表，direction 为 'out'/'in'。
        """
        self._ensure_finalized()
        if node not in self.name_to_id:
            return []

        gid = self.name_to_id[node]
        lid = self.csr.global_id_to_local_id(gid)
        results = []

        if direction in ("out", "both"):
            for eidx in range(
                int(self.csr.out_offset[lid]), int(self.csr.out_offset[lid + 1])
            ):
                rels = self._edge_relations(eidx)
                if relation is not None and relation not in rels:
                    continue
                nbr_lid = int(self.csr.outgoing_edges[eidx])
                nbr_gid = self.csr.local_id_to_global_id(nbr_lid)
                nbr_name = self.id_to_name[nbr_gid]
                # 多重图展开：一条拓扑边的每个关系各产一个元组
                for rel in rels:
                    results.append((nbr_name, rel, "out"))

        if direction in ("in", "both"):
            for eidx in range(
                int(self.csr.in_offset[lid]), int(self.csr.in_offset[lid + 1])
            ):
                rels = self._edge_relations(eidx)
                if relation is not None and relation not in rels:
                    continue
                nbr_lid = int(self.csr.incoming_edges[eidx])
                nbr_gid = self.csr.local_id_to_global_id(nbr_lid)
                nbr_name = self.id_to_name[nbr_gid]
                for rel in rels:
                    results.append((nbr_name, rel, "in"))

        return results

    def _edge_relations(self, eidx: int) -> List[str]:
        """一条拓扑边的全部关系（主关系 + alt_relations 多关系保全列）。"""
        rel = self.edge_attributes.get_string("relationship", eidx)
        if self.edge_attributes.get_attribute("alt_relations") is None:
            return [rel]
        alts = self.edge_attributes.get_list("alt_relations", eidx)
        return [rel] + [str(a) for a in alts] if alts else [rel]

    def multi_hop_neighbors(
        self,
        nodes: List[str],
        depth: int,
        max_nodes: Optional[int] = None,
        relation: Optional[str] = None,
    ) -> List[Tuple[List[str], Dict[str, Any]]]:
        """从多个种子节点出发做多跳遍历。"""
        self._ensure_finalized()
        if depth <= 0:
            return [([n], {}) for n in nodes if n in self.name_to_id]

        results = []
        visited = set()
        queue = deque()

        for start in nodes:
            if start in self.name_to_id:
                queue.append((start, [start], None))
                visited.add(start)

        while queue:
            current, path, _ = queue.popleft()
            if len(path) - 1 >= depth:
                continue

            for nbr, rel, _ in self.get_neighbors(current, "out", relation):
                if max_nodes is not None and len(visited) >= max_nodes:
                    break

                edge_data = self.get_edge_metadata(current, nbr,
                                                   relation=rel) or {}
                new_path = path + [nbr]
                results.append((new_path, edge_data))

                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, new_path, edge_data))

        return results

    # ---------- 纯拓扑计算 ----------

    def bfs(self, source: str, max_depth: int = 3) -> Dict[str, int]:
        """从 source 出发做 BFS，返回节点到距离的映射。"""
        self._ensure_finalized()
        if source not in self.name_to_id:
            return {}

        gid = self.name_to_id[source]
        lid = self.csr.global_id_to_local_id(gid)
        distances = {source: 0}
        queue = deque([lid])
        depth_map = {lid: 0}

        while queue:
            cur_lid = queue.popleft()
            cur_depth = depth_map[cur_lid]
            if cur_depth >= max_depth:
                continue

            for eidx in range(
                int(self.csr.out_offset[cur_lid]),
                int(self.csr.out_offset[cur_lid + 1]),
            ):
                nbr_lid = int(self.csr.outgoing_edges[eidx])
                if nbr_lid not in depth_map:
                    depth_map[nbr_lid] = cur_depth + 1
                    nbr_name = self.id_to_name[
                        self.csr.local_id_to_global_id(nbr_lid)
                    ]
                    distances[nbr_name] = cur_depth + 1
                    queue.append(nbr_lid)

        return distances

    def pagerank(self, top_k: int = 100) -> List[Tuple[str, float]]:
        """基于 CSR 实现迭代式 PageRank，返回 top-k 节点。"""
        self._ensure_finalized()
        n = self.csr.num_vertices
        if n == 0:
            return []

        damping = 0.85
        tol = 1e-6
        max_iter = 100

        pr = np.ones(n, dtype=np.float64) / n
        outdeg = self.csr.outdegree.astype(np.float64)
        dangling_nodes = np.where(outdeg == 0)[0]
        outdeg[outdeg == 0] = 1.0  # 避免除零

        for _ in range(max_iter):
            dangling = np.sum(pr[dangling_nodes])
            new_pr = np.full(n, (1.0 - damping) / n + damping * dangling / n)

            for u in range(n):
                if self.csr.outdegree[u] == 0:
                    continue
                contrib = damping * pr[u] / outdeg[u]
                start = int(self.csr.out_offset[u])
                end = int(self.csr.out_offset[u + 1])
                for eidx in range(start, end):
                    v = int(self.csr.outgoing_edges[eidx])
                    new_pr[v] += contrib

            if np.linalg.norm(new_pr - pr, ord=1) < tol:
                break
            pr = new_pr

        top_idx = np.argsort(-pr)[:top_k]
        return [
            (
                self.id_to_name[self.csr.local_id_to_global_id(int(i))],
                float(pr[i]),
            )
            for i in top_idx
        ]

    def wcc(self) -> Dict[str, int]:
        """弱连通分量，返回节点名到组件 ID 的映射。"""
        self._ensure_finalized()
        n = self.csr.num_vertices
        if n == 0:
            return {}

        visited = np.full(n, False)
        components = {}
        comp_id = 0

        for start in range(n):
            if visited[start]:
                continue

            queue = deque([start])
            visited[start] = True

            while queue:
                u = queue.popleft()
                name = self.id_to_name[self.csr.local_id_to_global_id(u)]
                components[name] = comp_id

                # 把图当成无向：出边 + 入边都走
                for eidx in range(
                    int(self.csr.out_offset[u]), int(self.csr.out_offset[u + 1])
                ):
                    v = int(self.csr.outgoing_edges[eidx])
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)

                for eidx in range(
                    int(self.csr.in_offset[u]), int(self.csr.in_offset[u + 1])
                ):
                    v = int(self.csr.incoming_edges[eidx])
                    if not visited[v]:
                        visited[v] = True
                        queue.append(v)

            comp_id += 1

        return components

    def subgraph_pattern_match(
        self, pattern_edges: List[Tuple[str, str, str]], limit: int = 100
    ) -> List[List[Tuple[str, str, str]]]:
        """关系链模式匹配。

        pattern_edges 中每个元素为 (var, relation, var)，变量名仅作占位，
        实际匹配时只检查关系。
        """
        self._ensure_finalized()
        if not pattern_edges:
            return []

        results = []

        def dfs(
            current_lid: int, pattern_idx: int, path: List[Tuple[str, str, str]]
        ) -> None:
            if len(results) >= limit:
                return
            if pattern_idx >= len(pattern_edges):
                results.append(path[:])
                return

            _, expected_relation, _ = pattern_edges[pattern_idx]
            for eidx in range(
                int(self.csr.out_offset[current_lid]),
                int(self.csr.out_offset[current_lid + 1]),
            ):
                rel = self.edge_attributes.get_string("relationship", eidx)
                if rel != expected_relation:
                    continue
                nbr_lid = int(self.csr.outgoing_edges[eidx])
                src_name = self.id_to_name[
                    self.csr.local_id_to_global_id(current_lid)
                ]
                dst_name = self.id_to_name[self.csr.local_id_to_global_id(nbr_lid)]
                path.append((src_name, rel, dst_name))
                dfs(nbr_lid, pattern_idx + 1, path)
                path.pop()

        for start in range(self.csr.num_vertices):
            dfs(start, 0, [])
            if len(results) >= limit:
                break

        return results

    # ---------- 持久化 ----------

    def save(self, path: str) -> None:
        """保存 CSR、Attributes 和 ID 映射。"""
        self._ensure_finalized()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "csr": self.csr,
            "node_attributes": self.node_attributes,
            "edge_attributes": self.edge_attributes,
            "name_to_id": self.name_to_id,
            "id_to_name": self.id_to_name,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str) -> None:
        """加载 CSR、Attributes 和 ID 映射。"""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.csr = state["csr"]
        self.node_attributes = state["node_attributes"]
        self.edge_attributes = state["edge_attributes"]
        self.name_to_id = state["name_to_id"]
        self.id_to_name = state["id_to_name"]
        self._triplets = []
        self._build_edge_lookups()
        self._finalized = True

    def stats(self) -> Dict[str, int]:
        """返回图统计信息。"""
        self._ensure_finalized()
        if self.csr is None:
            return {
                "num_nodes": 0,
                "num_edges": 0,
                "num_unique_relations": 0,
            }

        rel_attr = self.edge_attributes.get_attribute("relationship")
        unique_rels = set(rel_attr.data) if rel_attr is not None else set()
        return {
            "num_nodes": self.csr.num_vertices,
            "num_edges": self.csr.num_outgoing_edges,
            "num_unique_relations": len(unique_rels),
        }

    def export_for_external(self, path: str, fmt: str = "edgelist") -> None:
        """导出为外部工具可读格式。

        Args:
            path: 输出路径。
            fmt: 'edgelist' 输出 CSV；'matrixgraph' 输出 MatrixGraph 二进制目录。
        """
        self._ensure_finalized()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "edgelist":
            with open(output_path, "w", encoding="utf-8") as f:
                f.write("entity\trelation\ttarget\n")
                for eidx in range(self.csr.num_outgoing_edges):
                    s_gid = self.edge_attributes.get_int("src_global_id", eidx)
                    t_gid = self.edge_attributes.get_int("dst_global_id", eidx)
                    rel = self.edge_attributes.get_string("relationship", eidx)
                    f.write(f"{self.id_to_name[s_gid]}\t{rel}\t{self.id_to_name[t_gid]}\n")
        elif fmt == "matrixgraph":
            self.csr.write(str(output_path))
        else:
            raise ValueError(f"Unsupported export format: {fmt}")
