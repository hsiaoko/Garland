"""Python 版 ImmutableCSR，兼容 MatrixGraph 二进制格式。

MatrixGraph 的 ImmutableCSR 把有向图存成 CSR，并维护全局/局部 ID 映射。
本模块用 NumPy 数组在 Python 端复现这一结构，支持：
- 从 edge list 构建 CSR；
- 出边/入边遍历；
- 读写 MatrixGraph 二进制格式（graphs/0.bin, label/0.bin, meta.yaml）。
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


# MatrixGraph 类型宽度
VERTEX_ID_DTYPE = np.uint32
EDGE_INDEX_DTYPE = np.uint32
VERTEX_LABEL_DTYPE = np.uint32


class ImmutableCSR:
    """与 MatrixGraph 格式兼容的 CSR 有向图。"""

    def __init__(self) -> None:
        # 节点数
        self.num_vertices: int = 0
        # 边数（有向图：出边数 = 入边数 = 三元组数）
        self.num_incoming_edges: int = 0
        self.num_outgoing_edges: int = 0
        # 最大/最小全局 ID
        self.max_vid: int = 0
        self.min_vid: int = 0

        # 局部 ID → 全局 ID（原始实体名编码后的整数）
        self.globalid_by_localid: Optional[np.ndarray] = None
        # 全局 ID → 局部 ID
        self.localid_by_globalid: Optional[np.ndarray] = None

        # 度数
        self.indegree: Optional[np.ndarray] = None
        self.outdegree: Optional[np.ndarray] = None

        # CSR offset
        self.in_offset: Optional[np.ndarray] = None
        self.out_offset: Optional[np.ndarray] = None

        # CSR edges（存局部 ID）
        self.incoming_edges: Optional[np.ndarray] = None
        self.outgoing_edges: Optional[np.ndarray] = None

        # 边局部 ID → 全局 ID
        # MatrixGraph 用这个数组在遍历边时快速查回全局 ID。
        # 在我们的构造中，可以把它视为 globalid_by_localid 的扩展视图。
        self.edges_globalid_by_localid: Optional[np.ndarray] = None

        # 输入边顺序 → CSR outgoing_edges 位置的映射。
        # outgoing_edge_input_order[i] 表示第 i 条输入边在 outgoing_edges 数组中的下标。
        # 用于把边属性（如 relationship、chunk_text）与 CSR 边顺序对齐。
        self.outgoing_edge_input_order: Optional[np.ndarray] = None

        # 节点标签
        self.vertex_labels: Optional[np.ndarray] = None

    def build_from_edgelist(
        self,
        edges: List[Tuple[int, int]],
        vertex_labels: Optional[np.ndarray] = None,
    ) -> None:
        """从 (src_global_id, dst_global_id) 边列表构建 CSR。

        构建步骤：
            1. 收集所有出现的全局 ID，建立 global_id → local_id 映射。
            2. 把边列表中的全局 ID 替换为局部 ID。
            3. 计算每个节点的入度/出度。
            4. 计算 CSR 的 in_offset / out_offset（前缀和）。
            5. 填充 incoming_edges / outgoing_edges。
            6. 生成 edges_globalid_by_localid 和 localid_by_globalid。

        Args:
            edges: 有向边列表，元素为 (src, dst)，使用全局 ID。
            vertex_labels: 可选的节点标签数组，长度为 num_vertices。
                             若不提供，默认全 0。
        """
        if not edges:
            # 空图
            self.num_vertices = 0
            self.num_incoming_edges = 0
            self.num_outgoing_edges = 0
            self.max_vid = 0
            self.min_vid = 0
            self.globalid_by_localid = np.array([], dtype=VERTEX_ID_DTYPE)
            self.localid_by_globalid = np.array([], dtype=VERTEX_ID_DTYPE)
            self.indegree = np.array([], dtype=VERTEX_ID_DTYPE)
            self.outdegree = np.array([], dtype=VERTEX_ID_DTYPE)
            self.in_offset = np.array([0], dtype=EDGE_INDEX_DTYPE)
            self.out_offset = np.array([0], dtype=EDGE_INDEX_DTYPE)
            self.incoming_edges = np.array([], dtype=VERTEX_ID_DTYPE)
            self.outgoing_edges = np.array([], dtype=VERTEX_ID_DTYPE)
            self.edges_globalid_by_localid = np.array([], dtype=VERTEX_ID_DTYPE)
            self.vertex_labels = np.array([], dtype=VERTEX_LABEL_DTYPE)
            return

        edges_arr = np.asarray(edges, dtype=np.int64)
        src_global = edges_arr[:, 0]
        dst_global = edges_arr[:, 1]

        # 1. 建立全局 ID 到局部 ID 的映射
        all_global_ids = np.unique(np.concatenate([src_global, dst_global]))
        self.num_vertices = len(all_global_ids)
        self.min_vid = int(all_global_ids.min())
        self.max_vid = int(all_global_ids.max())

        # globalid_by_localid: local_id -> global_id
        self.globalid_by_localid = all_global_ids.astype(VERTEX_ID_DTYPE)

        # localid_by_globalid: global_id -> local_id，长度 max_vid + 1
        # 未使用的全局 ID 位置填 0xFFFFFFFF（MatrixGraph 的 MAX_VERTEX_ID）
        self.localid_by_globalid = np.full(
            self.max_vid + 1, 0xFFFFFFFF, dtype=VERTEX_ID_DTYPE
        )
        self.localid_by_globalid[all_global_ids] = np.arange(
            self.num_vertices, dtype=VERTEX_ID_DTYPE
        )

        # 2. 边转局部 ID
        src_local = self.localid_by_globalid[src_global]
        dst_local = self.localid_by_globalid[dst_global]

        # 3. 计算度数
        self.outdegree = np.zeros(self.num_vertices, dtype=VERTEX_ID_DTYPE)
        self.indegree = np.zeros(self.num_vertices, dtype=VERTEX_ID_DTYPE)
        np.add.at(self.outdegree, src_local, 1)
        np.add.at(self.indegree, dst_local, 1)

        self.num_outgoing_edges = len(edges)
        self.num_incoming_edges = len(edges)

        # 4. 计算 CSR offset
        self.out_offset = np.zeros(self.num_vertices + 1, dtype=EDGE_INDEX_DTYPE)
        self.in_offset = np.zeros(self.num_vertices + 1, dtype=EDGE_INDEX_DTYPE)
        self.out_offset[1:] = np.cumsum(self.outdegree)
        self.in_offset[1:] = np.cumsum(self.indegree)

        # 5. 填充 CSR edges
        self.outgoing_edges = np.empty(self.num_outgoing_edges, dtype=VERTEX_ID_DTYPE)
        self.incoming_edges = np.empty(self.num_incoming_edges, dtype=VERTEX_ID_DTYPE)
        self.outgoing_edge_input_order = np.empty(
            self.num_outgoing_edges, dtype=EDGE_INDEX_DTYPE
        )

        # 用临时指针记录每个节点当前写到 offset 的哪个位置
        out_ptr = np.zeros(self.num_vertices, dtype=EDGE_INDEX_DTYPE)
        in_ptr = np.zeros(self.num_vertices, dtype=EDGE_INDEX_DTYPE)

        for i, (s, d) in enumerate(zip(src_local, dst_local)):
            out_idx = self.out_offset[s] + out_ptr[s]
            self.outgoing_edges[out_idx] = d
            self.outgoing_edge_input_order[i] = out_idx
            out_ptr[s] += 1

            in_idx = self.in_offset[d] + in_ptr[d]
            self.incoming_edges[in_idx] = s
            in_ptr[d] += 1

        # 注：此处不对邻居排序，以保持 outgoing_edge_input_order 与输入边的一一对应。
        # 若后续需要排序，可单独实现一个 sort_neighbors() 方法并同步调整映射。

        # 6. edges_globalid_by_localid：长度 max_vid + 1
        # 对于存在的 local_id，放其全局 ID；不存在的 global_id 位置放 0。
        self.edges_globalid_by_localid = np.zeros(
            self.max_vid + 1, dtype=VERTEX_ID_DTYPE
        )
        self.edges_globalid_by_localid[
            np.arange(self.num_vertices, dtype=VERTEX_ID_DTYPE)
        ] = self.globalid_by_localid

        # 7. 节点标签
        if vertex_labels is not None:
            vertex_labels = np.asarray(vertex_labels)
            if len(vertex_labels) != self.num_vertices:
                raise ValueError(
                    f"vertex_labels length {len(vertex_labels)} != num_vertices {self.num_vertices}"
                )
            self.vertex_labels = vertex_labels.astype(VERTEX_LABEL_DTYPE)
        else:
            self.vertex_labels = np.zeros(self.num_vertices, dtype=VERTEX_LABEL_DTYPE)

    def get_outgoing_edges(self, local_id: int) -> np.ndarray:
        """获取某局部 ID 的出边邻居（局部 ID）。"""
        if self.outgoing_edges is None or self.out_offset is None:
            raise RuntimeError("CSR not built yet.")
        start = int(self.out_offset[local_id])
        end = int(self.out_offset[local_id + 1])
        return self.outgoing_edges[start:end]

    def get_incoming_edges(self, local_id: int) -> np.ndarray:
        """获取某局部 ID 的入边邻居（局部 ID）。"""
        if self.incoming_edges is None or self.in_offset is None:
            raise RuntimeError("CSR not built yet.")
        start = int(self.in_offset[local_id])
        end = int(self.in_offset[local_id + 1])
        return self.incoming_edges[start:end]

    def local_id_to_global_id(self, local_id: int) -> int:
        """局部 ID → 全局 ID。"""
        if self.globalid_by_localid is None:
            raise RuntimeError("CSR not built yet.")
        return int(self.globalid_by_localid[local_id])

    def global_id_to_local_id(self, global_id: int) -> int:
        """全局 ID → 局部 ID。"""
        if self.localid_by_globalid is None:
            raise RuntimeError("CSR not built yet.")
        if global_id > self.max_vid:
            raise ValueError(f"global_id {global_id} out of range [0, {self.max_vid}]")
        local_id = int(self.localid_by_globalid[global_id])
        if local_id == 0xFFFFFFFF:
            raise ValueError(f"global_id {global_id} not found in graph")
        return local_id

    def write(self, output_dir: str, gid: int = 0) -> None:
        """按 MatrixGraph 格式写出。

        输出：
            output_dir/meta.yaml
            output_dir/graphs/{gid}.bin
            output_dir/label/{gid}.bin
        """
        output_path = Path(output_dir)
        graphs_dir = output_path / "graphs"
        label_dir = output_path / "label"
        graphs_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        # 写 graphs/{gid}.bin
        # 顺序与 MatrixGraph ImmutableCSR::Write() 完全一致
        data_file = graphs_dir / f"{gid}.bin"
        with open(data_file, "wb") as f:
            f.write(self.globalid_by_localid.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.indegree.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.outdegree.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.in_offset.astype(EDGE_INDEX_DTYPE).tobytes())
            f.write(self.out_offset.astype(EDGE_INDEX_DTYPE).tobytes())
            f.write(self.incoming_edges.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.outgoing_edges.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.edges_globalid_by_localid.astype(VERTEX_ID_DTYPE).tobytes())
            f.write(self.localid_by_globalid.astype(VERTEX_ID_DTYPE).tobytes())

        # 写 label/{gid}.bin
        label_file = label_dir / f"{gid}.bin"
        with open(label_file, "wb") as f:
            f.write(self.vertex_labels.astype(VERTEX_LABEL_DTYPE).tobytes())

        # 写 meta.yaml
        meta = {
            "GraphMetadata": {
                "num_vertices": int(self.num_vertices),
                "num_edges": int(self.num_incoming_edges + self.num_outgoing_edges),
                "max_vid": int(self.max_vid),
                "min_vid": int(self.min_vid),
                "count_border_vertices": 0,
                "num_subgraphs": 1,
                "subgraphs": [
                    {
                        "gid": int(gid),
                        "num_vertices": int(self.num_vertices),
                        "num_incoming_edges": int(self.num_incoming_edges),
                        "num_outgoing_edges": int(self.num_outgoing_edges),
                        "max_vid": int(self.max_vid),
                        "min_vid": int(self.min_vid),
                    }
                ],
            }
        }
        with open(output_path / "meta.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(meta, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def read(cls, input_dir: str, gid: int = 0) -> "ImmutableCSR":
        """从 MatrixGraph 格式读取。"""
        input_path = Path(input_dir)

        with open(input_path / "meta.yaml", "r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)

        subgraph = meta["GraphMetadata"]["subgraphs"][0]
        num_vertices = int(subgraph["num_vertices"])
        num_incoming_edges = int(subgraph["num_incoming_edges"])
        num_outgoing_edges = int(subgraph["num_outgoing_edges"])
        max_vid = int(subgraph["max_vid"])
        min_vid = int(subgraph["min_vid"])

        csr = cls()
        csr.num_vertices = num_vertices
        csr.num_incoming_edges = num_incoming_edges
        csr.num_outgoing_edges = num_outgoing_edges
        csr.max_vid = max_vid
        csr.min_vid = min_vid

        data_file = input_path / "graphs" / f"{gid}.bin"
        with open(data_file, "rb") as f:
            def read_array(count, dtype):
                size = count * np.dtype(dtype).itemsize
                return np.frombuffer(f.read(size), dtype=dtype)

            csr.globalid_by_localid = read_array(num_vertices, VERTEX_ID_DTYPE)
            csr.indegree = read_array(num_vertices, VERTEX_ID_DTYPE)
            csr.outdegree = read_array(num_vertices, VERTEX_ID_DTYPE)
            csr.in_offset = read_array(num_vertices + 1, EDGE_INDEX_DTYPE)
            csr.out_offset = read_array(num_vertices + 1, EDGE_INDEX_DTYPE)
            csr.incoming_edges = read_array(num_incoming_edges, VERTEX_ID_DTYPE)
            csr.outgoing_edges = read_array(num_outgoing_edges, VERTEX_ID_DTYPE)
            csr.edges_globalid_by_localid = read_array(max_vid + 1, VERTEX_ID_DTYPE)
            csr.localid_by_globalid = read_array(max_vid + 1, VERTEX_ID_DTYPE)

        label_file = input_path / "label" / f"{gid}.bin"
        with open(label_file, "rb") as f:
            csr.vertex_labels = np.frombuffer(
                f.read(), dtype=VERTEX_LABEL_DTYPE
            )

        return csr

    def stats(self) -> Dict[str, int]:
        """返回图统计信息。"""
        return {
            "num_vertices": int(self.num_vertices),
            "num_incoming_edges": int(self.num_incoming_edges),
            "num_outgoing_edges": int(self.num_outgoing_edges),
            "num_edges_total": int(self.num_incoming_edges + self.num_outgoing_edges),
            "max_vid": int(self.max_vid),
            "min_vid": int(self.min_vid),
        }
