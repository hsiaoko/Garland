"""基于 FAISS 的向量索引，支持 GPU 加速。"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


class VectorIndex:
    """FAISS 向量索引封装，支持增量构建、批量检索和 GPU 加速。"""

    def __init__(self, dim: int, use_gpu: bool = False, gpu_id: int = 0) -> None:
        """
        Args:
            dim: 向量维度。
            use_gpu: 是否把索引放到 GPU 上。
            gpu_id: 使用的 GPU 设备号。
        """
        import faiss

        self.dim = dim
        # IndexFlatIP: 精确内积索引；向量需预先归一化才能等价于余弦相似度
        self.index = faiss.IndexFlatIP(dim)
        self.metadata: List[Dict] = []

        self.use_gpu = use_gpu
        self.gpu_id = gpu_id
        self._gpu_resources = None
        self._is_gpu_index = False

        if self.use_gpu:
            self._move_to_gpu()

    def _move_to_gpu(self) -> None:
        """把当前 CPU index 迁移到 GPU。"""
        if not self.use_gpu:
            return

        try:
            import faiss
            res = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(res, self.gpu_id, self.index)
            self._gpu_resources = res
            self._is_gpu_index = True
        except Exception as e:
            print(f"[VectorIndex] Failed to move index to GPU: {e}. Falling back to CPU.")
            self.use_gpu = False
            self._is_gpu_index = False

    def _move_to_cpu(self) -> None:
        """把当前 GPU index 迁回 CPU（用于保存）。"""
        if self._is_gpu_index:
            import faiss
            self.index = faiss.index_gpu_to_cpu(self.index)
            self._gpu_resources = None
            self._is_gpu_index = False

    def add(self, vectors: np.ndarray, metadata: List[Dict]) -> None:
        """添加向量及其元数据。

        Args:
            vectors: 向量数组，shape (n, dim)。
            metadata: 每条向量对应的元数据列表，长度与 vectors 一致。
        """
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata must have the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vectors dim {vectors.shape[1]} != index dim {self.dim}")

        vectors = np.asarray(vectors, dtype=np.float32)
        self.metadata.extend(metadata)
        self.index.add(vectors)

    def search(self, query_vectors: np.ndarray, top_k: int = 10) -> List[List[Dict]]:
        """批量检索，返回每条查询的 top-k 元数据。

        Args:
            query_vectors: 查询向量数组，shape (m, dim)。
            top_k: 每个查询返回的结果数。

        Returns:
            长度为 m 的列表，每个元素是 top-k 个元数据字典。
        """
        if len(self.metadata) == 0:
            return [[] for _ in range(len(query_vectors))]

        query_vectors = np.asarray(query_vectors, dtype=np.float32)
        top_k = min(top_k, len(self.metadata))

        distances, indices = self.index.search(query_vectors, top_k)

        results = []
        for idx_row in indices:
            row_results = []
            for idx in idx_row:
                if idx < 0 or idx >= len(self.metadata):
                    continue
                row_results.append(self.metadata[idx])
            results.append(row_results)

        return results

    def save(self, index_path: str, metadata_path: str) -> None:
        """保存索引和元数据。

        注意：GPU index 不能直接序列化，保存前会自动迁回 CPU。
        """
        import faiss

        # 保存前必须迁回 CPU，因为 GPU index 不能直接序列化
        self._move_to_cpu()

        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metadata_path).parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, index_path)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(
        cls,
        index_path: str,
        metadata_path: str,
        use_gpu: bool = False,
        gpu_id: int = 0,
    ) -> "VectorIndex":
        """加载索引和元数据。

        Args:
            index_path: FAISS 索引文件路径。
            metadata_path: 元数据 JSON 文件路径。
            use_gpu: 加载后是否迁移到 GPU。
            gpu_id: GPU 设备号。

        Returns:
            VectorIndex 实例。
        """
        import faiss

        index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        instance = cls.__new__(cls)
        instance.dim = index.d
        instance.index = index
        instance.metadata = metadata
        instance.use_gpu = use_gpu
        instance.gpu_id = gpu_id
        instance._gpu_resources = None
        instance._is_gpu_index = False

        if use_gpu:
            instance._move_to_gpu()

        return instance
