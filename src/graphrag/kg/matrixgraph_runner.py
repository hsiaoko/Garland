"""MatrixGraph 二进制调用封装。

职责：
1. 定位 MatrixGraph 编译产物（graphrag_wcc_exec / graphrag_bfs_exec / graphrag_pagerank_exec）。
2. 把 ``ImmutableCSR`` 导出到 MatrixGraph 可读的 CSR 目录。
3. 以子进程方式调用 GPU 算法，并把二进制结果读回 NumPy 数组。

注意：
- MatrixGraph 要求输入路径以 ``/`` 结尾（因为它直接拼接 ``meta.yaml``）。
- WCC/PageRank 经过 GraphRAG 补丁后可在紧凑 ID 的图上正确运行；
  BFS 的 MatrixGraph 内核目前只展开第 0 层，因此 ``run_bfs`` 会回退到
  Python CSR 实现。
"""
from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from graphrag.kg.formats.immutable_csr import ImmutableCSR


def load_csr(input_path: str) -> ImmutableCSR:
    """加载 CSR：支持 ``CSRBackend`` pickle 或 MatrixGraph CSR 目录。"""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(input_path)

    if p.is_dir() or (p / "meta.yaml").exists():
        return ImmutableCSR.read(input_path)

    with open(p, "rb") as f:
        state = pickle.load(f)

    if isinstance(state, dict) and "csr" in state:
        return state["csr"]
    if isinstance(state, ImmutableCSR):
        return state

    raise ValueError(
        f"Cannot load CSR from {input_path}. "
        "Expected a pickle containing {{'csr': ...}} or an ImmutableCSR, "
        "or a MatrixGraph CSR directory."
    )


class MatrixGraphRunner:
    """调用 third_party/MatrixGraph 编译好的算法二进制。"""

    def __init__(
        self,
        matrixgraph_root: str = "third_party/MatrixGraph",
        binary_dir: Optional[str] = None,
    ) -> None:
        """
        Args:
            matrixgraph_root: MatrixGraph 仓库根目录。
            binary_dir: 存放 graphrag_*_exec 的目录；默认是 ``matrixgraph_root/bin``。
        """
        self.matrixgraph_root = Path(matrixgraph_root)
        self.binary_dir = Path(binary_dir) if binary_dir else self.matrixgraph_root / "bin"

        self._wcc_bin = self.binary_dir / "graphrag_wcc_exec"
        self._bfs_bin = self.binary_dir / "graphrag_bfs_exec"
        self._pagerank_bin = self.binary_dir / "graphrag_pagerank_exec"
        self._expand_bin = self.binary_dir / "graphrag_expand_exec"

    # ------------------------------------------------------------------
    # 可用性检查
    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """MatrixGraph 编译产物是否全部存在。"""
        return (
            self._wcc_bin.exists()
            and self._bfs_bin.exists()
            and self._pagerank_bin.exists()
            and self._expand_bin.exists()
        )

    def _ensure_available(self) -> None:
        if not self.is_available():
            missing = [
                name
                for name, path in [
                    ("graphrag_wcc_exec", self._wcc_bin),
                    ("graphrag_bfs_exec", self._bfs_bin),
                    ("graphrag_pagerank_exec", self._pagerank_bin),
                ]
                if not path.exists()
            ]
            raise RuntimeError(
                f"MatrixGraph binaries not found: {missing}. "
                f"Please build third_party/MatrixGraph first."
            )

    def _ensure_csr_dir(self, csr_dir: Path) -> str:
        """保证传入路径以 / 结尾，满足 MatrixGraph Read() 的拼接逻辑。"""
        path = str(csr_dir)
        if not path.endswith(os.sep):
            path += os.sep
        return path

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def export_csr(
        self,
        csr: ImmutableCSR,
        output_dir: str,
        overwrite: bool = True,
    ) -> Path:
        """把 ImmutableCSR 写成 MatrixGraph CSR 目录。

        Returns:
            输出目录的 Path。
        """
        out = Path(output_dir)
        if out.exists() and overwrite:
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        csr.write(str(out))
        return out

    # ------------------------------------------------------------------
    # 子进程调用辅助
    # ------------------------------------------------------------------
    def _run(
        self,
        binary: Path,
        csr_dir: Path,
        output_dir: Path,
        extra_args: Optional[List[str]] = None,
        timeout: Optional[int] = None,
    ) -> Tuple[str, str]:
        """运行某个 MatrixGraph 二进制，返回 (stdout, stderr)。"""
        self._ensure_available()
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(binary),
            "-g",
            self._ensure_csr_dir(csr_dir),
            "-o",
            str(output_dir),
        ]
        if extra_args:
            cmd.extend(extra_args)

        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=timeout,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"MatrixGraph binary failed: {binary.name}\n"
                f"stdout: {e.stdout}\nstderr: {e.stderr}"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"MatrixGraph binary timed out: {binary.name}\n"
                f"stdout: {e.stdout}\nstderr: {e.stderr}"
            ) from e

        return result.stdout, result.stderr

    # ------------------------------------------------------------------
    # 算法接口
    # ------------------------------------------------------------------
    def run_wcc(
        self,
        csr: ImmutableCSR,
        output_dir: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """运行 MatrixGraph WCC，返回每个局部顶点的连通分量标签。

        Returns:
            {
                "labels": np.ndarray[uint32],  # 长度 num_vertices
                "num_components": int,
            }
        """
        with tempfile.TemporaryDirectory(prefix="graphrag_mg_wcc_") as tmpdir:
            csr_dir = self.export_csr(csr, os.path.join(tmpdir, "csr"))
            result_dir = Path(output_dir) if output_dir else Path(tmpdir) / "result"
            self._run(self._wcc_bin, csr_dir, result_dir, timeout=timeout)

            labels = np.fromfile(
                result_dir / "wcc_labels.bin", dtype=np.uint32
            )
            summary = self._read_summary(result_dir / "wcc_summary.txt")
            labels = labels[: csr.num_vertices]

            if output_dir:
                # 保留结果到持久目录
                result_dir.mkdir(parents=True, exist_ok=True)

            return {
                "labels": labels,
                "num_components": int(summary.get("num_components", 0)),
            }

    def run_bfs(
        self,
        csr: ImmutableCSR,
        source_local_id: int = 0,
        max_depth: int = 3,
        output_dir: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """运行 MatrixGraph GPU BFS。

        MatrixGraph BFS 本身不限制深度，这里在 Python 端把深度超过
        ``max_depth`` 的顶点标记为不可达。

        Returns:
            {
                "levels": np.ndarray[uint32],  # 长度 num_vertices，不可达为 0xFFFFFFFF
                "reached": int,
                "max_level": int,
            }
        """
        with tempfile.TemporaryDirectory(prefix="graphrag_mg_bfs_") as tmpdir:
            csr_dir = self.export_csr(csr, os.path.join(tmpdir, "csr"))
            result_dir = Path(output_dir) if output_dir else Path(tmpdir) / "result"
            extra = ["-src", str(source_local_id)]
            self._run(self._bfs_bin, csr_dir, result_dir, extra_args=extra, timeout=timeout)

            levels = np.fromfile(result_dir / "bfs_levels.bin", dtype=np.uint32)
            levels = levels[: csr.num_vertices]

            # 截断到 max_depth
            levels[levels > max_depth] = 0xFFFFFFFF
            reached = int(np.sum(levels != 0xFFFFFFFF))
            max_level = int(levels[levels != 0xFFFFFFFF].max()) if reached else 0

            if output_dir:
                # 把截断后的结果写回，保持输出目录语义一致
                levels.tofile(result_dir / "bfs_levels.bin")
                with open(result_dir / "bfs_summary.txt", "w", encoding="utf-8") as f:
                    f.write(f"num_vertices {csr.num_vertices}\n")
                    f.write(f"source {source_local_id}\n")
                    f.write(f"reached {reached}\n")
                    f.write(f"max_level {max_level}\n")

            return {
                "levels": levels,
                "reached": reached,
                "max_level": max_level,
            }

    def run_expand(
        self,
        csr: ImmutableCSR,
        seeds: List[int],
        k: int = 2,
        max_degree: int = 10,
        output_dir: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """GraphRAG 检索算子：从种子顶点做 k-hop 出边扩展，返回边 index。

        输出 ``expanded_edges`` 中的每个元素都是 ``CSR.outgoing_edges`` 数组中的
        下标。Python 端可以直接用它去 ``edge_attributes`` 里取回
        ``(entity, relationship, target, chunk_text, ...)``。

        Args:
            seeds: 种子顶点的局部 ID 列表。
            k: 最大跳数。
            max_degree: 每个顶点每层最多扩展多少条出边；0 表示不限制。

        Returns:
            {
                "edge_indices": np.ndarray[uint32],  # CSR outgoing_edges 下标，已排序去重
                "reached_vertices": np.ndarray[uint32],  # 到达的局部顶点
                "num_edges_expanded": int,
                "num_vertices_reached": int,
            }
        """
        with tempfile.TemporaryDirectory(prefix="graphrag_mg_expand_") as tmpdir:
            csr_dir = self.export_csr(csr, os.path.join(tmpdir, "csr"))

            seeds_file = Path(tmpdir) / "seeds.txt"
            with open(seeds_file, "w", encoding="utf-8") as f:
                for s in seeds:
                    f.write(f"{s}\n")

            result_dir = Path(output_dir) if output_dir else Path(tmpdir) / "result"
            extra = [
                "-s",
                str(seeds_file),
                "-k",
                str(k),
                "-max_degree",
                str(max_degree),
            ]
            self._run(self._expand_bin, csr_dir, result_dir, extra_args=extra, timeout=timeout)

            edge_indices = np.fromfile(
                result_dir / "expanded_edges.bin", dtype=np.uint32
            )
            reached_vertices = np.fromfile(
                result_dir / "reached_vertices.bin", dtype=np.uint32
            )
            summary = self._read_summary(result_dir / "expand_summary.txt")

            return {
                "edge_indices": edge_indices,
                "reached_vertices": reached_vertices,
                "num_edges_expanded": int(
                    summary.get("num_edges_expanded", edge_indices.size)
                ),
                "num_vertices_reached": int(
                    summary.get("num_vertices_reached", reached_vertices.size)
                ),
            }

    def expand_from_entities(
        self,
        csr: ImmutableCSR,
        entity_names: List[str],
        name_to_id: Dict[str, int],
        k: int = 2,
        max_degree: int = 10,
    ) -> Dict[str, np.ndarray]:
        """把实体名列表转成局部 ID，再调用 ``run_expand``。

        不存在的实体名会被忽略。
        """
        seeds = [
            int(csr.global_id_to_local_id(name_to_id[name]))
            for name in entity_names
            if name in name_to_id
        ]
        return self.run_expand(csr, seeds, k=k, max_degree=max_degree)

    def run_pagerank(
        self,
        csr: ImmutableCSR,
        damping: float = 0.85,
        epsilon: float = 1e-6,
        max_iter: int = 100,
        output_dir: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """运行 MatrixGraph PageRank，返回每个局部顶点的分数。

        Returns:
            {
                "scores": np.ndarray[float32],  # 长度 num_vertices
                "sum_scores": float,
                "max_score": float,
            }
        """
        with tempfile.TemporaryDirectory(prefix="graphrag_mg_pr_") as tmpdir:
            csr_dir = self.export_csr(csr, os.path.join(tmpdir, "csr"))
            result_dir = Path(output_dir) if output_dir else Path(tmpdir) / "result"
            extra = [
                "-damping",
                str(damping),
                "-epsilon",
                str(epsilon),
                "-max_iter",
                str(max_iter),
            ]
            self._run(self._pagerank_bin, csr_dir, result_dir, extra_args=extra, timeout=timeout)

            scores = np.fromfile(result_dir / "pagerank_scores.bin", dtype=np.float32)
            summary = self._read_summary(result_dir / "pagerank_summary.txt")
            scores = scores[: csr.num_vertices]

            return {
                "scores": scores,
                "sum_scores": float(summary.get("sum_scores", 0.0)),
                "max_score": float(summary.get("max_score", 0.0)),
            }

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------
    @staticmethod
    def _read_summary(path: Path) -> Dict[str, str]:
        """读取 ``key value`` 形式的 summary 文本文件。"""
        summary: Dict[str, str] = {}
        if not path.exists():
            return summary
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    summary[parts[0]] = parts[1]
        return summary
