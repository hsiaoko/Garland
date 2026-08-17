"""索引流程：从原始数据构建图和向量索引。"""
import time
from pathlib import Path
from typing import Dict, Optional

from graphrag.data.kg_loader import load_kg_sample
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.builder import build_kg_from_df
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, resolve_path


def _resolve_index_paths(config: Dict, index_name: Optional[str] = None) -> tuple[Path, Path]:
    """根据 index_name 解析向量索引和元数据的保存路径。

    目录结构：
        {index_dir}/{index_name}/vector_index.faiss
        {index_dir}/{index_name}/metadata.json

    如果未提供 index_name，则使用配置中的 indexing.index_name；
    若配置也没有，则回退到旧的 indexing.index_path / metadata_path。
    """
    indexing_cfg = config.get("indexing", {})
    name = index_name or indexing_cfg.get("index_name")

    if name:
        index_dir = resolve_path(indexing_cfg.get("index_dir", "outputs/indexes"))
        index_path = index_dir / name / "vector_index.faiss"
        metadata_path = index_dir / name / "metadata.json"
    else:
        index_path = get_path(config, "indexing.index_path")
        metadata_path = get_path(config, "indexing.metadata_path")

    return index_path, metadata_path


def run_index_pipeline(
    config: Dict,
    embedding_model: Optional[str] = None,
    index_name: Optional[str] = None,
    gpu_id: Optional[int] = None,
) -> None:
    """端到端索引流程。

    步骤：
        1. 按配置采样加载 KG parquet。
        2. 构建 CSR 图并保存。
        3. 对 chunk_text 生成向量，构建 FAISS 索引并保存。

    Args:
        config: 配置字典。
        embedding_model: 覆盖配置中的嵌入模型名称。
        index_name: 覆盖配置中的索引名称，用于多索引隔离。
        gpu_id: 覆盖配置中的 GPU 设备号。
    """
    total_start = time.time()

    # 1. 加载 KG 数据
    t0 = time.time()
    kg_dir = get_path(config, "data.kg_dir")
    sampling_cfg = config.get("sampling", {})
    df = load_kg_sample(
        kg_dir=str(kg_dir),
        rows_per_file=sampling_cfg.get("kg_rows_per_file", 5000),
    )
    print(f"[IndexPipeline] Loaded {len(df):,} triplets in {time.time() - t0:.2f}s")

    # 2. 构建图
    t0 = time.time()
    kg_cfg = config.get("kg", {})
    backend = create_backend_from_config(kg_cfg)
    store = KGStore(backend=backend)
    build_kg_from_df(df, store)
    store.finalize()
    print(f"[IndexPipeline] Graph built in {time.time() - t0:.2f}s")
    print(f"[IndexPipeline] Graph stats: {store.stats()}")

    if kg_cfg.get("save_graph", True):
        t0 = time.time()
        graph_path = get_path(config, "kg.graph_path")
        store.save(str(graph_path))
        print(f"[IndexPipeline] Graph saved to {graph_path} in {time.time() - t0:.2f}s")

    # 3. 构建向量索引
    indexing_cfg = config.get("indexing", {})
    model_name = embedding_model or indexing_cfg.get(
        "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
    )
    effective_gpu_id = gpu_id if gpu_id is not None else indexing_cfg.get("gpu_id", 0)
    device = indexing_cfg.get("device", "cpu")
    if device.startswith("cuda") and gpu_id is not None:
        device = f"cuda:{gpu_id}"

    t0 = time.time()
    embedder = Embedder(
        model_name=model_name,
        device=device,
        backend=indexing_cfg.get("backend", "sentence-transformers"),
        gpu_memory_utilization=indexing_cfg.get("gpu_memory_utilization", 0.8),
        max_model_len=indexing_cfg.get("max_model_len"),
        mrl_dim=indexing_cfg.get("mrl_dim"),
    )
    # 触发模型加载
    _ = embedder.dim
    print(f"[IndexPipeline] Embedder initialized in {time.time() - t0:.2f}s (model={model_name}, device={device}, backend={indexing_cfg.get('backend', 'sentence-transformers')})")

    # 只对有 chunk_text 的行建索引
    df_with_text = df[df["has_context"] == True]
    texts = df_with_text["chunk_text"].tolist()
    # FAISS metadata 只保留定位信息，chunk_text 统一从图边属性读取
    metadata = df_with_text[
        ["entity", "relationship", "target", "source_file", "page_id", "year", "ticker"]
    ].to_dict("records")

    t0 = time.time()
    print(f"[IndexPipeline] Encoding {len(texts):,} chunk texts...")
    vectors = embedder.encode(
        texts,
        batch_size=indexing_cfg.get("batch_size", 256),
        show_progress_bar=True,
    )
    print(f"[IndexPipeline] Encoding finished in {time.time() - t0:.2f}s")

    t0 = time.time()
    index = VectorIndex(
        dim=embedder.dim,
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=effective_gpu_id,
    )
    index.add(vectors, metadata)

    index_path, metadata_path = _resolve_index_paths(config, index_name)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(index_path), str(metadata_path))
    print(f"[IndexPipeline] Vector index saved in {time.time() - t0:.2f}s")
    print(f"[IndexPipeline] Vector index saved to {index_path}")
    print(f"[IndexPipeline] Metadata saved to {metadata_path}")
    print(f"[IndexPipeline] Total time: {time.time() - total_start:.2f}s")
