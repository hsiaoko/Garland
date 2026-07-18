"""索引流程：从原始数据构建图和向量索引。"""
import time
from typing import Dict

from graphrag.data.kg_loader import load_kg_sample
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.builder import build_kg_from_df
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path


def run_index_pipeline(config: Dict) -> None:
    """端到端索引流程。

    步骤：
        1. 按配置采样加载 KG parquet。
        2. 构建 CSR 图并保存。
        3. 对 chunk_text 生成向量，构建 FAISS 索引并保存。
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
    t0 = time.time()
    embedder = Embedder(
        model_name=indexing_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        device=indexing_cfg.get("device", "cpu"),
    )
    # 触发模型加载
    _ = embedder.dim
    print(f"[IndexPipeline] Embedder initialized in {time.time() - t0:.2f}s")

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
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )
    index.add(vectors, metadata)

    index_path = get_path(config, "indexing.index_path")
    metadata_path = get_path(config, "indexing.metadata_path")
    index.save(str(index_path), str(metadata_path))
    print(f"[IndexPipeline] Vector index saved in {time.time() - t0:.2f}s")
    print(f"[IndexPipeline] Vector index saved to {index_path}")
    print(f"[IndexPipeline] Metadata saved to {metadata_path}")
    print(f"[IndexPipeline] Total time: {time.time() - total_start:.2f}s")
