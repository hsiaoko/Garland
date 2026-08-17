"""按 chunk 去重构建向量索引。

背景：KG parquet 有 17.2M 行（边级），但 unique chunk 只有 ~1.4M。
边级索引既浪费（同一 chunk 重复嵌入 ~12 次），又让 top-k 被重复向量挤占。
本脚本按 (source_file, page_id, chunk_id) 去重后建 chunk 级索引。

产出（outputs/indexes/<index-name>/）：
  - vector_index.faiss : chunk 向量索引
  - metadata.json      : 每条 chunk 的定位信息（含 chunk_row 指向 chunks.parquet 行号）
  - chunks.parquet     : chunk 全文（chunk_text 不进 metadata.json，减小体积）
"""
import argparse
import glob
import json
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.pipeline.index_pipeline import _resolve_index_paths
from graphrag.utils.config import load_config

CHUNK_KEY_COLS = ["source_file", "page_id", "chunk_id"]
META_COLS = ["source_file", "page_id", "chunk_id", "ticker", "year"]


def extract_unique_chunks(kg_glob: str) -> pd.DataFrame:
    """从 KG parquet 提取去重后的 chunk 表。"""
    files = sorted(glob.glob(kg_glob))
    print(f"[ChunkIndex] scanning {len(files)} parquet files...")
    t0 = time.time()
    frames = []
    for i, fp in enumerate(files, 1):
        table = pq.read_table(
            fp,
            columns=CHUNK_KEY_COLS + ["chunk_text", "ticker", "year", "has_context"],
        )
        df = table.to_pandas()
        df = df[df["has_context"] == True]
        frames.append(df[CHUNK_KEY_COLS + ["chunk_text", "ticker", "year"]])
        if i % 20 == 0:
            print(f"[ChunkIndex] scanned {i}/{len(files)} files")
    chunks = pd.concat(frames, ignore_index=True)
    chunks = chunks.drop_duplicates(subset=CHUNK_KEY_COLS, keep="first")
    chunks = chunks.reset_index(drop=True)
    print(f"[ChunkIndex] {len(chunks):,} unique chunks extracted in {time.time() - t0:.1f}s")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated chunk-level vector index.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--index-name", required=True)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--chunks-parquet", default=None,
                        help="复用已提取的 chunks.parquet，跳过 parquet 扫描")
    parser.add_argument("--mrl-dim", type=int, default=None,
                        help="MRL 截取维度；0 表示不截取（用模型全维度）")
    args = parser.parse_args()

    total_start = time.time()
    config = load_config(args.config)
    indexing_cfg = config.get("indexing", {})

    index_path, metadata_path = _resolve_index_paths(config, args.index_name)
    chunks_path = Path(args.chunks_parquet) if args.chunks_parquet else (
        index_path.parent / "chunks.parquet"
    )

    # 1. 提取 / 加载 unique chunks
    if chunks_path.exists() and args.chunks_parquet:
        chunks = pd.read_parquet(chunks_path)
        print(f"[ChunkIndex] loaded {len(chunks):,} chunks from {chunks_path}")
    else:
        kg_glob = str(Path("data/FinReflectKG/data") / "*.parquet")
        chunks = extract_unique_chunks(kg_glob)
        chunks_path.parent.mkdir(parents=True, exist_ok=True)
        chunks.to_parquet(chunks_path, index=False)
        print(f"[ChunkIndex] chunks saved to {chunks_path}")

    # 2. 初始化 embedder
    model_name = args.embedding_model or indexing_cfg.get("embedding_model")
    mrl_dim = indexing_cfg.get("mrl_dim")
    if args.mrl_dim is not None:
        mrl_dim = args.mrl_dim if args.mrl_dim > 0 else None
    t0 = time.time()
    embedder = Embedder(
        model_name=model_name,
        device=indexing_cfg.get("device", "cpu"),
        backend=indexing_cfg.get("backend", "sentence-transformers"),
        gpu_memory_utilization=indexing_cfg.get("gpu_memory_utilization", 0.8),
        max_model_len=indexing_cfg.get("max_model_len"),
        mrl_dim=mrl_dim,
    )
    _ = embedder.dim
    print(f"[ChunkIndex] Embedder ready in {time.time() - t0:.1f}s "
          f"(model={model_name}, dim={embedder.dim})")

    # 3. 嵌入
    texts = chunks["chunk_text"].tolist()
    t0 = time.time()
    print(f"[ChunkIndex] Encoding {len(texts):,} chunks...")
    vectors = embedder.encode(
        texts,
        batch_size=indexing_cfg.get("batch_size", 256),
        show_progress_bar=True,
    )
    print(f"[ChunkIndex] Encoding done in {time.time() - t0:.1f}s")

    # 4. 建索引（metadata 含 chunk_row，便于回查 chunks.parquet 取全文）
    metadata = chunks[META_COLS].to_dict("records")
    for i, m in enumerate(metadata):
        m["chunk_row"] = i
        if isinstance(m.get("year"), (pd.Timestamp,)):
            m["year"] = m["year"].isoformat()
        elif m.get("year") is not None:
            m["year"] = int(m["year"]) if pd.notna(m["year"]) else None

    index = VectorIndex(
        dim=embedder.dim,
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )
    index.add(vectors, metadata)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(str(index_path), str(metadata_path))
    print(f"[ChunkIndex] Index saved to {index_path}")
    print(f"[ChunkIndex] Metadata saved to {metadata_path}")
    print(f"[ChunkIndex] Total time: {time.time() - total_start:.1f}s")


if __name__ == "__main__":
    main()
