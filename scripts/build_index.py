"""构建图索引和向量索引。"""
import argparse

from graphrag.pipeline.index_pipeline import run_index_pipeline
from graphrag.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Build KG graph and vector index.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Override embedding model name, e.g. BAAI/bge-m3 or Qwen/Qwen3-Embedding-0.6B.",
    )
    parser.add_argument(
        "--index-name",
        default=None,
        help="Index name for multi-index isolation, e.g. bge-m3, qwen3-0.6b. "
        "Index files are saved to {index_dir}/{index_name}/.",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=None,
        help="GPU device id for embedding and FAISS. Overrides config.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    print("Starting index pipeline...")
    run_index_pipeline(
        config,
        embedding_model=args.embedding_model,
        index_name=args.index_name,
        gpu_id=args.gpu_id,
    )
    print("Index pipeline finished.")


if __name__ == "__main__":
    main()
