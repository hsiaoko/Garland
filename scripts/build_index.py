"""构建图索引和向量索引。"""
import argparse

from graphrag.pipeline.index_pipeline import run_index_pipeline
from graphrag.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Build KG graph and vector index.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    print("Starting index pipeline...")
    run_index_pipeline(config)
    print("Index pipeline finished.")


if __name__ == "__main__":
    main()
