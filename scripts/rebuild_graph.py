"""全量重建知识图谱（不走向量索引）。

背景：outputs/kg_graph_csr.pkl 此前按 sampling.kg_rows_per_file=100000
采样构建（10.3M/17.5M 三元组，58.8%），Robbins-Cisco 等人事关系边
落在被丢弃的部分。本脚本按 rows_per_file=0 全量加载 103 个 parquet
（17,513,372 三元组）重建 CSR 图。

用法：
    PYTHONPATH=src python scripts/rebuild_graph.py
    PYTHONPATH=src python scripts/rebuild_graph.py --rows-per-file 100000  # 采样
"""
import argparse
import pickle
import time

from graphrag.data.kg_loader import load_kg_sample
from graphrag.kg.builder import build_kg_from_df
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild KG graph (full by default).")
    parser.add_argument("--config", default=None)
    parser.add_argument("--rows-per-file", type=int, default=0,
                        help="每个 parquet 最多读取行数，0=全量（默认）")
    parser.add_argument("--output", default=None,
                        help="输出路径（默认 kg.graph_path）")
    args = parser.parse_args()

    config = load_config(args.config)
    kg_dir = get_path(config, "data.kg_dir")
    out = args.output or str(get_path(config, "kg.graph_path"))

    t0 = time.time()
    df = load_kg_sample(str(kg_dir), rows_per_file=args.rows_per_file)
    print(f"[rebuild] loaded {len(df):,} triplets in {time.time() - t0:.1f}s",
          flush=True)

    t0 = time.time()
    backend = create_backend_from_config(config.get("kg", {}))
    store = KGStore(backend=backend)
    build_kg_from_df(df, store)
    print(f"[rebuild] triplets buffered in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    store.finalize()
    print(f"[rebuild] finalized in {time.time() - t0:.1f}s "
          f"stats={store.stats()}", flush=True)

    t0 = time.time()
    store.save(out)
    print(f"[rebuild] saved to {out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
