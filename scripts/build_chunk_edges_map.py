"""构建 chunk → 边端点映射表。

向量检索返回的是 chunk（source_file, page_id, chunk_id），
图扩展需要实体种子。本脚本扫描 KG parquet，建立
    {(source_file, page_id, chunk_id): [(entity, target), ...]}
的映射并保存为 pickle，供混合检索时从 chunk 反查种子实体。
"""
import glob
import pickle
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

OUTPUT = Path("outputs/chunk_edges_map.pkl")


def main() -> None:
    files = sorted(glob.glob("data/FinReflectKG/data/*.parquet"))
    print(f"scanning {len(files)} parquet files...")
    t0 = time.time()

    chunk_edges = defaultdict(list)
    n_rows = 0
    for i, fp in enumerate(files, 1):
        table = pq.read_table(
            fp,
            columns=["source_file", "page_id", "chunk_id", "entity", "target", "has_context"],
        )
        df = table.to_pandas()
        df = df[df["has_context"] == True]
        for row in df.itertuples(index=False):
            key = (row.source_file, row.page_id, row.chunk_id)
            chunk_edges[key].append((row.entity, row.target))
        n_rows += len(df)
        if i % 20 == 0:
            print(f"  {i}/{len(files)} files, {len(chunk_edges):,} chunks")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "wb") as f:
        pickle.dump(dict(chunk_edges), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"{len(chunk_edges):,} chunk keys, {n_rows:,} edges, "
          f"saved to {OUTPUT} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
