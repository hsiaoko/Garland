#!/usr/bin/env python
"""构建 HippoRAG baseline 的实体→passage 映射（一次性离线）。

HippoRAG 的 PPR 只在实体（phrase）节点上运行；passage 得分 = 该 passage
包含的全部实体的 PPR 分加总。本脚本从三元组 parquet 抽取唯一的
(entity|target, chunk) 对——chunk 用 chunk 向量索引的全局 chunk_row
标识（chunk_id 只在单文件内唯一，须借 metadata.json 映射）。

输出：outputs/indexes/hipporag/entity_passages.parquet，两列：
    entity    图节点名（与 CSR 图节点同名）
    chunk_row chunk 索引全局行号

用法：
    PYTHONPATH=src python scripts/build_hipporag_index.py
"""
import argparse
import glob
import json
import os
import time

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="HippoRAG entity→passage map builder")
    ap.add_argument("--triplets", default="data/FinReflectKG/data",
                    help="三元组 parquet 分片目录")
    ap.add_argument("--chunk-index", default="outputs/indexes/bge-m3-chunks-1024",
                    help="chunk 向量索引目录（取 metadata.json 做 chunk 映射）")
    ap.add_argument("--output", default="outputs/indexes/hipporag/entity_passages.parquet")
    args = ap.parse_args()

    t0 = time.time()
    with open(os.path.join(args.chunk_index, "metadata.json"),
              encoding="utf-8") as f:
        meta = json.load(f)
    key2row = {}
    for m in meta:
        key2row.setdefault((m["source_file"], m["chunk_id"]), m["chunk_row"])
    print(f"[build] {len(key2row)} chunk keys from metadata "
          f"({time.time() - t0:.1f}s)", flush=True)

    shards = sorted(glob.glob(os.path.join(args.triplets, "*.parquet")))
    print(f"[build] {len(shards)} triplet shards", flush=True)
    frames = []
    for i, path in enumerate(shards):
        df = pd.read_parquet(
            path, columns=["entity", "target", "source_file", "chunk_id"])
        key = list(zip(df["source_file"], df["chunk_id"]))
        chunk_row = pd.Series(key).map(key2row)
        ent = pd.concat([df[["entity"]].rename(columns={"entity": "e"}),
                         df[["target"]].rename(columns={"target": "e"})])
        cr = pd.concat([chunk_row, chunk_row])
        part = pd.DataFrame({"entity": ent["e"].values,
                             "chunk_row": cr.values})
        part = part.dropna()
        part["chunk_row"] = part["chunk_row"].astype("int32")
        frames.append(part)
        if (i + 1) % 20 == 0 or i + 1 == len(shards):
            print(f"[build] {i + 1}/{len(shards)} shards, "
                  f"{time.time() - t0:.1f}s", flush=True)

    pairs = pd.concat(frames, ignore_index=True)
    print(f"[build] raw pairs: {len(pairs)}", flush=True)
    pairs = pairs.drop_duplicates()
    print(f"[build] deduped pairs: {len(pairs)} "
          f"({time.time() - t0:.1f}s total)", flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    pairs.to_parquet(args.output, index=False)
    print(f"[build] written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
