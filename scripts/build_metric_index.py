#!/usr/bin/env python
"""全量构建指标表：chunks.parquet -> metrics.parquet（规则版指标抽取）。

用法：
    PYTHONPATH=src python scripts/build_metric_index.py \
        --chunks outputs/indexes/bge-m3-chunks-1024/chunks.parquet \
        --output outputs/indexes/metrics.parquet

冒烟：--limit 5000 只处理前 5000 个 chunk。
"""
import argparse
import time
from multiprocessing import Pool

import pandas as pd

from graphrag.metrics import extract_from_chunk
from graphrag.metrics.extractor import detect_scale

_BATCH = 20000  # 每批 chunk 数（也是多进程任务粒度）


def _scale_probe(rows):
    """第一遍：统计每个 chunk 的量级声明，供申报级多数投票。"""
    out = []
    for row in rows:
        s = detect_scale(row.get("chunk_text") or "")
        if s:
            out.append((row.get("source_file"), s))
    return out


def _worker(args):
    rows, filing_scale = args
    out = []
    for row in rows:
        out.extend(extract_from_chunk(
            row, default_scale=filing_scale.get(row.get("source_file"))))
    return out


def main():
    parser = argparse.ArgumentParser(description="Build metric table from chunks")
    parser.add_argument("--chunks", default="outputs/indexes/bge-m3-chunks-1024/chunks.parquet")
    parser.add_argument("--output", default="outputs/indexes/metrics.parquet")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 个 chunk（冒烟用）")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    df = pd.read_parquet(args.chunks)
    if args.limit:
        df = df.head(args.limit)
    print(f"[metrics] {len(df)} chunks loaded in {time.time() - t0:.1f}s", flush=True)

    cols = ["ticker", "year", "source_file", "page_id", "chunk_id", "chunk_text"]
    batches = [
        df.iloc[i : i + _BATCH][cols].to_dict("records")
        for i in range(0, len(df), _BATCH)
    ]

    # 第一遍：申报级量级声明多数投票（10-K 各表通常同一声明，
    # 单个 chunk 没提到时继承，避免表格裸数字不换算）
    from collections import Counter, defaultdict
    votes = defaultdict(Counter)
    with Pool(processes=args.workers) as pool:
        for out in pool.imap(_scale_probe, batches):
            for source_file, s in out:
                votes[source_file][s] += 1
    filing_scale = {f: c.most_common(1)[0][0] for f, c in votes.items()}
    print(f"[metrics] filing scales: {len(filing_scale)} filings "
          f"({time.time() - t0:.0f}s)", flush=True)

    records = []
    with Pool(processes=args.workers) as pool:
        tasks = [(b, filing_scale) for b in batches]
        for i, out in enumerate(pool.imap(_worker, tasks)):
            records.extend(out)
            done = min((i + 1) * _BATCH, len(df))
            print(f"[metrics] {done}/{len(df)} chunks -> {len(records)} records "
                  f"({time.time() - t0:.0f}s)", flush=True)

    metrics = pd.DataFrame.from_records(records)
    metrics.to_parquet(args.output, index=False)
    print(f"[metrics] wrote {len(metrics)} records -> {args.output} "
          f"in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
