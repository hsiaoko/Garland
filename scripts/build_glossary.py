#!/usr/bin/env python
"""从指标表构建指标词表（glossary）：每个 ticker 的高频指标名 + 数据年份范围。

用途：Int/Plan 阶段把"申报文件里真实存在的指标写法"喂给 LLM，
让 metric_keywords 直接抄表内名字，而不是凭空起名
（连字符差异、近义词偏差都会导致查不到/查错）。

用法：
    PYTHONPATH=src python scripts/build_glossary.py \
        --metrics outputs/indexes/metrics.parquet --top 100
"""
import argparse
import json
import re
import time

import pandas as pd

# 明显无信息量的行标签（空串/泛词）
_JUNK = {"", "total", "other", "none", "net", "gross", "na", "n/a",
         "yes", "no", "total total", "various"}
# 词表年份过滤窗口（本数据集申报年代；表头错位会产生 19xx/20xx 之外的脏年份）
_YEAR_MIN, _YEAR_MAX = 2006, 2025


def main():
    parser = argparse.ArgumentParser(description="Build metric glossary from metric table")
    parser.add_argument("--metrics", default="outputs/indexes/metrics.parquet")
    parser.add_argument("--top", type=int, default=100, help="每个 ticker 保留的词条数")
    parser.add_argument("--min-count", type=int, default=3, help="词条最少出现次数")
    parser.add_argument("--output", default=None,
                        help="默认 <metrics 同目录>/glossary.json")
    args = parser.parse_args()

    out = args.output
    if out is None:
        from pathlib import Path
        out = str(Path(args.metrics).with_name("glossary.json"))

    t0 = time.time()
    df = pd.read_parquet(args.metrics, columns=["ticker", "metric", "period_year"])
    print(f"[Glossary] loaded {len(df):,} rows in {time.time() - t0:.1f}s", flush=True)

    # 词条过滤：非泛词、含字母、长度 4..60、出现 ≥min-count 次
    metric = df["metric"].astype(str).str.strip()
    ok = metric.str.len().between(4, 60) & metric.str.contains(r"[a-z]", regex=True)
    df = df[ok & ~metric.str.lower().isin(_JUNK)]
    df = df.assign(metric=metric[ok & ~metric.str.lower().isin(_JUNK)].str.lower())

    t1 = time.time()
    counts = df.groupby("ticker")["metric"].value_counts()
    counts = counts[counts >= args.min_count]
    print(f"[Glossary] value_counts done in {time.time() - t1:.1f}s", flush=True)

    # 每个 ticker 的数据年份范围（限合理窗口内）
    years = df[(df["period_year"] >= _YEAR_MIN) & (df["period_year"] <= _YEAR_MAX)]
    year_range = years.groupby("ticker")["period_year"].agg(["min", "max"])

    glossary = {}
    tickers = counts.index.get_level_values(0).unique()
    for tk in tickers:
        terms = counts.loc[tk].sort_values(ascending=False).head(args.top)
        yr = year_range.loc[tk] if tk in year_range.index else None
        glossary[str(tk)] = {
            "years": ([int(yr["min"]), int(yr["max"])]
                      if yr is not None and pd.notna(yr["min"]) else None),
            "terms": {name: int(c) for name, c in terms.items()},
        }

    with open(out, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=1)
    print(f"[Glossary] {len(glossary)} tickers -> {out} "
          f"({time.time() - t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
