"""离线构建行动事件表（处方型查询的行动集数据源）。

扫 FinReflectKG 全量 parquet，把"行动性"关系（增持/减持/收购/剥离/回购/
重组/扩债/还债/裁员/扩产……）的边抽取为 (ticker, year, relationship, target)
事件：同一家公司同一年同一关系同一对象的多次披露折叠为一个事件（记 n_chunks）。

输出：outputs/indexes/action_events.parquet
    列：ticker, year, relationship, target, n_chunks, sample_text, source_file

用法：
    PYTHONPATH=src python scripts/build_action_events.py
"""
import re
from pathlib import Path

import pandas as pd

# 行动性关系：全词匹配（ anchored ），只保留"公司作为主体做出的动作"。
# 排除 discloses/subject_to 等披露/状态类，排除 bare "issue"（歧义大）；
# 排除 bare increase/decrease——那是业绩变动的披露（结果），不是可执行杠杆。
ACTION_REL = re.compile(
    r"^(reduces?|reduction|cuts?|invests_in|invests|acquires?"
    r"|sells?(_to|_through)?|divests?|disposes?|repurchases?|buybacks?"
    r"|restructures?|expands?(_in)?|consolidates?|hedges?|borrows?(_from)?"
    r"|repays?|prepays?|prepayment|paydown"
    r"|issues_(debt|bonds|notes|financial_instrument)|refinances?"
    r"|terminates?|launch(es)?|closes?|writes_(down|off)|impairs?"
    r"|layoffs?|hires?|raises?|lowers?|spin_offs?|merges?|settles?"
    r"|outsources?|buy)$")

SRC_DIR = Path("data/FinReflectKG/data")
OUT = Path("outputs/indexes/action_events.parquet")
COLS = ["relationship", "ticker", "year", "target", "chunk_text", "source_file"]

# 纯金额/数字不是行动对象（如 "$ 500 million"），过滤
_JUNK_TARGET = re.compile(r"^\s*\$?\s*[\d,.]+\s*(million|billion|thousand|%)?\s*$",
                          re.I)


def main() -> None:
    files = sorted(SRC_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet under {SRC_DIR}")
    parts = []
    for i, f in enumerate(files, 1):
        df = pd.read_parquet(f, columns=COLS)
        rel = df["relationship"].astype(str)
        df = df[rel.str.match(ACTION_REL)]
        tgt = df["target"].astype(str)
        df = df[(tgt.str.len() >= 4) & ~tgt.str.match(_JUNK_TARGET)]
        if not df.empty:
            parts.append(df)
        if i % 20 == 0 or i == len(files):
            print(f"[build_action_events] {i}/{len(files)} shards, "
                  f"kept {sum(len(p) for p in parts)} rows", flush=True)
    all_df = pd.concat(parts, ignore_index=True)
    all_df["year"] = pd.to_numeric(all_df["year"], errors="coerce")
    all_df = all_df.dropna(subset=["year", "ticker"])
    all_df["year"] = all_df["year"].astype(int)
    # 折叠同 (ticker, year, rel, target) 的重复披露为一个事件
    events = (
        all_df.groupby(["ticker", "year", "relationship", "target"], as_index=False)
        .agg(n_chunks=("chunk_text", "size"),
             sample_text=("chunk_text", "first"),
             source_file=("source_file", "first"))
    )
    events["sample_text"] = events["sample_text"].astype(str).str[:300]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUT, index=False)
    print(f"[build_action_events] {len(all_df)} rows -> {len(events)} events "
          f"({events['ticker'].nunique()} tickers, "
          f"years {events['year'].min()}-{events['year'].max()})")
    print(f"[build_action_events] written to {OUT}")


if __name__ == "__main__":
    main()
