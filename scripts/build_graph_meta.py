"""Build outputs/graph_meta.json — dataset-level statistics for the UI's
"Graph Overview" panel (Neo4j apoc.meta.stats-style: node/edge counts,
label & relationship-type distributions, property keys).

Scans the FinReflectKG source triples (only the light categorical columns),
plus the CSR binary metadata (meta.yaml) and the chunk index metadata.

Run from the repo root:

    python scripts/build_graph_meta.py

Output shape (consumed by frontend/server.py GET /api/graph/meta):

    {
      "num_vertices": int, "num_edges": int,          # from CSR meta.yaml
      "num_triplets": int,                            # source rows scanned
      "entity_types":   {"PERSON": n, ...},
      "target_types":   {"METRIC": n, ...},
      "relationships":  {"discloses": n, ...},
      "extraction_types": {...},
      "tickers":  ["AAPL", ...],
      "years":    [2014, ...],
      "num_source_files": int,
      "num_chunks": int | null,                       # from chunk index
      "property_keys": [...]                          # triplet attributes
    }
"""

from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TRIPLE_FILES = sorted(glob.glob(str(REPO_ROOT / "data" / "FinReflectKG" / "data" / "*.parquet")))
CSR_META = REPO_ROOT / "outputs" / "matrixgraph_full_csr" / "meta.yaml"
CHUNK_META = REPO_ROOT / "outputs" / "indexes" / "bge-m3-chunks" / "metadata.json"
OUT = REPO_ROOT / "outputs" / "graph_meta.json"
# 全量 motif 索引（meta graph）：推理管线的 schema 路由用，
# 与 graph_meta.json（前端概览，只留 top-200）分开存
SCHEMA_OUT = REPO_ROOT / "outputs" / "graph_schema.json"

COLUMNS = ["entity_type", "relationship", "target_type", "extraction_type",
           "ticker", "year", "source_file"]

# 类型化 motif（(entity_type)-[:relationship]->(target_type) 共现）保留条数
TOP_MOTIFS = 200


def main() -> None:
    counters = {c: Counter() for c in COLUMNS}
    motif_counter: Counter = Counter()  # (entity_type, relationship, target_type)
    num_triplets = 0

    for i, path in enumerate(TRIPLE_FILES, 1):
        table = pq.read_table(path, columns=COLUMNS)
        num_triplets += table.num_rows
        for c in COLUMNS:
            counters[c].update(v for v in table.column(c).to_pylist() if v is not None)
        # motif 共现：三者都在场的行才计数
        cols = [table.column(c).to_pylist() for c in ("entity_type", "relationship", "target_type")]
        motif_counter.update(
            (et, rel, tt) for et, rel, tt in zip(*cols)
            if et is not None and rel is not None and tt is not None
        )
        if i % 20 == 0 or i == len(TRIPLE_FILES):
            print(f"[{i}/{len(TRIPLE_FILES)}] rows so far: {num_triplets:,}", flush=True)

    meta = {}
    if CSR_META.exists():
        with CSR_META.open() as f:
            csr = yaml.safe_load(f)["GraphMetadata"]
        # CSR stores both directions; undirected edge count = outgoing of subgraph 0
        directed = csr["subgraphs"][0]["num_outgoing_edges"] if csr.get("subgraphs") else csr["num_edges"] // 2
        meta = {
            "num_vertices": csr["num_vertices"],
            "num_edges": directed,
            "num_directed_edge_slots": csr["num_edges"],
        }

    num_chunks = None
    if CHUNK_META.exists():
        with CHUNK_META.open() as f:
            num_chunks = len(json.load(f))

    meta.update(
        num_triplets=num_triplets,
        entity_types=dict(counters["entity_type"].most_common()),
        target_types=dict(counters["target_type"].most_common()),
        relationships=dict(counters["relationship"].most_common()),
        extraction_types=dict(counters["extraction_type"].most_common()),
        tickers=sorted(counters["ticker"]),
        years=sorted(counters["year"]),
        num_source_files=len(counters["source_file"]),
        num_chunks=num_chunks,
        motifs=[
            {"entity_type": et, "relationship": rel, "target_type": tt, "count": n}
            for (et, rel, tt), n in motif_counter.most_common(TOP_MOTIFS)
        ],
        property_keys=[
            "entity", "entity_type", "relationship", "target", "target_type",
            "start_date", "end_date", "ticker", "year",
            "source_file", "page_id", "chunk_id", "chunk_text",
        ],
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {OUT}: {meta.get('num_vertices')} vertices, "
          f"{meta.get('num_edges')} edges, {len(meta['relationships'])} relationship types")

    # 全量 (entity_type, relationship, target_type) 计数索引——meta graph。
    # Ind 的类型路径菜单（哪些类型之间有哪些关系、哪条链是死胡同）和
    # Ver 的 schema 可行性判断都从这里来；只截 count>=2 的长尾单行噪声
    # （count=1 多为抽取错误，且零/非零判别靠关系级词表兜底）
    full_motifs = [
        [et, rel, tt, n] for (et, rel, tt), n in motif_counter.most_common()
        if n >= 2
    ]
    with SCHEMA_OUT.open("w") as f:
        json.dump({"motifs": full_motifs}, f, separators=(",", ":"))
    print(f"wrote {SCHEMA_OUT}: {len(full_motifs):,} typed motifs (count>=2)")


if __name__ == "__main__":
    main()
