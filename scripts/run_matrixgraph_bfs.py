"""从指定源点运行 MatrixGraph GPU BFS。

用法：
    PYTHONPATH=src python scripts/run_matrixgraph_bfs.py \
        --csr outputs/kg_graph_csr.pkl \
        --source-local-id 580 \
        --max-depth 3 \
        --output outputs/matrixgraph_bfs.json

说明：
- 调用 third_party/MatrixGraph/bin/graphrag_bfs_exec 完成 GPU BFS；
- 结果中的 levels 已按 ``--max-depth`` 截断。
"""
import argparse
import json
from pathlib import Path

from graphrag.kg.matrixgraph_runner import MatrixGraphRunner, load_csr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run BFS from a source vertex (Python CSR fallback)."
    )
    parser.add_argument(
        "--csr",
        required=True,
        help="Input CSRBackend pickle or MatrixGraph CSR directory.",
    )
    parser.add_argument(
        "--source-local-id",
        type=int,
        default=0,
        help="Source vertex local id.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=3,
        help="Maximum BFS depth.",
    )
    parser.add_argument(
        "--output",
        default="outputs/matrixgraph_bfs.json",
        help="Output JSON file.",
    )
    args = parser.parse_args()

    csr = load_csr(args.csr)
    print("CSR stats:", csr.stats())

    runner = MatrixGraphRunner()
    result = runner.run_bfs(
        csr,
        source_local_id=args.source_local_id,
        max_depth=args.max_depth,
    )
    levels = result["levels"]

    output = {
        "source_local_id": args.source_local_id,
        "reached": result["reached"],
        "max_level": result["max_level"],
        "levels": [
            {
                "local_id": int(lid),
                "global_id": int(csr.local_id_to_global_id(int(lid))),
                "level": int(levels[lid]),
            }
            for lid in range(csr.num_vertices)
            if levels[lid] != 0xFFFFFFFF
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
