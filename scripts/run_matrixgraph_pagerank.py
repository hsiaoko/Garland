"""调用 MatrixGraph PageRank 并输出 top-k 实体。

用法：
    PYTHONPATH=src python scripts/run_matrixgraph_pagerank.py \
        --csr outputs/kg_graph_csr.pkl \
        --output outputs/matrixgraph_pagerank.json \
        --top-k 20 \
        --max-iter 100
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from graphrag.kg.matrixgraph_runner import MatrixGraphRunner, load_csr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MatrixGraph PageRank on a CSR graph."
    )
    parser.add_argument(
        "--csr",
        required=True,
        help="Input CSRBackend pickle or MatrixGraph CSR directory.",
    )
    parser.add_argument(
        "--output",
        default="outputs/matrixgraph_pagerank.json",
        help="Output JSON file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of top entities to return.",
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=0.85,
        help="PageRank damping factor.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-6,
        help="Convergence threshold.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Maximum iterations.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds for the MatrixGraph binary.",
    )
    args = parser.parse_args()

    csr = load_csr(args.csr)
    print("CSR stats:", csr.stats())

    runner = MatrixGraphRunner()
    if not runner.is_available():
        print(
            "Error: MatrixGraph binaries not found. "
            "Run: python scripts/build_matrixgraph.py",
            file=sys.stderr,
        )
        sys.exit(1)

    result = runner.run_pagerank(
        csr,
        damping=args.damping,
        epsilon=args.epsilon,
        max_iter=args.max_iter,
        timeout=args.timeout,
    )
    scores = result["scores"]
    top_idx = np.argsort(-scores)[: args.top_k]

    output = {
        "sum_scores": float(result["sum_scores"]),
        "max_score": float(result["max_score"]),
        "top_k": [
            {
                "local_id": int(i),
                "global_id": int(csr.local_id_to_global_id(int(i))),
                "score": float(scores[i]),
            }
            for i in top_idx
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
