"""调用 MatrixGraph WCC 并输出每个实体的连通分量 ID。

用法：
    PYTHONPATH=src python scripts/run_matrixgraph_wcc.py \
        --csr outputs/kg_graph_csr.pkl \
        --output outputs/matrixgraph_wcc.json

说明：
- 需要事先编译 third_party/MatrixGraph 并生成 graphrag_wcc_exec。
- 可使用 ``python scripts/build_matrixgraph.py`` 完成编译。
"""
import argparse
import json
import sys
from pathlib import Path

from graphrag.kg.matrixgraph_runner import MatrixGraphRunner, load_csr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MatrixGraph WCC on a CSR graph."
    )
    parser.add_argument(
        "--csr",
        required=True,
        help="Input CSRBackend pickle or MatrixGraph CSR directory.",
    )
    parser.add_argument(
        "--output",
        default="outputs/matrixgraph_wcc.json",
        help="Output JSON file mapping entity name to component id.",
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

    result = runner.run_wcc(csr, timeout=args.timeout)
    labels = result["labels"]
    num_components = result["num_components"]
    print(f"Found {num_components} weakly connected components.")

    output = {
        "num_components": num_components,
        "components": [
            {
                "local_id": int(lid),
                "global_id": int(csr.local_id_to_global_id(int(lid))),
                "component_id": int(labels[lid]),
            }
            for lid in range(csr.num_vertices)
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
