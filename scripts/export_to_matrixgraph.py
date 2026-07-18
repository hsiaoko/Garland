"""把项目内部 CSR 图导出为 MatrixGraph 可读格式。

用法：
    PYTHONPATH=src python scripts/export_to_matrixgraph.py \
        --input outputs/kg_graph_csr.pkl \
        --output outputs/matrixgraph_export

说明：
- 输入可以是 ``CSRBackend.save()`` 保存的 pickle 文件，也可以是
  ``ImmutableCSR.write()`` 写出的 MatrixGraph CSR 目录。
- 输出目录包含 ``meta.yaml``、``graphs/0.bin``、``label/0.bin``，
  可直接被 ``graphrag_wcc_exec`` / ``graphrag_pagerank_exec`` 读取。
"""
import argparse
import sys
from pathlib import Path

from graphrag.kg.matrixgraph_runner import MatrixGraphRunner, load_csr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an internal CSR graph to MatrixGraph format."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input: CSRBackend pickle or MatrixGraph CSR directory.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output MatrixGraph CSR directory.",
    )
    args = parser.parse_args()

    csr = load_csr(args.input)
    print("CSR stats:", csr.stats())

    runner = MatrixGraphRunner()
    out = runner.export_csr(csr, args.output)
    print(f"Exported to: {out}")
    print(f"  meta.yaml: {out / 'meta.yaml'}")
    print(f"  graphs/0.bin: {out / 'graphs' / '0.bin'}")
    print(f"  label/0.bin: {out / 'label' / '0.bin'}")


if __name__ == "__main__":
    main()
