"""调用 MatrixGraph GraphRAG expand 算子，输出扩展得到的三元组。

用法：
    PYTHONPATH=src python scripts/run_matrixgraph_expand.py \
        --csr outputs/kg_graph_csr.pkl \
        --seeds "net income" "director" \
        --k 2 \
        --max-degree 10 \
        --output outputs/matrixgraph_expand.json

输出 JSON 中每条记录包含 entity、relationship、target、chunk_text 等字段，
以及 ``edge_index``（CSR outgoing_edges 数组中的下标）。
"""
import argparse
import json
import sys
from pathlib import Path

from graphrag.kg.matrixgraph_runner import MatrixGraphRunner, load_csr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MatrixGraph GraphRAG k-hop expansion."
    )
    parser.add_argument(
        "--csr",
        required=True,
        help="Input CSRBackend pickle or MatrixGraph CSR directory.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        required=True,
        help="Seed entity names.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=2,
        help="Maximum hop depth.",
    )
    parser.add_argument(
        "--max-degree",
        type=int,
        default=10,
        help="Max outgoing edges per vertex per hop (0 = unlimited).",
    )
    parser.add_argument(
        "--output",
        default="outputs/matrixgraph_expand.json",
        help="Output JSON file.",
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

    # 加载 name_to_id/id_to_name 映射（CSRBackend pickle 里才有）
    import pickle

    name_to_id = {}
    id_to_name = {}
    p = Path(args.csr)
    if p.is_file():
        with open(p, "rb") as f:
            state = pickle.load(f)
        if isinstance(state, dict):
            name_to_id = state.get("name_to_id", {})
            id_to_name = state.get("id_to_name", {})

    if not name_to_id:
        print(
            "Warning: no name_to_id mapping found; seeds must be local integer ids.",
            file=sys.stderr,
        )

    result = runner.expand_from_entities(
        csr, args.seeds, name_to_id, k=args.k, max_degree=args.max_degree
    )
    edge_indices = result["edge_indices"].astype(int)
    print(
        f"Expanded {len(edge_indices)} edges from {len(args.seeds)} seeds "
        f"(reached {result['num_vertices_reached']} vertices)."
    )

    # 如果 pickle 里有 edge_attributes，就把边 index 映射回完整字段
    records = []
    edge_attributes = state.get("edge_attributes") if isinstance(state, dict) else None
    if edge_attributes is not None:
        from graphrag.kg.formats.attributes import ValueType

        def get_value(name, eidx):
            attr = edge_attributes.get_attribute(name)
            if attr is None:
                return None
            vt = attr.value_type
            if vt == ValueType.kString:
                return edge_attributes.get_string(name, eidx)
            if vt == ValueType.kInt:
                return int(edge_attributes.get_int(name, eidx))
            if vt == ValueType.kFloat64:
                return float(edge_attributes.get_float(name, eidx))
            if vt == ValueType.kBool:
                return bool(edge_attributes.get_bool(name, eidx))
            return edge_attributes.get_list(name, eidx)

        for eidx in edge_indices:
            record = {"edge_index": int(eidx)}
            for name in edge_attributes.list_attributes():
                record[name] = get_value(name, eidx)
            records.append(record)
    else:
        records = [{"edge_index": int(eidx)} for eidx in edge_indices]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_seeds": len(args.seeds),
                "k": args.k,
                "max_degree": args.max_degree,
                "num_edges_expanded": len(edge_indices),
                "num_vertices_reached": result["num_vertices_reached"],
                "triplets": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Results written to: {out_path}")


if __name__ == "__main__":
    main()
