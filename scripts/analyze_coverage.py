"""分析 QA 问题的知识覆盖情况：检查哪些问题能在图谱和索引中找到答案。"""
import json
from pathlib import Path
from typing import Any, Dict, List

from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.retrieval.entity_linker import EntityLinker
from graphrag.retrieval.graph_entity_search import GraphEntitySearcher
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, load_config


def analyze_question(
    question: str,
    entity_linker: EntityLinker,
    graph_searcher: GraphEntitySearcher,
) -> Dict[str, Any]:
    """分析单个问题的知识覆盖情况。"""
    # 1. 实体链接
    nodes = entity_linker.link(question)

    # 2. 检查节点是否存在
    existing_nodes = []
    missing_nodes = []
    for node in nodes:
        if graph_searcher.store.has_node(node):
            existing_nodes.append(node)
        else:
            missing_nodes.append(node)

    # 3. 如果所有节点都存在，检查是否有相关三元组
    triplet_count = 0
    if existing_nodes and not missing_nodes:
        triplets = graph_searcher.search(
            seed_nodes=existing_nodes,
            required_nodes=existing_nodes,
            depth=1,
            max_results=10,
        )
        triplet_count = len(triplets)

    # 4. 判断覆盖级别
    if not nodes:
        coverage = "no_entities"
    elif missing_nodes:
        coverage = "missing_nodes"
    elif triplet_count > 0:
        coverage = "covered"
    else:
        coverage = "no_triplets"

    return {
        "question": question,
        "linked_nodes": nodes,
        "existing_nodes": existing_nodes,
        "missing_nodes": missing_nodes,
        "triplet_count": triplet_count,
        "coverage": coverage,
    }


def main() -> None:
    config = load_config(None)
    kg_cfg = config.get("kg", {})
    backend = create_backend_from_config(kg_cfg)
    store = KGStore(backend=backend)
    store.load(str(get_path(config, "kg.graph_path")))

    entity_linker = EntityLinker(store)
    graph_searcher = GraphEntitySearcher(store)

    # 加载 QA 数据
    qa_data = load_qa(str(get_path(config, "data.qa_path")))
    questions = list_questions(qa_data)
    print(f"Total questions: {len(questions)}")

    # 分析每个问题
    results = []
    for i, q in enumerate(questions, 1):
        question_text = q.get("question", "")
        result = analyze_question(question_text, entity_linker, graph_searcher)
        result["question_id"] = q.get("question_id")
        result["gold_answer"] = q.get("answer", "")
        results.append(result)

        if i % 100 == 0:
            print(f"Processed {i}/{len(questions)}...")

    # 统计
    coverage_stats = {}
    for r in results:
        cov = r["coverage"]
        coverage_stats[cov] = coverage_stats.get(cov, 0) + 1

    print("\n=== Coverage Statistics ===")
    for cov, count in sorted(coverage_stats.items()):
        pct = count / len(results) * 100
        print(f"{cov}: {count} ({pct:.1f}%)")

    # 保存结果
    output_path = Path("outputs/coverage_analysis.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_questions": len(results),
                "coverage_stats": coverage_stats,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nResults saved to {output_path}")

    # 打印一些例子
    print("\n=== Covered Examples ===")
    covered = [r for r in results if r["coverage"] == "covered"]
    for r in covered[:3]:
        print(f"Q: {r['question'][:80]}...")
        print(f"  nodes: {r['linked_nodes']}, triplets: {r['triplet_count']}")

    print("\n=== Missing Nodes Examples ===")
    missing = [r for r in results if r["coverage"] == "missing_nodes"]
    for r in missing[:3]:
        print(f"Q: {r['question'][:80]}...")
        print(f"  missing: {r['missing_nodes']}")


if __name__ == "__main__":
    main()
