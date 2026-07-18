"""调试图扩展：打印向量召回结果和图扩展结果。"""
import argparse
import json

from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.store import KGStore
from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.semantic_search import SemanticSearcher
from graphrag.utils.config import get_path, load_config


def main():
    parser = argparse.ArgumentParser(description="Debug graph expansion.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument(
        "--question",
        default=None,
        help="Question to debug. If not set, use the first QA question.",
    )
    parser.add_argument(
        "--depth", type=int, default=2, help="Graph expansion hop depth."
    )
    parser.add_argument(
        "--max_nodes", type=int, default=100, help="Max nodes to visit in graph expansion."
    )
    parser.add_argument(
        "--top_k", type=int, default=10, help="Vector recall top-k."
    )
    args = parser.parse_args()

    config = load_config(args.config)

    print("Loading graph and index...")
    kg_store = KGStore()
    kg_store.load(str(get_path(config, "kg.graph_path")))

    indexing_cfg = config.get("indexing", {})
    embedder = Embedder(
        model_name=indexing_cfg.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        device=indexing_cfg.get("device", "cpu"),
    )
    vector_index = VectorIndex.load(
        str(get_path(config, "indexing.index_path")),
        str(get_path(config, "indexing.metadata_path")),
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )

    semantic_searcher = SemanticSearcher(embedder, vector_index)
    graph_searcher = GraphSearcher(kg_store)

    # 确定要调试的问题
    if args.question is None:
        qa_data = load_qa(str(get_path(config, "data.qa_path")))
        questions = list_questions(qa_data)
        question = questions[0]["question"]
    else:
        question = args.question

    print(f"\nQuestion: {question}\n")

    # 1. 向量召回
    print(f"=== Vector recall (top_k={args.top_k}) ===")
    vector_results = semantic_searcher.search(question, top_k=args.top_k)
    for i, triplet in enumerate(vector_results, start=1):
        print(
            f"{i}. {triplet.get('entity')} --({triplet.get('relationship')})--> {triplet.get('target')}"
        )
        print(f"   chunk: {triplet.get('chunk_text', '')[:120]}...")

    # 2. 提取种子实体
    seed_entities = set()
    for triplet in vector_results:
        entity = triplet.get("entity")
        target = triplet.get("target")
        if entity:
            seed_entities.add(entity)
        if target:
            seed_entities.add(target)
    print(f"\n=== Seed entities ({len(seed_entities)}) ===")
    print(", ".join(sorted(seed_entities)))

    # 3. 图扩展
    print(f"\n=== Graph expansion (depth={args.depth}, max_nodes={args.max_nodes}) ===")
    graph_triplets = graph_searcher.expand_from_entities(
        entities=list(seed_entities),
        depth=args.depth,
        max_nodes=args.max_nodes,
    )
    print(f"Got {len(graph_triplets)} triplets from graph expansion:\n")
    for i, triplet in enumerate(graph_triplets, start=1):
        print(
            f"{i}. {triplet.get('entity')} --({triplet.get('relation')})--> {triplet.get('target')}"
        )
        meta = triplet.get("metadata", {})
        chunk = meta.get("chunk_text", "")
        print(f"   chunk: {chunk[:120]}...")

    # 4. 保存完整结果（可选）
    output = {
        "question": question,
        "vector_results": vector_results,
        "seed_entities": sorted(seed_entities),
        "graph_triplets": graph_triplets,
    }
    with open("outputs/debug_graph_expansion.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("\nFull results saved to outputs/debug_graph_expansion.json")


if __name__ == "__main__":
    main()
