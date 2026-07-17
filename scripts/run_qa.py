"""运行 QA，生成预测答案。"""
import argparse
import json
from pathlib import Path

from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.generation.llm_client import LLMClient
from graphrag.generation.prompt_builder import PromptBuilder
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.store import KGStore
from graphrag.pipeline.query_pipeline import run_batch_query_pipeline
from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.rag_retriever import RAGRetriever
from graphrag.retrieval.semantic_search import SemanticSearcher
from graphrag.utils.config import get_path, load_config


def main():
    from graphrag.generation.llm_client import LLMClient

    parser = argparse.ArgumentParser(description="Run QA with GraphRAG.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to run.")
    parser.add_argument("--output", default=None, help="Path to write predictions JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    print("Starting QA pipeline...")

    # 1. 加载 KG 和向量索引
    print("Loading graph and index...")
    kg_store = KGStore()
    kg_store.load(str(get_path(config, "kg.graph_path")))

    indexing_cfg = config.get("indexing", {})
    embedder = Embedder(
        model_name=indexing_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    vector_index = VectorIndex.load(
        str(get_path(config, "indexing.index_path")),
        str(get_path(config, "indexing.metadata_path")),
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )

    # 2. 构建检索器
    semantic_searcher = SemanticSearcher(embedder, vector_index)
    graph_searcher = GraphSearcher(kg_store)

    retrieval_cfg = config.get("retrieval", {})
    retriever = RAGRetriever(
        semantic_searcher=semantic_searcher,
        graph_searcher=graph_searcher,
        vector_top_k=retrieval_cfg.get("vector_top_k", 10),
        graph_hop_depth=retrieval_cfg.get("graph_hop_depth", 2),
        max_context_triplets=retrieval_cfg.get("max_context_triplets", 50),
    )

    # 3. 构建生成器
    prompt_builder = PromptBuilder()
    generation_cfg = config.get("generation", {})
    llm_client = LLMClient(
        provider=generation_cfg.get("provider", "openai"),
        model=generation_cfg.get("model", "gpt-3.5-turbo"),
        api_base=generation_cfg.get("api_base"),
        api_key=generation_cfg.get("api_key"),
        temperature=generation_cfg.get("temperature", 0.0),
        max_tokens=generation_cfg.get("max_tokens", 512),
    )

    # 4. 加载 QA 数据
    print("Loading QA data...")
    qa_data = load_qa(str(get_path(config, "data.qa_path")))
    questions = list_questions(qa_data)
    if args.limit is not None:
        questions = questions[: args.limit]
    queries = [q["question"] for q in questions]

    print(f"Running QA on {len(queries)} questions...")

    # 5. 批量运行查询
    results = run_batch_query_pipeline(queries, retriever, prompt_builder, llm_client)

    # 6. 构造 predictions
    predictions = []
    for q, result in zip(questions, results):
        predictions.append(
            {
                "question_id": q.get("question_id"),
                "question": q.get("question"),
                "answer": result["answer"],
                "gold_answer": q.get("answer"),
                "context": result["context"],
                "hop_count": q.get("hop_count"),
                "pattern": q.get("pattern"),
            }
        )

    # 7. 保存结果
    output_path = args.output or config["output"]["predictions_path"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"Predictions written to {output_path}")


if __name__ == "__main__":
    main()
