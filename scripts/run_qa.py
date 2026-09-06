"""运行 QA，生成预测答案。"""
import argparse
import json
import time
from pathlib import Path

from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.generation.llm_client import LLMClient
from graphrag.generation.prompt_builder import PromptBuilder
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.pipeline.query_pipeline import run_batch_query_pipeline
from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.rag_retriever import RAGRetriever
from graphrag.retrieval.semantic_search import SemanticSearcher
from graphrag.utils.config import get_path, load_config


def main():
    parser = argparse.ArgumentParser(description="Run QA with GraphRAG.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to run.")
    parser.add_argument("--output", default=None, help="Path to write predictions JSON.")
    parser.add_argument(
        "--mode",
        choices=["vector_only", "hybrid", "entity_link", "hybrid_entity"],
        default=None,
        help="Retrieval mode: vector_only = pure RAG, hybrid = vector + graph expansion, "
        "entity_link = entity linking + graph traversal, hybrid_entity = vector + entity linking. Overrides config.",
    )
    parser.add_argument(
        "--index-name",
        default=None,
        help="Index name to load from {index_dir}/{index_name}/. Overrides config.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Override embedding model name for query encoding. Overrides config.",
    )
    args = parser.parse_args()

    total_start = time.time()
    config = load_config(args.config)
    print("[QA] Starting QA pipeline...")

    # 1. 加载 KG 和向量索引
    print("[QA] Loading graph and index...")
    t0 = time.time()
    kg_cfg = config.get("kg", {})
    backend = create_backend_from_config(kg_cfg)
    kg_store = KGStore(backend=backend)
    kg_store.load(str(get_path(config, "kg.graph_path")))
    print(f"[QA] Graph loaded in {time.time() - t0:.2f}s")

    indexing_cfg = config.get("indexing", {})
    index_name = args.index_name or indexing_cfg.get("index_name")
    t0 = time.time()
    model_name = args.embedding_model or indexing_cfg.get(
        "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedder = Embedder(
        model_name=model_name,
        device=indexing_cfg.get("device", "cpu"),
        backend=indexing_cfg.get("backend", "sentence-transformers"),
        gpu_memory_utilization=indexing_cfg.get("gpu_memory_utilization", 0.8),
        max_model_len=indexing_cfg.get("max_model_len"),
        mrl_dim=indexing_cfg.get("mrl_dim"),
    )
    # 触发一次 embedder 加载，让模型真正初始化
    _ = embedder.dim
    print(f"[QA] Embedder initialized in {time.time() - t0:.2f}s")

    t0 = time.time()
    if index_name:
        from graphrag.pipeline.index_pipeline import _resolve_index_paths
        index_path, metadata_path = _resolve_index_paths(config, index_name)
    else:
        index_path = get_path(config, "indexing.index_path")
        metadata_path = get_path(config, "indexing.metadata_path")
    vector_index = VectorIndex.load(
        str(index_path),
        str(metadata_path),
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )
    print(f"[QA] Vector index loaded in {time.time() - t0:.2f}s (index={index_name or 'default'})")

    # 2. 构建检索器
    t0 = time.time()
    semantic_searcher = SemanticSearcher(embedder, vector_index)
    graph_searcher = GraphSearcher(kg_store)

    retrieval_cfg = config.get("retrieval", {})
    mode = args.mode or retrieval_cfg.get("mode", "hybrid")
    retriever = RAGRetriever(
        semantic_searcher=semantic_searcher,
        graph_searcher=graph_searcher,
        vector_top_k=retrieval_cfg.get("vector_top_k", 10),
        graph_hop_depth=retrieval_cfg.get("graph_hop_depth", 2),
        max_context_triplets=retrieval_cfg.get("max_context_triplets", 50),
        mode=mode,
    )
    print(f"[QA] Retriever built in {time.time() - t0:.2f}s (mode={mode})")

    # 3. 构建生成器
    t0 = time.time()
    prompt_builder = PromptBuilder()
    generation_cfg = config.get("generation", {})
    llm_client = LLMClient(
        provider=generation_cfg.get("provider", "openai"),
        model=generation_cfg.get("model", "gpt-3.5-turbo"),
        api_base=generation_cfg.get("api_base"),
        api_key=generation_cfg.get("api_key"),
        temperature=generation_cfg.get("temperature", 0.0),
        max_tokens=generation_cfg.get("max_tokens", 512),
        disable_thinking=generation_cfg.get("disable_thinking", False),
    )
    print(f"[QA] LLM client initialized in {time.time() - t0:.2f}s")

    # 4. 加载 QA 数据
    t0 = time.time()
    qa_data = load_qa(str(get_path(config, "data.qa_path")))
    questions = list_questions(qa_data)
    if args.limit is not None:
        questions = questions[: args.limit]
    queries = [q["question"] for q in questions]
    print(f"[QA] QA data loaded in {time.time() - t0:.2f}s ({len(queries)} questions)")

    # 5. 批量运行查询
    t0 = time.time()
    results = run_batch_query_pipeline(queries, retriever, prompt_builder, llm_client)
    print(f"[QA] Query pipeline finished in {time.time() - t0:.2f}s")

    # 6. 构造 predictions
    t0 = time.time()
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
    print(f"[QA] Predictions written to {output_path} in {time.time() - t0:.2f}s")
    print(f"[QA] Total time: {time.time() - total_start:.2f}s")


if __name__ == "__main__":
    main()
