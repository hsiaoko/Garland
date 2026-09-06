"""用子问题集合跑 QA 并评估准确率。"""
import argparse
import json
import time
from pathlib import Path

from graphrag.generation.llm_client import LLMClient
from graphrag.generation.prompt_builder import PromptBuilder
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.pipeline.query_pipeline import run_batch_query_pipeline
from graphrag.retrieval.entity_linker import EntityLinker
from graphrag.retrieval.graph_entity_search import GraphEntitySearcher
from graphrag.retrieval.graph_search import GraphSearcher
from graphrag.retrieval.rag_retriever import RAGRetriever
from graphrag.retrieval.semantic_search import SemanticSearcher
from graphrag.utils.config import get_path, load_config


def load_covered_questions(path: str) -> list:
    """加载子问题集合。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_answer(answer: str, gold_answer: str) -> bool:
    """简单评估答案是否正确。

    当前用字符串包含作为粗略判断，后续可以替换为 LLM 评估或语义相似度。
    """
    if not answer or not gold_answer:
        return False

    answer_lower = answer.lower()
    gold_lower = gold_answer.lower()

    # 如果 gold_answer 的关键数字/实体出现在 answer 中，认为正确
    # 这里用简单启发式：如果 gold_answer 的前 20 个字符出现在 answer 中
    if gold_lower[:20] in answer_lower:
        return True

    # 如果 answer 包含 gold_answer 中的数字
    import re
    gold_numbers = set(re.findall(r"\d+\.?\d*", gold_answer))
    answer_numbers = set(re.findall(r"\d+\.?\d*", answer))
    if gold_numbers and gold_numbers.issubset(answer_numbers):
        return True

    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QA on covered questions subset.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--subset", default="outputs/covered_questions_subset.json", help="Path to covered questions subset JSON.")
    parser.add_argument("--index-name", default=None, help="Index name to load.")
    parser.add_argument("--embedding-model", default=None, help="Embedding model name.")
    parser.add_argument("--mode", default="entity_link", choices=["vector_only", "hybrid", "entity_link", "hybrid_entity"], help="Retrieval mode.")
    parser.add_argument("--reranker-model", default=None, help="Reranker model name, e.g. BAAI/bge-reranker-v2-m3. If set, enables cross-encoder reranking.")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to run.")
    parser.add_argument("--output", default="outputs/eval_covered_predictions.json", help="Output predictions JSON.")
    args = parser.parse_args()

    total_start = time.time()
    config = load_config(args.config)
    print("[Eval] Starting evaluation on covered questions...")

    # 1. 加载 KG 和向量索引
    print("[Eval] Loading graph and index...")
    t0 = time.time()
    kg_cfg = config.get("kg", {})
    backend = create_backend_from_config(kg_cfg)
    kg_store = KGStore(backend=backend)
    kg_store.load(str(get_path(config, "kg.graph_path")))
    print(f"[Eval] Graph loaded in {time.time() - t0:.2f}s")

    indexing_cfg = config.get("indexing", {})
    index_name = args.index_name or indexing_cfg.get("index_name")
    model_name = args.embedding_model or indexing_cfg.get("embedding_model")

    t0 = time.time()
    embedder = Embedder(
        model_name=model_name,
        device=indexing_cfg.get("device", "cpu"),
        backend=indexing_cfg.get("backend", "sentence-transformers"),
        gpu_memory_utilization=indexing_cfg.get("gpu_memory_utilization", 0.8),
        max_model_len=indexing_cfg.get("max_model_len"),
        mrl_dim=indexing_cfg.get("mrl_dim"),
    )
    _ = embedder.dim
    print(f"[Eval] Embedder initialized in {time.time() - t0:.2f}s")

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
    print(f"[Eval] Vector index loaded in {time.time() - t0:.2f}s (index={index_name or 'default'})")

    # 2. 构建检索器
    t0 = time.time()
    semantic_searcher = SemanticSearcher(embedder, vector_index)
    graph_searcher = GraphSearcher(kg_store)
    entity_linker = EntityLinker(kg_store)
    graph_entity_searcher = GraphEntitySearcher(kg_store)

    # 可选：加载 reranker
    reranker = None
    if args.reranker_model:
        from graphrag.retrieval.reranker import Reranker
        reranker = Reranker(
            model_name=args.reranker_model,
            device=indexing_cfg.get("device", "cpu"),
        )
        print(f"[Eval] Reranker loaded: {args.reranker_model}")

    retrieval_cfg = config.get("retrieval", {})
    mode = args.mode or retrieval_cfg.get("mode", "entity_link")
    retriever = RAGRetriever(
        semantic_searcher=semantic_searcher,
        graph_searcher=graph_searcher,
        vector_top_k=retrieval_cfg.get("vector_top_k", 10),
        graph_hop_depth=retrieval_cfg.get("graph_hop_depth", 2),
        max_context_triplets=retrieval_cfg.get("max_context_triplets", 50),
        mode=mode,
        entity_linker=entity_linker,
        graph_entity_searcher=graph_entity_searcher,
        reranker=reranker,
    )
    print(f"[Eval] Retriever built in {time.time() - t0:.2f}s (mode={mode})")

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
    print(f"[Eval] LLM client initialized in {time.time() - t0:.2f}s")

    # 4. 加载子问题集合
    t0 = time.time()
    questions = load_covered_questions(args.subset)
    if args.limit is not None:
        questions = questions[: args.limit]
    queries = [q["question"] for q in questions]
    print(f"[Eval] Subset loaded in {time.time() - t0:.2f}s ({len(queries)} questions)")

    # 5. 批量运行查询
    t0 = time.time()
    results = run_batch_query_pipeline(queries, retriever, prompt_builder, llm_client)
    print(f"[Eval] Query pipeline finished in {time.time() - t0:.2f}s")

    # 6. 评估结果
    t0 = time.time()
    predictions = []
    correct = 0
    for q, result in zip(questions, results):
        is_correct = evaluate_answer(result["answer"], q["answer"])
        if is_correct:
            correct += 1
        predictions.append({
            "question_id": q.get("question_id"),
            "question": q.get("question"),
            "answer": result["answer"],
            "gold_answer": q.get("answer"),
            "correct": is_correct,
            "context": result["context"],
        })

    accuracy = correct / len(questions) if questions else 0.0
    print(f"[Eval] Evaluation finished in {time.time() - t0:.2f}s")
    print(f"[Eval] Accuracy: {correct}/{len(questions)} = {accuracy:.2%}")

    # 7. 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total": len(questions),
                "correct": correct,
                "accuracy": accuracy,
                "predictions": predictions,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[Eval] Predictions written to {output_path}")
    print(f"[Eval] Total time: {time.time() - total_start:.2f}s")


if __name__ == "__main__":
    main()
