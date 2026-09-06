"""chunk 级 RAG 评估：vector 纯向量检索 / hybrid 向量+图扩展混合检索。"""
import argparse
import json
import pickle
import time
from pathlib import Path

from graphrag.generation.llm_client import LLMClient
from graphrag.indexing.embedder import Embedder
from graphrag.indexing.vector_index import VectorIndex
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, load_config


CHUNK_SYSTEM_PROMPT = (
    "You are a helpful financial assistant. Answer the question based only on "
    "the provided context passages. Be concise and cite the evidence when possible."
)

DECOMPOSE_PROMPT = """Break the following complex question into at most {max_sub} simpler sub-questions that can be looked up independently. Output one sub-question per line. No numbering, no explanations. If the question is already simple, output it as-is.

Question: {query}
Sub-questions:"""


def decompose_query(llm_client: LLMClient, query: str, max_sub: int = 3) -> list:
    """用 LLM 把多跳问题拆成子问题，失败时回退为原问题。"""
    prompt = DECOMPOSE_PROMPT.format(max_sub=max_sub, query=query)
    try:
        response = llm_client.chat([{"role": "user", "content": prompt}])
    except Exception as e:
        print(f"  [warn] decompose failed: {e}, fallback to original query")
        return [query]
    subs = [line.strip().lstrip("0123456789.-) ") for line in response.splitlines()]
    subs = [s for s in subs if s and not s.lower().startswith("sub-question")]
    return subs[:max_sub] if subs else [query]


def build_chunk_prompt(query: str, chunks: list) -> list:
    """用纯 chunk 文本构建 prompt。"""
    context_lines = []
    for i, chunk in enumerate(chunks, 1):
        context_lines.append(f"[{i}] {chunk}")

    context_text = "\n\n".join(context_lines)
    user_content = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
    return [
        {"role": "system", "content": CHUNK_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pure chunk-level RAG.")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--subset", default="outputs/covered_questions_subset.json", help="Covered questions subset JSON.")
    parser.add_argument("--index-name", default=None, help="Index name to load.")
    parser.add_argument("--embedding-model", default=None, help="Embedding model name.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of chunks to retrieve.")
    parser.add_argument("--mrl-dim", type=int, default=None,
                        help="MRL 截取维度；0 表示不截取（需与索引构建时一致）")
    parser.add_argument("--limit", type=int, default=None, help="Number of questions to run.")
    parser.add_argument("--output", default="outputs/eval_chunk_rag.json", help="Output predictions JSON.")
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid", "decompose"],
                        help="vector=纯向量检索；hybrid=向量+图扩展；decompose=问题分解+分头检索")
    parser.add_argument("--sub-top-k", type=int, default=5, help="每个子问题检索多少 chunk（decompose 模式）")
    parser.add_argument("--max-sub", type=int, default=3, help="最多拆成几个子问题（decompose 模式）")
    parser.add_argument("--graph-depth", type=int, default=2, help="图扩展跳数（hybrid 模式）")
    parser.add_argument("--graph-max-chunks", type=int, default=10, help="图扩展最多补充多少 chunk（hybrid 模式）")
    parser.add_argument("--graph-max-seeds", type=int, default=50, help="图扩展种子实体上限（hybrid 模式）")
    parser.add_argument("--edges-map", default="outputs/chunk_edges_map.pkl",
                        help="chunk→边端点映射表（build_chunk_edges_map.py 生成）")
    args = parser.parse_args()

    total_start = time.time()
    config = load_config(args.config)
    print("[ChunkRAG] Starting pure chunk-level RAG evaluation...")

    # 1. KG store 延迟决策：chunk 级索引（metadata 带 chunk_row）不需要图
    kg_store = None

    def get_kg_store():
        nonlocal kg_store
        if kg_store is None:
            t0 = time.time()
            kg_cfg = config.get("kg", {})
            backend = create_backend_from_config(kg_cfg)
            kg_store = KGStore(backend=backend)
            kg_store.load(str(get_path(config, "kg.graph_path")))
            print(f"[ChunkRAG] Graph loaded in {time.time() - t0:.2f}s")
        return kg_store

    # 2. 加载 embedder 和向量索引
    indexing_cfg = config.get("indexing", {})
    index_name = args.index_name or indexing_cfg.get("index_name")
    model_name = args.embedding_model or indexing_cfg.get("embedding_model")
    mrl_dim = indexing_cfg.get("mrl_dim")
    if args.mrl_dim is not None:
        mrl_dim = args.mrl_dim if args.mrl_dim > 0 else None

    t0 = time.time()
    embedder = Embedder(
        model_name=model_name,
        device=indexing_cfg.get("device", "cpu"),
        backend=indexing_cfg.get("backend", "sentence-transformers"),
        gpu_memory_utilization=indexing_cfg.get("gpu_memory_utilization", 0.8),
        max_model_len=indexing_cfg.get("max_model_len"),
        mrl_dim=mrl_dim,
    )
    _ = embedder.dim
    print(f"[ChunkRAG] Embedder initialized in {time.time() - t0:.2f}s")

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
    print(f"[ChunkRAG] Vector index loaded in {time.time() - t0:.2f}s (index={index_name or 'default'})")

    # chunk 级索引：metadata 含 chunk_row，直接从 chunks.parquet 取全文
    chunk_texts = None
    if vector_index.metadata and "chunk_row" in vector_index.metadata[0]:
        import pandas as pd
        chunks_parquet = Path(index_path).parent / "chunks.parquet"
        chunk_texts = pd.read_parquet(chunks_parquet, columns=["chunk_text"])["chunk_text"].tolist()
        print(f"[ChunkRAG] Loaded chunk texts from {chunks_parquet}")

    # hybrid 模式：加载 chunk→边端点映射 + 图检索器
    edges_map = None
    graph_searcher = None
    if args.mode == "hybrid":
        from graphrag.retrieval.graph_search import GraphSearcher
        t0 = time.time()
        with open(args.edges_map, "rb") as f:
            edges_map = pickle.load(f)
        graph_searcher = GraphSearcher(get_kg_store())
        print(f"[ChunkRAG] Hybrid mode: edges map ({len(edges_map):,} chunks) "
              f"and graph loaded in {time.time() - t0:.2f}s")

    # 3. LLM client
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

    # 4. 加载问题集合
    if args.subset == "all":
        from graphrag.data.qa_loader import load_qa, list_questions
        qa_data = load_qa(str(get_path(config, "data.qa_path")))
        questions = list_questions(qa_data)
    else:
        with open(args.subset, "r", encoding="utf-8") as f:
            questions = json.load(f)
    if args.limit is not None:
        questions = questions[: args.limit]
    print(f"[ChunkRAG] Loaded {len(questions)} questions")

    # 5. 逐题检索 + 生成
    predictions = []
    for i, q in enumerate(questions, 1):
        query = q["question"]
        print(f"[Query {i}/{len(questions)}] {query[:70]}...")

        # 向量检索（decompose 模式先拆子问题再分头检索）
        t0 = time.time()
        sub_queries = [query]
        if args.mode == "decompose":
            sub_queries = decompose_query(llm_client, query, args.max_sub)
            print(f"  decomposed: {sub_queries}")
            raw_results = []
            seen_keys = set()
            for sq in sub_queries:
                sqvec = embedder.encode([sq])
                for item in vector_index.search(sqvec, top_k=args.sub_top_k)[0]:
                    key = (item.get("source_file", ""), item.get("page_id", ""),
                           item.get("chunk_id", ""))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    raw_results.append(item)
        else:
            qvec = embedder.encode([query])
            raw_results = vector_index.search(qvec, top_k=args.top_k)[0]

        # 补全 chunk_text：chunk 级索引用 chunk_row 直查，边级索引用图边属性
        seen_chunks = {}
        chunks = []
        chunk_sources = []
        for triplet in raw_results:
            if chunk_texts is not None:
                row = triplet.get("chunk_row")
                chunk_text = chunk_texts[row] if row is not None else ""
            else:
                metadata = get_kg_store().get_edge_metadata(
                    triplet.get("entity", ""), triplet.get("target", "")
                )
                chunk_text = metadata.get("chunk_text", "") if metadata else ""
            if chunk_text and chunk_text not in seen_chunks:
                seen_chunks[chunk_text] = len(chunks)
                chunks.append(chunk_text)
                chunk_sources.append("vector")

        # 图扩展：向量命中的 chunk → 种子实体 → k-hop 子图 → 补充 chunk
        n_seeds = 0
        if args.mode == "hybrid" and edges_map is not None:
            seeds = []
            for triplet in raw_results:
                key = (triplet.get("source_file", ""), triplet.get("page_id", ""),
                       triplet.get("chunk_id", ""))
                for entity, target in edges_map.get(key, []):
                    seeds.append(entity)
                    seeds.append(target)
            # 去重保序，限制种子数量
            seeds = list(dict.fromkeys(seeds))[: args.graph_max_seeds]
            n_seeds = len(seeds)

            triplets = graph_searcher.expand_from_entities(
                seeds, depth=args.graph_depth, max_nodes=200
            )
            n_graph_chunks = 0
            for t in triplets:
                if n_graph_chunks >= args.graph_max_chunks:
                    break
                graph_text = (t.get("metadata") or {}).get("chunk_text", "")
                if not graph_text:
                    continue
                if graph_text in seen_chunks:
                    # 向量已命中的 chunk 同时被图覆盖，标记为 both
                    chunk_sources[seen_chunks[graph_text]] = "both"
                    continue
                seen_chunks[graph_text] = len(chunks)
                chunks.append(graph_text)
                chunk_sources.append("graph")
                n_graph_chunks += 1

        print(f"  retrieval: {time.time() - t0:.2f}s, got {len(chunks)} chunks"
              + (f" (seeds={n_seeds})" if args.mode == "hybrid" else ""))

        # 生成
        t0 = time.time()
        messages = build_chunk_prompt(query, chunks)
        answer = llm_client.chat(messages)
        print(f"  LLM call: {time.time() - t0:.2f}s")

        predictions.append({
            "question_id": q.get("question_id"),
            "question": query,
            "sub_queries": sub_queries,
            "answer": answer,
            "gold_answer": q.get("answer"),
            "chunks": chunks,
            "chunk_sources": chunk_sources,
        })

    # 6. 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"predictions": predictions}, f, ensure_ascii=False, indent=2)
    print(f"[ChunkRAG] Predictions written to {output_path}")
    print(f"[ChunkRAG] Total time: {time.time() - total_start:.2f}s")


if __name__ == "__main__":
    main()
