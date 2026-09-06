#!/usr/bin/env python
"""AGQ 控制器批量评测：对 benchmark 问题跑 Int→Plan→Ret→{Ind→Ver}*→Syn 全流程。

用法：
    PYTHONPATH=src python scripts/run_agq.py --limit 20 \
        --output outputs/agq_eval20.json

每题独立 try/except，单题失败不影响整批；进度实时打印（flush）。
"""
import argparse
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from graphrag.agq.controller import AGQController
from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.generation.llm_client import LLMClient
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, load_config


def _build_retriever(args):
    """构建 chunk 级向量检索器；索引不存在时返回 None（Ret 层不启用）。"""
    from pathlib import Path
    if not Path(args.chunk_index, "vector_index.faiss").exists():
        print("[AGQ] Chunk index not found, vector retrieval disabled", flush=True)
        return None
    from graphrag.indexing.embedder import Embedder
    from graphrag.retrieval.chunk_retriever import ChunkRetriever
    t0 = time.time()
    embedder = Embedder(model_name=args.embedding_model, device=args.device,
                        backend="sentence-transformers", mrl_dim=None,
                        local_files_only=True)
    _ = embedder.dim
    retriever = ChunkRetriever(args.chunk_index, embedder)
    print(f"[AGQ] Chunk retriever in {time.time() - t0:.1f}s "
          f"({args.embedding_model} on {args.device})", flush=True)
    return retriever


def main():
    parser = argparse.ArgumentParser(description="AGQ batch evaluation")
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--limit", type=int, default=20, help="Number of questions.")
    parser.add_argument("--questions", default=None,
                        help="只跑指定题号（1 起始，逗号分隔），如 '1,8,10'；"
                             "优先级高于 --limit")
    parser.add_argument("--max-rounds", type=int, default=2, help="Ind->Ver rounds.")
    parser.add_argument("--output", default="outputs/agq_eval.json")
    parser.add_argument("--model", default=None,
                        help="Override generation model from config.")
    parser.add_argument("--metrics", default=None,
                        help="指标表 parquet 路径（启用 compare 数值核查），"
                             "如 outputs/indexes/metrics.parquet")
    parser.add_argument("--chunk-index", default="outputs/indexes/bge-m3-chunks-1024",
                        help="chunk 级向量索引目录（Ret 层）；不存在则不启用")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--device", default="cpu", help="嵌入设备（cpu/cuda）")
    parser.add_argument("--workers", type=int, default=1,
                        help="题目级并行度（每题一个 controller，LLM 调用 I/O 并行）")
    parser.add_argument("--goal-workers", type=int, default=4,
                        help="题内子目标并行度（总并发 ≈ workers × goal-workers）")
    args = parser.parse_args()

    config = load_config(args.config)

    t0 = time.time()
    backend = create_backend_from_config(config.get("kg", {}))
    store = KGStore(backend=backend)
    store.load(str(get_path(config, "kg.graph_path")))
    print(f"[AGQ] Graph loaded in {time.time() - t0:.2f}s", flush=True)

    from graphrag.kg.schema import GraphMeta
    graph_meta = GraphMeta.load_if_exists()
    print(f"[AGQ] Graph meta: {'loaded' if graph_meta else 'not found (run build_graph_meta.py)'}",
          flush=True)

    gen = config.get("generation", {})
    llm = LLMClient(
        provider=gen.get("provider", "openai"),
        model=args.model or gen.get("model", "deepseek-v4-flash"),
        api_base=gen.get("api_base"),
        api_key=gen.get("api_key"),
        temperature=gen.get("temperature", 0.0),
        # 推理型模型（gemini flash 等）的思考 token 计入 max_tokens：
        # 词表/schema 注入后 prompt 变大、推理变长，2048 会把 Plan JSON 截断
        max_tokens=8192,
        disable_thinking=gen.get("disable_thinking", False),
    )

    qa_data = load_qa(str(get_path(config, "data.qa_path")))
    all_questions = list_questions(qa_data)
    if args.questions:
        idx = [int(x) - 1 for x in args.questions.split(",") if x.strip()]
        questions = [all_questions[i] for i in idx if 0 <= i < len(all_questions)]
    else:
        questions = all_questions[: args.limit]
    print(f"[AGQ] Running {len(questions)} questions", flush=True)

    metric_store = None
    glossary = None
    if args.metrics:
        from graphrag.metrics.glossary import MetricGlossary
        from graphrag.metrics.store import MetricStore
        t_m = time.time()
        metric_store = MetricStore(args.metrics)
        metric_store._load_slim()
        print(f"[AGQ] Metric store loaded in {time.time() - t_m:.1f}s", flush=True)
        glossary = MetricGlossary.load_if_exists(args.metrics)
        print(f"[AGQ] Glossary: {'loaded' if glossary else 'not found (run build_glossary.py)'}",
              flush=True)
    retriever = _build_retriever(args)
    retriever_lock = threading.Lock()  # 所有 controller 共享：串行化 BGE-M3 编码

    def _run_one(i: int, q: dict) -> dict:
        """单题全流程（每题独立 controller，共享只读资源，线程安全）。"""
        ctrl = AGQController(llm, store, max_rounds=args.max_rounds, debug=True,
                             retriever=retriever, metric_store=metric_store,
                             glossary=glossary, graph_meta=graph_meta,
                             goal_workers=args.goal_workers,
                             retriever_lock=retriever_lock)
        qtext = q.get("question", "")
        print(f"\n===== [{i + 1}/{len(questions)}] {qtext[:100]}", flush=True)
        t_q = time.time()
        try:
            trace = ctrl.answer(qtext)
            statuses = [
                c["status"]
                for g in trace.get("goals", [])
                for c in g.get("candidates", [])
            ] + [
                c["status"]
                for g in trace.get("goals", [])
                for r in g.get("rounds", [])
                for c in r.get("candidates", [])
            ]
            return {
                "id": q.get("id", i),
                "question": qtext,
                "gold_answer": q.get("answer"),
                "answer_text": trace["answer_text"],
                "confidence": trace["answer"]["confidence"],
                "n_verified": statuses.count("supported"),
                "statuses": statuses,
                "trace": trace,
                "elapsed": time.time() - t_q,
            }
        except Exception as e:
            print(f"  [ERROR] {e}", flush=True)
            traceback.print_exc()
            return {
                "id": q.get("id", i),
                "question": qtext,
                "gold_answer": q.get("answer"),
                "error": str(e),
                "elapsed": time.time() - t_q,
            }

    results: list = []
    save_lock = threading.Lock()

    def _save():
        # 中途也落盘，崩溃不丢进度；按原题序保持输出稳定
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(sorted(results, key=lambda r: r.get("id", 0)),
                      f, ensure_ascii=False, indent=1)

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run_one, i, q)
                       for i, q in enumerate(questions)]
            for fut in as_completed(futures):
                with save_lock:
                    results.append(fut.result())
                    _save()
                print(f"[AGQ] progress {len(results)}/{len(questions)}",
                      flush=True)
    else:
        for i, q in enumerate(questions):
            results.append(_run_one(i, q))
            _save()

    n_ok = sum(1 for r in results if "error" not in r)
    n_verified = sum(1 for r in results if r.get("n_verified"))
    print(f"\n[AGQ] Done. {n_ok}/{len(results)} succeeded, "
          f"{n_verified} with verified conclusions.", flush=True)
    print(f"[AGQ] Results written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
