#!/usr/bin/env python
"""单问题运行：输入一个问题，输出规则/证据、推理链与回答。

用法：
    # 自由提问
    PYTHONPATH=src python scripts/ask.py \
        --question "How did the credit rating agency requirements described in AIG's 2022 filing influence asset sales?"

    # 跑 benchmark 第 N 题（带 gold answer 对照）
    PYTHONPATH=src python scripts/ask.py --qid 2

    # SOTA baseline（同一 benchmark/图/索引）：--model hipporag|graphsearch
    PYTHONPATH=src python scripts/ask.py --qid 2 --model hipporag
    # （hipporag 首次使用前先构建实体→passage 映射：
    #   PYTHONPATH=src python scripts/build_hipporag_index.py）

输出：终端可读渲染 + JSON 报告（--output，默认 outputs/ask_result.json）。

注意：启用 chunk 向量检索（默认 --chunk-index outputs/indexes/bge-m3-chunks-1024）
需要导入 sentence-transformers，其 torchcodec 依赖 FFmpeg 与 CUDA 运行库，
本机需加环境前缀（FFmpeg 来自 graphagent conda env）：

    MKL_SERVICE_FORCE_INTEL=1 \
    LD_LIBRARY_PATH=/home/zhuxk/anaconda3/envs/graphagent/lib:\
/home/zhuxk/anaconda3/lib/python3.13/site-packages/nvidia/cu13/lib:\
/home/zhuxk/anaconda3/lib/python3.13/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH \
    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/ask.py --qid 2
"""
import argparse
import json
import time

from graphrag.agq.controller import AGQController
from graphrag.agq.report import build_report, render_text
from graphrag.data.qa_loader import list_questions, load_qa
from graphrag.generation.llm_client import LLMClient
from graphrag.kg.schema import GraphMeta
from graphrag.kg.store import KGStore, create_backend_from_config
from graphrag.utils.config import get_path, load_config


def _build_rule_store(args, config):
    """规则资产库（已验证 GAR = 企业数字 AI 资产）。

    kg_version 用 graph_path 的 mtime 充当图构建戳：KG 重建后旧资产
    降权（不召回/不剔除，但保留），防止陈旧结论污染新图。"""
    if args.no_rule_store:
        return None
    import os
    from graphrag.agq.rulestore import RuleStore
    gpath = str(get_path(config, "kg.graph_path"))
    try:
        kg_version = f"{os.path.basename(gpath)}:{int(os.path.getmtime(gpath))}"
    except OSError:
        kg_version = None
    rs = RuleStore(args.rule_store, kg_version=kg_version)
    print(f"[ASK] Rule store: {rs.size} assets ({args.rule_store})", flush=True)
    return rs


def main():
    parser = argparse.ArgumentParser(description="AGQ single-question runner")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--question", help="自由问题文本")
    src.add_argument("--qid", type=int, help="benchmark 题号（1 起始）")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default="agq",
                        choices=["agq", "hipporag", "graphsearch"],
                        help="RAG 方法：agq=本项目（默认）；hipporag/"
                             "graphsearch=SOTA baseline（复用同一数据）")
    parser.add_argument("--llm-model", default=None,
                        help="覆盖 generation.model（LLM 型号）")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--metrics", default="outputs/indexes/metrics.parquet")
    parser.add_argument("--chunk-index", default="outputs/indexes/bge-m3-chunks-1024",
                        help="chunk 级向量索引目录（Ret 层）；不存在则不启用")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3",
                        help="与 chunk 索引一致的嵌入模型")
    parser.add_argument("--device", default="cpu", help="嵌入设备（cpu/cuda）")
    parser.add_argument("--output", default="outputs/ask_result.json")
    parser.add_argument("--rule-store", default="outputs/rule_store/rules.jsonl",
                        help="规则资产库路径（已验证 GAR 的企业数字 AI 资产）")
    parser.add_argument("--no-rule-store", action="store_true",
                        help="关闭规则资产库（不存不取）")
    parser.add_argument("--cache-dir", default="outputs/answer_cache",
                        help="答案结果缓存目录（命中即回放，不重算）")
    parser.add_argument("--no-cache", action="store_true",
                        help="跳过缓存读取（强制重算并刷新缓存）")
    args = parser.parse_args()

    config = load_config(args.config)

    # ---- 问题解析 + 结果缓存（命中即回放：不加载图/索引，秒回）----
    from graphrag import answer_cache as ac
    question, gold = args.question, None
    if args.qid:
        qa_data = load_qa(str(get_path(config, "data.qa_path")))
        q = list_questions(qa_data)[args.qid - 1]
        question, gold = q.get("question", ""), q.get("answer")
        print(f"[ASK] benchmark question #{args.qid}", flush=True)
    kg_version = ac.kg_version_of(str(get_path(config, "kg.graph_path")))
    ck = ac.cache_key(question, args.model, kg_version)
    if not args.no_cache:
        hit = ac.load(args.cache_dir, ck)
        if hit is not None:
            report = hit.get("report") or {}
            trace = hit.get("trace")
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=1)
            trace_path = args.output.replace(".json", "") + "_trace.json"
            if trace is not None:
                with open(trace_path, "w", encoding="utf-8") as f:
                    json.dump(trace, f, ensure_ascii=False, indent=1)
            if hit.get("kind") == "baseline":
                print(f"\n=== ANSWER ({args.model}, cached) ===\n"
                      f"{report.get('answer')}", flush=True)
            else:
                print("\n" + render_text(report), flush=True)
            print(f"\n[ASK] cache hit ({args.cache_dir}/{ck}.json) — "
                  f"replayed without pipeline", flush=True)
            return

    t0 = time.time()
    backend = create_backend_from_config(config.get("kg", {}))
    store = KGStore(backend=backend)
    store.load(str(get_path(config, "kg.graph_path")))
    print(f"[ASK] Graph loaded in {time.time() - t0:.1f}s", flush=True)

    graph_meta = GraphMeta.load_if_exists()
    print(f"[ASK] Graph meta: {'loaded' if graph_meta else 'not found'}", flush=True)

    # Ret 层：chunk 级向量检索（存在则启用）
    retriever = None
    from pathlib import Path
    if Path(args.chunk_index, "vector_index.faiss").exists():
        from graphrag.indexing.embedder import Embedder
        from graphrag.retrieval.chunk_retriever import ChunkRetriever
        t_r = time.time()
        embedder = Embedder(model_name=args.embedding_model, device=args.device,
                            backend="sentence-transformers", mrl_dim=None,
                            local_files_only=True)
        _ = embedder.dim  # 触发模型加载
        retriever = ChunkRetriever(args.chunk_index, embedder)
        print(f"[ASK] Chunk retriever in {time.time() - t_r:.1f}s "
              f"({args.embedding_model} on {args.device})", flush=True)
    else:
        print("[ASK] Chunk index not found, vector retrieval disabled", flush=True)

    metric_store = None
    glossary = None
    if args.metrics and args.model == "agq":
        from graphrag.metrics.glossary import MetricGlossary
        from graphrag.metrics.store import MetricStore
        t_m = time.time()
        metric_store = MetricStore(args.metrics)
        metric_store._load_slim()
        glossary = MetricGlossary.load_if_exists(args.metrics)
        print(f"[ASK] Metric store + glossary in {time.time() - t_m:.1f}s", flush=True)

    gen = config.get("generation", {})
    llm = LLMClient(
        provider=gen.get("provider", "openai"),
        model=args.llm_model or gen.get("model", "deepseek-v4-flash"),
        api_base=gen.get("api_base"),
        api_key=gen.get("api_key"),
        temperature=gen.get("temperature", 0.0),
        max_tokens=8192,
        disable_thinking=gen.get("disable_thinking", False),
    )

    # ---- SOTA baselines（复用同一 benchmark / 图 / 索引，不经 AGQ 管线）----
    if args.model in ("hipporag", "graphsearch"):
        from graphrag.baselines import GraphSearchBaseline, HippoRAGBaseline
        if retriever is None:
            raise SystemExit("[ASK] baseline 需要 chunk 向量索引"
                             "（--chunk-index）")
        if args.model == "hipporag":
            result = HippoRAGBaseline(store, retriever, llm).answer(question)
        else:
            result = GraphSearchBaseline(store, retriever, llm,
                                         max_rounds=args.max_rounds + 1
                                         ).answer(question)
        if gold is not None:
            result["gold_answer"] = gold
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        ac.save(args.cache_dir, ck,
                {"kind": "baseline", "report": result, "trace": None})
        print(f"\n=== ANSWER ({args.model}) ===\n{result['answer']}",
              flush=True)
        print(f"\n[ASK] {args.model} result written to {args.output} "
              f"({result['elapsed']:.1f}s)", flush=True)
        return

    ctrl = AGQController(llm, store, max_rounds=args.max_rounds, debug=True,
                         retriever=retriever,
                         metric_store=metric_store, glossary=glossary,
                         graph_meta=graph_meta,
                         rule_store=_build_rule_store(args, config))
    trace = ctrl.answer(question)
    report = build_report(trace, gold_answer=gold)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    # 原始 trace 同步落盘（report 渲染器迭代后可离线重渲染，不用重跑推理）
    trace_path = args.output.replace(".json", "") + "_trace.json"
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(trace, f, ensure_ascii=False, indent=1)
    ac.save(args.cache_dir, ck,
            {"kind": "agq", "report": report, "trace": trace})
    print("\n" + render_text(report), flush=True)
    print(f"\n[ASK] Report written to {args.output} (trace: {trace_path})",
          flush=True)


if __name__ == "__main__":
    main()
