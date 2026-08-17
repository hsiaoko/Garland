"""检索召回率诊断：不跑 LLM，直接检查问题的证据 chunk 能否被检索到。

Stage A（数据存在性）：gold chunk 是否存在于 KG parquet 中。
Stage B（检索召回）：向量检索 top-k 能否命中 gold chunk。

gold chunk 从 QA 数据集的 path_data.hop_*_rel 提取
(source_file, page_id, chunk_id, chunk_text)。
"""
import argparse
import glob
import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from graphrag.utils.config import get_path, load_config


def norm_text(s: str) -> str:
    return " ".join((s or "").split())


def extract_gold_chunks(question: dict) -> list:
    """从 path_data 提取 gold 证据 chunk 列表。"""
    chunks = []
    path_data = question.get("path_data", {})
    for key, value in path_data.items():
        if not key.startswith("hop_") or not isinstance(value, dict):
            continue
        if "chunk_id" not in value:
            continue
        chunks.append({
            "hop": key,
            "source_file": value.get("source_file", ""),
            "page_id": value.get("page_id", ""),
            "chunk_id": value.get("chunk_id", ""),
            "chunk_text": value.get("chunk_text", ""),
        })
    return chunks


def stage_a(questions: list, kg_glob: str) -> dict:
    """检查 gold chunk 是否存在于 KG parquet。"""
    # 收集全部 gold chunk key
    gold_keys = set()
    for q in questions:
        for c in q["_gold"]:
            gold_keys.add((c["source_file"], c["page_id"], c["chunk_id"]))
    print(f"[StageA] {len(gold_keys)} unique gold chunks to locate")

    # 扫描 parquet，找到 gold chunk 并记录其 chunk_text 用于文本比对
    found = {}
    files = sorted(glob.glob(kg_glob))
    t0 = time.time()
    for i, fp in enumerate(files, 1):
        table = pq.read_table(
            fp, columns=["source_file", "page_id", "chunk_id", "chunk_text"]
        )
        df = table.to_pandas()
        for row in df.itertuples(index=False):
            key = (row.source_file, row.page_id, row.chunk_id)
            if key in gold_keys and key not in found:
                found[key] = row.chunk_text
        if i % 20 == 0:
            print(f"[StageA] scanned {i}/{len(files)} files, found {len(found)}")
    print(f"[StageA] scan done in {time.time() - t0:.1f}s, "
          f"found {len(found)}/{len(gold_keys)} gold chunks in KG")

    # 文本一致性：KG 中的 chunk_text 与 QA 数据集中的 chunk_text 是否一致
    text_match = text_mismatch = 0
    for q in questions:
        for c in q["_gold"]:
            key = (c["source_file"], c["page_id"], c["chunk_id"])
            if key in found:
                if norm_text(found[key]) == norm_text(c["chunk_text"]):
                    text_match += 1
                else:
                    text_mismatch += 1

    # 逐题统计：全部 gold chunk 都在 KG 中才算"可回答"
    per_question = []
    for q in questions:
        missing = [
            c for c in q["_gold"]
            if (c["source_file"], c["page_id"], c["chunk_id"]) not in found
        ]
        per_question.append({
            "question_id": q.get("question_id"),
            "hop_count": q.get("hop_count"),
            "document_relationship": q.get("document_relationship"),
            "n_gold": len(q["_gold"]),
            "n_missing_in_kg": len(missing),
            "all_in_kg": len(missing) == 0,
        })

    n_all = sum(1 for p in per_question if p["all_in_kg"])
    return {
        "n_questions": len(questions),
        "n_gold_chunks": sum(len(q["_gold"]) for q in questions),
        "n_unique_gold": len(gold_keys),
        "n_found_in_kg": len(found),
        "kg_coverage": len(found) / len(gold_keys) if gold_keys else 0,
        "text_match": text_match,
        "text_mismatch": text_mismatch,
        "questions_all_chunks_in_kg": n_all,
        "per_question": per_question,
    }


def stage_b(questions: list, config: dict, args) -> dict:
    """向量检索召回测试。"""
    from graphrag.indexing.embedder import Embedder
    from graphrag.indexing.vector_index import VectorIndex

    indexing_cfg = config.get("indexing", {})
    index_name = args.index_name or indexing_cfg.get("index_name")
    model_name = args.embedding_model or indexing_cfg.get("embedding_model")
    mrl_dim = indexing_cfg.get("mrl_dim")
    if getattr(args, "mrl_dim", None) is not None:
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
    print(f"[StageB] Embedder ready in {time.time() - t0:.1f}s")

    t0 = time.time()
    if index_name:
        from graphrag.pipeline.index_pipeline import _resolve_index_paths
        index_path, metadata_path = _resolve_index_paths(config, index_name)
    else:
        index_path = get_path(config, "indexing.index_path")
        metadata_path = get_path(config, "indexing.metadata_path")
    vector_index = VectorIndex.load(
        str(index_path), str(metadata_path),
        use_gpu=indexing_cfg.get("use_gpu", False),
        gpu_id=indexing_cfg.get("gpu_id", 0),
    )
    print(f"[StageB] Index loaded in {time.time() - t0:.1f}s")

    # chunk 级索引（metadata 带 chunk_id）可直接按键匹配；
    # 边级索引需要 kg_store 反查 chunk_text 做文本比对
    is_chunk_index = bool(vector_index.metadata) and "chunk_id" in vector_index.metadata[0]
    kg_store = None
    if not is_chunk_index:
        from graphrag.kg.store import KGStore, create_backend_from_config
        t0 = time.time()
        kg_cfg = config.get("kg", {})
        backend = create_backend_from_config(kg_cfg)
        kg_store = KGStore(backend=backend)
        kg_store.load(str(get_path(config, "kg.graph_path")))
        print(f"[StageB] Graph loaded in {time.time() - t0:.1f}s (edge-level index)")
    else:
        print("[StageB] chunk-level index detected, matching by (source_file, page_id, chunk_id)")

    max_k = args.top_k
    k_points = [k for k in (10, 20, 50, 100) if k <= max_k]
    if max_k not in k_points:
        k_points.append(max_k)
    k_points.sort()

    per_question = []
    t0 = time.time()
    for i, q in enumerate(questions, 1):
        gold = q["_gold"]
        gold_pages = {(c["source_file"], c["page_id"]) for c in gold}
        gold_keys = {(c["source_file"], c["page_id"], c["chunk_id"]) for c in gold}
        gold_texts = {norm_text(c["chunk_text"]) for c in gold}

        qvec = embedder.encode([q["question"]])
        raw_results = vector_index.search(qvec, top_k=max_k)[0]

        # 检索结果 → (page 集合, chunk 集合)，保持顺序以便截断到各 k
        hit_pages = []
        hit_chunks = []  # chunk key（chunk 级索引）或 norm chunk_text（边级索引）
        seen_chunk = set()
        for triplet in raw_results:
            page = (triplet.get("source_file", ""), triplet.get("page_id", ""))
            if is_chunk_index:
                chunk = (triplet.get("source_file", ""), triplet.get("page_id", ""),
                         triplet.get("chunk_id", ""))
            else:
                metadata = kg_store.get_edge_metadata(
                    triplet.get("entity", ""), triplet.get("target", "")
                )
                chunk = norm_text(metadata.get("chunk_text", "")) if metadata else ""
            if not chunk or chunk in seen_chunk:
                continue
            seen_chunk.add(chunk)
            hit_pages.append(page)
            hit_chunks.append(chunk)

        rec = {"question_id": q.get("question_id"),
               "hop_count": q.get("hop_count"),
               "document_relationship": q.get("document_relationship"),
               "n_gold": len(gold)}
        gold_chunk_set = gold_keys if is_chunk_index else gold_texts
        for k in k_points:
            sub_pages = set(hit_pages[:k])
            sub_chunks = set(hit_chunks[:k])
            page_hits = len(gold_pages & sub_pages)
            chunk_hits = len(gold_chunk_set & sub_chunks)
            rec[f"page_recall@{k}"] = page_hits / len(gold_pages) if gold_pages else 0
            rec[f"chunk_recall@{k}"] = chunk_hits / len(gold_chunk_set) if gold_chunk_set else 0
            rec[f"page_full@{k}"] = page_hits == len(gold_pages)
            rec[f"chunk_full@{k}"] = chunk_hits == len(gold_chunk_set)
        per_question.append(rec)
        if i % 50 == 0:
            print(f"[StageB] {i}/{len(questions)} ({time.time() - t0:.0f}s)")

    # 聚合
    summary = {"k_points": k_points}
    for k in k_points:
        summary[f"page_recall@{k}"] = (
            sum(r[f"page_recall@{k}"] for r in per_question) / len(per_question)
        )
        summary[f"chunk_recall@{k}"] = (
            sum(r[f"chunk_recall@{k}"] for r in per_question) / len(per_question)
        )
        summary[f"page_full@{k}"] = (
            sum(1 for r in per_question if r[f"page_full@{k}"]) / len(per_question)
        )
        summary[f"chunk_full@{k}"] = (
            sum(1 for r in per_question if r[f"chunk_full@{k}"]) / len(per_question)
        )

    # 按 hop_count / category 细分（以最大 k 的 chunk_full 为准）
    k = k_points[-1]
    breakdown = {}
    for r in per_question:
        for dim in ("hop_count", "document_relationship"):
            key = f"{dim}={r[dim]}"
            b = breakdown.setdefault(key, {"n": 0, "full": 0})
            b["n"] += 1
            b["full"] += 1 if r[f"chunk_full@{k}"] else 0
    for key, b in breakdown.items():
        b["full_rate"] = b["full"] / b["n"] if b["n"] else 0

    return {
        "summary": summary,
        "breakdown_by_full_recall": breakdown,
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval recall diagnostic.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--stage", choices=["a", "b", "both"], default="both")
    parser.add_argument("--index-name", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--mrl-dim", type=int, default=None,
                        help="MRL 截取维度；0 表示不截取（需与索引构建时一致）")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="outputs/eval_recall.json")
    args = parser.parse_args()

    config = load_config(args.config)

    from graphrag.data.qa_loader import load_qa, list_questions
    qa_data = load_qa(str(get_path(config, "data.qa_path")))
    questions = list_questions(qa_data)
    if args.limit:
        questions = questions[: args.limit]
    for q in questions:
        q["_gold"] = extract_gold_chunks(q)
    n_no_gold = sum(1 for q in questions if not q["_gold"])
    print(f"Loaded {len(questions)} questions, {n_no_gold} without gold chunks")

    result = {}
    if args.stage in ("a", "both"):
        kg_glob = str(Path("data/FinReflectKG/data") / "*.parquet")
        result["stage_a"] = stage_a(questions, kg_glob)
        s = result["stage_a"]
        print(f"\n=== Stage A: KG 数据存在性 ===")
        print(f"gold chunks: {s['n_gold_chunks']} (unique {s['n_unique_gold']})")
        print(f"在 KG 中找到: {s['n_found_in_kg']}/{s['n_unique_gold']} "
              f"({s['kg_coverage']:.1%})")
        print(f"chunk_text 一致: {s['text_match']}, 不一致: {s['text_mismatch']}")
        print(f"全部证据都在 KG 中的问题: "
              f"{s['questions_all_chunks_in_kg']}/{s['n_questions']}")

    if args.stage in ("b", "both"):
        result["stage_b"] = stage_b(questions, config, args)
        s = result["stage_b"]["summary"]
        print(f"\n=== Stage B: 检索召回 ===")
        for k in s["k_points"]:
            print(f"k={k:4d}  page_recall={s[f'page_recall@{k}']:.1%}  "
                  f"chunk_recall={s[f'chunk_recall@{k}']:.1%}  "
                  f"page_full={s[f'page_full@{k}']:.1%}  "
                  f"chunk_full={s[f'chunk_full@{k}']:.1%}")
        print("\n按维度细分（最大 k 的 chunk_full）：")
        for key, b in sorted(result["stage_b"]["breakdown_by_full_recall"].items()):
            print(f"  {key}: {b['full']}/{b['n']} = {b['full_rate']:.1%}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
