"""Garland frontend — FastAPI server (static SPA + live AGQ pipeline).

Serves the static SPA in this folder and exposes:

    GET  /api/health        -> {"status": "ok", "records": N, "pipeline": ...}
    GET  /api/records       -> [summary of each precomputed record]
    GET  /api/records/{id}  -> full record incl. trace (reasoning chain + evidence)
    GET  /api/graph/meta    -> dataset statistics (outputs/graph_meta.json)
    GET  /api/rules         -> dataset-wide GAR library
    POST /api/query         -> live query through the real AGQ pipeline
                               (Int → Plan → Ret ∪ (Ind → Ver)* → Syn)

Run from the repo root:

    uvicorn frontend.server:app --host 0.0.0.0 --port 8791

The pipeline (KG store, LLM client, metric store, AGQController) is loaded
lazily on the first /api/query call — loading the CSR graph pickle takes a
while, so the first live query is slow; subsequent ones are not.
Precomputed records are loaded from outputs/agq_eval20.json (GARLAND_DATA).
"""

from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = REPO_ROOT / "outputs" / "agq_eval20.json"

app = FastAPI(title="Garland frontend")


class QueryRequest(BaseModel):
    question: str


@lru_cache(maxsize=1)
def _records() -> list[dict]:
    path = Path(os.environ.get("GARLAND_DATA", DEFAULT_DATA))
    if not path.exists():
        return []
    with path.open() as f:
        data = json.load(f)
    # tolerate either a bare array or {"predictions": [...]}
    if isinstance(data, dict):
        data = data.get("predictions", [])
    return [r for r in data if isinstance(r, dict) and "id" in r]


@app.get("/api/health")
def health() -> dict:
    pipeline = "ready" if _PIPELINE is not None else ("error" if _PIPELINE_ERROR else "not_loaded")
    return {"status": "ok", "records": len(_records()), "pipeline": pipeline}


@app.get("/api/records")
def list_records() -> list[dict]:
    return [
        {
            "id": r["id"],
            "question": r.get("question", ""),
            "confidence": r.get("confidence"),
            "n_verified": r.get("n_verified"),
            "elapsed": r.get("elapsed"),
        }
        for r in _records()
    ]


@app.get("/api/records/{record_id}")
def get_record(record_id: int) -> dict:
    for r in _records():
        if r["id"] == record_id:
            return r
    raise HTTPException(status_code=404, detail=f"record {record_id} not found")


@app.get("/api/graph/meta")
def graph_meta() -> dict:
    """Dataset-level graph statistics (Neo4j apoc.meta.stats-style).

    Built offline by scripts/build_graph_meta.py -> outputs/graph_meta.json.
    Override path with the GARLAND_META env var.
    """
    path = Path(os.environ.get("GARLAND_META", REPO_ROOT / "outputs" / "graph_meta.json"))
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="graph meta not built — run scripts/build_graph_meta.py",
        )
    with path.open() as f:
        return json.load(f)


def _derive_rules() -> list[dict]:
    """Placeholder rule library: dataset-wide GARs harvested from the
    precomputed traces (deduped by pattern+premise, best stats kept).

    The real backend should write verified dataset-wide rules to
    outputs/rules_library.json (set GARLAND_RULES to override); this
    derivation only exists so the UI is demonstrable today.
    """
    best: dict[tuple, dict] = {}
    for r in _records():
        for rnd in (r.get("trace") or {}).get("rounds", []):
            for c in rnd.get("candidates", []):
                gp = c.get("graph_pattern") or {}
                ev = c.get("evidence") or {}
                key = (gp.get("source"), gp.get("relationship"), c.get("premise"))
                cand_stats = (ev.get("confidence") or 0, ev.get("support") or 0)
                rule = best.get(key)
                if rule is None:
                    seen = 1
                else:
                    rule["seen_in"] += 1
                    if cand_stats <= (rule.get("confidence") or 0, rule.get("support") or 0):
                        continue
                    seen = rule["seen_in"]
                best[key] = {
                    "premise": c.get("premise"),
                    "target": r.get("trace", {}).get("int", {}).get("target") or c.get("target"),
                    "graph_pattern": gp,
                    "operator": c.get("operator"),
                    "status": c.get("status"),
                    "support": ev.get("support"),
                    "confidence": ev.get("confidence"),
                    "coverage": ev.get("coverage"),
                    "seen_in": seen,
                }
    rules = list(best.values())
    rank = {"supported": 0, "suspended": 1, "unknown": 2, "refuted": 3}
    rules.sort(key=lambda x: (rank.get(x["status"], 4), -(x["confidence"] or 0)))
    for i, rule in enumerate(rules, 1):
        rule["id"] = i
    return rules


@app.get("/api/rules")
def rules_library() -> dict:
    """Dataset-wide GAR library. Prefers outputs/rules_library.json
    (env GARLAND_RULES); falls back to rules derived from traces."""
    path = Path(os.environ.get("GARLAND_RULES", REPO_ROOT / "outputs" / "rules_library.json"))
    if path.exists():
        with path.open() as f:
            rules = json.load(f)
    else:
        rules = _derive_rules()
    return {"count": len(rules), "rules": rules}


# --- live AGQ pipeline (lazy singleton) -------------------------------------

_PIPELINE = None
_PIPELINE_ERROR: str | None = None


def _get_pipeline():
    """Load the AGQ pipeline once (KG store + LLM + metric store + controller).

    Mirrors scripts/run_agq.py. The first call loads the CSR graph pickle
    (~1.6 GB) and can take a minute; the result is cached process-wide.
    """
    global _PIPELINE, _PIPELINE_ERROR
    if _PIPELINE is not None:
        return _PIPELINE
    if _PIPELINE_ERROR is not None:
        raise HTTPException(status_code=503, detail=f"pipeline unavailable: {_PIPELINE_ERROR}")
    try:
        src = str(REPO_ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)

        from graphrag.agq.controller import AGQController
        from graphrag.generation.llm_client import LLMClient
        from graphrag.kg.schema import GraphMeta
        from graphrag.kg.store import KGStore, create_backend_from_config
        from graphrag.utils.config import get_path, load_config

        config = load_config(None)
        backend = create_backend_from_config(config.get("kg", {}))
        store = KGStore(backend=backend)
        store.load(str(get_path(config, "kg.graph_path")))

        # Ret layer: chunk-level vector retrieval (mirrors scripts/ask.py)
        retriever = None
        chunk_index = REPO_ROOT / "outputs" / "indexes" / "bge-m3-chunks-1024"
        if (chunk_index / "vector_index.faiss").exists():
            from graphrag.indexing.embedder import Embedder
            from graphrag.retrieval.chunk_retriever import ChunkRetriever

            embedder = Embedder(model_name="BAAI/bge-m3", device="cpu",
                                backend="sentence-transformers", mrl_dim=None,
                                local_files_only=True)
            _ = embedder.dim  # trigger model load
            retriever = ChunkRetriever(str(chunk_index), embedder)

        gen = config.get("generation", {})
        llm = LLMClient(
            provider=gen.get("provider", "openai"),
            model=gen.get("model", "deepseek-v4-flash"),
            api_base=gen.get("api_base"),
            api_key=gen.get("api_key"),
            temperature=gen.get("temperature", 0.0),
            max_tokens=8192,
        )

        metric_store = None
        glossary = None
        metrics_path = REPO_ROOT / "outputs" / "indexes" / "metrics.parquet"
        if metrics_path.exists():
            from graphrag.metrics.glossary import MetricGlossary
            from graphrag.metrics.store import MetricStore

            metric_store = MetricStore(str(metrics_path))
            metric_store._load_slim()
            glossary = MetricGlossary.load_if_exists(str(metrics_path))

        _PIPELINE = AGQController(
            llm, store, max_rounds=2, debug=False,
            retriever=retriever,
            metric_store=metric_store, glossary=glossary,
            graph_meta=GraphMeta.load_if_exists(),
        )
    except HTTPException:
        raise
    except Exception as e:  # cache the failure instead of retrying every request
        _PIPELINE_ERROR = str(e)
        raise HTTPException(status_code=503, detail=f"pipeline failed to load: {e}")
    return _PIPELINE


@app.post("/api/query")
def query(req: QueryRequest) -> dict:
    """Live query through the AGQ pipeline. Returns the same record shape as
    the precomputed samples (trace uses the current goals-based schema)."""
    ctrl = _get_pipeline()
    t0 = time.time()
    try:
        trace = ctrl.answer(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"pipeline error: {e}")
    # 与 scripts/ask.py 共用同一份报告契约（前端主体仍用完整 trace，
    # report 提供紧凑的 rules / reasoning_chain 摘要，便于对齐 CLI 输出）
    from graphrag.agq.report import build_report

    report = build_report(trace)
    statuses = [
        c.get("status")
        for g in trace.get("goals", [])
        for c in g.get("candidates", [])
    ] + [
        c.get("status")
        for g in trace.get("goals", [])
        for r in g.get("rounds", [])
        for c in r.get("candidates", [])
    ]
    return {
        "id": int(t0 * 1000) % 100_000_000,
        "question": req.question,
        "answer_text": trace.get("answer_text", ""),
        "confidence": (trace.get("answer") or {}).get("confidence", "insufficient"),
        "n_verified": statuses.count("supported"),
        "statuses": statuses,
        "trace": trace,
        "report": report,
        "elapsed": time.time() - t0,
    }


# --- static SPA (mounted last so /api/* wins) -----------------------------

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="spa")
