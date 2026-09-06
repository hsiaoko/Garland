"""SOTA baseline 复现（essence 级，复用本项目的 benchmark、图与索引）。

两个 baseline 共用同一套数据资产（CSR 图 / chunk 向量索引 / LLM 网关），
与本项目 AGQ 管线同题同库对比：

- ``HippoRAGBaseline`` — HippoRAG（NeurIPS 2024, arXiv:2405.14831）与
  HippoRAG 2（ICML 2025, arXiv:2502.14802）核心机制的复现：
  查询实体链接 → 实体图 Personalized PageRank（damping=0.5，查询实体
  为 teleport）→ passage 得分 = 其包含实体的 PPR 分加总 + dense 检索
  加分（HippoRAG 2 混合）→ top passages 交 LLM 回答。
  图直接复用本项目 CSR（对称化），实体→passage 映射由
  ``scripts/build_hipporag_index.py`` 离线构建。

- ``GraphSearchBaseline`` — GraphSearch（arXiv:2509.22009）核心机制的
  复现：查询分解 → 双通道检索（语义 = chunk 向量检索；结构 = 实体
  1-hop 三元组）→ LLM 反思（证据充分性判断 + 改写查询）多轮循环 →
  汇总回答。

两者都是"检索 + 生成"基线：不做规则归纳与验证，答案无可信等级——
这正是与 AGQ 的对比点。
"""
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from graphrag.generation.llm_client import LLMClient
from graphrag.kg.store import KGStore

# ---------------------------------------------------------------- prompts

_ENTITY_EXTRACT_PROMPT = """Extract the named entities from the question below
(companies, people, products, financial metrics, regions, regulations, events).
Return ONLY a JSON array of strings, e.g. ["AIG", "Validus Re"].
Use the exact surface forms from the question. No explanation.

Question: {question}"""

_ANSWER_PROMPT = """You are a financial QA assistant. Answer the question based
ONLY on the retrieved passages below. Be concise and cite sources as
(file#page) when possible. If the passages do not contain the answer,
say so explicitly.

Question: {question}

Passages:
{passages}

Answer:"""

_GRAPHSEARCH_DECOMPOSE_PROMPT = """Decompose the question into 1-3 standalone
search queries that together gather the evidence needed to answer it.
Return ONLY a JSON array of query strings. No explanation.

Question: {question}"""

_GRAPHSEARCH_REFLECT_PROMPT = """You are verifying retrieval sufficiency for a QA task.

Question: {question}

Evidence collected so far:
{evidence}

Do you have enough evidence to answer the question? If yes, return
{{"enough": true}}. If not, return {{"enough": false, "new_queries": [...]}}
with 1-3 refined search queries targeting the missing pieces.
Return ONLY the JSON object."""

# ------------------------------------------------------------- helpers


def _extract_query_entities(llm: Optional[LLMClient], question: str) -> List[str]:
    """查询实体抽取：LLM 优先（HippoRAG 用 LLM 做 query NER），
    规则兜底（大写词组 n-gram）。"""
    if llm is not None:
        try:
            raw = llm.chat([{"role": "user", "content":
                             _ENTITY_EXTRACT_PROMPT.format(question=question)}])
            m = re.search(r"\[.*\]", raw, re.S)
            ents = json.loads(m.group(0)) if m else []
            ents = [str(e).strip() for e in ents if str(e).strip()]
            if ents:
                return ents
        except Exception:
            pass
    # 兜底：连续大写词 / 全大写缩写（AIG, Validus Re, Charles H. Robbins）
    spans = re.findall(r"(?:[A-Z][\w&.-]*(?:\s+|$))+", question)
    return [s.strip() for s in spans if len(s.strip()) > 1]


def _link_entities(store: KGStore, names: List[str],
                   max_linked: int = 8) -> List[str]:
    """实体名 → 图节点（find_node：精确 → 忽略大小写 → 子串）。"""
    linked: List[str] = []
    for name in names:
        for cand in (name, name.lower(),
                     name.lower().replace("'s", "").strip()):
            node = store.find_node(cand)
            if node and node not in linked:
                linked.append(node)
                break
        if len(linked) >= max_linked:
            break
    return linked


def _format_passages(facts: List[Dict[str, Any]], limit: int = 10,
                     width: Optional[int] = None) -> str:
    """passage 渲染：默认给全文（chunk 索引已按 1024 token 切块，
    RAG 惯例是全块进 prompt——截断会切掉块中部的决定性内容）。"""
    lines = []
    for f in facts[:limit]:
        loc = f.get("source_file") or ""
        page = f.get("page_id")
        if loc and page is not None:
            loc = f"{loc}#{page}"
        text = str(f.get("chunk_text") or "")
        if width:
            text = text[:width]
        lines.append(f"[{loc}]\n{text}")
    return "\n\n".join(lines)


# ------------------------------------------------------------- HippoRAG


class HippoRAGBaseline:
    """HippoRAG 复现：实体图 PPR + passage 聚合 + dense 混合 + LLM 回答。"""

    def __init__(self, store: KGStore, retriever: Any,
                 llm: Optional[LLMClient],
                 entity_passages_path: str =
                 "outputs/indexes/hipporag/entity_passages.parquet",
                 damping: float = 0.5) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.damping = damping
        self.entity_passages_path = entity_passages_path
        self._graph = None          # scipy row-normalized sym graph
        self._name2lid: Optional[Dict[str, int]] = None
        self._pairs = None          # (lid:int32, chunk_row:int32) np arrays

    # -- 图与映射（惰性加载/构建） --------------------------------------

    def _scipy_graph(self):
        """CSR → scipy 对称化行归一转移矩阵（PPR 的 P）。"""
        if self._graph is not None:
            return self._graph
        from scipy.sparse import csr_matrix
        csr = self.store.backend.csr
        n = csr.num_vertices
        indptr = np.asarray(csr.out_offset, dtype=np.int64)
        indices = np.asarray(csr.outgoing_edges, dtype=np.int32)
        data = np.ones(len(indices), dtype=np.float64)
        a = csr_matrix((data, indices, indptr), shape=(n, n))
        a = a + a.T  # 对称化（HippoRAG 的 OpenIE 图按无向处理）
        deg = np.asarray(a.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        self._graph = a.multiply(1.0 / deg[:, None]).tocsr()
        # 名字 → 局部 id
        backend = self.store.backend
        self._name2lid = {
            name: int(csr.global_id_to_local_id(gid))
            for name, gid in backend.name_to_id.items()
        }
        return self._graph

    def _load_pairs(self) -> None:
        """实体→passage 映射（lid, chunk_row 两个 numpy 数组）。"""
        if self._pairs is not None:
            return
        import pandas as pd
        df = pd.read_parquet(self.entity_passages_path)
        self._scipy_graph()  # 确保 name2lid 就绪
        lid = df["entity"].map(self._name2lid)
        keep = lid.notna()
        self._pairs = (
            lid[keep].astype(np.int32).to_numpy(),
            df.loc[keep, "chunk_row"].to_numpy(dtype=np.int32),
        )

    # -- PPR -----------------------------------------------------------

    def _ppr(self, seed_names: List[str], max_iter: int = 50,
             tol: float = 1e-6) -> np.ndarray:
        """以查询实体为 teleport 的 Personalized PageRank（幂迭代）。"""
        p = self._scipy_graph()
        n = p.shape[0]
        lids = [self._name2lid[s] for s in seed_names if s in self._name2lid]
        teleport = np.zeros(n, dtype=np.float64)
        if lids:
            teleport[np.array(lids)] = 1.0 / len(lids)
        else:  # 一个实体都没链上：均匀 teleport 退化为全局 PageRank
            teleport[:] = 1.0 / n
        pr = teleport.copy()
        for _ in range(max_iter):
            new = self.damping * (p.T @ pr) + (1.0 - self.damping) * teleport
            if np.abs(new - pr).sum() < tol:
                pr = new
                break
            pr = new
        return pr

    # -- 主流程 ---------------------------------------------------------

    def answer(self, question: str, top_k: int = 10,
               dense_k: int = 40) -> Dict[str, Any]:
        t0 = time.time()
        entities = _extract_query_entities(self.llm, question)
        linked = _link_entities(self.store, entities)
        print(f"[HippoRAG] entities={entities} linked={linked}", flush=True)

        pr = self._ppr(linked)
        self._load_pairs()
        lids, rows = self._pairs
        # passage PPR 分 = 其包含实体的 PPR 分加总（官方做法）
        ppr_score = np.bincount(rows, weights=pr[lids],
                                minlength=len(self.retriever.chunk_texts))

        # dense 通道（HippoRAG 2：PPR 分 + dense 相似度加分）
        dense_facts = self.retriever(question, top_k=dense_k) \
            if self.retriever is not None else []
        dense_score = np.zeros_like(ppr_score)
        for rank, f in enumerate(dense_facts):
            r = f.get("chunk_row")
            if r is not None:
                dense_score[r] = 1.0 - rank / max(len(dense_facts), 1)

        def _norm(v: np.ndarray) -> np.ndarray:
            mx = v.max()
            return v / mx if mx > 0 else v

        final = _norm(ppr_score) + _norm(dense_score)
        top_rows = np.argpartition(-final, top_k)[:top_k]
        top_rows = top_rows[np.argsort(-final[top_rows])]

        passages = []
        for r in top_rows:
            meta = self.retriever.vector_index.metadata[r] \
                if hasattr(self.retriever.vector_index, "metadata") else {}
            passages.append({
                "chunk_row": int(r),
                "chunk_text": self.retriever.chunk_texts[r],
                "source_file": meta.get("source_file"),
                "page_id": meta.get("page_id"),
                "ticker": meta.get("ticker"),
                "year": meta.get("year"),
                "score": float(final[r]),
                "ppr_score": float(ppr_score[r]),
                "dense_score": float(dense_score[r]),
            })

        if self.llm is not None:
            text = self.llm.chat([{"role": "user", "content":
                                   _ANSWER_PROMPT.format(
                                       question=question,
                                       passages=_format_passages(passages))}])
        else:
            text = "(no LLM) top passages:\n" + _format_passages(passages, 5)
        return {
            "question": question, "model": "hipporag", "answer": text,
            "elapsed": time.time() - t0, "linked_entities": linked,
            "retrieved": [{k: v for k, v in p.items() if k != "chunk_text"}
                          for p in passages],
        }


# ------------------------------------------------------------- GraphSearch


class GraphSearchBaseline:
    """GraphSearch 复现：分解 → 双通道检索 → 反思 的 agentic 多轮循环。"""

    def __init__(self, store: KGStore, retriever: Any, llm: LLMClient,
                 max_rounds: int = 3) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.max_rounds = max_rounds

    # -- 双通道检索 -----------------------------------------------------

    def _semantic_channel(self, query: str, top_k: int = 5
                          ) -> List[Dict[str, Any]]:
        if self.retriever is None:
            return []
        return self.retriever(query, top_k=top_k)

    def _structural_channel(self, query: str,
                            per_entity: int = 12) -> List[str]:
        """结构通道：链接查询实体 → 1-hop 三元组（截断到 per_entity 条）。"""
        names = _extract_query_entities(self.llm, query)
        linked = _link_entities(self.store, names, max_linked=4)
        triplets: List[str] = []
        for node in linked:
            for nbr, rel, d in self.store.get_neighbors(node)[:per_entity]:
                triplets.append(f"({node})-[{rel}]->({nbr})"
                                if d == "out" else
                                f"({nbr})-[{rel}]->({node})")
        return list(dict.fromkeys(triplets))

    # -- 主流程 ---------------------------------------------------------

    def answer(self, question: str) -> Dict[str, Any]:
        t0 = time.time()
        try:
            raw = self.llm.chat([{"role": "user", "content":
                                  _GRAPHSEARCH_DECOMPOSE_PROMPT.format(
                                      question=question)}])
            m = re.search(r"\[.*\]", raw, re.S)
            queries = json.loads(m.group(0)) if m else [question]
        except Exception:
            queries = [question]
        queries = [str(q) for q in queries][:3] or [question]
        print(f"[GraphSearch] decomposed: {queries}", flush=True)

        passages: List[Dict[str, Any]] = []
        triplets: List[str] = []
        seen_rows = set()
        rounds = 0
        for rnd in range(1, self.max_rounds + 1):
            rounds = rnd
            for q in queries:
                for f in self._semantic_channel(q):
                    r = f.get("chunk_row")
                    if r not in seen_rows:
                        seen_rows.add(r)
                        passages.append(f)
                triplets.extend(self._structural_channel(q))
            triplets = list(dict.fromkeys(triplets))[:60]
            print(f"[GraphSearch] round {rnd}: {len(passages)} passages, "
                  f"{len(triplets)} triplets", flush=True)

            if rnd == self.max_rounds:
                break
            evidence = _format_passages(passages, limit=8, width=400)
            evidence += "\n\nGraph triplets:\n" + "\n".join(triplets[:20])
            try:
                raw = self.llm.chat([{"role": "user", "content":
                                      _GRAPHSEARCH_REFLECT_PROMPT.format(
                                          question=question,
                                          evidence=evidence)}])
                m = re.search(r"\{.*\}", raw, re.S)
                verdict = json.loads(m.group(0)) if m else {"enough": True}
            except Exception:
                break
            if verdict.get("enough"):
                print(f"[GraphSearch] round {rnd}: evidence sufficient",
                      flush=True)
                break
            queries = [str(q) for q in
                       (verdict.get("new_queries") or [])][:3]
            if not queries:
                break
            print(f"[GraphSearch] refined queries: {queries}", flush=True)

        prompt_evidence = _format_passages(passages, limit=12)
        if triplets:
            prompt_evidence += "\n\nGraph triplets:\n" + "\n".join(triplets[:30])
        text = self.llm.chat([{"role": "user", "content":
                               _ANSWER_PROMPT.format(
                                   question=question,
                                   passages=prompt_evidence)}])
        return {
            "question": question, "model": "graphsearch", "answer": text,
            "elapsed": time.time() - t0, "rounds": rounds,
            "retrieved": [{k: v for k, v in p.items() if k != "chunk_text"}
                          for p in passages[:12]],
            "triplets": triplets[:30],
        }
