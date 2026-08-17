"""chunk 级向量检索器：AGQ Ret 层的最简 sentence-embedding 检索。

加载 chunk 级 FAISS 索引（scripts/build_chunk_index.py 的产物：
vector_index.faiss + metadata.json + chunks.parquet，按 chunk 去重、
与图边解耦），用与索引一致的嵌入模型编码查询，返回 top-k chunk 证据。

控制器接口：`retriever(query_text) -> List[dict]`，dict 含
chunk_text / source_file / page_id / ticker / year。
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from graphrag.indexing.vector_index import VectorIndex


class ChunkRetriever:
    """chunk 级语义检索（最简 RAG：embed query → FAISS top-k → 取全文）。"""

    def __init__(self, index_dir: str, embedder: Any) -> None:
        self.index_dir = Path(index_dir)
        self.embedder = embedder
        self.vector_index = VectorIndex.load(
            str(self.index_dir / "vector_index.faiss"),
            str(self.index_dir / "metadata.json"),
        )
        self.chunk_texts = pd.read_parquet(
            self.index_dir / "chunks.parquet", columns=["chunk_text"]
        )["chunk_text"].tolist()

    def __call__(self, query_text: str, top_k: int = 5,
                 tickers: Optional[List[str]] = None,
                 years: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """检索 top-k chunk 证据。

        tickers：公司过滤（743 家公司的近重复财报里不锁公司会被淹）；
        years：年份软偏好（匹配年份的排前面，不够再拿其他年份补）。"""
        oversample = top_k * 8 if tickers else top_k
        vec = self.embedder.encode([query_text])
        results = self.vector_index.search(vec, top_k=oversample)[0]
        if tickers:
            wanted = {str(t).upper() for t in tickers}
            results = [it for it in results
                       if str(it.get("ticker") or "").upper() in wanted]
        if years:
            yr = {int(y) for y in years}
            results.sort(key=lambda it: 0 if it.get("year") in yr else 1)
        facts = []
        for item in results[:top_k]:
            row = item.get("chunk_row")
            text = self.chunk_texts[row] if row is not None else ""
            if not text:
                continue
            facts.append({
                "chunk_text": text,
                "source_file": item.get("source_file"),
                "page_id": item.get("page_id"),
                "chunk_id": item.get("chunk_id"),
                "ticker": item.get("ticker"),
                "year": item.get("year"),
            })
        return facts
