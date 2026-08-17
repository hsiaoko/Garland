"""重排序器：用 cross-encoder 对检索结果重新排序。"""
import os
from typing import List, Optional, Tuple

import numpy as np


class Reranker:
    """基于 cross-encoder 的重排序器。

    用 BGE-Reranker 等模型计算 (query, document) 相关性分数，
    对检索到的三元组按分数重新排序。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        use_hf_mirror: bool = True,
        local_files_only: bool = False,
        max_length: int = 512,
    ) -> None:
        """
        Args:
            model_name: cross-encoder 模型名或本地路径。
            device: 运行设备，如 'cuda', 'cuda:0', 'cpu'。
            use_hf_mirror: 是否自动使用国内镜像。
            local_files_only: 是否只使用本地缓存。
            max_length: 最大序列长度。
        """
        self.model_name = model_name
        self.device = device
        self.use_hf_mirror = use_hf_mirror
        self.local_files_only = local_files_only
        self.max_length = max_length
        self.model = None
        self.tokenizer = None

    def _lazy_load(self) -> None:
        """延迟加载模型。"""
        if self.model is not None:
            return

        if self.use_hf_mirror and "HF_ENDPOINT" not in os.environ:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )

        if self.device:
            import torch
            device = torch.device(self.device) if isinstance(self.device, str) else self.device
            self.model = self.model.to(device)
        self.model.eval()

    def score(self, query: str, documents: List[str]) -> List[float]:
        """计算 query 与每个 document 的相关性分数。

        Args:
            query: 查询文本。
            documents: 文档文本列表。

        Returns:
            分数列表，与 documents 一一对应。
        """
        self._lazy_load()

        pairs = [[query, doc] for doc in documents]
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        if self.device:
            import torch
            device = torch.device(self.device) if isinstance(self.device, str) else self.device
            inputs = {k: v.to(device) for k, v in inputs.items()}

        import torch
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = outputs.logits.squeeze(-1).cpu().numpy()

        return scores.tolist()

    def rerank(
        self, query: str, documents: List[str], top_k: Optional[int] = None
    ) -> List[Tuple[int, float]]:
        """对 documents 重排序，返回 (index, score) 列表。

        Args:
            query: 查询文本。
            documents: 文档文本列表。
            top_k: 返回前 k 个，None 表示全部返回。

        Returns:
            (index, score) 列表，按分数降序排列。
        """
        scores = self.score(query, documents)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked
