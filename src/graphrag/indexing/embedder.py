"""文本嵌入模型封装。"""
import os
from typing import List

import numpy as np


class Embedder:
    """基于 sentence-transformers 的文本嵌入器。"""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = None,
        use_hf_mirror: bool = True,
        local_files_only: bool = False,
    ) -> None:
        """
        Args:
            model_name: sentence-transformers 模型名或本地路径。
            device: 运行设备，如 'cuda', 'cuda:0', 'cpu'。None 时自动选择。
            use_hf_mirror: 是否自动使用国内镜像（hf-mirror.com）下载模型。
            local_files_only: 是否只使用本地缓存，不联网下载。
        """
        self.model_name = model_name
        self.device = device
        self.use_hf_mirror = use_hf_mirror
        self.local_files_only = local_files_only
        self.model = None

    def _lazy_load(self) -> None:
        """延迟加载模型，避免没用到时占用显存/内存。"""
        if self.model is not None:
            return

        # 设置 HuggingFace 镜像（如果用户没有显式设置 HF_ENDPOINT）
        if self.use_hf_mirror and "HF_ENDPOINT" not in os.environ:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        # 如果模型已经下载过，使用 local_files_only 可以避免联网检查
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def encode(self, texts: List[str], batch_size: int = 256, show_progress_bar: bool = False) -> np.ndarray:
        """把文本列表编码为向量。

        Args:
            texts: 待编码文本列表。
            batch_size: 编码批量大小。
            show_progress_bar: 是否显示进度条。

        Returns:
            向量数组，shape 为 (len(texts), dim)。
        """
        self._lazy_load()

        # 过滤空字符串，sentence-transformers 对空字符串可能报错
        safe_texts = [t if t and str(t).strip() else " " for t in texts]

        vectors = self.model.encode(
            safe_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    @property
    def dim(self) -> int:
        """向量维度。"""
        self._lazy_load()
        return self.model.get_sentence_embedding_dimension()
