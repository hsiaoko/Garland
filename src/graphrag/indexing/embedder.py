"""文本嵌入模型封装。"""
import os
from typing import List, Optional

import numpy as np


class Embedder:
    """文本嵌入器，支持 sentence-transformers 和 vLLM 两种后端。"""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = None,
        use_hf_mirror: bool = True,
        local_files_only: bool = False,
        backend: str = "sentence-transformers",
        gpu_memory_utilization: float = 0.8,
        max_model_len: Optional[int] = None,
        mrl_dim: Optional[int] = None,
    ) -> None:
        """
        Args:
            model_name: 模型名或本地路径。
            device: 运行设备，如 'cuda', 'cuda:0', 'cpu'。None 时自动选择。
            use_hf_mirror: 是否自动使用国内镜像（hf-mirror.com）下载模型。
            local_files_only: 是否只使用本地缓存，不联网下载。
            backend: 嵌入后端，``sentence-transformers`` 或 ``vllm``。
            gpu_memory_utilization: vLLM 的 GPU 显存利用率（0-1），仅 vLLM 有效。
            max_model_len: 最大序列长度，仅 vLLM 有效。
            mrl_dim: MRL 截取维度，如 128。None 表示不截取。
        """
        if backend not in ("sentence-transformers", "vllm"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.model_name = model_name
        self.device = device
        self.use_hf_mirror = use_hf_mirror
        self.local_files_only = local_files_only
        self.backend = backend
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len
        self.mrl_dim = mrl_dim
        self.model = None
        self._tokenizer = None

    def _lazy_load(self) -> None:
        """延迟加载模型，避免没用到时占用显存/内存。"""
        if self.model is not None:
            return

        # 设置 HuggingFace 镜像（如果用户没有显式设置 HF_ENDPOINT）
        if self.use_hf_mirror and "HF_ENDPOINT" not in os.environ:
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        if self.backend == "sentence-transformers":
            self._load_sentence_transformers()
        else:
            self._load_vllm()

    def _load_sentence_transformers(self) -> None:
        """加载 sentence-transformers 模型。"""
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            local_files_only=self.local_files_only,
        )

    def _load_vllm(self) -> None:
        """加载 vLLM 嵌入模型。"""
        from vllm import LLM

        kwargs = {
            "model": self.model_name,
            "runner": "pooling",
            "convert": "embed",
            "gpu_memory_utilization": self.gpu_memory_utilization,
        }
        if self.max_model_len is not None:
            kwargs["max_model_len"] = self.max_model_len

        self.model = LLM(**kwargs)

    def encode(
        self,
        texts: List[str],
        batch_size: int = 256,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """把文本列表编码为向量。

        Args:
            texts: 待编码文本列表。
            batch_size: 编码批量大小（vLLM 后端会忽略，由 vLLM 自动调度）。
            show_progress_bar: 是否显示进度条。

        Returns:
            向量数组，shape 为 (len(texts), dim)。
        """
        self._lazy_load()

        # 过滤空字符串
        safe_texts = [t if t and str(t).strip() else " " for t in texts]

        if self.backend == "sentence-transformers":
            vectors = self.model.encode(
                safe_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
        else:
            # vLLM 后端：分批截断 + 编码，避免一次性处理全部文本导致内存爆炸
            vectors = self._encode_vllm_batched(safe_texts, batch_size, show_progress_bar)

        vectors = np.asarray(vectors, dtype=np.float32)

        # MRL 维度截取
        if self.mrl_dim is not None and vectors.shape[1] > self.mrl_dim:
            vectors = vectors[:, : self.mrl_dim]

        return vectors

    def _encode_vllm_batched(
        self,
        texts: List[str],
        batch_size: int,
        show_progress_bar: bool,
    ) -> np.ndarray:
        """vLLM 分批编码，每批先截断再编码。"""
        all_vectors = []
        # 用较大的内部 batch，减少 vLLM 调用次数
        inner_batch = max(batch_size * 4, 1024)

        for start in range(0, len(texts), inner_batch):
            batch_texts = texts[start : start + inner_batch]
            if self.max_model_len is not None:
                batch_texts = self._truncate_texts(batch_texts, self.max_model_len)
            outputs = self.model.embed(batch_texts)
            batch_vectors = np.array(
                [o.outputs.embedding for o in outputs], dtype=np.float32
            )
            all_vectors.append(batch_vectors)

        return np.vstack(all_vectors)

    def _truncate_texts(self, texts: List[str], max_tokens: int) -> List[str]:
        """用 tokenizer 截断超过 max_tokens 的文本。

        注意：保留开头和结尾，中间截断，因为财报文本的关键信息通常在首尾。
        """
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        truncated = []
        for text in texts:
            tokens = self._tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) <= max_tokens:
                truncated.append(text)
            else:
                # 保留开头 3/4 和结尾 1/4，为 " ... " 连接符留出 4 token 空间
                head_len = int((max_tokens - 4) * 0.75)
                tail_len = max_tokens - 4 - head_len
                head = self._tokenizer.decode(tokens[:head_len], skip_special_tokens=True)
                tail = self._tokenizer.decode(tokens[-tail_len:], skip_special_tokens=True)
                truncated.append(head + " ... " + tail)
        return truncated

    @property
    def dim(self) -> int:
        """向量维度。"""
        self._lazy_load()
        if self.backend == "sentence-transformers":
            base_dim = self.model.get_embedding_dimension()
        else:
            # vLLM：从模型配置读取维度
            base_dim = self.model.llm_engine.model_config.get_hidden_size()

        if self.mrl_dim is not None and base_dim > self.mrl_dim:
            return self.mrl_dim
        return base_dim
