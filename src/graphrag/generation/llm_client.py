"""LLM 客户端封装，兼容 OpenAI 格式。"""
import time
from typing import Dict, Optional


class LLMClient:
    """调用大语言模型生成答案。

    支持 OpenAI 官方 API 或任何兼容 OpenAI 接口的本地/第三方服务
    （如 vLLM、Ollama、llama.cpp server 等）。
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-3.5-turbo",
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 120.0,     # 单次请求超时（秒），防止 API 挂死阻塞批处理
        max_retries: int = 2,       # 超时/API 错误后的重试次数
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = None

    def _lazy_init(self) -> None:
        """延迟初始化 openai 客户端。"""
        if self.client is not None:
            return

        try:
            import openai
        except ImportError as e:
            raise ImportError(
                "openai package is required for LLMClient. "
                "Please install it with: pip install openai"
            ) from e

        if self.provider != "openai":
            raise ValueError(f"Unsupported provider: {self.provider}")

        self.client = openai.OpenAI(
            base_url=self.api_base,
            api_key=self.api_key or "sk-no-key-required",
            timeout=self.timeout,
        )

    def chat(self, messages: list) -> str:
        """传入对话消息，返回模型回复文本。

        超时或 API 错误时按 max_retries 重试（间隔递增），
        全部失败抛异常，由上层决定跳过或降级。

        Args:
            messages: OpenAI 风格的消息列表，如 [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
            ]

        Returns:
            模型回复的文本内容。
        """
        self._lazy_init()

        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                print(f"  [LLM] request failed ({type(e).__name__}), "
                      f"retry {attempt + 1}/{self.max_retries}", flush=True)
                time.sleep(2 * (attempt + 1))
        raise last_err

    def complete(self, prompt: str) -> str:
        """单轮补全。

        Args:
            prompt: 用户输入文本。

        Returns:
            模型回复文本。
        """
        return self.chat([{"role": "user", "content": prompt}])
