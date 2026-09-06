"""LLM 客户端封装，兼容 OpenAI 格式。"""
import time
from typing import Dict, Optional


def _call_with_deadline(fn, deadline: float):
    """墙钟死线内执行 fn；超时抛 TimeoutError（底层线程弃置不管）。

    httpx 的请求超时是"每次 socket 读"的超时——思考模型持续滴 token
    时永不触发（实测 115s 思考顶着 40s timeout 跑完），只有客户端
    墙钟中止能封住尾延迟。"""
    import queue
    import threading
    q: "queue.Queue" = queue.Queue(maxsize=1)

    def _run():
        try:
            q.put(("ok", fn()))
        except Exception as exc:  # noqa: BLE001 - 透传给主线程
            q.put(("err", exc))

    threading.Thread(target=_run, daemon=True).start()
    try:
        status, val = q.get(timeout=deadline)
    except queue.Empty:
        raise TimeoutError(f"LLM call exceeded {deadline:.0f}s wall clock")
    if status == "err":
        raise val
    return val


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
        disable_thinking: bool = False,  # 推理模型关闭思考（思考 token 计入
                                         # max_tokens，会把 content 挤成空串）
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_base = api_base
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking
        self.client = None
        # 调用统计（性能诊断）：次数/累计秒数/慢调用（>10s 即打印）
        import threading
        self._stat_lock = threading.Lock()
        self.n_calls = 0
        self.total_secs = 0.0
        self.slow_calls: list = []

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

    def chat(self, messages: list, disable_thinking: Optional[bool] = None,
             timeout: Optional[float] = None) -> str:
        """传入对话消息，返回模型回复文本。

        超时或 API 错误时按 max_retries 重试（间隔递增），
        全部失败抛异常，由上层决定跳过或降级。

        Args:
            messages: OpenAI 风格的消息列表，如 [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
            ]
            disable_thinking: 逐次调用覆盖实例默认。结构化抽取（Int/Plan/
                Ind/Syn）关思考（快且 content 不会被思考 token 挤空）；
                判断类调用（数值消歧）开思考（质量明显更好）。
            timeout: 逐次调用覆盖实例超时。开思考的判定调用用它封顶
                尾延迟——超时后自动降级：后续重试改关思考（同一 prompt，
                质量优先但不被 55s+ 的思考拖死）。

        Returns:
            模型回复的文本内容。
        """
        self._lazy_init()

        t_call = time.time()
        last_err = None
        thinking_off = self.disable_thinking if disable_thinking is None \
            else disable_thinking
        extra = ({"extra_body": {"thinking": {"type": "disabled"}}}
                 if thinking_off else {})
        req_timeout = timeout or self.timeout
        for attempt in range(self.max_retries + 1):
            try:
                _create = lambda: self.client.chat.completions.create(  # noqa: E731
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=req_timeout,
                    **extra,
                )
                # 传了逐次 timeout（判定调用尾延迟封顶）→ 墙钟死线执行
                response = (_call_with_deadline(_create, req_timeout)
                            if timeout is not None else _create())
                content = response.choices[0].message.content or ""
                elapsed = time.time() - t_call
                with self._stat_lock:
                    self.n_calls += 1
                    self.total_secs += elapsed
                if elapsed > 10.0:
                    hint = (str(messages[-1].get("content") or "")
                            [:60].replace("\n", " "))
                    print(f"  [LLM] slow call {elapsed:.1f}s "
                          f"(thinking {'OFF' if thinking_off else 'ON'}): "
                          f"{hint}", flush=True)
                    with self._stat_lock:
                        self.slow_calls.append((elapsed, thinking_off, hint))
                return content
            except Exception as e:
                last_err = e
                # 开思考的调用超时/失败后降级：改关思考重试（尾延迟封顶）
                if not thinking_off:
                    thinking_off = True
                    extra = {"extra_body": {"thinking": {"type": "disabled"}}}
                    print("  [LLM] falling back to thinking OFF for retry",
                          flush=True)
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
