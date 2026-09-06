"""直测：用真实 Plan prompt 打网关，检查空 content 的 finish_reason/usage。

复现 controller.answer() 的 Plan 调用条件（同 prompt、同 max_tokens=8192），
但走裸 HTTP 拿完整响应体，绕过 LLMClient 的 `or ""` 吞掉的信息。
"""
import json
import os
import sys
import time

import requests

sys.path.insert(0, "src")
from graphrag.agq.planner import PLAN_PROMPT, Planner  # noqa: E402
from graphrag.kg.schema import GraphMeta  # noqa: E402
from graphrag.metrics.glossary import MetricGlossary  # noqa: E402
from graphrag.utils.config import load_config  # noqa: E402

QUERY = ("What was the dollar increase in Cisco's APJC revenue from 2023 to "
         "2024, and how does this growth relate to Charles H. Robbins' "
         "executive responsibilities as disclosed in Cisco's filings?")

config = load_config(None)
gen = config.get("generation", {})

graph_meta = GraphMeta.load_if_exists()
glossary = MetricGlossary.load_if_exists("outputs/indexes/metrics.parquet")

planner = Planner.__new__(Planner)  # 不调用 LLM，只借用 prompt 模板
int_result = {
    "analysis_type": "descriptive",
    "target": "Cisco APJC revenue increase from 2023 to 2024",
    "y": "Cisco APJC revenue",
    "x_hints": ["Charles H. Robbins' executive responsibilities"],
    "objects": ["Cisco", "Charles H. Robbins", "APJC"],
    "tickers": ["CSCO"],
    "time_window": "2023-2024",
}
prompt = PLAN_PROMPT.format(
    int_result=json.dumps(int_result, ensure_ascii=False),
    query=QUERY,
    metric_vocab=(glossary.vocab_for(["CSCO"], query=QUERY)
                  if glossary else "(none)"),
    schema_block=(graph_meta.schema_block() if graph_meta else "(none)"),
)
print(f"prompt chars: {len(prompt)} (~{len(prompt) // 4} tokens est.)",
      flush=True)
with open("/tmp/plan_prompt.txt", "w") as f:
    f.write(prompt)

payload = {
    "model": gen.get("model", "deepseek-v4-flash"),
    "temperature": 0.0,
    "max_tokens": 8192,
    "messages": [{"role": "user", "content": prompt}],
}
t0 = time.time()
r = requests.post(
    f"{gen.get('api_base')}/chat/completions",
    headers={"Authorization": f"Bearer {os.environ['PIOD_API_KEY']}"},
    json=payload, timeout=600)
print(f"HTTP {r.status_code} in {time.time() - t0:.1f}s", flush=True)
d = r.json()
ch = d["choices"][0]
content = ch["message"].get("content") or ""
print("finish_reason:", ch.get("finish_reason"))
print("content len:", len(content))
print("content head:", repr(content[:200]))
print("usage:", d.get("usage"))
