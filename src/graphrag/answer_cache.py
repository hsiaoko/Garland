"""问答结果缓存：展示/重复运行免重算。

key = sha1(规范化问题 | 方法 | 图版本)。图版本取 graph_path 的 mtime
——KG 重建后旧缓存自动失效，不会回放陈旧答案。value 是 ask.py 的
两份产物（report + trace），命中即整体回放：不加载图、不调 LLM。

CLI（scripts/ask.py）与前端（frontend/server.py）共用同一口子。
"""
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

DEFAULT_DIR = "outputs/answer_cache"


def normalize(question: str) -> str:
    """问题规范化：大小写/空白差异不挡缓存命中。"""
    return re.sub(r"\s+", " ", question.strip().lower())


def kg_version_of(graph_path: str) -> Optional[str]:
    """图版本戳：文件名:mtime（与 rule store 的 kg_version 同规则）。"""
    try:
        return f"{os.path.basename(graph_path)}:{int(os.path.getmtime(graph_path))}"
    except OSError:
        return None


def cache_key(question: str, model: str = "agq",
              kg_version: Optional[str] = None) -> str:
    raw = f"{normalize(question)}|{model}|{kg_version or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _path(cache_dir: str, key: str) -> Path:
    return Path(cache_dir) / f"{key}.json"


def load(cache_dir: str, key: str) -> Optional[dict]:
    p = _path(cache_dir, key)
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # 缓存损坏按未命中处理，不影响主流程
        return None


def save(cache_dir: str, key: str, payload: dict) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tmp = str(_path(cache_dir, key)) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, _path(cache_dir, key))
