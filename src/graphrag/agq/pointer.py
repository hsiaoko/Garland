"""X/Y 查询指针：Plan 的自然语言 X/Y 短语 → 数据库可查的具体规格。

Plan 拆出的 X/Y 回答"这轮 QA 要分析什么"（问题侧），但它只是自然语言
短语，本身不指向任何数据。本模块在 Plan 之后、目标执行之前，把每个
X/Y 短语解析成一份**查询指针**——"在数据库里找什么"：

- 锚点：公司/实体提及 → KG 真实节点（find_node 存在性检查）；
- 话题关键词：内容词 + 词形变体（chunk_text 谓词与词法扫描的原料）；
- 时间约束：短语年份（缺省回退问题时间窗）→ (ticker, year) →
  来源文件约束（10-K 命名约定 <TICKER>_10k_<YEAR>.pdf，用 GraphMeta
  的数据边界校验该 (ticker, year) 在不在数据里）；
- 图通道：锚点邻边中与话题词重合的真实节点（motif 的实例接地，
  与 controller._topic_grounding 同源，但发生在 Plan 层、按子问题
  只算一次）+ 命中节点上的关系分布（候选关系词表）；
- 指标通道：指标表中与话题词重合的真实指标名（行数 + 年份覆盖）；
- 路由裁决：该短语应查哪些存储（graph / metrics / chunks）。

全程不调用 LLM：指针必须是可审计的数据事实，不能再叠一层猜测。
产物进三处：console [Ptr] 日志、trace["plan"]["subquestions"][i]
["pointers"]（report/前端消费）、Ind 构造提示的 QUERY POINTERS 段。
"""
import re
from typing import Any, Dict, List, Optional

from graphrag.agq.verifier import Verifier

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _word_parts(words: List[str]) -> List[str]:
    """内容词拆连字符（'pre-tax' → pre/tax），指标名匹配用。"""
    out: List[str] = []
    for w in words:
        for part in w.replace("-", " ").split():
            if part and part not in out:
                out.append(part)
    return out


class PointerResolver:
    """X/Y 短语 → 查询指针。

    邻边扫描与指标表切片按锚点/ticker 缓存——同一子问题的多个短语、
    多个子问题共享锚点时只扫一次。"""

    def __init__(self, store=None, metric_store=None, graph_meta=None,
                 per_topic: int = 5) -> None:
        self.store = store
        self.metric_store = metric_store
        self.graph_meta = graph_meta
        self.per_topic = per_topic
        self._nbr_cache: Dict[str, List[tuple]] = {}
        self._metric_cache: Dict[str, Any] = {}

    # ---- 锚点 ----

    def _neighbors(self, node: str) -> List[tuple]:
        if node not in self._nbr_cache:
            try:
                self._nbr_cache[node] = list(self.store.get_neighbors(node))
            except Exception:
                self._nbr_cache[node] = []
        return self._nbr_cache[node]

    def _resolve_anchors(self, objects: List[str]) -> List[dict]:
        out = []
        seen = set()
        for o in (objects or []):
            key = str(o).lower()
            if key in seen:
                continue
            seen.add(key)
            if len(out) >= 4:
                break
            node = None
            if self.store is not None:
                try:
                    node = self.store.find_node(o)
                except Exception:
                    node = None
            out.append({"mention": str(o), "node": node, "exists": bool(node)})
        return out

    # ---- 图通道：话题词 → 锚点邻边里的真实节点 ----

    def _graph_probe(self, words: List[str],
                     anchors: List[dict]) -> Dict[str, Any]:
        nodes = [a["node"] for a in anchors if a.get("node")]
        if not nodes or self.store is None:
            return {"nodes": [], "relations": []}
        match_words = [w for w in words if len(w) >= 4 and not w.isdigit()]
        if not match_words:
            return {"nodes": [], "relations": []}
        nbrs: List[tuple] = []
        seen = set()
        for n in nodes:
            for name, rel, direction in self._neighbors(n):
                k = (name, rel, direction)
                if k not in seen:
                    seen.add(k)
                    nbrs.append(k)
        scored = []
        rel_count: Dict[str, int] = {}
        for name, rel, direction in nbrs:
            low = " ".join(str(name).lower().split())
            hits = sum(1 for w in match_words if any(
                re.search(r"\b" + re.escape(v) + r"\b", low)
                for v in Verifier._word_variants(w)))
            if hits:
                scored.append((hits, str(name), rel, direction))
                rel_count[rel] = rel_count.get(rel, 0) + 1
        scored.sort(key=lambda t: (-t[0], t[1]))
        relations = [r for r, _c in sorted(rel_count.items(),
                                           key=lambda kv: -kv[1])[:8]]
        return {
            "nodes": [{"name": n, "via": r, "direction": d, "hits": h}
                      for h, n, r, d in scored[: self.per_topic]],
            "n_matched": len(scored),
            "relations": relations,
        }

    # ---- 指标通道：话题词 → 指标表里的真实指标名 ----

    def _metric_frame(self, ticker: str):
        if ticker not in self._metric_cache:
            try:
                df = self.metric_store._load_slim()
                mask = df["ticker"].astype(str).str.upper() == ticker.upper()
                self._metric_cache[ticker] = df.loc[
                    mask, ["metric", "period_year"]]
            except Exception:
                self._metric_cache[ticker] = None
        return self._metric_cache[ticker]

    def _metric_candidates(self, words: List[str], tickers: List[str],
                           years: List[int], limit: int = 5) -> List[dict]:
        if self.metric_store is None:
            return []
        parts = [p for p in _word_parts(words)
                 if len(p) >= 3 and not p.isdigit()]
        if not parts:
            return []
        cands: Dict[str, Dict[str, Any]] = {}
        for t in (tickers or [])[:2]:
            sub = self._metric_frame(str(t))
            if sub is None or sub.empty:
                continue
            for metric, grp in sub.groupby("metric"):
                mlow = str(metric).lower().replace("-", " ")
                hits = sum(1 for p in parts
                           if re.search(r"\b" + re.escape(p) + r"\b", mlow))
                if not hits:
                    continue
                entry = cands.setdefault(str(metric), {
                    "metric": str(metric), "hits": 0, "rows": 0,
                    "years": set()})
                entry["hits"] = max(entry["hits"], hits)
                entry["rows"] += len(grp)
                ys = {int(y) for y in grp["period_year"].dropna().tolist()}
                entry["years"] |= ys
        out = []
        for e in cands.values():
            covered = sorted(e["years"] & set(years)) if years else []
            out.append({"metric": e["metric"], "hits": e["hits"],
                        "rows": e["rows"],
                        "years": sorted(e["years"])[:8],
                        "year_covered": covered})
        out.sort(key=lambda e: (-e["hits"], -e["rows"]))
        return out[:limit]

    # ---- 时间约束 → 来源文件 ----

    def _source_files(self, tickers: List[str],
                      years: List[int]) -> List[dict]:
        meta_years, meta_tickers = None, None
        if self.graph_meta is not None:
            meta_years = self.graph_meta._data.get("years") or None
            meta_tickers = {str(t).upper()
                            for t in (self.graph_meta._data.get("tickers") or [])}
        out = []
        for t in (tickers or [])[:2]:
            for y in years:
                in_data = True
                if meta_tickers is not None and str(t).upper() not in meta_tickers:
                    in_data = False
                if meta_years is not None and y not in meta_years:
                    in_data = False
                out.append({"file": f"{str(t).upper()}_10k_{y}.pdf",
                            "in_data": in_data})
        return out

    # ---- 主入口 ----

    def resolve(self, phrase: str, tickers: List[str], objects: List[str],
                fallback_years: Optional[List[int]] = None,
                role: str = "X") -> Dict[str, Any]:
        """把一个 X/Y 短语解析成查询指针（纯数据探查，无 LLM）。"""
        phrase = str(phrase or "").strip()
        # 纯数字词（年份）不进关键词——它们已是 time 约束，留在词表里
        # 只会和年份约束重复（"2023" 既是 year=2023 又是关键词 '2023'）
        words = [w for w in Verifier._content_words(phrase)
                 if not w.isdigit()]
        years = [int(y) for y in _YEAR_RE.findall(phrase)]
        if not years and fallback_years:
            years = list(fallback_years)
        anchors = self._resolve_anchors(objects)
        graph = self._graph_probe(words, anchors)
        metrics = self._metric_candidates(words, tickers, years)
        files = self._source_files(tickers, years)
        route: List[str] = []
        if graph["nodes"]:
            route.append("graph")
        if metrics:
            route.append("metrics")
        route.append("chunks")  # 叙述载体恒在（chunk 索引兜底）
        return {"role": role, "phrase": phrase, "keywords": words,
                "years": years, "anchors": anchors, "source_files": files,
                "graph": graph, "metrics": metrics, "route": route}


# ---- 渲染（console / Ind prompt / report 三处共享同一数据）----

def render_pointer_log(ptr: Dict[str, Any]) -> List[str]:
    """console [Ptr] 块：每个短语一段，逐行返回（调用方加缩进）。"""
    lines = [f"{ptr.get('role', '?')} '{str(ptr.get('phrase', ''))[:70]}'"]
    anchors = [a for a in (ptr.get("anchors") or [])]
    if anchors:
        astr = ", ".join(
            f"{a['mention']}→'{a['node']}'" if a.get("exists")
            else f"{a['mention']}→✗(no node)" for a in anchors)
        lines.append(f"anchors: {astr}")
    if ptr.get("keywords"):
        lines.append(f"keywords: {', '.join(ptr['keywords'][:8])}")
    files = ptr.get("source_files") or []
    if ptr.get("years"):
        fstr = ", ".join(
            f"{f['file']}{'' if f.get('in_data') else ' (NOT in data)'}"
            for f in files) or "(no file constraint)"
        lines.append(f"time: years={ptr['years']} → {fstr}")
    g = ptr.get("graph") or {}
    if g.get("nodes"):
        show = ", ".join(f"'{n['name']}' [{n['via']}({n['direction']})]"
                         for n in g["nodes"])
        more = (f" (+{g['n_matched'] - len(g['nodes'])} more)"
                if g.get("n_matched", 0) > len(g["nodes"]) else "")
        lines.append(f"graph: {g['n_matched']} nodes — {show}{more}")
        if g.get("relations"):
            lines.append(f"       candidate relations: "
                         f"{', '.join(g['relations'])}")
    else:
        lines.append("graph: no node matches — chunk_text carrier only")
    ms = ptr.get("metrics") or []
    if ms:
        show = "; ".join(
            f"'{m['metric']}' ({m['rows']} rows"
            + (f", years {m['year_covered']} ✓" if m.get("year_covered")
               else f", years {m['years']} (target year NOT covered)"
                  if ptr.get("years") else f", years {m['years']}")
            + ")" for m in ms[:3])
        lines.append(f"metrics: {show}")
    else:
        lines.append("metrics: no metric rows match")
    lines.append(f"route: {' + '.join(ptr.get('route') or [])}")
    return lines


def render_pointer_prompt(ptrs: List[Dict[str, Any]]) -> str:
    """Ind 构造提示的 QUERY POINTERS 段（紧凑单行/短语）。"""
    lines = []
    for ptr in ptrs:
        parts = [f"{ptr.get('role', '?')} "
                 f"'{str(ptr.get('phrase', ''))[:60]}'"]
        anchors = [a for a in (ptr.get("anchors") or []) if a.get("exists")]
        if anchors:
            parts.append("anchor node(s) "
                         + ", ".join(f"'{a['node']}'" for a in anchors))
        if ptr.get("years"):
            files = [f["file"] for f in (ptr.get("source_files") or [])
                     if f.get("in_data")]
            parts.append(f"year {ptr['years']}"
                         + (f" (source_file {files})" if files else ""))
        g = ptr.get("graph") or {}
        if g.get("nodes"):
            show = ", ".join(f"'{n['name']}' via {n['via']}({n['direction']})"
                             for n in g["nodes"][:4])
            parts.append(f"real topic node(s): {show}")
            if g.get("relations"):
                parts.append("candidate relations: "
                             + ", ".join(g["relations"][:5]))
        else:
            parts.append("NO graph node for this topic — carry it via "
                         "t.chunk_text predicates")
        ms = ptr.get("metrics") or []
        if ms:
            parts.append("metric rows exist: " + "; ".join(
                f"'{m['metric']}' ({m['rows']} rows"
                + (f", target year covered" if m.get("year_covered") else "")
                + ")" for m in ms[:3]))
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines)


def render_pointer_oneline(ptr: Dict[str, Any]) -> str:
    """report PLAN 段的一行摘要。"""
    g = ptr.get("graph") or {}
    bits = []
    if ptr.get("years"):
        bits.append(f"yr={ptr['years']}")
    if g.get("nodes"):
        bits.append(f"graph:{g.get('n_matched', len(g['nodes']))} nodes")
    else:
        bits.append("graph:∅")
    ms = ptr.get("metrics") or []
    if ms:
        bits.append(f"metrics:{len(ms)} cand")
    bits.append("→" + "+".join(ptr.get("route") or []))
    return (f"{ptr.get('role', '?')} '{str(ptr.get('phrase', ''))[:50]}' "
            + " ".join(bits))
