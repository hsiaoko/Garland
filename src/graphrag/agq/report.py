"""AGQ 输出报告：把 controller 的执行 trace 重塑为统一输出契约。

输入一个问题，输出三块：
- rules：验证过的/被拒的规则基元（含算子、图模式、support/confidence、
  可信等级、最相关证据引文、数值计算值、消歧事件）；
- reasoning_chain：Int → Plan → 每个子目标的分派与核查 → Syn 的完整推理链；
- answer：自然语言回答 + 整体可信等级。

供 scripts/ask.py（单问题运行）与前端展示复用。
"""
from typing import Any, Dict, List, Optional


def build_report(trace: Dict[str, Any],
                 gold_answer: Optional[str] = None) -> Dict[str, Any]:
    """trace → 结构化报告。"""
    report = {
        "question": trace.get("query"),
        "answer": trace.get("answer_text"),
        "confidence": (trace.get("answer") or {}).get("confidence"),
        "elapsed": trace.get("elapsed"),
        "int": trace.get("int"),
        "plan": trace.get("plan"),
        "reasoning_chain": _reasoning_chain(trace),
        "rules": _rules(trace),
        "why": _why(trace),
    }
    if gold_answer is not None:
        report["gold_answer"] = gold_answer
    return report


# ---- 答案依据（为什么这么答）----

def _why(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """逐子目标给出判定依据：成立的规则（FOL + 等级 + 评分 + 证据出处），
    或失败原因（unknown_reason）——全部来自 trace，确定性生成，不经 LLM。"""
    out: List[Dict[str, Any]] = []
    for g in trace.get("goals", []):
        kind = g.get("kind")
        if kind == "anchor":
            continue
        entry: Dict[str, Any] = {"goal": g.get("goal"), "kind": kind,
                                 "scope": g.get("scope")}
        candidates = [c for c in (g.get("candidates") or [])
                      if isinstance(c, dict)]
        for r in g.get("rounds", []):
            candidates.extend(c for c in (r.get("candidates") or [])
                              if isinstance(c, dict))
        supported = []
        reasons = []
        for c in candidates:
            ev = c.get("evidence") or {}
            if c.get("status") == "supported":
                item = {"rule": c.get("premise_fol") or c.get("premise"),
                        "level": _confidence_level(c)}
                if c.get("operator") == "correlate":
                    item["support"] = ev.get("support")
                    item["confidence"] = ev.get("confidence")
                comp = ev.get("computed")
                if comp:
                    item["computed"] = _compact_computed(comp)
                srcs = [q.get("source") for q in _evidence_quotes(ev)
                        if q.get("source")]
                if srcs:
                    item["sources"] = srcs[:3]
                supported.append(item)
            elif ev.get("unknown_reason"):
                reasons.append(ev["unknown_reason"])
        entry["supported_rules"] = supported
        entry["failure_reasons"] = list(dict.fromkeys(reasons))[:3]
        out.append(entry)
    return out


# ---- 推理链 ----

def _reasoning_chain(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    chain = [
        {"stage": "Int", "detail": trace.get("int")},
        {"stage": "Plan", "detail": trace.get("plan")},
    ]
    for g in trace.get("goals", []):
        entry: Dict[str, Any] = {
            "stage": "Goal",
            "goal": g.get("goal"),
            "kind": g.get("kind"),
            "type": g.get("type"),
            "scope": g.get("scope"),
            "analysis_type": g.get("analysis_type"),
            "dispatch": _dispatch_of(g),
        }
        if g.get("candidates"):
            entry["verification"] = [_candidate_summary(c) for c in g["candidates"]]
        if g.get("ret_facts"):
            entry["retrieved_facts"] = len(g["ret_facts"])
            entry["retrieved"] = _retrieved_summary(g["ret_facts"])
        if g.get("rounds"):
            entry["rounds"] = [
                {"round": r.get("round"),
                 "candidates": [_candidate_summary(c) for c in r.get("candidates", [])]}
                for r in g["rounds"]
            ]
        chain.append(entry)
    answer = trace.get("answer") or {}
    chain.append({"stage": "Syn", "detail": {
        "confidence": answer.get("confidence"),
        "n_conclusions": len(answer.get("conclusion") or []),
    }})
    return chain


def _dispatch_of(goal: Dict[str, Any]) -> str:
    kind = goal.get("kind")
    if kind == "anchor":
        return "anchor (binding only)"
    if kind == "action_search":
        return "action_set_search (prescribe)"
    if kind == "forecast":
        return "backtest + forecast (predict)"
    if kind == "fact_lookup":
        return "graph fact_lookup (no computation)"
    if kind in ("numeric_lookup", "comparison"):
        return "metric_verify (skip Ind)"
    if kind == "association" and goal.get("scope") == "general":
        return "ind_ver_loop"
    return "retrieve + existence_check"


def _candidate_summary(c: Dict[str, Any]) -> Dict[str, Any]:
    ev = c.get("evidence") or {}
    summary = {
        "premise": c.get("premise"),
        "premise_fol": c.get("premise_fol"),
        "x_predicates": c.get("x_predicates"),
        "target_fol": c.get("target_fol"),
        "y_predicate": c.get("y_predicate"),
        "gar": c.get("gar"),
        "operator": c.get("operator"),
        "status": c.get("status"),
    }
    if c.get("status") == "supported":
        summary["confidence_level"] = _confidence_level(c)
    if ev.get("unknown_reason"):
        summary["unknown_reason"] = ev.get("unknown_reason")
    if c.get("operator") == "correlate":
        summary["support"] = ev.get("support")
        summary["confidence"] = ev.get("confidence")
    comp = ev.get("computed")
    if comp and comp.get("kind") in ("compare", "ratio", "lookup"):
        summary["computed"] = _compact_computed(comp)
    return summary


def _retrieved_summary(facts: List[Dict[str, Any]], limit: int = 5) -> List[Dict[str, Any]]:
    """Ret 检索事实的报告形态：向量 chunk 给原文+出处，图三元组给关系式。"""
    out = []
    for f in facts[:limit]:
        if f.get("source") == "vector":
            chunk = f.get("chunk") or {}
            text = chunk.get("chunk_text")
            if not text:
                continue
            item = {"source": "vector", "text": str(text)[:300]}
            src = chunk.get("source_file")
            if src:
                page = chunk.get("page_id")
                item["loc"] = (f"{src}#p{page}" if page is not None else str(src))
            out.append(item)
        elif f.get("source") == "graph":
            t = f.get("triplet") or {}
            rel = t.get("relationship") or t.get("relation")
            if t.get("entity") and rel and t.get("target"):
                item = {"source": "graph",
                        "text": f"({t['entity']})-[{rel}]->({t['target']})"}
                meta_text = (t.get("metadata") or {}).get("chunk_text")
                if meta_text:
                    item["text"] += f" :: {str(meta_text)[:200]}"
                out.append(item)
    return out


# ---- 规则与证据 ----

def _rules(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    rules = []
    for g in trace.get("goals", []):
        candidates = list(g.get("candidates", []))
        for r in g.get("rounds", []):
            candidates.extend(r.get("candidates", []))
        for c in candidates:
            rules.append(_rule_entry(g.get("goal"), c))
    return rules


def _rule_entry(goal: Optional[str], c: Dict[str, Any]) -> Dict[str, Any]:
    ev = c.get("evidence") or {}
    entry: Dict[str, Any] = {
        "goal": goal,
        "premise": c.get("premise"),
        "premise_fol": c.get("premise_fol"),
        "x_predicates": c.get("x_predicates"),
        "target_fol": c.get("target_fol"),
        "y_predicate": c.get("y_predicate"),
        "gar": c.get("gar"),
        "operator": c.get("operator"),
        "graph_pattern": c.get("graph_pattern"),
        "status": c.get("status"),
        "unknown_reason": ev.get("unknown_reason"),
    }
    if c.get("status") == "supported":
        entry["confidence_level"] = _confidence_level(c)
    if c.get("operator") == "correlate":
        entry["support"] = ev.get("support")
        entry["confidence"] = ev.get("confidence")
        entry["coverage"] = ev.get("coverage")
    comp = ev.get("computed")
    if comp:
        entry["computed"] = _compact_computed(comp)
        if comp.get("disambiguation"):
            entry["disambiguation"] = comp["disambiguation"]
    entry["evidence"] = _evidence_quotes(ev)
    return entry


def _evidence_quotes(ev: Dict[str, Any], limit: int = 3) -> List[Dict[str, Any]]:
    """最相关证据引文（Ver 已按相关性排序）：原文 + 出处 + 命中词留痕。
    同一 chunk 被多条边重复命中时只保留第一条。"""
    quotes = []
    seen = set()
    for inst in (ev.get("support_instances") or []):
        if len(quotes) >= limit:
            break
        text = inst.get("chunk_text") or inst.get("sentence")
        if not text:
            continue
        key = str(text)[:120]
        if key in seen:
            continue
        seen.add(key)
        quote: Dict[str, Any] = {"text": str(text)[:300]}
        src = inst.get("source_file")
        if src:
            page = inst.get("page_id")
            quote["source"] = (f"{src}#p{page}" if page is not None else str(src))
        hits = (inst.get("_premise_hits") or []) + (inst.get("_target_hits") or [])
        if hits:
            quote["matched_terms"] = hits
        quotes.append(quote)
    return quotes


# ---- 工具 ----

def _confidence_level(c: Dict[str, Any]) -> str:
    op = c.get("operator")
    if op in ("contribute", "prescribe", "forecast"):
        return "contributory"
    if op in ("aggregate", "compare", "fact_lookup"):
        return "reproducible"
    return "associative"


def _compact_computed(comp: Dict[str, Any]) -> Dict[str, Any]:
    """算子计算值的紧凑形态（报告用，去掉证据句/消歧，另列）。"""
    keep = ("kind", "ticker", "keywords", "year", "value",
            "year_a", "value_a", "year_b", "value_b", "diff", "ratio",
            "numerator", "denominator", "value_num", "value_den", "percentage",
            "strong", "scale_suspect", "narrative", "narrative_a", "narrative_b",
            "direction", "n_pairs", "actions", "entity", "answers",
            "method", "predicted_year", "predicted_value", "median_ape",
            "mape", "n_windows")
    out = {k: comp[k] for k in keep if k in comp}
    # 行动集在报告里去掉实例引文（引文走 evidence 通道），只留统计量
    if out.get("actions"):
        out["actions"] = [
            {k: a[k] for k in ("action", "effect", "treated_median",
                               "control_median", "n_companies", "n_control",
                               "consistency", "direction_ok") if k in a}
            for a in out["actions"][:5]
        ]
    return out


def render_text(report: Dict[str, Any]) -> str:
    """报告的可读文本渲染（终端输出用）。

    版面：规范化（q̂）→ 分解（子问题 + 子目标）→ 规则（X₁∧…→Y + 评分 +
    证据实例）→ 推理链 → 答案与逐条依据（为什么这么答）。"""
    lines = [f"Q: {report['question']}", ""]
    if report.get("gold_answer"):
        lines.append(f"GOLD: {report['gold_answer'][:300]}")
        lines.append("")

    # ---- 规范化（Int：意图对齐 + 符号接地，不含拆分）----
    intd = report.get("int") or {}
    pland = report.get("plan") or {}
    if intd:
        lines.append("=== INT (normalized question q̂) ===")
        atype = intd.get("analysis_type")
        n_subs = len(pland.get("subquestions") or [])
        if n_subs > 1:
            # 复合问题：顶层类型只是主导值，每个子问题有自己的性质（PLAN 段）
            lines.append(f"analysis_type: {atype} (primary only — each "
                         f"sub-question carries its own type, see PLAN)")
        else:
            lines.append(f"analysis_type: {atype}")
        if intd.get("y"):
            lines.append(f"target (Y): {intd['y']}")
        if intd.get("x_hints"):
            lines.append(f"x_hints (drivers given in question): "
                         f"{intd['x_hints']}")
        if intd.get("objects"):
            lines.append(f"objects: {intd['objects']}")
        if intd.get("tickers"):
            lines.append(f"tickers: {intd['tickers']}")
        if intd.get("time_window"):
            lines.append(f"time_window: {intd['time_window']}")
        if intd.get("constraints"):
            lines.append(f"constraints: {intd['constraints']}")
        lines.append("")

    # ---- 分解（Plan：子问题拆分 + 子目标，X/Y 槽位在此展示）----
    if pland:
        subs = pland.get("subquestions") or []
        goals = pland.get("goals") or []
        lines.append("=== PLAN (decomposition & scheduling) ===")
        for sq in subs:
            if not isinstance(sq, dict):
                continue
            dep = sq.get("depends_on") or []
            rel = (f"  ⇐ depends_on {dep} (upstream Y feeds this X)"
                   if dep else "")
            lines.append(f"  subq[{sq.get('id', '?')}][{sq.get('role', '?')}] "
                         f"{str(sq.get('text'))[:90]}{rel}")
            if sq.get("x"):
                lines.append(f"      X: {'; '.join(str(v) for v in sq['x'])}")
            if sq.get("y"):
                lines.append(f"      Y: {str(sq['y'])[:90]}")
        for g in goals:
            kind = g.get("kind", "?")
            scope = f"/{g.get('scope')}" if kind == "association" else ""
            extra = ""
            if g.get("metric_keywords"):
                extra = f" | metric='{g['metric_keywords']}'"
                if g.get("year") is not None:
                    extra += f" year={g['year']}"
                if g.get("years"):
                    extra += f" years={g['years']}"
            lines.append(f"    goal[subq {g.get('subq', 0)}] "
                         f"({kind}{scope}) {str(g.get('goal'))[:80]}{extra}")
        lines.append("")

    # ---- 规则 ----
    lines.append("=== RULES (X₁ ∧ X₂ ∧ … ⟹ Y, with verification) ===")
    rules = report.get("rules") or []
    if not rules:
        lines.append("(no rules constructed)")
    for i, r in enumerate(rules, 1):
        head = f"[{i}] ({r['status']}"
        if r.get("confidence_level"):
            head += f"/{r['confidence_level']}"
        head += ")"
        lines.append(head)
        gar = r.get("gar")
        if gar:
            # φ = Q[x̄](X → p₀) 完整符号渲染（含 Q 的连接/标签谓词展开）
            for gl in str(gar).splitlines():
                lines.append(f"    {gl.strip()}")
        else:
            x = r.get("premise_fol") or r.get("premise")
            y = r.get("target_fol")
            lines.append(f"    X: {x}")
            if y:
                lines.append(f"     ⟹ Y: {y}")
        lines.append(f"    gloss: {r.get('premise')}")
        lines.append(f"    goal={r.get('goal')} | op={r.get('operator')} "
                     f"pattern={r.get('graph_pattern')}")
        if r.get("support") is not None:
            lines.append(f"    scores: support={r['support']:.4f} "
                         f"confidence={r['confidence']:.4f} "
                         f"coverage={r.get('coverage'):.2f}")
        if r.get("computed"):
            lines.append(f"    computed={r['computed']}")
        if r.get("disambiguation"):
            lines.append(f"    disambiguation={r['disambiguation']}")
        if r.get("unknown_reason"):
            lines.append(f"    unknown_reason={r['unknown_reason']}")
        for q in r.get("evidence") or []:
            src = f" ({q['source']})" if q.get("source") else ""
            lines.append(f"    > \"{q['text'][:180]}\"{src}")
    lines.append("")

    # ---- 推理链 ----
    lines.append("=== REASONING CHAIN ===")
    for step in report.get("reasoning_chain") or []:
        lines.append(_render_step(step))
    lines.append("")

    # ---- 答案与依据 ----
    lines.append(f"=== ANSWER ({report.get('confidence')}) ===")
    lines.append(str(report.get("answer")))
    why = report.get("why") or []
    if why:
        lines.append("")
        lines.append("=== WHY THIS ANSWER (per sub-goal, from trace) ===")
        for w in why:
            lines.append(f"- [{w.get('kind')}/{w.get('scope') or '-'}] "
                         f"{str(w.get('goal'))[:90]}")
            for sr in w.get("supported_rules") or []:
                frag = f"  ✓ {sr['rule']} [{sr['level']}]"
                if sr.get("support") is not None:
                    frag += (f" (support={sr['support']:.3f} "
                             f"confidence={sr['confidence']:.3f})")
                lines.append(frag)
                if sr.get("computed"):
                    lines.append(f"    computed: {sr['computed']}")
                for s_ in sr.get("sources") or []:
                    lines.append(f"    evidence: {s_}")
            for reason in w.get("failure_reasons") or []:
                lines.append(f"  ✗ {reason}")
    return "\n".join(lines)


def _render_step(step: Dict[str, Any]) -> str:
    stage = step.get("stage")
    if stage == "Goal":
        atype = step.get("analysis_type")
        head = f"  [Goal/{step.get('kind')}/{step.get('scope') or step.get('type')}]"
        if atype:
            head += f" [{atype}]"
        parts = [f"{head} {step.get('goal')}"
                 f" -> {step.get('dispatch')}"]
        for v in step.get("verification") or []:
            disp = str(v.get("premise_fol") or v.get("premise"))[:80]
            parts.append(f"      [{v['status']}] {disp}"
                         + (f" ({v['unknown_reason']})" if v.get("unknown_reason") else ""))
        for rd in step.get("rounds") or []:
            parts.append(f"      round {rd['round']}:")
            for v in rd.get("candidates") or []:
                disp = str(v.get("premise_fol") or v.get("premise"))[:80]
                parts.append(f"        [{v['status']}] {disp}"
                             + (f" ({v['unknown_reason']})" if v.get("unknown_reason") else ""))
        if step.get("retrieved_facts"):
            parts.append(f"      retrieved_facts={step['retrieved_facts']}")
            for item in (step.get("retrieved") or [])[:3]:
                loc = f" ({item['loc']})" if item.get("loc") else ""
                parts.append(f"        ~ [{item['source']}] {item['text'][:130]!r}{loc}")
        return "\n".join(parts)
    detail = str(step.get("detail"))
    return f"  [{stage}] {detail[:200]}"
