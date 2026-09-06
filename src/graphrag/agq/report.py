"""AGQ 输出报告：把 controller 的执行 trace 重塑为统一输出契约。

输入一个问题，输出四块：
- goals：逐子目标执行总览（gid/kind/status/一句话 verdict/规则编号），
  前端导航骨架；
- rules：验证过的/被拒的规则基元（含算子、图模式、support/confidence、
  可信等级、最相关证据引文、数值计算值、消歧事件）；
- reasoning_chain：Int → Plan → 每个子目标的分派与核查 → Syn 的完整推理链；
- answer：自然语言回答 + 整体可信等级。

编号契约：子目标 G# = plan 目标序（controller 写入 trace 的 gid，并行
完成序不影响编号）；规则 G#.R# = 目标内候选的执行序（Ind 轮次在前，
直接核验/兜底在后）。console 日志、报告文本、trace JSON 三处同号。

供 scripts/ask.py（单问题运行）与前端展示复用。
"""
from typing import Any, Dict, List, Optional

from graphrag.agq.pointer import render_pointer_oneline


def build_report(trace: Dict[str, Any],
                 gold_answer: Optional[str] = None) -> Dict[str, Any]:
    """trace → 结构化报告。"""
    report = {
        "question": trace.get("query"),
        "answer": trace.get("answer_text"),
        "summary": trace.get("answer_summary"),
        "confidence": (trace.get("answer") or {}).get("confidence"),
        "elapsed": trace.get("elapsed"),
        "int": trace.get("int"),
        "plan": trace.get("plan"),
        "goals": _goals_summary(trace),
        "reasoning_chain": _reasoning_chain(trace),
        "rules": _rules(trace),
        "why": _why(trace),
        "rule_store": trace.get("rule_store"),
    }
    if gold_answer is not None:
        report["gold_answer"] = gold_answer
    return report


# ---- 子目标总览（前端/报告的导航骨架）----

def _goals_summary(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """逐子目标的执行 verdict：状态 + 一句话结论 + 规则编号列表。

    前端按此渲染总览，不必再走 rounds/candidates 自行推导。"""
    out: List[Dict[str, Any]] = []
    for i, g in enumerate(trace.get("goals", []), 1):
        gid = _gid_of(g, i)
        cands = _ordered_candidates(g)
        supported = [c for c in cands if c.get("status") == "supported"]
        reasons = [(c.get("evidence") or {}).get("unknown_reason")
                   for c in cands if (c.get("evidence") or {}).get("unknown_reason")]
        if g.get("kind") == "anchor":
            status = "binding"
        elif supported:
            status = "supported"
        elif cands:
            status = "unknown"
        else:
            status = "no-candidates"
        verdict = ""
        if supported:
            c = supported[0]
            comp = ((c.get("evidence") or {}).get("computed")) or {}
            verdict = str(comp.get("bridge") or c.get("premise") or "")[:160]
        elif reasons:
            verdict = str(reasons[0])[:160]
        out.append({
            "gid": gid,
            "goal": g.get("goal"),
            "kind": g.get("kind"),
            "scope": g.get("scope"),
            "analysis_type": g.get("analysis_type"),
            "dispatch": _dispatch_of(g),
            "status": status,
            "verdict": verdict,
            "n_supported": len(supported),
            "n_candidates": len(cands),
            "rule_ids": [f"{gid}.R{j}" for j in range(1, len(cands) + 1)],
        })
    return out


# ---- 答案依据（为什么这么答）----

def _why(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    """逐子目标给出判定依据：成立的规则（FOL + 等级 + 评分 + 证据出处），
    或失败原因（unknown_reason）——全部来自 trace，确定性生成，不经 LLM。"""
    out: List[Dict[str, Any]] = []
    for i, g in enumerate(trace.get("goals", []), 1):
        kind = g.get("kind")
        if kind == "anchor":
            continue
        entry: Dict[str, Any] = {"goal": g.get("goal"), "kind": kind,
                                 "scope": g.get("scope"),
                                 "gid": _gid_of(g, i)}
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

def _gid_of(g: Dict[str, Any], i: int) -> str:
    """稳定目标编号：优先 controller 写入的 gid（并行波次下 trace["goals"]
    按完成序追加，编号必须内嵌）；老 trace 回退枚举序。"""
    return str(g.get("gid") or f"G{i}")


def _ordered_candidates(g: Dict[str, Any]) -> List[Dict[str, Any]]:
    """单目标候选的执行序：Ind 轮次候选在前，直接核验/兜底在后
    （trace 里 rounds 与 candidates 分存，展示按真实执行序拼接）。"""
    out: List[Dict[str, Any]] = []
    for r in g.get("rounds", []):
        out.extend(c for c in (r.get("candidates") or []) if isinstance(c, dict))
    out.extend(c for c in (g.get("candidates") or []) if isinstance(c, dict))
    return out


def _reasoning_chain(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Int/Plan 只放摘要（全文在本报告的 INT/PLAN 段），不再内嵌大 JSON
    intd = trace.get("int") or {}
    pland = trace.get("plan") or {}
    chain = [
        {"stage": "Int",
         "detail": {"canonical": intd.get("canonical"),
                    "intent_hint": intd.get("intent_hint")}},
        {"stage": "Plan",
         "detail": {"n_subquestions": len(pland.get("subquestions") or []),
                    "n_goals": len(pland.get("goals") or [])}},
    ]
    for i, g in enumerate(trace.get("goals", []), 1):
        gid = _gid_of(g, i)
        entry: Dict[str, Any] = {
            "stage": "Goal",
            "gid": gid,
            "goal": g.get("goal"),
            "kind": g.get("kind"),
            "type": g.get("type"),
            "scope": g.get("scope"),
            "analysis_type": g.get("analysis_type"),
            "dispatch": _dispatch_of(g),
        }
        if g.get("note"):
            entry["note"] = g["note"]
        # 候选编号与 rules 段一致（G#.R#），按执行序：轮次在前兜底在后
        j = 0
        if g.get("rounds"):
            rounds = []
            for r in g["rounds"]:
                cands = []
                for c in r.get("candidates", []):
                    j += 1
                    cands.append(_candidate_summary(c, rid=f"{gid}.R{j}"))
                rounds.append({"round": r.get("round"), "candidates": cands})
            entry["rounds"] = rounds
        if g.get("candidates"):
            verif = []
            for c in g["candidates"]:
                j += 1
                verif.append(_candidate_summary(c, rid=f"{gid}.R{j}"))
            entry["verification"] = verif
        if g.get("ret_facts"):
            entry["retrieved_facts"] = len(g["ret_facts"])
            entry["retrieved"] = _retrieved_summary(g["ret_facts"])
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


def _candidate_summary(c: Dict[str, Any],
                       rid: Optional[str] = None) -> Dict[str, Any]:
    ev = c.get("evidence") or {}
    summary = {
        "id": rid,
        "form": "rule" if c.get("y_predicate") else "evaluation",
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
    for i, g in enumerate(trace.get("goals", []), 1):
        gid = _gid_of(g, i)
        for j, c in enumerate(_ordered_candidates(g), 1):
            entry = _rule_entry(g.get("goal"), c)
            entry["id"] = f"{gid}.R{j}"
            entry["goal_id"] = gid
            rules.append(entry)
    return rules


def _topology(c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """规则的图模式拓扑约束（motif 骨架）：节点（常量绑定/自由变量）+
    边列表 <src, dst>——供报告文本渲染与前端画规则子图。

    数据来源：graph_pattern.edges（可执行形态）+ x/y 谓词（语义约束：
    第 i 条边对应元组变量 t{i}；attr=target/entity 的话题词挂到节点，
    attr=chunk_text 的挂到边；y_predicate 的关系名是待检验假设，
    hypothesis=True 标记，前端画虚线）。"""
    pat = c.get("graph_pattern") or {}
    edges = list(pat.get("edges") or [])
    if not edges and pat.get("source"):
        # 单边/载体形态 {source, relationship?, target_type?}
        e: Dict[str, Any] = {"src": pat["source"]}
        if pat.get("relationship"):
            e["relationship"] = pat["relationship"]
        if pat.get("target_type"):
            e["dst_type"] = pat["target_type"]
            e["dst_var"] = "t0"
        if len(e) > 1:
            edges = [e]
        else:
            # 纯 source 绑定（chunk 载体）：单点无边
            return {"nodes": [{"id": str(pat["source"]).lower(),
                               "kind": "const"}], "edges": []}
    if not edges:
        return None
    preds = [p for p in (c.get("x_predicates") or []) if isinstance(p, dict)]
    yp = c.get("y_predicate")
    has_y = isinstance(yp, dict) and yp
    if has_y:
        preds.append(yp)

    def _preds_of(tvar: str, attr: str) -> List[Dict[str, Any]]:
        return [p for p in preds
                if p.get("var") == tvar and p.get("attr") == attr]

    nodes: Dict[str, Dict[str, Any]] = {}
    out_edges: List[Dict[str, Any]] = []
    for i, e in enumerate(edges):
        t = f"t{i}"
        sid = str(e.get("src") or e.get("src_var"))
        did = str(e.get("dst") or e.get("dst_var") or t)
        sn = nodes.setdefault(sid, {"id": sid,
                                    "kind": "const" if e.get("src") else "var"})
        dn = nodes.setdefault(did, {"id": did,
                                    "kind": "const" if e.get("dst") else "var"})
        for p in _preds_of(t, "target"):
            if p.get("kind") == "sim_const":
                dn["topic"] = str(p.get("const"))
        if e.get("dst_type"):
            dn["type"] = str(e["dst_type"])
        for p in _preds_of(t, "entity"):
            if p.get("kind") == "sim_const":
                sn["topic"] = str(p.get("const"))
        rel = e.get("relationship")
        hypothesis = False
        if not rel and has_y:
            for p in _preds_of(t, "relationship"):
                if p is yp and p.get("kind") == "eq_const":
                    rel, hypothesis = str(p.get("const")), True
        edge_out: Dict[str, Any] = {"src": sid, "dst": did,
                                    "relationship": rel,
                                    "hypothesis": hypothesis}
        chunk_topics = [str(p.get("const")) for p in _preds_of(t, "chunk_text")
                        if p.get("kind") == "sim_const"]
        if chunk_topics:
            edge_out["chunk_topic"] = "; ".join(chunk_topics[:2])
        out_edges.append(edge_out)
    return {"nodes": list(nodes.values()), "edges": out_edges}


def _rule_entry(goal: Optional[str], c: Dict[str, Any]) -> Dict[str, Any]:
    ev = c.get("evidence") or {}
    entry: Dict[str, Any] = {
        "goal": goal,
        # 形态标注（gar_form.md §3）：rule = 泛化性断言 φ（有 p₀，过
        # support/confidence 闸）；evaluation = 求值查询 ψ（无 p₀，
        # 答案是满足 X 的赋值本身）——前端按此分槽渲染
        "form": "rule" if c.get("y_predicate") else "evaluation",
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
    entry["topology"] = _topology(c)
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
    # 单见证叙述来源（C 通道金额回退 / B 通道机制判定 / B2 推断桥）
    # 不得标 reproducible——文本判定,封顶 associative
    comp = ((c.get("evidence") or {}).get("computed")) or {}
    if comp.get("discovery") == "chunk_fallback" \
            or comp.get("kind") in ("narrative_mechanism",
                                    "narrative_bridge"):
        return "associative"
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
            "mape", "n_windows", "x", "y", "bridge", "carrier")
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
        lines.append("=== INT (canonical form q̂) ===")
        if intd.get("canonical"):
            lines.append(f"canonical: {intd['canonical']}")
        atype = intd.get("analysis_type")
        n_subs = len(pland.get("subquestions") or [])
        hint = intd.get("intent_hint")
        if hint:
            lines.append(f"intent_hint: {hint}")
        if n_subs > 1:
            # 复合问题：顶层类型只是主导读法，每个子问题有自己的性质（PLAN 段）
            lines.append(f"primary_type: {atype} (primary reading only — "
                         f"each sub-question carries its own type, see PLAN)")
        else:
            lines.append(f"primary_type: {atype}")
        if intd.get("y"):
            lines.append(f"primary_y: {intd['y']}")
        sym = intd.get("symbols") or {}
        ents = sym.get("entities") or []
        if ents:
            rendered = []
            for e in ents:
                tag = e.get("ticker") or e.get("node") or ""
                if e.get("resolve"):
                    tag = (tag + " " if tag else "") + "RESOLVE(unnamed)"
                rendered.append(f"{e.get('mention')}" +
                                (f" [{tag}]" if tag else ""))
            lines.append("entities: " + "; ".join(rendered))
        if sym.get("time_window"):
            lines.append(f"time_window: {sym['time_window']}")
        if sym.get("metrics"):
            lines.append(f"metrics: {sym['metrics']}")
        if sym.get("constraints"):
            lines.append(f"constraints: {sym['constraints']}")
        if sym.get("anchors"):
            lines.append(f"anchors: {sym['anchors']}")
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
            # X/Y 查询指针（Plan 层数据探查：锚点/节点/指标/路由，详见
            # trace["plan"]["subquestions"][i]["pointers"] 全量结构）
            for ptr in (sq.get("pointers") or [])[:4]:
                lines.append(f"      ptr → {render_pointer_oneline(ptr)}")
        for gi, g in enumerate(goals, 1):
            kind = g.get("kind", "?")
            scope = f"/{g.get('scope')}" if kind == "association" else ""
            extra = ""
            if g.get("metric_keywords"):
                extra = f" | metric='{g['metric_keywords']}'"
                if g.get("year") is not None:
                    extra += f" year={g['year']}"
                if g.get("years"):
                    extra += f" years={g['years']}"
            lines.append(f"    [G{gi}] goal[subq {g.get('subq', 0)}] "
                         f"({kind}{scope}) {str(g.get('goal'))[:80]}{extra}")
        lines.append("")

    # ---- 子目标执行总览（每个 G# 一句话判定，导航用）----
    gsum = report.get("goals") or []
    if gsum:
        lines.append("=== GOALS (execution verdicts) ===")
        icon = {"supported": "✓", "unknown": "✗", "binding": "○",
                "no-candidates": "·"}
        for gs in gsum:
            kind = gs.get("kind") or "?"
            sc = f"/{gs.get('scope')}" if kind == "association" else ""
            line = (f"  {str(gs['gid']):3s} {icon.get(gs['status'], '?')} "
                    f"[{kind}{sc}] {str(gs.get('goal'))[:78]}")
            if gs.get("verdict"):
                line += f"\n      ↳ {str(gs['verdict'])[:120]}"
            lines.append(line)
        lines.append("")

    # ---- 规则（按子目标分组，编号 G#.R# 与 console/GOALS 段一致）----
    lines.append("=== RULES (X₁ ∧ X₂ ∧ … ⟹ Y, with verification) ===")
    rules = report.get("rules") or []
    if not rules:
        lines.append("(no rules constructed)")
    by_goal: Dict[str, List[Dict[str, Any]]] = {}
    for r in rules:
        by_goal.setdefault(str(r.get("goal_id") or "?"), []).append(r)
    gmeta = {str(gs.get("gid")): gs for gs in (report.get("goals") or [])}
    for gid, grp in by_goal.items():
        gs = gmeta.get(gid) or {}
        gkind = gs.get("kind") or "?"
        gsc = f"/{gs.get('scope')}" if gkind == "association" else ""
        gtitle = str(gs.get("goal") or grp[0].get("goal") or "")
        lines.append(f"── {gid} · {gkind}{gsc} · {gtitle[:86]} "
                     f"({gs.get('n_supported', 0)}/{len(grp)} supported)")
        for r in grp:
            head = f"[{r.get('id')}] ({r['status']}"
            if r.get("confidence_level"):
                head += f"/{r['confidence_level']}"
            head += ")"
            # ψ/φ 形态显式标注：求值查询不是规则，不许混为一谈
            head += f" · {r.get('form') or 'rule'}"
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
            lines.append(f"    op={r.get('operator')}")
            topo = r.get("topology")
            if topo:
                topo_edges = topo.get("edges") or []
                if not topo_edges:
                    lines.append(f"    topology: source binding "
                                 f"({topo['nodes'][0]['id']}) — chunk carrier")
                else:
                    lines.append(f"    topology: {len(topo_edges)} edge(s)")
                    nmap = {n["id"]: n for n in topo.get("nodes") or []}
                    for te in topo_edges:
                        rel = te.get("relationship") or "*"
                        if te.get("hypothesis"):
                            rel += " (hypothesis)"
                        line = f"      <{te['src']}, {te['dst']}> [{rel}]"
                        dn = nmap.get(te["dst"]) or {}
                        ann = []
                        if dn.get("type"):
                            ann.append(f"type={dn['type']}")
                        if dn.get("topic"):
                            ann.append(f"≈ '{dn['topic']}'")
                        if te.get("chunk_topic"):
                            ann.append(f"chunk ≈ '{te['chunk_topic']}'")
                        if ann:
                            line += f"   {te['dst']}: " + ", ".join(ann)
                        lines.append(line)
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
    lines.append("")

    # ---- 推理链 ----
    lines.append("=== REASONING CHAIN ===")
    for step in report.get("reasoning_chain") or []:
        lines.append(_render_step(step))
    lines.append("")

    # ---- 规则资产库（本题存取统计）----
    rs = report.get("rule_store")
    if rs:
        lines.append(f"=== RULE STORE: {rs.get('reused', 0)} reused as priors, "
                     f"{rs.get('dead_skipped', 0)} dead-ends skipped, "
                     f"{rs.get('stored_new', 0)} new + "
                     f"{rs.get('stored_merged', 0)} merged "
                     f"(total {rs.get('total', 0)} assets) ===")
        lines.append("")

    # ---- 答案与依据 ----
    lines.append(f"=== ANSWER ({report.get('confidence')}) ===")
    # 问题类型在生成阶段告知读者：以 Plan 的逐子题角色为准（Int 不打类型）
    roles = [str(sq.get("role")) for sq in (pland.get("subquestions") or [])
             if isinstance(sq, dict) and sq.get("role")]
    if roles:
        qtype = (roles[0] if len(roles) == 1
                 else "compound(" + " + ".join(roles) + ")")
        lines.append(f"question type: {qtype}")
    lines.append(str(report.get("answer")))
    why = report.get("why") or []
    if why:
        lines.append("")
        lines.append("=== WHY THIS ANSWER (per sub-goal, from trace) ===")
        for w in why:
            lines.append(f"- [{w.get('gid') or '?'}] "
                         f"[{w.get('kind')}/{w.get('scope') or '-'}] "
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
        head = f"  [{step.get('gid') or 'Goal'}]" \
               f"[{step.get('kind')}/{step.get('scope') or step.get('type')}]"
        if atype:
            head += f" [{atype}]"
        parts = [f"{head} {step.get('goal')}"
                 f" -> {step.get('dispatch')}"]
        if step.get("note"):
            parts.append(f"      note: {step['note']}")
        # 执行序：Ind 轮次候选在前，直接核验/兜底在后（与 RULES 段同序）
        for rd in step.get("rounds") or []:
            chain_tag = ""
            if rd.get("chain"):
                chain_tag = (" (chain, anchors="
                             + ",".join(rd.get("anchors") or []) + ")")
            parts.append(f"      round {rd['round']}{chain_tag}:")
            for v in rd.get("candidates") or []:
                disp = str(v.get("premise_fol") or v.get("premise"))[:80]
                rid = f"{v['id']} " if v.get("id") else ""
                parts.append(f"        [{v['status']}] {rid}{disp}"
                             + (f" ({v['unknown_reason']})"
                                if v.get("unknown_reason") else ""))
        for v in step.get("verification") or []:
            disp = str(v.get("premise_fol") or v.get("premise"))[:80]
            rid = f"{v['id']} " if v.get("id") else ""
            parts.append(f"      [{v['status']}] {rid}{disp}"
                         + (f" ({v['unknown_reason']})"
                            if v.get("unknown_reason") else ""))
        if step.get("retrieved_facts"):
            parts.append(f"      retrieved_facts={step['retrieved_facts']}")
            for item in (step.get("retrieved") or [])[:3]:
                loc = f" ({item['loc']})" if item.get("loc") else ""
                parts.append(f"        ~ [{item['source']}] {item['text'][:130]!r}{loc}")
        return "\n".join(parts)
    # Int/Plan 段已在报告前部展开，链上只留一行摘要
    detail = step.get("detail")
    if isinstance(detail, dict):
        if stage == "Int":
            detail = f"canonical: {str(detail.get('canonical'))[:150]}"
        elif stage == "Plan":
            detail = (f"{detail.get('n_subquestions')} subquestions, "
                      f"{detail.get('n_goals')} goals")
    return f"  [{stage}] {str(detail)[:200]}"
