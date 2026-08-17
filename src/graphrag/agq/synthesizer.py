"""Syn：答案综合（大模型分析控制层）。

对应论文 2.5.1（4）：Syn 仅将满足类型化成立条件的结构化结论与证据
组织为自然语言回答，**不改变其可信等级**——只有关联证据时表述为
"相关"，不表述为"导致"。
"""
from typing import List, Optional

from graphrag.agq.primitive import RulePrimitive
from graphrag.agq.types import AnalysisType, Confidence, TypedAnswer
from graphrag.generation.llm_client import LLMClient

SYN_PROMPT = """You are synthesizing an analytical answer. The question was decomposed into
sub-goals; verified conclusions are grouped below by sub-goal. Each verified RULE
(a general pattern, stated with its confidence level) is followed by QUOTED
evidence instances — the most relevant concrete records matching that rule.

Rules:
- Address each sub-goal in turn. If a sub-goal has no verified conclusion,
  explicitly say that this part could not be answered from the available evidence.
- Lines quoted with "~" are RETRIEVED CONTEXT (UNVERIFIED): you may summarize
  what they say with attribution (e.g. "the filing excerpt states..."),
  but never present them as verified conclusions.
- Lines under "Graph neighborhood" are k-hop structural context around the
  question's entities (also UNVERIFIED): they show which relations exist.
- You MAY connect verified conclusions with retrieved/neighborhood context to
  address relational or open-ended parts (e.g. "how does X relate to Y") —
  phrase every such link as INTERPRETIVE ("falls within the scope of",
  "is consistent with", "suggests"), attribute it to the quoted evidence,
  and never state causation or mechanisms absent from the evidence.
- Ground the answer in BOTH the rule and its quoted evidence; do NOT invent
  facts, numbers, or events that appear in neither.
- State conclusions at exactly the strength of their confidence level:
  reproducible → state as fact; contributory → "contributes to"; associative → "is associated with";
  NEVER claim causation unless confidence is causal.
- Prescriptive results (action candidates from historical data): present them as
  candidates associated with improvement in the target metric — never as
  guaranteed causes or certain outcomes.
- Predictive results (forecasts): ALWAYS state the predicted value together with
  its backtest error (median APE) and the method used — a forecast without its
  error range is not a verified conclusion.
- Cite evidence locations when possible.

Question: {query}

Sub-goal results:
{verified}

Write a concise answer."""


class Synthesizer:
    """答案综合器。"""

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm = llm_client

    def synthesize(
        self,
        query: str,
        analysis_type: AnalysisType,
        supported: List[RulePrimitive],
        ret_facts: Optional[List[dict]] = None,
        graph_context: Optional[List[dict]] = None,
    ) -> TypedAnswer:
        """由已验证基元 + 检索事实 + 图邻域上下文组织类型化答案。"""
        confidence = max(
            (self._confidence_rank(p) for p in supported), default=0
        )
        answer = TypedAnswer(
            analysis_type=analysis_type,
            conclusion=[p.premise for p in supported],
            evidence=([p.evidence.to_dict() for p in supported]
                      + (ret_facts or []) + (graph_context or [])),
            process=[p.to_dict() for p in supported],
            confidence=Confidence(self._rank_to_confidence(confidence)),
        )
        return answer

    def render_text(self, query: str, answer: TypedAnswer,
                    goals: Optional[List[dict]] = None,
                    goal_facts: Optional[dict] = None,
                    graph_context: Optional[List[dict]] = None) -> str:
        """把类型化答案渲染为自然语言（可选，需 LLM）。

        goals（Plan 的子目标列表）给定后按子目标分组渲染；
        无结论的子目标显式标注"该部分无证据"。
        goal_facts：{子目标文本: Ret 检索事实}，无已验证结论的子目标
        若检索到了事实，作为"未验证检索上下文"附在块中（标注不可当结论）。
        graph_context：query-aware k-hop 图邻域（全局结构上下文），
        供 LLM 在 interpretive 标注下做关系型/开放型组装。"""
        verified = self._grouped_block(answer, goals, goal_facts)
        nbr = self._neighborhood_block(graph_context or [])
        if nbr:
            verified = (verified + "\n\n" + nbr) if verified.strip() else nbr
        if self.llm is None or not verified.strip():
            return self._render_fallback(answer, goals)
        prompt = SYN_PROMPT.format(query=query, verified=verified)
        try:
            return self.llm.chat([{"role": "user", "content": prompt}])
        except Exception:
            return self._render_fallback(answer, goals)

    @staticmethod
    def _neighborhood_block(facts: List[dict], limit: int = 12) -> str:
        """k-hop 图邻域的 prompt 渲染：关系式 + 边证据句 + 出处。"""
        lines = []
        for f in facts[:limit]:
            t = f.get("triplet") or {}
            ent, tgt = t.get("entity"), t.get("target")
            rel = t.get("relationship") or t.get("relation")
            if not (ent and rel and tgt):
                continue
            line = f"  ~ ({ent})-[{rel}]->({tgt})"
            meta = t.get("metadata") or {}
            txt = meta.get("chunk_text")
            if txt:
                line += f' :: "{str(txt)[:160]}"'
            src = meta.get("source_file")
            page = meta.get("page_id")
            if src:
                line += f" ({src}#p{page})" if page is not None else f" ({src})"
            lines.append(line)
        if not lines:
            return ""
        return ("Graph neighborhood (k-hop around question entities, "
                "UNVERIFIED structural context):\n" + "\n".join(lines))

    def _grouped_block(self, answer: TypedAnswer,
                       goals: Optional[List[dict]],
                       goal_facts: Optional[dict] = None) -> str:
        """按子目标分组渲染已验证结论；无结论的子目标显式标注。

        每条 supported 规则后附第二道关筛出的最相关证据引文
        （chunk 原文 + 出处），LLM 综合时同时看到规则与实例。
        无已验证结论但 Ret 检索到事实的子目标，附"未验证检索上下文"。"""
        by_goal: dict = {}
        for p in answer.process:
            if p.get("status") != "supported":
                continue
            line = (f"- [{p.get('status')}/{self._confidence_of(p).value}] "
                    f"{p.get('premise_fol') or p.get('premise')}")
            comp = (p.get("evidence") or {}).get("computed")
            if comp:
                line += " | computed: " + self._format_computed(comp)
            quotes = self._evidence_quotes(p)
            if quotes:
                line += "\n" + "\n".join(quotes)
            by_goal.setdefault(str(p.get("query") or ""), []).append(line)
        if not goals:
            return "\n".join(line for lines in by_goal.values() for line in lines)
        blocks = []
        covered = set()
        for g in goals:
            gtext = str(g.get("goal", ""))
            lines = by_goal.get(gtext)
            if lines:
                covered.add(gtext)
                blocks.append(f"Sub-goal: {gtext}\n" + "\n".join(lines))
            else:
                retrieved = self._retrieved_quotes(
                    (goal_facts or {}).get(gtext) or [])
                if retrieved:
                    blocks.append(f"Sub-goal: {gtext}\n"
                                  "- (no verified conclusion; retrieved context "
                                  "below is UNVERIFIED)\n" + "\n".join(retrieved))
                else:
                    blocks.append(f"Sub-goal: {gtext}\n"
                                  "- (no verified conclusion for this sub-goal)")
        # 兜底：process 里有但对不上任何子目标的结论（query 文本不一致）
        orphans = [line for key, lines in by_goal.items() if key not in covered
                   for line in lines]
        if orphans:
            blocks.append("Other verified conclusions:\n" + "\n".join(orphans))
        return "\n\n".join(blocks)

    @staticmethod
    def _retrieved_quotes(facts: List[dict], limit: int = 3) -> List[str]:
        """Ret 检索事实的引文渲染（向量 chunk 为主，图三元组简写）。"""
        quotes = []
        for f in facts[:limit]:
            if f.get("source") == "vector":
                chunk = f.get("chunk") or {}
                text = chunk.get("chunk_text")
                if not text:
                    continue
                src = chunk.get("source_file") or ""
                page = chunk.get("page_id")
                loc = f"{src}#p{page}" if src and page is not None else str(src)
                quote = f'  ~ "{str(text)[:220]}"'
                if loc:
                    quote += f" ({loc})"
                quotes.append(quote)
            elif f.get("source") == "graph":
                t = f.get("triplet") or {}
                rel = t.get("relationship") or t.get("relation")
                ent, tgt = t.get("entity"), t.get("target")
                if ent and rel and tgt:
                    quotes.append(f"  ~ ({ent})-[{rel}]->({tgt})")
        return quotes

    @staticmethod
    def _evidence_quotes(p: dict, limit: int = 2) -> List[str]:
        """从基元证据轨迹取最相关的实例引文（已在 Ver 按相关性排序）。"""
        instances = (p.get("evidence") or {}).get("support_instances") or []
        quotes = []
        for inst in instances[:limit]:
            text = inst.get("chunk_text") or inst.get("sentence")
            if not text:
                continue
            src = inst.get("source_file") or ""
            page = inst.get("page_id")
            loc = f"{src}#p{page}" if src and page is not None else str(src)
            quote = f'  > "{str(text)[:200]}"'
            if loc:
                quote += f" ({loc})"
            quotes.append(quote)
        return quotes

    @staticmethod
    def _confidence_of(p: dict) -> Confidence:
        op = p.get("operator", "")
        if op in ("contribute", "prescribe", "forecast"):
            return Confidence.CONTRIBUTORY
        if op in ("aggregate", "compare", "fact_lookup"):
            return Confidence.REPRODUCIBLE
        return Confidence.ASSOCIATIVE

    def _confidence_rank(self, p: RulePrimitive) -> int:
        return {
            Confidence.REPRODUCIBLE: 3,
            Confidence.CONTRIBUTORY: 2,
            Confidence.ASSOCIATIVE: 1,
            Confidence.INSUFFICIENT: 0,
        }[self._confidence_of(p.to_dict())]

    @staticmethod
    def _rank_to_confidence(rank: int) -> Confidence:
        return {
            3: Confidence.REPRODUCIBLE,
            2: Confidence.CONTRIBUTORY,
            1: Confidence.ASSOCIATIVE,
        }.get(rank, Confidence.INSUFFICIENT)

    @staticmethod
    def _fmt_value(v: float, unit: str = "USD") -> str:
        """数值渲染：percent 保留两位小数带 %（5.25 不能渲成 5），
        USD 保持千分位整数。"""
        if unit == "percent":
            return f"{v:.2f}%"
        return f"{v:,.0f}"

    @staticmethod
    def _format_computed(comp: dict) -> str:
        """算子计算值的可读渲染（lookup / compare / ratio / prescribe / forecast）。"""
        if comp.get("kind") == "fact":
            answers = comp.get("answers") or []
            return "graph answers: " + ", ".join(str(a) for a in answers[:5])
        if comp.get("kind") == "forecast":
            return (f"{comp['method']}: {comp['predicted_year']} = "
                    f"{comp['predicted_value']:,.0f} "
                    f"(median APE {comp['median_ape']:.0%} over "
                    f"{comp['n_windows']} backtest windows)")
        if comp.get("kind") == "prescribe":
            acts = comp.get("actions") or []
            eff = [a for a in acts if a.get("direction_ok")]
            if not eff:
                return "no effective action found in history"
            top = eff[0]
            return (f"top action: {top['action']} "
                    f"(effect={top['effect']:+.2f}, n_co={top['n_companies']}, "
                    f"consistency={top['consistency']:.0%}); "
                    f"{len(eff)} effective candidates")
        unit = comp.get("unit", "USD")
        if comp.get("kind") == "lookup":
            return (f"{comp['keywords']}({comp['year']}) = "
                    f"{Synthesizer._fmt_value(comp['value'], unit)}")
        if comp.get("kind") == "ratio":
            return (f"{comp['numerator']}({comp['year']})="
                    f"{Synthesizer._fmt_value(comp['value_num'], unit)} / "
                    f"{comp['denominator']}({comp['year']})="
                    f"{Synthesizer._fmt_value(comp['value_den'], unit)} "
                    f"= {comp['percentage']:.2f}%")
        base = (f"{comp['year_a']}={Synthesizer._fmt_value(comp['value_a'], unit)}, "
                f"{comp['year_b']}={Synthesizer._fmt_value(comp['value_b'], unit)}, "
                f"diff={Synthesizer._fmt_value(comp['diff'], unit)}")
        if comp.get("ratio") is not None:
            base += f", ratio={comp['ratio']:.4f}"
        return base

    @staticmethod
    def _render_fallback(answer: TypedAnswer,
                         goals: Optional[List[dict]] = None) -> str:
        if not answer.conclusion:
            if goals:
                return ("No verified conclusion could be formed. "
                        "Sub-goals without evidence: "
                        + "; ".join(str(g.get("goal")) for g in goals))
            return "No verified conclusion could be formed from the available data."
        items = []
        for p in answer.process:
            disp = p.get("premise_fol") or p.get("premise")
            comp = (p.get("evidence") or {}).get("computed")
            if comp:
                items.append(f"{disp} [{Synthesizer._format_computed(comp)}]")
            else:
                items.append(str(disp))
        return f"Verified findings ({answer.confidence.value}): " + "; ".join(items)
