"""Syn：答案综合（大模型分析控制层）。

对应论文 2.5.1（4）：Syn 仅将满足类型化成立条件的结构化结论与证据
组织为自然语言回答，**不改变其可信等级**——只有关联证据时表述为
"相关"，不表述为"导致"。
"""
import re
from typing import List, Optional, Tuple

from graphrag.agq.primitive import RulePrimitive
from graphrag.agq.types import AnalysisType, Confidence, TypedAnswer
from graphrag.agq.verifier import Verifier, _anchor_window
from graphrag.generation.llm_client import LLMClient


def _quote_words(text: str) -> List[str]:
    """引文锚定窗口的锚词：内容词 + 词形变体。"""
    return [v for w in Verifier._content_words(text or "")
            for v in Verifier._word_variants(w)]

# ---- Syn 输出契约 ----
# LLM 全文 = 逐子目标正文 + 固定标记的收尾段。前端/报告按标记切分，
# "最终答案"不再随 LLM 自由发挥的标题漂移（Summary / Overall synthesis）。
SUMMARY_MARKER = "## SUMMARY"
_SUMMARY_RE = re.compile(r"(?im)^\s*#{1,4}\s*summary\b[^\n]*$")


def split_summary(text: str) -> Tuple[str, Optional[str]]:
    """把 Syn 全文切成 (body, summary)；无标记段时 summary=None。

    正文与总结都可能是空串/None——调用方按 None 回退到全文展示。"""
    m = _SUMMARY_RE.search(text or "")
    if not m:
        return (text or ""), None
    body = (text[:m.start()] or "").rstrip()
    summary = (text[m.end():] or "").strip() or None
    return body, summary

SYN_PROMPT = """You are synthesizing an analytical answer. The question was decomposed into
sub-goals; verified conclusions are grouped below by sub-goal. Each verified RULE
(a general pattern, stated with its confidence level) is followed by QUOTED
evidence instances — the most relevant concrete records matching that rule.

Rules:
- Address each sub-goal in turn under a THREE-TIER protocol, and start
  every sub-goal section with exactly one status tag line:
  * [VERIFIED] — verified conclusions are given (lines marked
    [supported/...]): state them at exactly their confidence level.
    A sub-goal with a [supported/...] line IS verified — you MUST tag
    it [VERIFIED]; never demote or contradict it from your own reading
    of the quotes.
  * [UNVERIFIED — retrieval-based] — no verified conclusion, but
    retrieved context is quoted: DO give the best informational answer
    the retrieved context supports (summarize what the filings say,
    with attribution). An honest labeled answer is far more useful than
    a bare refusal — but never present any of it as verified.
  * [NO EVIDENCE] — neither conclusions nor retrieved context: say
    plainly that no relevant evidence was found.
- Lines quoted with "~" are RETRIEVED CONTEXT (UNVERIFIED): you may summarize
  what they say with attribution (e.g. "the filing excerpt states..."),
  but never present them as verified conclusions.
- Lines under "Retrieved evidence pool" were gathered by Ret while working on
  the sub-goals (also UNVERIFIED): chunk excerpts and graph edges related to
  the question. No new retrieval happens at synthesis time.
- For relational or open-ended parts (e.g. "how does X relate to Y"):
  connect verified conclusions with retrieved context when possible;
  if there is no verified conclusion, still give an interpretive
  informational answer from the retrieved context — phrase every such
  link as INTERPRETIVE ("falls within the scope of", "is consistent
  with", "suggests"), attribute it to the quoted evidence, tag the
  section [UNVERIFIED — retrieval-based], and never state causation or
  mechanisms absent from the evidence.
- Ground the answer in BOTH the rule and its quoted evidence; do NOT invent
  facts, numbers, or events that appear in neither.
- State conclusions at exactly the strength of their confidence level:
  reproducible → state as fact; contributory → "contributes to"; associative → "is associated with";
  NEVER claim causation unless confidence is causal.
- COMPARISON DIRECTION comes ONLY from the computed diff sign (the
  (INCREASE/DECREASE, x%) annotation), NEVER from the question's wording.
  If the question presupposes an "increase"/"growth" but the computed diff
  is negative, the verified answer is a DECREASE: state the decrease plainly
  and explicitly note it contradicts the question's framing. Same for a
  "decrease"/"decline" question with a positive diff.
- Prescriptive results (action candidates from historical data): present them as
  candidates associated with improvement in the target metric — never as
  guaranteed causes or certain outcomes.
- Predictive results (forecasts): ALWAYS state the predicted value together with
  its backtest error (median APE) and the method used — a forecast without its
  error range is not a verified conclusion.
- Cite evidence locations when possible.

Output structure (MANDATORY):
- One section per sub-goal, headed "**Sub-goal N: <short title>**",
  with its status tag line immediately below the heading.
- The final section MUST start with the exact marker line "## SUMMARY"
  (alone on its own line), followed by 2-4 sentences answering the
  original question directly. Never omit it, never rename it — it is the
  machine-read final answer. In the SUMMARY, mark each part as verified
  or retrieval-based (e.g. "(verified)" / "(retrieval-based, unverified)").

Question: {query}

Sub-goal results:
{verified}

Write a concise answer following the mandatory output structure."""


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
    ) -> TypedAnswer:
        """由已验证基元 + Ret 证据池（过程中检索事实的跨目标去重并集）组织类型化答案。"""
        confidence = max(
            (self._confidence_rank(p) for p in supported), default=0
        )
        answer = TypedAnswer(
            analysis_type=analysis_type,
            conclusion=[p.premise for p in supported],
            evidence=([p.evidence.to_dict() for p in supported]
                      + (ret_facts or [])),
            process=[p.to_dict() for p in supported],
            confidence=Confidence(self._rank_to_confidence(confidence)),
        )
        return answer

    def render_text(self, query: str, answer: TypedAnswer,
                    goals: Optional[List[dict]] = None,
                    goal_facts: Optional[dict] = None,
                    pool: Optional[List[dict]] = None) -> str:
        """把类型化答案渲染为自然语言（可选，需 LLM）。

        goals（Plan 的子目标列表）给定后按子目标分组渲染；
        无结论的子目标显式标注"该部分无证据"。
        goal_facts：{子目标文本: Ret 检索事实}，无已验证结论的子目标
        若检索到了事实，作为"未验证检索上下文"附在块中（标注不可当结论）。
        pool：Ret 证据池（各子目标检索事实的跨目标去重并集）——
        Syn 不重新检索，开放型/关系型部分的 interpretive 组装从池中取料。"""
        verified = self._grouped_block(answer, goals, goal_facts)
        pool_block = self._pool_block(pool or [],
                                      anchor_words=_quote_words(query))
        if pool_block:
            verified = (verified + "\n\n" + pool_block) if verified.strip() \
                else pool_block
        if self.llm is None or not verified.strip():
            return self._render_fallback(answer, goals)
        prompt = SYN_PROMPT.format(query=query, verified=verified)
        try:
            return self.llm.chat([{"role": "user", "content": prompt}])
        except Exception:
            return self._render_fallback(answer, goals)

    @staticmethod
    def _pool_block(facts: List[dict], limit: int = 10,
                    anchor_words: Optional[List[str]] = None) -> str:
        """Ret 证据池的 prompt 渲染：chunk 引文 + 图三元组，统一标注
        UNVERIFIED（复用 Ret 产出，Syn 阶段不做新检索）。"""
        lines = Synthesizer._retrieved_quotes(facts, limit=limit,
                                              anchor_words=anchor_words)
        if not lines:
            return ""
        return ("Retrieved evidence pool (gathered by Ret during the run, "
                "UNVERIFIED context):\n" + "\n".join(lines))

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
                    (goal_facts or {}).get(gtext) or [],
                    anchor_words=_quote_words(gtext))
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
    def _retrieved_quotes(facts: List[dict], limit: int = 3,
                          anchor_words: Optional[List[str]] = None) -> List[str]:
        """Ret 检索事实的引文渲染（向量 chunk 为主，图三元组简写）。

        引文用关键词锚定窗口（600 字，锚词覆盖最多处居中）而非头截断：
        决定性内容常在 chunk 中部（如"评级触发→抵押品"段落在页脚
        1200 字开外），头 220 字注定错过。"""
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
                win = (_anchor_window(str(text), anchor_words, 600)
                       if anchor_words else str(text)[:220])
                quote = f'  ~ "{win}"'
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
        """从基元证据轨迹取最相关实例的引文（已在 Ver 按相关性排序）。

        引文用 premise 内容词的锚定窗口（600 字）而非头截断：长 chunk
        常在同页先讲别的交易/主题，头 200 字是"邻近噪声"——Syn 读到
        与结论无关的证词会合理推翻已验证标签（AIG 题实证：验证过了
        "sold Validus Re"，证词头截断却显示同页 AIG Life 段，答案被
        写成"无证据"）。"""
        instances = (p.get("evidence") or {}).get("support_instances") or []
        anchor_words = _quote_words(p.get("premise") or "")
        quotes = []
        for inst in instances[:limit]:
            text = inst.get("chunk_text") or inst.get("sentence")
            if not text:
                continue
            src = inst.get("source_file") or ""
            page = inst.get("page_id")
            loc = f"{src}#p{page}" if src and page is not None else str(src)
            win = (_anchor_window(str(text), anchor_words, 600)
                   if anchor_words else str(text)[:220])
            quote = f'  > "{win}"'
            if loc:
                quote += f" ({loc})"
            quotes.append(quote)
        return quotes

    @staticmethod
    def _confidence_of(p: dict) -> Confidence:
        # 单见证叙述来源（C 通道金额回退 / B 通道机制判定 / B2 推断桥）
        # 不得标 reproducible——文本判定，封顶 associative（与
        # report._confidence_level 同规则，否则头部总分与逐条矛盾）
        comp = ((p.get("evidence") or {}).get("computed")) or {}
        if comp.get("discovery") == "chunk_fallback" \
                or comp.get("kind") in ("narrative_mechanism",
                                        "narrative_bridge"):
            return Confidence.ASSOCIATIVE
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
        if comp.get("kind") == "narrative_mechanism":
            # B 通道：chunk 叙述的机制关联（文本判定,interpretive 档）
            return (f"mechanism narrated in filings: {comp.get('x')} -> "
                    f"{comp.get('y')} (direction: {comp.get('direction')}) "
                    f"[narrative, interpretive]")
        if comp.get("kind") == "narrative_bridge":
            # B2 通道：双侧独立证据 + LLM 推断桥（显式推断，非原文陈述）
            return (f"INFERRED bridge (not stated in filings): "
                    f"{comp.get('bridge')} "
                    f"(direction: {comp.get('direction')}) "
                    f"[cross-passage inference, interpretive]")
        unit = comp.get("unit", "USD")
        if comp.get("kind") == "lookup":
            return (f"{comp['keywords']}({comp['year']}) = "
                    f"{Synthesizer._fmt_value(comp['value'], unit)}")
        if comp.get("kind") == "narrative_lookup":
            # C 通道：chunk 叙述句来源的数值（非指标表），标注出处性质
            return (f"{comp['keywords']}({comp['year']}) = "
                    f"{Synthesizer._fmt_value(comp['value'], unit)} "
                    f"[narrative disclosure]")
        if comp.get("kind") == "ratio":
            return (f"{comp['numerator']}({comp['year']})="
                    f"{Synthesizer._fmt_value(comp['value_num'], unit)} / "
                    f"{comp['denominator']}({comp['year']})="
                    f"{Synthesizer._fmt_value(comp['value_den'], unit)} "
                    f"= {comp['percentage']:.2f}%")
        # compare：方向显式渲染（diff 符号唯一决定，题干的预设方向词
        # 无权覆盖——"dollar increase" 题算出负 diff 时必须渲染 DECREASE）
        direction = comp.get("direction")
        if direction is None:
            d = comp.get("diff") or 0
            direction = ("increase" if d > 0 else "decrease" if d < 0
                         else "flat")
        base = (f"{comp['year_a']}={Synthesizer._fmt_value(comp['value_a'], unit)}, "
                f"{comp['year_b']}={Synthesizer._fmt_value(comp['value_b'], unit)}, "
                f"diff={Synthesizer._fmt_value(comp['diff'], unit)} "
                f"({direction.upper()}")
        if comp.get("ratio") is not None:
            base += f", {comp['ratio'] * 100:+.2f}%"
        return base + ")"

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
