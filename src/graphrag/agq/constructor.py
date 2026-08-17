"""Ind：候选规则基元构造（先验引导 + 目标约束）。

对应论文 2.5.2：围绕分析目标 Y，利用大模型先验提出候选前提 X，
封装为规则基元 μ = ⟨g, ϕ, Ω, ν, Π, s⟩；并接收核查反馈
（候选状态 + 修正约束）更新候选空间。

规则形式（与 Fan et al. PVLDB 2022 §2 / Deng et al. ICDE 2022 §2 对齐）：
    φ = Q[x̄](X → p₀)
X 与 p₀ 都是元组变量上的谓词（t.A = c / t.A = s.B / t.A ≈ c / t.A ≈ s.B），
元组变量遍历 KG 三元组表 R 的行（schema 见 primitive.EDGE_ATTRS）。
"""
import json
import re
import time
from typing import Any, Dict, List, Optional

from graphrag.agq.planner import Planner, salvage_json_objects
from graphrag.agq.primitive import Predicate, RulePrimitive
from graphrag.agq.types import AnalysisType
from graphrag.generation.llm_client import LLMClient

CONSTRUCT_PROMPT = """You are constructing candidate GARs (graph association rules) to verify
against an enterprise knowledge graph.

Analysis type: {analysis_type}
Analysis target (Y): {target}
Question context: {query}
Available graph relationships: {relation_hints}
  (suffix "(out)" = the entity is the edge source, "(in)" = the entity is the edge target;
   pick relationships whose direction fits the premise)
Common relationship motifs in this KG (entity_type)-[:relationship]->(target_type), with frequencies:
{motif_menu}
{context_section}
{feedback_section}

FORMAL MODEL. The KG is an edge table R with schema:
  R(entity, entity_type, relationship, target, target_type, ticker, year,
    start_date, end_date, source_file, page_id, chunk_id, chunk_text)
Tuple variables (t, s, t0, t1, ...) range over rows of R (one row = one edge).
A rule is a GAR  φ = Q[x̄](X → p₀):
  - Q[x̄]: graph pattern (executable form: graph_pattern below; tuple variables
    joined by  t0.target = t1.entity);
  - X: precondition, a CONJUNCTION OF PREDICATES over the variables;
  - p₀: consequence, ONE predicate.
Predicate grammar (Deng et al. ICDE 2022; Fan et al. PVLDB 2022):
  {{"var": "t", "attr": "year",      "op": "=", "const": 2021}}        t.year = 2021
  {{"var": "t", "attr": "entity",    "op": "≈", "const": "hedging"}}   t.entity ≈ 'hedging'
  {{"var": "t", "attr": "target",    "op": "=", "other_var": "s", "other_attr": "entity"}}
  Attributes usable in predicates: entity, entity_type, relationship, target,
  target_type, ticker, year, chunk_text.
  op "="  = exact (normalized) equality; op "≈" = fuzzy/semantic match
  (use ≈ for long entity/metric names, = for year/ticker/relationship/type).

HARD CONSTRAINTS on form:
1. X is a conjunction of DECLARATIVE predicates, NEVER an interrogative clause.
   INVALID: "whether AIG sold Validus Re in 2023", "if requirements influenced sales".
2. DIRECTION (increase vs decrease) lives ONLY in p₀ as a relationship constant
   (t.relationship = 'negatively_impacts'  vs  t.relationship = 'increase'),
   NEVER inside X and never buried in prose. X selects the POPULATION
   (topic + object + time); p₀ tests the DIRECTION on that population.
3. ANTI-CIRCULARITY: if p₀ tests a directional relationship, graph_pattern must
   NOT pre-filter that relationship (leave pattern.relationship out, or use a
   neutral one like 'discloses') — otherwise verification is trivially circular.
4. p₀ must not already appear in X (trivial rules are useless).

Respond with ONLY a JSON list. Three candidate shapes:

1. Numeric comparison (whenever the question asks for concrete amounts/changes/percentages,
   regardless of analysis type):
[{{"premise": "TXN total revenue changed from 2021 to 2022", "operator": "compare",
   "metric_keywords": "total revenue", "years": [2021, 2022]}}]
   - metric_keywords: 1-3 English words naming the metric as written in filings
   - years: exactly two integers [earlier, later]

   For "what percentage/fraction of X was Y in YEAR" questions use the ratio form:
[{{"premise": "restructuring charges were 1.3% of total revenue in 2022",
   "operator": "compare",
   "metric_keywords": "restructuring charges", "metric_keywords_b": "total revenue",
   "year": 2022}}]

2. Association GAR over one edge variable — directional hypothesis pair.
   For DIAGNOSTIC goals propose BOTH directions as SEPARATE candidates
   (same X, opposite p₀); verification kills the wrong direction.
   NOTE: when graph_pattern.source binds the company, every matched edge has
   the company as one endpoint — so TOPICAL predicates (the driver, the
   phenomenon) must test t.chunk_text (the edge's evidence text), not
   t.entity/t.target:
[{{"premise": "interest rate hedging reduced policyholder benefits and claims in 2021",
   "variables": ["t"],
   "x": [
     {{"var": "t", "attr": "chunk_text", "op": "≈", "const": "interest rate derivative hedging"}},
     {{"var": "t", "attr": "chunk_text", "op": "≈", "const": "policyholder benefits and claims"}},
     {{"var": "t", "attr": "year", "op": "=", "const": 2021}}],
   "y": {{"var": "t", "attr": "relationship", "op": "=", "const": "negatively_impacts"}},
   "operator": "correlate",
   "graph_pattern": {{"source": "MET"}}}},
 {{"premise": "interest rate hedging increased policyholder benefits and claims in 2021",
   "variables": ["t"],
   "x": [
     {{"var": "t", "attr": "chunk_text", "op": "≈", "const": "interest rate derivative hedging"}},
     {{"var": "t", "attr": "chunk_text", "op": "≈", "const": "policyholder benefits and claims"}},
     {{"var": "t", "attr": "year", "op": "=", "const": 2021}}],
   "y": {{"var": "t", "attr": "relationship", "op": "=", "const": "increase"}},
   "operator": "correlate",
   "graph_pattern": {{"source": "MET"}}}}]
   - premise: ONE-LINE natural-language summary of X → p₀ (display gloss only).
   - x: REQUIRED predicate conjunction. Keep entity/metric names as written in
     filings; decompose topic / object / year / segment into SEPARATE predicates.
   - y: REQUIRED single predicate.
   - graph_pattern.source: the company ticker or entity name.
   - The rule is judged AS A RULE (gate 1): it must hold across the matched
     population (support/confidence thresholds); a single matching record is
     NOT enough. If it passes, its most relevant matching instances are quoted
     as concrete evidence in the final answer (gate 2).

3. Multi-edge motif GAR — the premise is a PATH of two relationships
   (e.g. a requirement that impacts a metric). Tuple variables t0, t1 are
   joined by t0.target = t1.entity:
[{{"premise": "credit rating requirements negatively impact AIG financial metrics",
   "variables": ["t0", "t1"],
   "x": [
     {{"var": "t0", "attr": "entity", "op": "=", "const": "AIG"}},
     {{"var": "t0", "attr": "relationship", "op": "=", "const": "subject_to"}},
     {{"var": "t0", "attr": "target", "op": "≈", "const": "credit rating agency requirements"}},
     {{"var": "t1", "attr": "relationship", "op": "=", "const": "negatively_impacts"}},
     {{"var": "t1", "attr": "target_type", "op": "=", "const": "FIN_METRIC"}}],
   "y": {{"var": "t1", "attr": "target", "op": "≈", "const": "net pre-tax loss"}},
   "operator": "correlate",
   "graph_pattern": {{"edges": [
     {{"src": "AIG", "relationship": "subject_to", "dst_var": "req"}},
     {{"src_var": "req", "relationship": "negatively_impacts",
       "dst_type": "FIN_METRIC"}}]}}}}]
   - edges[0].src: the entity name; edges[1].src_var references dst_var from
     the previous edge; dst_type optional on any edge (use node labels from the
     motif menu, e.g. "REGULATORY_REQUIREMENT");
   - prefer relationships from the hints or the motif menu (exact underscore form).

Do NOT use "contribute"/"aggregate" (not supported yet)."""


# X/Y 抽取模式：从子目标自然语言里拆出原因侧与现象侧
_XY_PATTERNS = (
    re.compile(r"how (?:did|does|do|could|would|might)?\s*(.+?)\s+"
               r"(?:influence|influenced|affect|affected|impact|impacted|"
               r"drive|drove|shape|shaped|cause|caused)\s+(.+)", re.IGNORECASE),
    re.compile(r"(?:influence|effect|impact|role) of (.+?) on (.+)",
               re.IGNORECASE),
    re.compile(r"relationship between (.+?) and (.+)", re.IGNORECASE),
)

# 来源限定语不是 X/Y 的一部分（"described in AIG's 2022 filing"）
_PROVENANCE_RE = re.compile(
    r"\s*(?:as\s+)?(?:described|disclosed|reported|stated|shown) in .+$",
    re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_POSSESSIVE_RE = re.compile(r"\b[A-Z][A-Za-z]*'s\s+")


def _split_x_y(goal_text: str) -> tuple:
    """从子目标文本拆 (X, Y)；拆不出返回 (None, None)。"""
    for pat in _XY_PATTERNS:
        m = pat.search(goal_text or "")
        if m:
            x = _PROVENANCE_RE.sub("", m.group(1)).strip(" .?,")
            y = _PROVENANCE_RE.sub("", m.group(2)).strip(" .?,")
            # 公司所有格剥离（"AIG's credit rating requirements" -> 去头）
            x = _POSSESSIVE_RE.sub("", x, count=1)
            return x or None, y or None
    return None, None


def _norm_predicates(raw: Any) -> List[Predicate]:
    """谓词列表归一：逐项走 Predicate.from_dict，非法项丢弃。"""
    out: List[Predicate] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        p = Predicate.from_dict(item)
        if p is not None:
            out.append(p)
    return out


# 疑问式前提（不是断言，不能作为 X）：
# "whether/if/what/how ..." 开头或带问号
_INTERROGATIVE_RE = re.compile(
    r"^\s*(whether|if|what|how|why|when|where|which|who|whom|does|do|did|"
    r"is|are|was|were|can|could|should)\b", re.IGNORECASE)


def _is_interrogative(premise: str) -> bool:
    """前提形式审查：X 必须是断言句，疑问子句/问句不是合法前提。"""
    text = (premise or "").strip()
    return bool(text) and ("?" in text or bool(_INTERROGATIVE_RE.match(text)))


# 方向关系常量（与 verifier._DIRECTION_REL 保持一致）：
# 诊断型方向对假设的 p₀ 结论谓词取值
_DIRECTION_DOWN_REL = "negatively_impacts"
_DIRECTION_UP_REL = "increase"


class Constructor:
    """候选基元构造器。"""

    def __init__(self, llm_client: LLMClient, max_candidates: int = 3) -> None:
        self.llm = llm_client
        self.max_candidates = max_candidates

    def construct(
        self,
        query: str,
        target: str,
        analysis_type: AnalysisType,
        relation_hints: Optional[List[str]] = None,
        feedback: Optional[List[Dict[str, Any]]] = None,
        parents: Optional[List[int]] = None,
        motif_menu: Optional[str] = None,
        context_facts: Optional[List[str]] = None,
    ) -> List[RulePrimitive]:
        """构造候选基元；带 feedback 时为反馈修正后的再构造。

        motif_menu：KG 全局 motif 榜（来自 GraphMeta），与局部
        relation_hints 互补——hints 来自问题实体邻边，motif 来自全图先验。
        context_facts：上游子问题的已验证结论（依赖波次执行时注入），
        作为已知 X 侧事实——假设要解释/关联它们，不得重新推导。"""
        feedback_section = ""
        if feedback:
            feedback_section = (
                "Previous verification feedback (avoid rejected directions, "
                "apply revision hints):\n" + json.dumps(feedback, ensure_ascii=False)
            )
        context_section = ""
        if context_facts:
            context_section = (
                "Verified facts from upstream sub-questions (GROUND TRUTH — the "
                "known X side of this sub-question; your hypotheses must "
                "EXPLAIN or RELATE these facts, never re-derive them; quote "
                "their numbers verbatim in X predicates when relevant):\n"
                + "\n".join(f"  - {f}" for f in context_facts)
            )

        prompt = CONSTRUCT_PROMPT.format(
            target=target,
            query=query,
            analysis_type=analysis_type.value,
            relation_hints=", ".join(relation_hints or []) or "(unknown)",
            motif_menu=motif_menu or "  (unavailable)",
            context_section=context_section,
            feedback_section=feedback_section,
            max_candidates=self.max_candidates,
        )
        response = ""
        for attempt in range(3):
            response = self.llm.chat([{"role": "user", "content": prompt}])
            if response.strip():
                break
            print(f"  [Ind] empty response, retry {attempt + 1}/3")
            time.sleep(2)  # API 偶发空响应，稍等重试
        try:
            raw = json.loads(Planner._extract_json(response))
            if isinstance(raw, dict):
                raw = [raw]
        except Exception as e:
            print(f"  [Ind] full parse failed ({e}), salvaging complete objects")
            raw = salvage_json_objects(response)
        if not raw:
            print(f"  [Ind] no candidates parsed, raw response: {response[:200]!r}")
            return []

        primitives = []
        for item in raw[: self.max_candidates]:
            if not isinstance(item, dict):
                continue
            premise = item.get("premise", "")
            if not isinstance(premise, str):
                # LLM 偶尔把 premise 返回成 list/dict，统一转成字符串
                premise = (json.dumps(premise, ensure_ascii=False)
                           if isinstance(premise, (dict, list)) else str(premise))
            # X/p₀ 的谓词形态（核验/展示以它为准，NL 仅摘要）
            x_predicates = _norm_predicates(item.get("x"))
            y_predicate = Predicate.from_dict(item.get("y"))
            # 形式审查：疑问式前提（"whether AIG sold ..."）不是合法 X。
            # 有谓词时 NL 仅作释义可以保留；无谓词则该候选不可用，丢弃
            if _is_interrogative(premise) and not x_predicates:
                print(f"  [Ind] dropped interrogative premise: {premise[:60]!r}",
                      flush=True)
                continue
            graph_pattern = item.get("graph_pattern", {})
            variables = item.get("variables")
            if not isinstance(variables, list) or not variables:
                variables = (["t0", "t1"] if graph_pattern.get("edges")
                             else ["t"])
            # compare 候选的数值核查入参（years 校验为两个整数）
            scope: Dict[str, Any] = {}
            if item.get("metric_keywords"):
                scope["metric_keywords"] = str(item["metric_keywords"])
            if item.get("metric_keywords_b"):
                scope["metric_keywords_b"] = str(item["metric_keywords_b"])
            years = item.get("years")
            if isinstance(years, list) and len(years) == 2:
                try:
                    scope["years"] = sorted(int(y) for y in years)
                except (TypeError, ValueError):
                    pass
            year = item.get("year")
            if year is not None:
                try:
                    scope["year"] = int(year)
                except (TypeError, ValueError):
                    pass
            primitives.append(RulePrimitive(
                query=query,
                target=target,
                premise=premise,
                x_predicates=x_predicates,
                y_predicate=y_predicate,
                variables=[str(v) for v in variables],
                scope=scope,
                graph_pattern=graph_pattern,
                operator=item.get("operator", "correlate"),
                analysis_type=analysis_type,
                validity={"min_confidence": 0.5},
                parents=parents or [],
            ))
        return primitives

    def fallback_hypotheses(
        self,
        query: str,
        goal_text: str,
        target: str,
        analysis_type: AnalysisType,
        relation_hints: Optional[List[str]] = None,
        parents: Optional[List[int]] = None,
    ) -> List[RulePrimitive]:
        """Ind LLM 失败时的模板降级：从子目标文本拆 X/Y，生成**方向对立**
        的 GAR 候选对——同 X（话题+对象+年份谓词合取），p₀ 分别为
        t.relationship = 'negatively_impacts' / 'increase'。
        验证器会杀掉错误方向——候选空间必须先有对立假设，
        否则 Ind 一挂整个"假设→验证"过程就从推理链里消失。
        """
        x, y = _split_x_y(goal_text)
        if not y:
            y = _PROVENANCE_RE.sub("", target).strip(" .?,")
        if not x or not y:
            return []
        years = [int(v) for v in _YEAR_RE.findall(goal_text or "")]
        # 话题锚定在 chunk_text 属性上：模式把 source 绑到公司后，
        # 边的一端恒为公司名，驱动因素/现象的话题词只存在于证据文本里
        base_x: List[Predicate] = [
            Predicate(kind="sim_const", var="t", attr="chunk_text", const=x),
            Predicate(kind="sim_const", var="t", attr="chunk_text", const=y),
        ]
        if years:
            base_x.append(Predicate(kind="eq_const", var="t", attr="year",
                                    const=years[0]))
        prims: List[RulePrimitive] = []
        for rel in (_DIRECTION_DOWN_REL, _DIRECTION_UP_REL):
            prims.append(RulePrimitive(
                query=query,
                target=target,
                premise=f"{x} {rel} {y}",
                x_predicates=list(base_x),
                y_predicate=Predicate(kind="eq_const", var="t",
                                      attr="relationship", const=rel),
                scope={},
                graph_pattern={},
                operator="correlate",
                analysis_type=analysis_type,
                validity={"min_confidence": 0.5},
                parents=parents or [],
            ))
        # 机制变体：用图谱关系提示当"通过什么作用于"的候选通道
        if relation_hints:
            rel = str(relation_hints[0]).split("(")[0]
            prims.append(RulePrimitive(
                query=query,
                target=target,
                premise=f"{x} affects {y} via {rel}",
                x_predicates=list(base_x),
                y_predicate=Predicate(kind="eq_const", var="t",
                                      attr="relationship", const=rel),
                scope={},
                graph_pattern={"relationship": rel},
                operator="correlate",
                analysis_type=analysis_type,
                validity={"min_confidence": 0.5},
                parents=parents or [],
            ))
        return prims
