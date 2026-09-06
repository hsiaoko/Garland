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
import os
import re
import time
from typing import Any, Dict, List, Optional

from graphrag.agq.planner import Planner, salvage_json_objects
from graphrag.agq.primitive import Predicate, RulePrimitive
from graphrag.agq.primitive import PROVENANCE_RE as _PROVENANCE_RE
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
Meta-graph paths between the anchored node types of THIS question (hard-earned
structural truth: patterns built outside these paths almost always match ZERO
instances; DEAD END middle types have no outgoing edge to the target type —
never route a 2-hop chain through them). Off-menu relationships exist in the
long tail; you may propose one, only when no menu path fits:
{schema_menu}
{grounding}
{pointer_section}
{analyst_skill}
{context_section}
{rules_section}
{chain_section}
{feedback_section}

{form_skill}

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
   - mechanism: ONE-LINE mechanism chain behind the hypothesis (analyst
     reasoning, e.g. "downgrade → collateral posting → liquidity pressure →
     forced sale"); display/trace only, not evaluated.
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
   joined by t0.target = t1.entity. HARD CONSTRAINTS 2-3 apply to EVERY
   edge: the direction relationship of t1 lives ONLY in p₀ — it must NOT
   appear in X and NOT in the pattern (edges[1] carries NO "relationship"
   key; dst_type is allowed, it is a scope constraint not a direction).
   X selects the POPULATION (what the requirement is, what the impacted
   metric is); p₀ tests the DIRECTION on that population:
[{{"premise": "credit rating requirements negatively impact AIG net pre-tax loss",
   "variables": ["t0", "t1"],
   "x": [
     {{"var": "t0", "attr": "entity", "op": "=", "const": "AIG"}},
     {{"var": "t0", "attr": "relationship", "op": "=", "const": "subject_to"}},
     {{"var": "t0", "attr": "target", "op": "≈", "const": "credit rating agency requirements"}},
     {{"var": "t1", "attr": "target", "op": "≈", "const": "net pre-tax loss"}}],
   "y": {{"var": "t1", "attr": "relationship", "op": "=", "const": "negatively_impacts"}},
   "operator": "correlate",
   "graph_pattern": {{"edges": [
     {{"src": "AIG", "relationship": "subject_to", "dst_var": "req"}},
     {{"src_var": "req", "dst_var": "metric", "dst_type": "FIN_METRIC"}}]}}}}]
   - edges[0].src: the entity name; edges[1].src_var references dst_var from
     the previous edge; dst_type optional on any edge (use node labels from the
     motif menu, e.g. "REGULATORY_REQUIREMENT");
   - prefer relationships from the hints or the motif menu (exact underscore form);
   - for DIAGNOSTIC goals propose BOTH directions as separate candidates
     (same X, p₀ = 'negatively_impacts' and p₀ = 'increase').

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

# _PROVENANCE_RE 已上移 primitive.py（形式层唯一事实源），此处为别名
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
    """候选基元构造器。

    skill_path：分析师 skill pack（领域手册）路径，注入构造提示提升
    motif 的分析质量（机制链模板 + 财报语言手册）；默认
    skills/financial_analyst.md，None 显式关闭。
    FORM_SKILL：规则形式权威定义（skills/gar_form.md），永远注入——
    X/p₀ 的合法形态以它为准，prompt 不再内联形式定义。"""

    DEFAULT_SKILL = os.path.join(os.path.dirname(__file__),
                                 "skills", "financial_analyst.md")
    FORM_SKILL = os.path.join(os.path.dirname(__file__),
                              "skills", "gar_form.md")

    def __init__(self, llm_client: LLMClient, max_candidates: int = 3,
                 skill_path: Optional[str] = DEFAULT_SKILL) -> None:
        self.llm = llm_client
        self.max_candidates = max_candidates
        self.analyst_skill = ""
        if skill_path and os.path.exists(skill_path):
            with open(skill_path, encoding="utf-8") as f:
                self.analyst_skill = f.read()
        self.form_skill = ""
        if os.path.exists(self.FORM_SKILL):
            with open(self.FORM_SKILL, encoding="utf-8") as f:
                self.form_skill = f.read()

    def construct(
        self,
        query: str,
        target: str,
        analysis_type: AnalysisType,
        relation_hints: Optional[List[str]] = None,
        feedback: Optional[List[Dict[str, Any]]] = None,
        parents: Optional[List[int]] = None,
        motif_menu: Optional[str] = None,
        schema_menu: Optional[str] = None,
        grounding: Optional[str] = None,
        context_facts: Optional[List[str]] = None,
        verified_rules: Optional[List[str]] = None,
        chain_context: Optional[List[str]] = None,
        pointer_text: Optional[str] = None,
    ) -> List[RulePrimitive]:
        """构造候选基元；带 feedback 时为反馈修正后的再构造。

        motif_menu：KG 全局 motif 榜（来自 GraphMeta），与局部
        relation_hints 互补——hints 来自问题实体邻边，motif 来自全图先验。
        schema_menu：锚定类型对之间的 meta graph 路径菜单（1-hop 关系 /
        2-hop 链 / 死胡同），把 motif 生成从自由猜测约束为受控选择。
        grounding：实例接地——话题词映射到锚实体邻边的真实节点名
        （无节点的话题显式标注，只能走 chunk_text 载体）；
        LLM 引用真实节点名，而非编造"类型合法、实例为空"的名字。
        context_facts：上游子问题的已验证结论（依赖波次执行时注入），
        作为已知 X 侧事实——假设要解释/关联它们，不得重新推导。
        verified_rules：规则资产库的同 ticker/话题已验证规则——企业
        数字 AI 资产，作为 GROUND TRUTH 先验注入，不得重复假设同模式。
        chain_context：链式行走的已验证前序跳 + 新锚点（深挖轮注入）——
        从前序跳的中间节点出发，假设朝向 Y 的下一跳。
        pointer_text：Plan 层 X/Y 查询指针段（agq/pointer.py 解析）——
        X/Y 短语已对接真实数据（锚点节点、真实话题节点、候选关系、
        指标行、年份→来源文件约束），motif 必须绑定这些具体名。"""
        feedback_section = ""
        if feedback:
            feedback_section = (
                "Previous verification feedback (avoid rejected directions, "
                "apply revision hints; 'samples' are REAL matched instances "
                "from the KG — read them before rephrasing):\n"
                + json.dumps(feedback, ensure_ascii=False))
        chain_section = ""
        if chain_context:
            chain_section = (
                "VERIFIED CHAIN SO FAR (each line below is EVIDENCED on the "
                "KG — ground truth). We are digging deeper toward the target "
                "phenomenon Y. Hypothesize the NEXT hop DEPARTING FROM the "
                "new anchor(s): bind graph_pattern.source to the anchor node, "
                "and make X's topic literals continue the chain (the anchor's "
                "subject matter), with Y as the eventual landing:\n"
                + "\n".join(f"  - {c}" for c in chain_context))
        pointer_section = ""
        if pointer_text:
            pointer_section = (
                "QUERY POINTERS — the X/Y phrases of this sub-question were "
                "already resolved against the actual data stores (pure data "
                "probe, no guessing): which anchor nodes EXIST, which real "
                "neighbor node names carry each topic, which relations "
                "co-occur, which metric rows exist, and which years / "
                "source_files constrain the search. Bind your motifs to "
                "THESE concrete names — do NOT re-phrase the X/Y text into "
                "invented node or metric names:\n" + pointer_text)
        rules_section = ""
        if verified_rules:
            rules_section = (
                "Verified rule assets on this KG (established by prior "
                "verification runs — GROUND TRUTH, same status as upstream "
                "facts: reuse them as known facts, quote their predicate "
                "bindings; do NOT re-hypothesize the same pattern — build "
                "NEW hypotheses that extend or connect them):\n"
                + "\n".join(f"  - {r}" for r in verified_rules))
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
            schema_menu=schema_menu or "  (unavailable — propose from the "
                                       "global motif menu above)",
            grounding=grounding or "GROUNDING: (unavailable)",
            pointer_section=pointer_section or "QUERY POINTERS: (unavailable)",
            form_skill=self.form_skill or "(GAR form spec unavailable)",
            analyst_skill=(self.analyst_skill
                           or "(no analyst skill pack loaded)"),
            context_section=context_section,
            rules_section=rules_section,
            chain_section=chain_section,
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
            if item.get("mechanism"):
                # 机制链一句话（分析师推理痕迹，只进 trace/展示，不参与判定）
                scope["mechanism"] = str(item["mechanism"])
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
