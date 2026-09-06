"""Int + Plan：问题规范化与目标分解（大模型分析控制层）。

对应论文表 1：
- Int：意图对齐 + 规范化重写（NL → canonical 三段式：规范文本 + 符号表 +
  意图先验）——符号接地（entities/tickers/时间窗/约束/锚点）在这里完成；
  **不做拆分、不做逐子题类型判决**（type/Y 只是主导读法 primary_*）；
- Plan：消费 canonical + symbols（原始问题为权威），拆分子问题（含 X/Y
  槽位与 depends_on 数据依赖），分解分析目标，区分可直接检索（进 Ret）
  和需要推导（进 Ind→Ver）的子目标，规划执行顺序。
"""
import json
import time
from typing import Any, Dict, List, Optional

from graphrag.agq.types import AnalysisType
from graphrag.generation.llm_client import LLMClient


def salvage_json_objects(text: str) -> list:
    """从（可能被截断的）回复中逐个抢救完整的 JSON 对象。"""
    objects = []
    depth = start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth is None:
                start = i
                depth = 1
            else:
                depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    objects.append(json.loads(text[start : i + 1]))
                except json.JSONDecodeError:
                    pass
                depth = None
    return objects


# 子问题角色 → 分析类型：复合问题中每个子问题有自己的性质
# （comparison 子问题 + diagnostic 子问题），顶层 analysis_type 只是
# 主导值/回退值；执行以子问题角色为准（诊断特化如方向对假设依赖它）。
ROLE_TO_ANALYSIS_TYPE: Dict[str, AnalysisType] = {
    "diagnostic": AnalysisType.DIAGNOSTIC,
    "predictive": AnalysisType.PREDICTIVE,
    "prescriptive": AnalysisType.PRESCRIPTIVE,
    "fact_lookup": AnalysisType.FACTUAL,
    "numeric_lookup": AnalysisType.DESCRIPTIVE,
    "comparison": AnalysisType.DESCRIPTIVE,
    "descriptive": AnalysisType.DESCRIPTIVE,
}


def _norm_subquestions(raw: Any, query: str) -> List[Dict[str, Any]]:
    """子问题归一：补 id/x/y/depends_on 默认值，兼容旧版 {text, role} 形态。

    depends_on 的语义：B.depends_on = [A.id] 表示 A 的 Y 是 B 的 X 的
    一部分（"this growth" 回指 A 算出的增量）——B 必须在 A 之后分析；
    无依赖的子问题相互独立，可并行。"""
    out: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        for i, sq in enumerate(raw, 1):
            if isinstance(sq, str):
                sq = {"text": sq}
            if not isinstance(sq, dict) or not sq.get("text"):
                continue
            try:
                sid = int(sq.get("id", i))
            except (TypeError, ValueError):
                sid = i
            deps = []
            for d in (sq.get("depends_on") or []):
                try:
                    d = int(d)
                except (TypeError, ValueError):
                    continue
                if d != sid and d not in deps:
                    deps.append(d)
            x = sq.get("x")
            if isinstance(x, str):
                x = [x]
            out.append({
                "id": sid,
                "text": str(sq["text"]),
                "role": str(sq.get("role") or "descriptive"),
                "x": [str(v) for v in (x or [])],
                "y": str(sq.get("y") or sq["text"]),
                "depends_on": deps,
            })
    if not out:
        out = [{"id": 1, "text": query, "role": "descriptive",
                "x": [], "y": query, "depends_on": []}]
    return out

INT_PROMPT = """You are rewriting an analytical question over an enterprise knowledge graph
into a CANONICAL form. You are NOT solving it and NOT decomposing it into
sub-questions — decomposition and per-sub-question typing are the planner's
job. Your job: intent alignment + rewriting arbitrary natural language into
a standard description + grounding every referring expression onto symbols
that actually exist in this dataset.

Dataset context: {dataset_context}

Output a JSON object with:

1. "canonical": a normalized restatement of the question. Rules:
   - NAME intermediate quantities as variables and bind them before use, e.g.
     "Let R2023 = Cisco[CSCO]'s APJC revenue (FY2023); R2024 = ... (FY2024).
     Compute D = R2024 - R2023 (dollar increase). AND: analyze how D relates
     to Charles H. Robbins' executive responsibilities GIVEN Cisco[CSCO]
     filings.";
   - resolve every anaphora ("this growth", "the company", "these charges")
     to the variable/entity it refers to;
   - tag each entity at first mention with its grounded symbol: Name[TICKER];
   - use ONLY these connectives between clauses: "AND" (independent parts),
     "COMPARE" (side-by-side difference), "HOW DOES X RELATE TO / INFLUENCE Y"
     (diagnostic), "WHAT DOES THIS REVEAL ABOUT" (interpretive),
     "GIVEN" (premise/constraint clause);
   - keep every constraint VERBATIM (years, filing attributions like
     "described in the 2022 filing", dollar amounts, negations) — never
     paraphrase a constraint away;
2. "intent_hint": "simple(<type>)" or "compound(<type> + <type>)" with
   <type> in factual|descriptive|diagnostic|predictive|prescriptive —
   a PRIMARY reading only; final per-sub-question typing is the planner's;
3. "primary_y": the main phenomenon/metric asked about, ONE short phrase
   (e.g. "dollar increase in APJC revenue 2023→2024");
4. "symbols": {{
     "entities": [{{"mention": "Cisco", "ticker": "CSCO", "node": "cisco"}},
                  {{"mention": "Duke Energy's CEO", "resolve": true}}],
     // mention = exactly as written; ticker = primary US listing ticker if
     //   the entity is a company (the KG keys each company's own filings by
     //   its ticker); node = the lowercase KG node name when obvious;
     // resolve: true marks UNNAMED references ("the CEO", "its chairman") —
     //   do NOT invent a name; the planner will emit a lookup goal;
     "time_window": ["2023", "2024"],
     // years/ranges AS WRITTEN; flag years outside the dataset range with
     // a "(outside data)" suffix instead of silently keeping them;
     "metrics": ["APJC revenue"],
     // metric/phenomenon names AS WRITTEN in the question;
     "constraints": ["..."],
     // explicit constraints, VERBATIM;
     "anchors": [{{"value": 35000000, "year": 2021,
                   "context": "policyholder benefits and claims"}}]
     // dollar amounts / concrete values EMBEDDED in the question text
     // (number as float; they later anchor value-based ticker validation)
   }}

Question: {query}

Respond with ONLY a JSON object, no other text."""

PLAN_PROMPT = """You are planning how to answer an analytical question.

Canonical question form (from Int — a normalized rewrite; the ORIGINAL
question below is AUTHORITATIVE if they conflict, and constraints in
"symbols.constraints" are verbatim):
{int_result}

Original question: {query}

How to consume the canonical form:
- the canonical text NAMES intermediate quantities (R2023, D, ...). A clause
  referencing another clause's variable (e.g. "how D relates to ...") is
  DEPENDENT on it — that becomes depends_on in STEP 1;
- symbols.entities with "resolve": true are UNNAMED references (e.g. "the
  CEO of X") — emit an "anchor" or "fact_lookup" goal to identify them;
- symbols.anchors are dollar values embedded in the question — keep them in
  the text of the sub-goal they belong to (they later anchor value checks);
- symbols.time_window entries suffixed "(outside data)" are years the
  dataset does not cover — do NOT emit numeric goals for them.

STEP 1 — Decompose the question into sub-questions. SPLIT POLICY:
- SPLIT when the question fuses multiple interrogative parts (two question
  words, or "and"/"while" joining two questions, e.g. "What was the dollar
  increase ..., and how does this growth relate to ...?");
- DO NOT split off grounding clauses ("As Robbins serves as Cisco's CEO...",
  "as disclosed in Cisco's filings") — they belong to the sub-question they
  modify (keep them in that sub-question's x or the top-level constraints);
- for EACH sub-question determine X and Y according to its role:
  * comparison/descriptive: x = the factual bindings to retrieve
    (e.g. ["APJC revenue 2023", "APJC revenue 2024"]),
    y = the derived trend/ratio (e.g. "dollar increase of APJC revenue
    from 2023 to 2024");
  * diagnostic: y = the KNOWN phenomenon to explain, x = candidate drivers
    to hypothesize (from the question text);
  * numeric_lookup: x = the metric+period binding, y = the value to find;
  * fact_lookup: x = the subject entity, y = the requested relation/
    attribute (the answer is a graph element itself);
  * predictive: x = the historical series/features, y = the future value;
  * prescriptive: x = current state + constraints + action space, y = target;
- depends_on: if sub-question B needs the ANSWER of sub-question A as an
  input (e.g. "this growth" refers to the increase computed in A), set
  B.depends_on = [A's id] — the relation is "A's Y becomes part of B's X".
  Independent sub-questions have depends_on: [] and can be analyzed in
  parallel; dependent ones are analyzed AFTER their upstream answers exist.
- a simple (single-part) question is a single-element list carrying the
  original question.

STEP 2 — Plan sub-goals grouped under each sub-question; do not let one
sub-question's goals swallow another's.
Tag EVERY sub-goal with "subq": the id of the sub-question it serves.
If sub-question B has depends_on=[A], B's sub-goals may treat A's answer as
verified ground truth (it will be computed first and supplied as context).

For each sub-goal decide:
- "type": "retrievable" (directly answerable by retrieval / metric lookup)
  or "derivable" (needs hypothesis construction and data verification)
- "kind": "numeric_lookup" (a single concrete metric value: an amount, a loss,
  a total), "comparison" (change/ratio of a metric across years),
  "association" (qualitative fact, reason, or relationship),
  or "anchor" (a clause that only identifies WHICH entity/person/period the
  question refers to — e.g. "As X serves as Y's CEO..."; it is NOT a query
  target, it only grounds the other sub-goals, so give it no other fields)

For prescriptive questions ("how can/could X improve/reduce/avoid ...",
"what actions should X take to ..."), emit ONE sub-goal with:
- "kind": "action_search", "type": "derivable"
- "metric_keywords": the Y metric to improve, COPIED verbatim from the
  metric vocabulary below
- "direction": "increase" (grow/raise/improve Y) or "decrease"
  (reduce/cut/avoid Y — losses, costs, risk)

For predictive questions ("what will X's <metric> be in <year>", "forecast",
"predict", "expected", "预计"), emit ONE sub-goal with:
- "kind": "forecast", "type": "derivable"
- "metric_keywords": the metric to predict, COPIED verbatim from the
  metric vocabulary below
- "year": the target year to predict (optional; must be AFTER the latest
  data year shown in the vocabulary — already-observed years are
  numeric_lookup, not forecast)

For factual questions whose ANSWER IS a graph element itself (an entity
name, a relation, an attribute — "who is X's CEO", "what is the relationship
between A and B", "which year did X acquire Y"), emit sub-goal(s) with:
- "kind": "fact_lookup", "type": "retrievable"
- "entity": the subject entity the question asks about
- "relationship": relation hint (optional, single word/phrase)
- "target_hint": words the expected answer entity should contain (optional)

For "association" sub-goals also decide:
- "scope": "existential" — a single concrete fact about named entities
  (one matching record settles it, e.g. "Robbins is Cisco's CEO",
  "AIG sold Validus Re in 2023");
  or "general" — a pattern, influence or causation claim over a class of
  entities (needs hypothesis construction and graph verification, e.g.
  "credit rating requirements negatively impact asset sale outcomes")

For numeric_lookup / comparison goals also provide:
- "metric_keywords": COPY verbatim (1-3 words) from the metric vocabulary below
  when the company is listed there — do NOT invent names, hyphenation or synonyms;
  pick the name whose meaning best matches the sub-goal
- "year": single integer (for numeric_lookup), or "years": [earlier, later]
  (for comparison); stay within the data years shown in the vocabulary
- "metric_keywords_b": denominator metric, only for percentage-of questions

Metric vocabulary (metric names as actually written in the filings):
{metric_vocab}

KG schema (relationship patterns available for graph verification):
{schema_block}

Respond with ONLY a JSON object:
{{"subquestions": [{{"id": 1, "text": "...", "role": "diagnostic|numeric_lookup|fact_lookup|comparison|descriptive|predictive|prescriptive",
                    "x": ["..."], "y": "...", "depends_on": []}}],
  "goals": [{{"goal": "...", "type": "...", "kind": "...", "subq": 1}}]}}

Example (AIG-style fused question "How did X influence Y, and what was Z?"):
{{"subquestions": [
   {{"id": 1, "text": "How did the credit rating agency requirements influence the financial outcomes from asset sales?",
     "role": "diagnostic",
     "x": ["credit rating agency requirements (2022 filing)"],
     "y": "financial outcomes from asset sales (2023 filing)",
     "depends_on": []}},
   {{"id": 2, "text": "What was the net pre-tax loss from the Validus Re sale?",
     "role": "numeric_lookup",
     "x": ["net pre-tax loss", "Validus Re sale", "2023"],
     "y": "value of the net pre-tax loss from the Validus Re sale",
     "depends_on": []}}],
  "goals": [
   {{"goal": "Charles H. Robbins's role as Cisco's CEO",
     "type": "retrievable", "kind": "anchor", "subq": 1}},
   {{"goal": "net pre-tax loss from the Validus Re sale",
     "type": "retrievable", "kind": "numeric_lookup",
     "metric_keywords": "pre-tax loss", "year": 2023, "subq": 2}},
   {{"goal": "whether AIG sold Validus Re in 2023",
     "type": "retrievable", "kind": "association", "scope": "existential",
     "subq": 2}},
   {{"goal": "how the rating requirements influenced asset sale outcomes",
     "type": "derivable", "kind": "association", "scope": "general",
     "subq": 1}}]}}"""


class Planner:
    """问题理解与规划。"""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm = llm_client

    def _chat_retry(self, prompt: str, attempts: int = 3) -> str:
        """空响应重试（API 偶发返回空串，不是异常，chat 层不会重试）。"""
        for i in range(attempts):
            resp = self.llm.chat([{"role": "user", "content": prompt}])
            if resp.strip():
                return resp
            print(f"  [LLM] empty response, retry {i + 1}/{attempts}", flush=True)
            time.sleep(2)
        return ""

    def understand(self, query: str,
                   dataset_context: Optional[str] = None) -> Dict[str, Any]:
        """Int：规范化问题（意图对齐 + 符号接地），**不做拆分**——拆分到 Plan。

        失败时返回保守默认值。
        dataset_context：数据集边界摘要（年份/ticker 范围，来自 GraphMeta）。"""
        prompt = INT_PROMPT.format(
            query=query,
            dataset_context=dataset_context or "(dataset context unavailable)",
        )
        try:
            response = self._chat_retry(prompt)
            return self._normalize_int(
                json.loads(self._extract_json(response)), query)
        except Exception as e:
            print(f"  [Int] parse failed ({e}), using defaults")
            return self._normalize_int({}, query)

    @staticmethod
    def _normalize_int(data: Dict[str, Any], query: str) -> Dict[str, Any]:
        """Int 三段式产出的归一 + 派生旧版字段（下游 controller/report/
        前端仍消费 target/y/tickers/objects 等键，在这里从 symbols 派生，
        协议只认 canonical/intent_hint/primary_type/primary_y/symbols）。"""
        if not isinstance(data, dict):
            data = {}
        symbols = data.get("symbols")
        if not isinstance(symbols, dict):
            symbols = {}
        entities = [e for e in (symbols.get("entities") or [])
                    if isinstance(e, dict) and e.get("mention")]
        tickers = [str(e["ticker"]).upper() for e in entities if e.get("ticker")]
        objects = [str(e["mention"]) for e in entities]
        primary_y = str(data.get("primary_y") or query)
        out = {
            # 新协议字段
            "canonical": str(data.get("canonical") or query),
            "intent_hint": str(data.get("intent_hint") or "simple(descriptive)"),
            "primary_type": str(data.get("primary_type") or "descriptive"),
            "primary_y": primary_y,
            "symbols": {
                "entities": entities,
                "time_window": symbols.get("time_window"),
                "metrics": [str(m) for m in (symbols.get("metrics") or [])],
                "constraints": [str(c) for c in
                                (symbols.get("constraints") or [])],
                "anchors": [a for a in (symbols.get("anchors") or [])
                            if isinstance(a, dict)],
            },
            # 派生的旧版兼容字段（report/前端/controller 消费）
            "analysis_type": str(data.get("primary_type") or "descriptive"),
            "target": primary_y,
            "y": primary_y,
            "x_hints": [],  # X/Y 槽位归属 Plan（见 PLAN 段），Int 不再产出
            "objects": objects,
            "tickers": tickers,
            "time_window": symbols.get("time_window"),
            "constraints": symbols.get("constraints") or [],
        }
        return out

    def plan(self, int_result: Dict[str, Any],
             query: Optional[str] = None,
             metric_vocab: Optional[str] = None,
             schema_block: Optional[str] = None) -> Dict[str, Any]:
        """Plan：拆分子问题 + 分解子目标。失败时退化为单问题单目标。

        返回 {"subquestions": [...], "goals": [...]}：
        subquestions 带 id/role/x/y/depends_on（依赖波次执行的数据依赖）；
        goals 带 subq 标签归属子问题。
        归一化：补 type/kind 默认值；kind 缺失时按是否带 metric_keywords
        推断（带 → comparison，不带 → association）。
        兜底目标用原始问题全文（保留年份等约束，供 Ind 构造数值候选）。
        metric_vocab：指标词表块（来自 MetricGlossary），注入提示词让
        LLM 逐字抄用真实指标名。schema_block：KG schema 摘要（来自
        GraphMeta），让 LLM 知道有哪些关系 motif 可用于图核查。"""
        prompt = PLAN_PROMPT.format(
            int_result=json.dumps(int_result, ensure_ascii=False),
            query=query or "",
            metric_vocab=metric_vocab or "(metric vocabulary unavailable)",
            schema_block=schema_block or "(KG schema unavailable)",
        )
        response = ""
        try:
            response = self._chat_retry(prompt)
            parsed = json.loads(self._extract_json(response))
        except Exception as e:
            # 整体解析失败（截断/格式错误）→ 抢救带 goal 键的对象，再不行才兜底
            print(f"  [Plan] parse failed ({e}), salvaging goal objects; "
                  f"raw response: {response[:300]!r}")
            parsed = {"goals": [o for o in salvage_json_objects(response)
                                if isinstance(o, dict) and o.get("goal")]}
        if isinstance(parsed, list):
            # LLM 未按新协议：直接给了目标列表（旧形态容错）
            parsed = {"goals": parsed}
        if not isinstance(parsed, dict):
            parsed = {}
        subs = _norm_subquestions(parsed.get("subquestions"),
                                  query or str(int_result.get("target", "")))
        goals = parsed.get("goals")
        normalized = []
        for g in goals if isinstance(goals, list) else []:
            if not isinstance(g, dict) or not g.get("goal"):
                continue
            g.setdefault("type", "derivable")
            kind = str(g.get("kind", "")).lower()
            if kind not in ("numeric_lookup", "comparison", "association",
                            "anchor", "action_search", "forecast",
                            "fact_lookup"):
                kind = "comparison" if g.get("metric_keywords") else "association"
            g["kind"] = kind
            if kind == "association":
                scope = str(g.get("scope", "")).lower()
                if scope not in ("existential", "general"):
                    scope = "general" if g.get("type") == "derivable" else "existential"
                g["scope"] = scope
            # 子问题归属：depends_on 波次执行按它分组（缺失=0，第一波）
            try:
                g["subq"] = int(g.get("subq", 0) or 0)
            except (TypeError, ValueError):
                g["subq"] = 0
            normalized.append(g)
        if not normalized:
            normalized = [{"goal": query or int_result.get("target", ""),
                           "type": "derivable", "kind": "association"}]
        return {"subquestions": subs, "goals": normalized}

    @staticmethod
    def analysis_type_of(int_result: Dict[str, Any]) -> AnalysisType:
        raw = str(int_result.get("analysis_type", "descriptive")).lower()
        for t in AnalysisType:
            if t.value in raw:
                return t
        return AnalysisType.DESCRIPTIVE

    @staticmethod
    def _extract_json(text: str) -> str:
        """从模型回复中提取 JSON（容忍 markdown 代码块）。"""
        text = text.strip()
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("{") or part.startswith("["):
                    return part
        start = min([p for p in (text.find("{"), text.find("[")) if p >= 0], default=0)
        return text[start:]
