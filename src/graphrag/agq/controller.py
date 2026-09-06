"""Ctrl_B：AGQ 主控制器 —— 预算约束下的迭代推理循环。

对应论文 2.5.1（3）：

    Ctrl_B[Int → Plan → {Ret ∪ (Ind → Ver)}* → Syn]

- Int/Plan：问题理解与目标分解（planner）
- Ret：事实检索（复用 GraphSearcher / chunk 向量索引）
- Ind：候选基元构造（constructor）
- Ver：图上核查 + 修正约束（verifier）
- Syn：答案综合（synthesizer）
- 预算控制：限制迭代轮数与候选数量，低价值分支剪枝，保证终止。
"""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from graphrag.agq.actions import ActionSetBuilder
from graphrag.agq.constructor import Constructor
from graphrag.agq.planner import Planner, ROLE_TO_ANALYSIS_TYPE
from graphrag.agq.pointer import (PointerResolver, render_pointer_log,
                                  render_pointer_prompt)
from graphrag.agq.primitive import (Predicate, RulePrimitive,
                                    claim_x_predicates, declarative_core)
from graphrag.agq.synthesizer import Synthesizer, split_summary
from graphrag.agq.types import CandidateStatus, TypedAnswer
from graphrag.agq.verifier import Verifier, _anchor_window
from graphrag.generation.llm_client import LLMClient
from graphrag.kg.store import KGStore
from graphrag.retrieval.graph_search import GraphSearcher

# 目标文本的 "Sub-question N (kind): " 前缀（LLM 模仿 Plan subquestions
# 结构的产物），分派时统一剥除
_SUBQ_PREFIX_RE = re.compile(
    r"^\s*sub[\s-]*question\s*\d+\s*(?:\([^)]*\))?\s*[:：]\s*", re.IGNORECASE)

# 问句式目标文本（"how/what/whether ..."）：词面无实体，向量检索会落入
# 跨公司模板区（oversample 饥饿，实证 ticker 过滤后 0/80）——这类目标
# 改用所属子问题的 X/Y 名词短语做检索查询
_INTERROGATIVE_GOAL_RE = re.compile(
    r"^\s*(how|what|why|whether|when|which|who|whom)\b", re.IGNORECASE)

# 目标现象的类型推断：子目标/目标文本出现财务指标词 → dst_type=FIN_METRIC
# （meta graph 菜单的锚定类型对推断；主语侧有 ticker 即 ORG）
_METRIC_WORD_RE = re.compile(
    r"\b(revenue|sales|loss|losses|income|earnings|profit|margin|expenses?|"
    r"assets?|liabilit\w+|cash\s*flow\w*|debt|equity|premiums?|claims?|"
    r"benefits?|dividends?|interest|investment\w*|returns?|costs?|gains?|"
    r"reserves?|surplus|capital|charge\w*|impairment\w*|expense ratio)\b",
    re.IGNORECASE)


# 候选指纹：算子 + 图模式 + X/p₀ 谓词 + 数值入参。premise 措辞不同
# 但形式相同的候选视为同一候选（跨轮去重，不重复验证）
def _cand_fingerprint(c: "RulePrimitive") -> tuple:
    xs = tuple(sorted(
        (p.kind, str(p.var), str(p.attr), str(p.const),
         str(p.other_var), str(p.other_attr))
        for p in (c.x_predicates or [])))
    y = c.y_predicate
    yt = (y.kind, str(y.var), str(y.attr), str(y.const)) if y else None
    pat = json.dumps(c.graph_pattern or {}, sort_keys=True, default=str)
    scope = tuple(sorted(
        (k, str(c.scope.get(k)))
        for k in ("metric_keywords", "metric_keywords_b", "years", "year")))
    return (c.operator, pat, xs, yt, scope)


_EXIST_PROMPT = """You are verifying a single factual claim against retrieved evidence.

Claim: {claim}

Retrieved evidence:
{facts}

Notes:
- Lines of the form (entity)-[relation]->(target) are knowledge-graph edges;
  read them as factual statements (e.g. "(j. smith)-[holds_position]->(ceo)"
  states that J. Smith holds the position of CEO).
- A claim about a person's role/responsibilities IS confirmed by evidence of
  their position/title.

Does any piece of evidence DIRECTLY confirm the claim (the claim may be
paraphrased; indirect/topical relevance does NOT count)?
Answer with ONLY a JSON object:
{{"confirmed": true/false, "fact_index": <1-based index of the confirming evidence, or null>}}"""


# C 通道（数值目标的 chunk 金额回退）：指标表只绑了表格行，金牌数值
# 可能只在叙述句里（如 "resulting in a pre-tax loss of $78 million"）。
# 指标表核查落空后，从 Ret 的 chunk 事实里抽金额、按目标话题词预筛、
# LLM 仲裁出唯一答案；任一环节不确定都 UNKNOWN（不错数优先）。
_NARRATIVE_AMOUNT_PROMPT = """You are identifying the exact dollar amount that answers a financial question.

Question: {goal}
Metric sought: {keywords} (ticker {ticker}, year {year})

Candidate passages from the company's filings (amounts pre-extracted):
{passages}

Rules:
- Pick a passage ONLY if it explicitly states the amount of the sought metric
  for the sought subject (same event/entity/period as the question).
- Topical relatedness is NOT enough; the passage must state THE number.
- If none qualifies, answer null.
Answer with ONLY a JSON object:
{{"passage": <1-based index or null>, "amount": <number in USD, exactly as
normalized in the passage's amount list, or null>}}"""

# 金额抽取：$78 million / $2.7 billion / $(78) million / 78 million 等
_AMOUNT_RE = re.compile(
    r"\$\s*\(?\s*([\d,]+(?:\.\d+)?)\s*\)?\s*(million|billion|thousand)?"
    r"|\b([\d,]+(?:\.\d+)?)\s*(million|billion)\b", re.IGNORECASE)
_AMOUNT_SCALE = {"million": 1e6, "billion": 1e9, "thousand": 1e3}
# 候选窗口：金额提及点前后各取这么多字符（跨句子边界，防长句切断）
_AMOUNT_WINDOW = 260

# B 通道（chunk 载体的机制关联核验）：association/general 的图候选全部
# UNKNOWN（Y 无节点/链断——机制只在叙述里）后的兜底。词法锁定 X∧Y
# 共现 chunk，LLM 判定是否存在 X→Y 的机制陈述。文本判定，置信度封顶
# associative（interpretive），不得升级为边级规则结论。
_MECHANISM_PROMPT = """You are judging whether a company's filings NARRATE a mechanism
linking a driver to an outcome.

Driver (X): {x}
Outcome (Y): {y}
Question: {goal}

Passages from the company's filings:
{passages}

Rules:
- mechanism_found=true ONLY if a passage explicitly describes a causal or
  associative link by which X leads to / forces / motivates / contributes
  to Y (or states that Y results from X).
- X and Y merely co-occurring in a list of unrelated risk factors is NOT
  a mechanism. Generic "could adversely affect our business" boilerplate
  without naming the outcome is NOT a mechanism.
- If found, give the direction of influence: 'negative' (X worsens /
  reduces Y), 'positive' (X improves / increases Y), or 'unclear'.
Answer with ONLY a JSON object:
{{"mechanism_found": true/false, "passage": <1-based index or null>,
  "direction": "negative/positive/unclear"}}"""

# B2 通道（跨 chunk 推断桥）：B 通道确认"无单段显式机制"后的最后兜底。
# diagnostic 题的 gold 常是"两块各自属实的证据 + 一条分析师推断链"
# （filing 从不直说机制）。X 侧 / Y 侧分别词法锁定独立证据，LLM 判定
# 能否搭一条有依据的影响链；桥必须显式标注为推断，置信度封顶 0.4
# （< B 通道单段机制陈述 0.5），LLM 可拒搭（宁可不答也不硬连）。
_BRIDGE_PROMPT = """You are judging whether two independently-true pieces of evidence from a
company's filings can be connected by a DEFENSIBLE analytical inference.

Driver (X): {x}
Outcome (Y): {y}
Question: {goal}

X-side passages (evidence about the driver):
{x_passages}

Y-side passages (evidence about the outcome):
{y_passages}

Rules:
- The filings do NOT state the link explicitly — you are judging whether an
  analyst could reasonably infer how X relates to Y from THESE passages alone.
- bridgeable=true ONLY if one X-side passage and one Y-side passage together
  support a concrete influence story (e.g. X creates a pressure/constraint
  that plausibly motivated or shaped Y). Mere topical relatedness is NOT
  enough, and a vague "both are risks" connection is NOT enough.
- The bridge must use facts from BOTH sides; do not import outside knowledge.
- If bridgeable, write the bridge in 1-2 sentences phrased explicitly as an
  inference (e.g. "The filings do not state this link directly; however, ..."),
  and give the direction of influence: 'negative', 'positive', or 'unclear'.
- If the passages are too generic or the link would be speculative, answer
  bridgeable=false.
Answer with ONLY a JSON object:
{{"bridgeable": true/false, "x_passage": <1-based index or null>,
  "y_passage": <1-based index or null>,
  "bridge": "<1-2 sentence inference, or null>",
  "direction": "negative/positive/unclear"}}"""

# 推断桥证据窗口：每侧 chunk 围绕该侧话题词的锚定摘录宽度
_BRIDGE_WINDOW = 450


_TICKER_PROMPT = """Map the company names mentioned in this text to their US stock ticker symbols.

Text: {text}

Rules:
- Use the primary US listing ticker (e.g. MetLife -> MET, Caterpillar -> CAT,
  JPMorgan -> JPM, Goldman Sachs -> GS).
- Only include companies explicitly mentioned in the text.
Answer with ONLY a JSON object: {{"tickers": ["MET"]}} or {{"tickers": []}}"""


_MONEY_AMOUNT_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand|mm|bn)?",
    re.IGNORECASE)
_AMOUNT_MULT = {"million": 1e6, "mm": 1e6, "billion": 1e9, "bn": 1e9,
                "thousand": 1e3}


def _money_amounts(text: str) -> List[float]:
    """从文本抓金额锚点："reported at $35 million" -> [35e6]（无量纲词按原值）。"""
    out = []
    for m in _MONEY_AMOUNT_RE.finditer(text or ""):
        v = float(m.group(1).replace(",", ""))
        v *= _AMOUNT_MULT.get((m.group(2) or "").lower(), 1.0)
        if v > 0:
            out.append(v)
    return out


def _anchor_words(text: str) -> set:
    """锚点打分用词集：内容词 + 剥所有格（"segment's"→"segment"）——
    表格行标签永远没有所有格，不剥会少算一个重合词。"""
    return {w[:-2] if w.endswith("'s") else w
            for w in Verifier._content_words(str(text))}


def _dep_waves(deps: Dict[int, List[int]]) -> List[set]:
    """子问题依赖分层（Kahn）：同层无相互依赖可并行；下层依赖上层。

    未分组的 0 号恒在第一层；环/悬垂依赖容错并入同一层，保证终止。"""
    ids = set(deps) | {0}
    layers: List[set] = []
    done: set = set()
    remaining = set(ids)
    while remaining:
        layer = {i for i in remaining
                 if all(d in done or d not in ids for d in deps.get(i, []))}
        if not layer:
            layer = set(remaining)
        layers.append(layer)
        done |= layer
        remaining -= layer
    return layers


def _derived_fact(p: RulePrimitive) -> str:
    """上游子问题的已验证结论 -> 下游子问题的已知事实文本（X 侧输入）。"""
    comp = p.evidence.computed or {}
    kind = comp.get("kind")
    try:
        if kind == "compare":
            return (f"{p.premise} — {comp.get('year_a')}="
                    f"{comp.get('value_a'):,.0f}, {comp.get('year_b')}="
                    f"{comp.get('value_b'):,.0f}, diff={comp.get('diff'):,.0f}"
                    " (verified)")
        if kind == "lookup":
            return (f"{p.premise} — {comp.get('year')}="
                    f"{comp.get('value'):,.0f} (verified)")
        if kind == "ratio":
            return (f"{p.premise} — {comp.get('percentage'):.2f}% "
                    f"({comp.get('value_num'):,.0f}/{comp.get('value_den'):,.0f})"
                    " (verified)")
        if kind == "fact":
            answers = ", ".join(str(a) for a in (comp.get("answers") or []))
            return f"{p.premise} — answers: {answers} (verified)"
    except (TypeError, ValueError):
        pass
    return f"{p.premise} (verified)"


def _metric_variables(scope: Dict[str, Any]) -> List[str]:
    """数值查询的元组变量：单年单指标一个变量 m（指标表 M 的行）；
    两年对比/占比两个变量 m1, m2（两次赋值的对比/相除）。"""
    if scope.get("years") or scope.get("metric_keywords_b"):
        return ["m1", "m2"]
    return ["m"]


def _metric_x_predicates(scope: Dict[str, Any],
                         tickers: List[str]) -> List[Predicate]:
    """数值求值查询的 X：指标表 M 上的绑定谓词合取（展示/审计用，
    无 p₀——答案是满足 X 的赋值的读值，不是待检验的结论）。

    M(ticker, metric, year, value, unit)；compare 用两个变量分别绑两年，
    ratio 用 eq_var 谓词 m1.year = m2.year 约束同年。"""
    preds: List[Predicate] = []
    kw = scope.get("metric_keywords")
    kw_b = scope.get("metric_keywords_b")
    years = scope.get("years") or []
    year = scope.get("year")
    if len(years) == 2:
        # compare：m1 绑 earlier，m2 绑 later，ticker 相同
        if tickers:
            preds.append(Predicate("eq_const", "m1", "ticker", const=tickers[0]))
        if kw:
            preds.append(Predicate("sim_const", "m1", "metric", const=kw))
            preds.append(Predicate("sim_const", "m2", "metric", const=kw))
        preds.append(Predicate("eq_const", "m1", "year", const=int(years[0])))
        preds.append(Predicate("eq_const", "m2", "year", const=int(years[1])))
        if tickers:
            preds.append(Predicate("eq_var", "m1", "ticker",
                                   other_var="m2", other_attr="ticker"))
    elif kw_b and year is not None:
        # ratio：m1 分子、m2 分母，同年
        if tickers:
            preds.append(Predicate("eq_const", "m1", "ticker", const=tickers[0]))
        preds.append(Predicate("sim_const", "m1", "metric", const=kw))
        preds.append(Predicate("sim_const", "m2", "metric", const=kw_b))
        preds.append(Predicate("eq_const", "m1", "year", const=int(year)))
        preds.append(Predicate("eq_var", "m1", "year",
                               other_var="m2", other_attr="year"))
    else:
        # lookup：单赋值读值
        if tickers:
            preds.append(Predicate("eq_const", "m", "ticker", const=tickers[0]))
        if kw:
            preds.append(Predicate("sim_const", "m", "metric", const=kw))
        if year is not None:
            preds.append(Predicate("eq_const", "m", "year", const=int(year)))
    return preds


class AGQController:
    """分析型图查询控制器。"""

    def __init__(
        self,
        llm_client: LLMClient,
        kg_store: KGStore,
        max_rounds: int = 3,          # 预算：Ind→Ver 最大迭代轮数
        max_candidates: int = 3,      # 预算：每轮最多候选数
        retriever: Optional[Any] = None,  # Ret 层（chunk 向量检索），可空
        metric_store: Optional[Any] = None,  # 指标表（compare 数值核查），可空
        glossary: Optional[Any] = None,      # 指标词表（Plan 的 metric_keywords 来源），可空
        graph_meta: Optional[Any] = None,    # 图谱 schema 元信息（各阶段的先验），可空
        action_events_path: str = "outputs/indexes/action_events.parquet",  # 行动事件表
        goal_workers: int = 4,      # 子目标级并行度（LLM 调用是 I/O 型，线程即可）
        retriever_lock: Optional[Any] = None,  # 跨 controller 共享的检索器锁
        rule_store: Optional[Any] = None,  # 规则资产库（rulestore.RuleStore），可空
        debug: bool = False,          # Ver 打印核查中间状态
    ) -> None:
        self.llm = llm_client
        self.store = kg_store
        self.max_rounds = max_rounds
        self.retriever = retriever
        self.glossary = glossary
        self.graph_meta = graph_meta
        self.metric_store = metric_store
        self.goal_workers = max(1, goal_workers)
        # BGE-M3 编码是 CPU 型且非线程安全：检索调用串行化（LLM 调用仍并行）
        self._retriever_lock = retriever_lock or threading.Lock()
        # 目标级并行下的日志归属：每个 goal 线程自己的 G# 前缀（thread-local）
        self._tls = threading.local()
        # 规则资产库（数字 AI 资产）：统计跨 goal 线程累加，加锁
        self.rule_store = rule_store
        self._rs_lock = threading.Lock()
        self._rs_stats = {"reused": 0, "dead_skipped": 0,
                          "stored_new": 0, "stored_merged": 0}

        self.planner = Planner(llm_client)
        self.constructor = Constructor(llm_client, max_candidates=max_candidates)
        action_builder = (ActionSetBuilder(metric_store, action_events_path)
                          if metric_store is not None else None)
        from graphrag.metrics.formulas import MetricFormulas
        self.formulas = MetricFormulas.load_if_exists()
        self.verifier = Verifier(kg_store, debug=debug, metric_store=metric_store,
                                 graph_meta=graph_meta, llm=llm_client,
                                 action_builder=action_builder,
                                 formulas=self.formulas)
        self.synthesizer = Synthesizer(llm_client)
        self.graph_searcher = GraphSearcher(kg_store)

    def answer(self, query: str) -> Dict[str, Any]:
        """求解一个分析问题，返回 TypedAnswer + 自然语言渲染 + 过程记录。

        子目标驱动：Plan 的每个子目标按 kind/scope 分派执行路径——
        - anchor：实体/时期锚点，只做绑定不进管线；
        - numeric_lookup/comparison：直接封装 compare 基元进 Ver 指标核查（跳过 Ind）；
        - association/existential：Ret（chunk 向量 + 图 1-hop）+ 存在性核验
          （一条匹配记录即可成立，不算 support/confidence）；
        - association/general：Ind→Ver motif 迭代（泛化性规则的两道关）；
        - action_search：处方型——历史面板上搜索行动集 argmax P(Y|do(a),X)，
          因果强度封顶 CONTRIBUTORY；
        - forecast：预测型——时间隔离回测验证方法后外推，封顶 CONTRIBUTORY；
        - fact_lookup：事实型——答案即图元素（实体/关系/属性），直查返回。
        """
        t0 = time.time()
        trace: Dict[str, Any] = {"query": query, "goals": []}

        # ---- Int ----
        dataset_context = (self.graph_meta.dataset_context()
                           if self.graph_meta is not None else None)
        t_int = time.time()
        int_result = self.planner.understand(query, dataset_context=dataset_context)
        analysis_type = Planner.analysis_type_of(int_result)
        target = int_result.get("target", query)
        if not isinstance(target, str):
            target = json.dumps(target, ensure_ascii=False)
        trace["int"] = int_result
        print(f"[Int] target={str(target)[:60]}, "
              f"tickers={int_result.get('tickers')}", flush=True)
        # 规范文本与意图先验（拆分与逐子题类型归属 Plan，见 [Plan] 输出）
        if int_result.get("canonical"):
            print(f"[Int] canonical: {str(int_result['canonical'])[:150]}",
                  flush=True)
        print(f"[Int] intent_hint: {int_result.get('intent_hint')}", flush=True)
        print(f"[Int] done in {time.time() - t_int:.1f}s", flush=True)

        # ---- Plan ----
        t_plan = time.time()
        tickers = [str(t) for t in (int_result.get("tickers") or [])]
        metric_vocab = (self.glossary.vocab_for(tickers, query=query)
                        if self.glossary is not None else None)
        schema_block = (self.graph_meta.schema_block()
                        if self.graph_meta is not None else None)
        plan_result = self.planner.plan(int_result, query=query,
                                        metric_vocab=metric_vocab,
                                        schema_block=schema_block)
        goals = plan_result["goals"]
        subs = plan_result["subquestions"]
        trace["plan"] = plan_result
        # 绑定点 = 问题实体 + 公司 ticker（本 KG 中公司自身申报以 ticker 为节点）
        objects = (int_result.get("objects") or []) + tickers

        # ---- anchor 正名（确定性规则，无 LLM）----
        # 出现在某个子问题 x/y 槽位里的短语是"待求内容"而非纯指代：
        # 它的内容必须取回，Ind/Syn 才有米下锅——不许贴 anchor 标签，
        # 降级为 existential 关联走检索。真锚点（"As X serves as Y's
        # CEO" 这类纯背景句）与任何 X/Y 槽位无词面重合，不受影响。
        xy_phrases: List[str] = []
        subq_xy_map: Dict[int, Dict[str, Any]] = {}
        for sq in subs:
            if not isinstance(sq, dict):
                continue
            try:
                sid0 = int(sq.get("id", 0))
            except (TypeError, ValueError):
                sid0 = 0
            xs0 = [str(v) for v in (sq.get("x") or [])]
            y0 = str(sq.get("y") or "")
            subq_xy_map[sid0] = {"x": xs0, "y": y0}
            xy_phrases.extend(xs0)
            if y0:
                xy_phrases.append(y0)

        def _phrase_overlap(a: str, b: str) -> float:
            wa = set(Verifier._content_words(a))
            wb = set(Verifier._content_words(b))
            if not wa or not wb:
                return 0.0
            return len(wa & wb) / min(len(wa), len(wb))

        for g in goals:
            if g.get("kind") != "anchor":
                continue
            gtext0 = str(g.get("goal", ""))
            ov = max((_phrase_overlap(gtext0, ph) for ph in xy_phrases),
                     default=0.0)
            if ov >= 0.5:
                g["kind"] = "association"
                g["type"] = "retrievable"
                g["scope"] = "existential"
                print(f"[Plan] anchor demoted to existential "
                      f"(overlaps X/Y slot {ov:.2f}): {gtext0[:60]}",
                      flush=True)

        # 子问题拆分（Plan 的职责）：X/Y 槽位与依赖关系在此展示
        if len(subs) > 1:
            print(f"[Plan] compound question split ({len(subs)} subquestions):",
                  flush=True)
            for sq in subs:
                dep = sq.get("depends_on") or []
                rel = (f"  <= depends_on {dep} (upstream Y feeds this X)" if dep
                       else "  (independent, parallelizable)")
                print(f"    - [{sq.get('role', '?')}] "
                      f"{str(sq.get('text'))[:80]}{rel}", flush=True)
                if sq.get("x"):
                    print(f"        X: {'; '.join(sq['x'])}", flush=True)
                if sq.get("y"):
                    print(f"        Y: {str(sq['y'])[:90]}", flush=True)
        print(f"[Plan] {len(goals)} goals: "
              + ", ".join(
                  f"{g.get('kind', '?')}"
                  + (f"/{g.get('scope')}" if g.get("kind") == "association" else "")
                  for g in goals),
              flush=True)
        print(f"[Plan] done in {time.time() - t_plan:.1f}s", flush=True)

        # ---- X/Y 查询指针：Plan 的 X/Y 只是"要分析什么"（问题侧复述），
        # 指针把它落成"在数据库里找什么"（数据侧）——锚点存在性、话题
        # 关键词、年份→来源文件约束、锚邻边里的真实节点/候选关系、指标
        # 表里的真实指标名、存储路由。纯数据探查（无 LLM），按子问题只
        # 算一次；产物进 console（[Ptr]）、trace（report/前端）、Ind
        # 构造提示（QUERY POINTERS 段）。
        pointer_text_by_subq: Dict[int, str] = {}
        if self.store is not None:
            resolver = PointerResolver(self.store, self.metric_store,
                                       self.graph_meta)
            qyears = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", query)]
            printed_ptr_header = False
            for sq in subs:
                if not isinstance(sq, dict):
                    continue
                phrases = [("X", x) for x in (sq.get("x") or [])]
                if sq.get("y"):
                    phrases.append(("Y", sq["y"]))
                ptrs = []
                for role, phrase in phrases[:4]:
                    ptr = resolver.resolve(phrase, tickers, objects,
                                           fallback_years=qyears, role=role)
                    ptrs.append(ptr)
                    if not printed_ptr_header:
                        print("[Ptr] X/Y resolved to data-store query specs "
                              "(no LLM):", flush=True)
                        printed_ptr_header = True
                    for line in render_pointer_log(ptr):
                        print(f"    {line}", flush=True)
                if ptrs:
                    sq["pointers"] = ptrs
                    try:
                        sid = int(sq.get("id", 0))
                    except (TypeError, ValueError):
                        sid = 0
                    pointer_text_by_subq[sid] = render_pointer_prompt(ptrs)

        relation_hints = self._relation_hints(objects)
        graph_facts = self._graph_facts(objects)

        # anchor 子目标的绑定载荷：金额锚点与年份（"reported at $35 million
        # in 2021"），传给数值通道做值锚定定位——问题不报公司名时
        # （"the Corporate & Other segment"）这是唯一的 ticker 线索
        # anchor 绑定载荷：**金额/年份以原始问题为主源**（planner 改写
        # anchor 文本会丢金额），**打分词集只用 anchor 子目标文本**
        # （题干里的 "net effect / hedging" 等问法词会撞中带 derivative
        # 字样的噪声行，实测 NLSN 因此挤掉 MET）。
        anchor_values: List[float] = _money_amounts(query)
        anchor_years: List[int] = [int(y) for y in
                                   re.findall(r"\b(?:19|20)\d{2}\b", query)]
        anchor_texts: List[str] = []
        for g in goals:
            if g.get("kind") == "anchor":
                gtext_a = str(g.get("goal", ""))
                anchor_texts.append(gtext_a)
                anchor_values.extend(_money_amounts(gtext_a))
                anchor_years.extend(
                    int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", gtext_a))
        if not anchor_texts:
            anchor_texts = [query]
        anchor_values = list(dict.fromkeys(anchor_values))
        anchor_years = sorted(set(anchor_years))
        bindings = {"values": anchor_values, "years": anchor_years,
                    "texts": anchor_texts}

        # anchor 金额对 Int ticker 的证伪：问题不报公司名时，Int 的 LLM
        # 猜测可能张冠李戴（实测把 MetLife 的题猜成 PRU 并算出 -$51M 的
        # 自信错答）。锚值×年份在该公司无重合行、而全市场有强候选时纠正。
        if tickers and anchor_values and self.metric_store is not None:
            vt = self._validate_tickers_by_value(tickers, bindings)
            if vt and vt != tickers:
                print(f"[Int] tickers {tickers} rejected by value anchor "
                      f"-> {vt}", flush=True)
                trace["int_ticker_correction"] = {"from": tickers, "to": vt}
                tickers = vt

        # ---- 按子问题依赖波次执行 ----
        # Int 的子问题带 depends_on：B 依赖 A 表示 A 的 Y 是 B 的 X 的一部分
        # （"this growth" 回指 A 算出的增量）。无依赖的子问题（及未分组目标）
        # 在第一波并行；依赖波等上游结论落地后执行，上游结论作为已知事实
        # 注入下游的 Ret（检索查询增强）与 Ind（构造提示的 ground truth）。
        jobs = [(gi, goal) for gi, goal in enumerate(goals, 1)
                if str(goal.get("goal", "")).strip()]
        n_jobs = len(jobs)
        subq_deps: Dict[int, List[int]] = {}
        for si, sq in enumerate(subs, 1):
            if isinstance(sq, dict):
                try:
                    sid = int(sq.get("id", si))
                except (TypeError, ValueError):
                    sid = si
                subq_deps[sid] = list(sq.get("depends_on") or [])
        wave_of: Dict[int, int] = {}
        for wi, layer in enumerate(_dep_waves(subq_deps)):
            for sid in layer:
                wave_of[sid] = wi
        wave_jobs: Dict[int, List[tuple]] = {}
        for j in jobs:
            sid = j[1].get("subq", 0)
            wave_jobs.setdefault(wave_of.get(sid, 0), []).append(j)
        if len(wave_jobs) > 1:
            print(f"[Plan] dependency waves: "
                  + " -> ".join(f"wave{w}({len(wave_jobs[w])} goals)"
                               for w in sorted(wave_jobs)),
                  flush=True)

        # 子问题角色 → 分析类型：复合问题中每个子问题有自己的性质，
        # 顶层 analysis_type 只是主导值/回退值（诊断子问题在描述型大题下
        # 仍按诊断执行——Ind 的方向对假设等诊断特化按此触发）
        subq_atype: Dict[int, Any] = {}
        for sq in subs:
            if isinstance(sq, dict):
                t_ = ROLE_TO_ANALYSIS_TYPE.get(str(sq.get("role", "")).lower())
                if t_ is not None:
                    try:
                        subq_atype[int(sq.get("id", 0))] = t_
                    except (TypeError, ValueError):
                        pass

        def _atype_of(goal: Dict[str, Any]):
            return subq_atype.get(goal.get("subq", 0), analysis_type)

        results = []
        derived_facts: List[str] = []
        t_goals = time.time()
        for wi in sorted(wave_jobs):
            wjobs = wave_jobs[wi]
            ctx = list(derived_facts) if (wi > 0 and derived_facts) else None
            if ctx:
                print(f"[Wave {wi}] injecting {len(ctx)} verified upstream "
                      f"conclusions:", flush=True)
                for f in ctx:
                    print(f"    ⇐ {f[:110]}", flush=True)
            if self.goal_workers > 1 and len(wjobs) > 1:
                with ThreadPoolExecutor(max_workers=min(self.goal_workers,
                                                        len(wjobs))) as ex:
                    wres = list(ex.map(
                        lambda j: self._timed_run_goal(
                            j[0], n_jobs, j[1], target, tickers, objects,
                            _atype_of(j[1]), relation_hints, graph_facts,
                            bindings, context_facts=ctx,
                            pointer_text=pointer_text_by_subq.get(
                                j[1].get("subq", 0)),
                            subq_xy=subq_xy_map.get(j[1].get("subq", 0))),
                        wjobs))
            else:
                wres = [self._timed_run_goal(
                            gi, n_jobs, goal, target, tickers, objects,
                            _atype_of(goal), relation_hints,
                            graph_facts, bindings, context_facts=ctx,
                            pointer_text=pointer_text_by_subq.get(
                                goal.get("subq", 0)),
                            subq_xy=subq_xy_map.get(
                                goal.get("subq", 0)))
                        for gi, goal in wjobs]
            results.extend(wres)
            for _g, verified, _f in wres:
                derived_facts.extend(_derived_fact(p) for p in verified)
        print(f"[Goals] all done in {time.time() - t_goals:.1f}s", flush=True)

        all_verified: List[RulePrimitive] = []
        ret_facts: List[dict] = []
        seen_facts = set()
        for gtrace, verified, facts in results:
            trace["goals"].append(gtrace)
            all_verified.extend(verified)
            for f in facts:  # 跨子目标去重在合并时做
                key = str(f)[:200]
                if key not in seen_facts:
                    seen_facts.add(key)
                    ret_facts.append(f)
        trace["ret_facts"] = ret_facts[:20]

        # ---- 规则资产入库（Syn 前）：过三关的 supported = 正资产，
        # 结构性死因 = 负资产——验证过的 GAR 是企业的数字 AI 资产，
        # 不是一次性中间产物
        self._store_assets(trace)

        # ---- Syn ----
        # 证据池复用（不重新检索）：Ret 在各子目标中检索到的事实已跨目标
        # 去重收进 ret_facts，直接作为 Syn 的组装材料——与 verified 结论
        # （推理产出的一等公民）一起喂给 LLM。开放型/关系型子问题的
        # interpretive 组装也从池中取料，池中没有的就是没检索到。
        print(f"[Syn] evidence pool: {len(ret_facts)} facts from Ret "
              f"(no re-retrieval)", flush=True)
        answer = self.synthesizer.synthesize(
            query, analysis_type, all_verified, ret_facts
        )
        goal_facts = {g["goal"]: g["ret_facts"] for g in trace["goals"]
                      if g.get("ret_facts")}
        # anchor 不是查询目标，不参与按子目标的渲染
        syn_goals = [g for g in goals if g.get("kind") != "anchor"]
        t_syn = time.time()
        text = self.synthesizer.render_text(query, answer, goals=syn_goals,
                                            goal_facts=goal_facts,
                                            pool=ret_facts)
        print(f"[Syn] rendered in {time.time() - t_syn:.1f}s", flush=True)
        trace["answer"] = answer.to_dict()
        trace["answer_text"] = text
        # 结构契约：answer_text 保留全文（CLI/报告兼容），body/summary
        # 按固定 ## SUMMARY 标记切分，前端分区展示不再猜标题
        answer_body, answer_summary = split_summary(text)
        trace["answer_body"] = answer_body
        trace["answer_summary"] = answer_summary
        trace["elapsed"] = time.time() - t0
        if self.rule_store is not None:
            trace["rule_store"] = dict(self._rs_stats,
                                       total=self.rule_store.size)
        print(f"[Syn] confidence={answer.confidence.value}, "
              f"{len(all_verified)} verified, {trace['elapsed']:.1f}s")
        llm_stats = getattr(self.planner, "llm", None)
        if llm_stats is not None and getattr(llm_stats, "n_calls", 0):
            print(f"[Perf] LLM calls: {llm_stats.n_calls}, "
                  f"cumulative {llm_stats.total_secs:.1f}s "
                  f"(wall {trace['elapsed']:.1f}s, "
                  f"slow>10s: {len(llm_stats.slow_calls)})", flush=True)
        return trace

    def _store_assets(self, trace: Dict[str, Any]) -> None:
        """本题验证过的规则入库（正/负资产），打印存取统计。"""
        if self.rule_store is None:
            return
        from graphrag.agq.report import _confidence_level
        from graphrag.agq.rulestore import is_structural_death
        n_new = n_merged = 0
        for g in trace.get("goals", []):
            cands = [c for c in (g.get("candidates") or [])
                     if isinstance(c, dict)]
            for r in g.get("rounds", []):
                cands.extend(c for c in (r.get("candidates") or [])
                             if isinstance(c, dict))
            for c in cands:
                st = c.get("status")
                reason = (c.get("evidence") or {}).get("unknown_reason") or ""
                if st == "supported":
                    kind = "positive"
                elif st == "unknown" and is_structural_death(reason):
                    kind = "negative"
                else:
                    continue  # LLM 判定类死因有运行间方差，不作资产
                merged = self.rule_store.add(
                    c, question=trace.get("query") or "", kind=kind,
                    confidence_level=(_confidence_level(c)
                                      if st == "supported" else None),
                    goal=g.get("goal"))
                n_new += (not merged)
                n_merged += merged
        with self._rs_lock:
            self._rs_stats["stored_new"] += n_new
            self._rs_stats["stored_merged"] += n_merged
        if n_new or n_merged:
            self.rule_store.save()
        print(f"[Store] assets: {n_new} new, {n_merged} merged "
              f"(total {self.rule_store.size})", flush=True)

    def _timed_run_goal(self, *args, **kwargs) -> tuple:
        """_run_goal 的计时包装（性能诊断）。"""
        t_g = time.time()
        try:
            return self._run_goal(*args, **kwargs)
        finally:
            gid = getattr(self._tls, "gid", "?")
            print(f"[{gid}] goal done in {time.time() - t_g:.1f}s", flush=True)

    def _run_goal(self, gi: int, n_goals: int, goal: Dict[str, Any],
                  target: str, tickers: List[str], objects: List[str],
                  analysis_type, relation_hints: List[str],
                  graph_facts: List[dict],
                  bindings: Optional[Dict[str, Any]] = None,
                  context_facts: Optional[List[str]] = None,
                  pointer_text: Optional[str] = None,
                  subq_xy: Optional[Dict[str, Any]] = None) -> tuple:
        """单个子目标的分派执行（线程内运行，只用局部状态）。

        返回 (gtrace, verified_prims, ret_facts)；
        跨子目标的事实去重由调用方合并时做。
        context_facts：上游子问题的已验证结论（依赖波次注入）——
        Ret 用它增强检索查询，Ind 把它当作已知 X 侧 ground truth。
        pointer_text：本子问题 X/Y 的查询指针段（Plan 层解析），
        透传给 Ind 让 motif 绑定指针里的真实节点/关系/指标名。
        subq_xy：所属子问题的 X/Y 槽位（问句式目标的检索查询源）。"""
        # LLM 有时给子目标文本加 "Sub-question 2 (numeric_lookup): " 前缀
        # （模仿 Plan 的 subquestions 结构）——剥掉，否则前缀词会污染
        # premise 语境词表（'sub-question'/'numeric'/'lookup' 被当成区分词）
        gtext = _SUBQ_PREFIX_RE.sub("", str(goal.get("goal", ""))).strip()
        # 日志/报告的稳定编号：plan 目标序 G{gi}（并行波次下 trace["goals"]
        # 按完成序追加，gid 必须内嵌，console/report/trace 三处同号）
        gid = f"G{gi}"
        self._tls.gid = gid
        gtype = goal.get("type", "derivable")
        gkind = goal.get("kind", "association")
        gscope = goal.get("scope") or (
            "general" if gtype == "derivable" else "existential")
        # 数值/行动/预测目标缺 metric_keywords、事实目标缺 entity 时
        # 无法走结构化通道，降级为存在性关联检索
        if (gkind in ("numeric_lookup", "comparison", "action_search",
                      "forecast") and not goal.get("metric_keywords")) \
                or (gkind == "fact_lookup" and not goal.get("entity")):
            gkind = "association"
            gtype = "retrievable"
            gscope = "existential"
        gtrace: Dict[str, Any] = {"goal": gtext, "gid": gid, "type": gtype,
                                  "kind": gkind,
                                  "scope": gscope,
                                  "analysis_type": analysis_type.value,
                                  "candidates": [], "rounds": [], "ret_facts": []}
        # 数值类通道必须有 ticker；Int 漏提取时两级兜底：
        # ① LLM 别名解析（MetLife→MET）；② 值锚定反查（问题不报公司名时，
        #    用 anchor 金额+年份在指标表里定位，命中行的 ticker 即答案来源）
        if gkind in ("numeric_lookup", "comparison", "forecast",
                     "action_search") and not tickers:
            tickers = self._resolve_tickers(gtext, target)
            if tickers:
                gtrace["note"] = f"tickers resolved by alias: {tickers}"
        if gkind in ("numeric_lookup", "comparison", "forecast",
                     "action_search") and not tickers and bindings \
                and bindings.get("values") and self.metric_store is not None:
            tickers = self._tickers_by_value(goal, bindings)
            if tickers:
                gtrace["note"] = f"tickers resolved by value anchor: {tickers}"
        verified: List[RulePrimitive] = []
        facts_out: List[dict] = []
        print(f"[Goal {gi}/{n_goals}] {gkind}/{gscope} "
              f"[{analysis_type.value}]: {gtext[:70]}", flush=True)

        def _collect(facts: List[dict]) -> None:
            for f in facts:
                gtrace["ret_facts"].append(f)
                facts_out.append(f)

        def _check(prim: RulePrimitive, tag: str = "") -> None:
            print(f"  {self._pfx()}[{tag}{prim.status.value}] "
                  f"{prim.premise[:60]}", flush=True)
            if prim.status == CandidateStatus.SUPPORTED:
                verified.append(prim)
            gtrace["candidates"].append(prim.to_dict())

        if gkind == "anchor":
            # 锚点：只做实体/时期绑定，不进管线（Int 已提取 tickers/objects）
            gtrace["note"] = "anchor: entity/period binding only, not executed"
            print("  [Anchor] binding only", flush=True)
        elif gkind == "action_search" and goal.get("metric_keywords"):
            _check(self._verify_one(
                self._prescribe_primitive(goal, gtext, target, tickers,
                                          analysis_type)))
        elif gkind == "forecast" and goal.get("metric_keywords"):
            _check(self._verify_one(
                self._forecast_primitive(goal, gtext, target, tickers,
                                         analysis_type)))
        elif gkind == "fact_lookup":
            prim = self._verify_one(
                self._fact_primitive(goal, gtext, target, analysis_type))
            _check(prim)
            if prim.status != CandidateStatus.SUPPORTED and self.retriever:
                # 图 pickle 是部分的：图直查未命中，回退 chunk 存在性核验
                # （附点名实体的直接邻边，防通用种子扩展漏掉角色边）
                _collect(self._vector_facts(gtext, tickers=tickers)
                         + self._entity_facts(gtext, objects))
                fb = self._verify_existence(gtext, target, gtrace["ret_facts"],
                                            analysis_type, tickers=tickers)
                _check(fb, tag="fallback→")
        elif gkind in ("numeric_lookup", "comparison"):
            prim = self._metric_primitive(goal, gtext, target, tickers,
                                          analysis_type)
            if bindings and bindings.get("values"):
                prim.scope["anchor_values"] = bindings["values"]
            # C 通道投机并行（与指标通道同时启动）：指标先成则 C 结果
            # 弃用（daemon 线程不 join、不阻塞）；指标落空则 C 已在途中
            # ——串行时 G4 = 消歧 + 仲裁之和（实测 120s），并行后取 max。
            spec: Optional[dict] = None
            if gkind == "numeric_lookup" and self.retriever:
                _collect(self._vector_facts(gtext, tickers=tickers,
                                            context=context_facts))
                import threading
                spec = {}

                def _spec_c(facts=list(gtrace["ret_facts"])):
                    spec["prim"] = self._verify_narrative_amount(
                        gtext, target, prim, facts, analysis_type)

                spec["thread"] = threading.Thread(target=_spec_c, daemon=True)
                spec["thread"].start()
            _check(self._verify_one(prim))
            # C 通道：指标表落空（数值只在叙述 chunk，不在表格行——
            # 已知抽取缺口，如 Validus Re $78M）→ chunk 金额回退。
            # 仅单年 numeric_lookup（comparison 要两个数，不在此通道）
            if spec is not None and prim.status != CandidateStatus.SUPPORTED:
                spec["thread"].join()
                _check(spec["prim"], tag="fallback→")
        elif gkind == "association" and gscope == "general":
            grounding_text, empty_topics = self._topic_grounding(
                gtext, target, objects)
            # 无节点路由规则：X 或 Y 话题在锚实体邻边零节点命中——
            # 图模式注定实例为空，跳过图 Ind 直接走 chunk 载体
            # （把"两轮扫描才发现没有"变成"一次查表就知道没有"）
            if "X/driver" in empty_topics or "Y/phenomenon" in empty_topics:
                v, rounds = [], []
                gtrace["note"] = (f"grounding fail-fast: {empty_topics} "
                                  f"have no graph node — graph Ind skipped, "
                                  f"chunk carrier only")
                print(f"  {self._pfx()}[Grounding] {empty_topics} have no "
                      f"graph node — graph Ind skipped, chunk carrier only",
                      flush=True)
            else:
                v, rounds = self._run_ind_loop(
                    gtext, target, analysis_type, relation_hints, tickers,
                    objects, context_facts=context_facts,
                    grounding_text=grounding_text, pointer_text=pointer_text)
            verified.extend(v)
            gtrace["rounds"] = rounds
            # B 通道：图候选全部落空（机制只在叙述 chunk）→ chunk 载体
            # 机制核验。文本判定，置信度封顶 associative
            if not v and self.retriever:
                _collect(self._vector_facts(gtext, tickers=tickers,
                                            context=context_facts)
                         + self._xy_facts(gtext, subq_xy, tickers))
                fb = self._verify_narrative_mechanism(
                    gtext, target, tickers, gtrace["ret_facts"],
                    analysis_type)
                _check(fb, tag="fallback→")
                # B2 通道：单 chunk 无显式机制陈述 → X/Y 双侧独立证据 +
                # LLM 推断桥（diagnostic 题的 filing 从不直说机制，
                # gold 即"两块证据 + 人脑连线"）；桥显式标推断，
                # 置信度 0.4（< B 通道 0.5），LLM 可拒搭
                if fb.status != CandidateStatus.SUPPORTED:
                    br = self._verify_narrative_bridge(
                        gtext, target, tickers, gtrace["ret_facts"],
                        analysis_type)
                    _check(br, tag="bridge→")
        else:
            # 存在性关联：Ret 检索 + 存在性核验（一条直接确认的记录即成立）
            # 图证据优先用点名实体的直接邻边，通用种子 1-hop 殿后；
            # 问句式目标（"how/what..."）追加所属子问题的 X/Y 短语检索
            _collect(self._vector_facts(gtext, tickers=tickers,
                                        context=context_facts)
                     + self._xy_facts(gtext, subq_xy, tickers)
                     + self._entity_facts(gtext, objects) + graph_facts)
            print(f"  {self._pfx()}[Ret] {len(gtrace['ret_facts'])} facts",
                  flush=True)
            _check(self._verify_existence(gtext, target, gtrace["ret_facts"],
                                          analysis_type, tickers=tickers))
        return gtrace, verified, facts_out

    def _pfx(self) -> str:
        """goal 线程的日志前缀（"[G3] "）：并行波次下每行可归因到目标。"""
        gid = getattr(self._tls, "gid", None)
        return f"[{gid}] " if gid else ""

    def _verify_one(self, prim: RulePrimitive) -> RulePrimitive:
        # gid 透传给 Ver 的调试打印（第三道关等行同样可归因）
        prim.gid = getattr(self._tls, "gid", None)
        return self.verifier.verify(prim)

    def _resolve_tickers(self, *texts: str) -> List[str]:
        """Int 未提取到 ticker 时的兜底：LLM 别名解析（MetLife→MET）。

        用词表（数据里真实存在的 ticker 集合）过滤，防 LLM 幻觉出
        数据集中不存在的代码。"""
        text = " | ".join(t for t in texts if t)[:800]
        resp = ""
        try:
            for attempt in range(3):
                resp = self.llm.chat(
                    [{"role": "user",
                      "content": _TICKER_PROMPT.format(text=text)}])
                if resp and resp.strip():
                    break
                print(f"  [Ticker] empty response, retry {attempt + 1}/3",
                      flush=True)
            m = re.search(r"\{.*\}", resp or "", re.DOTALL)
            data = json.loads(m.group(0)) if m else {}
            out = [str(t).upper() for t in (data.get("tickers") or [])]
        except Exception as e:
            print(f"  [Ticker] alias resolution failed: {e}", flush=True)
            return []
        if self.glossary is not None:
            out = [t for t in out if self.glossary.years(t) is not None]
        if out:
            print(f"  [Ticker] alias resolved: {out}", flush=True)
        else:
            print("  [Ticker] alias resolution: no ticker resolved", flush=True)
        return out

    def _tickers_by_value(self, goal: Dict[str, Any],
                          bindings: Dict[str, Any]) -> List[str]:
        """值锚定 ticker 解析：anchor 金额×年份反查指标表，词重合过滤后投票。

        裸值投票噪声太大（$35M 是常见数字）；用 anchor 文本的内容词对
        （指标名+章节）打分——重合 ≥3 时在本数据集中基本唯一（实测
        $35M×2021 全市场 2307 行，≥3 只剩 MET 的 "corporate &other" 行）。
        命中全部可审计（非 LLM 猜测）。"""
        year = goal.get("year")
        if year is None:
            years = goal.get("years") or bindings.get("years") or []
            year = int(years[0]) if years else None
        rows = self.metric_store.rows_by_value(bindings["values"], year=year,
                                               tol=0.005, limit=100000)
        if rows.empty and year is not None:
            rows = self.metric_store.rows_by_value(bindings["values"],
                                                   tol=0.005, limit=100000)
        if rows.empty:
            print("  [Ticker] value anchor: no rows matched", flush=True)
            return []
        anchor_words = set()
        # 只用 anchor 文本打分：goal/题干里的问法词（net effect / hedging /
        # derivative）会撞中带 derivative 字样的噪声行（实测 NLSN 挤掉 MET）
        for text in list(bindings.get("texts") or []):
            anchor_words |= _anchor_words(text)
        if anchor_words:
            def _score(r) -> int:
                text = f"{r['metric']} {r.get('section') or ''}"
                return len(anchor_words & _anchor_words(text))
            rows = rows.copy()
            rows["_sc"] = rows.apply(_score, axis=1)
            hit = rows[rows["_sc"] >= 3]
            if hit.empty:
                hit = rows[rows["_sc"] >= 2]
            if not hit.empty:
                rows = hit
        # 同分时取词重合最高者（实测 $35M×2021：MET 行重合 3 词，
        # 噪声行只有计数没有重合度，按 max-score 过滤掉并列噪声）
        if "_sc" in rows.columns and not rows.empty:
            best_sc = rows["_sc"].max()
            rows = rows[rows["_sc"] == best_sc]
        counts = rows["ticker"].astype(str).str.upper().value_counts()
        out = counts.index.tolist()[:3]
        print(f"  [Ticker] value anchor {bindings['values'][:3]} @ {year}: "
              f"{dict(counts.head(5))} -> {out}", flush=True)
        return out

    def _validate_tickers_by_value(self, tickers: List[str],
                                   bindings: Dict[str, Any]
                                   ) -> Optional[List[str]]:
        """用 anchor 金额验证 Int 给出的 ticker。

        - 任一 ticker 有锚值×年份重合行（指标/章节与 anchor 文本词重合≥2）
          → 通过，返回 None（不干预）；
        - 全部无重合，且全市场有强候选 → 返回纠正后的 ticker 列表；
        - 全市场也没有 → None（开放世界：表里没有不等于猜错，不证伪）。
        """
        years = bindings.get("years") or []
        year = int(years[0]) if years else None
        words = set()
        for text in bindings.get("texts") or []:
            words |= _anchor_words(text)

        def _hit(tk: str) -> bool:
            rows = self.metric_store.rows_by_value(
                bindings["values"], ticker=tk, year=year, tol=0.005,
                limit=100000)
            if rows.empty:
                return False
            if not words:
                return True
            for _, r in rows.iterrows():
                rw = _anchor_words(f"{r['metric']} {r.get('section') or ''}")
                # 与全市场解析同档的 ≥3 阈值：≥2 太松
                # （PRU 的无关行也能撞出 2 个通用词）
                if len(words & rw) >= 3:
                    return True
            return False

        if any(_hit(t) for t in tickers):
            return None
        fake_goal = {"goal": " ".join(bindings.get("texts") or [])}
        return self._tickers_by_value(fake_goal, bindings) or None

    def _verify_existence(self, gtext: str, target: str, facts: List[dict],
                          analysis_type,
                          tickers: Optional[List[str]] = None
                          ) -> RulePrimitive:
        """存在性核验：检索事实中是否有一条直接确认该单点事实断言。

        存在性断言（"Robbins 是 Cisco 的 CEO"）一条匹配记录即成立，
        不走 Ind、不算 support/confidence；无直接确认时保持 UNKNOWN
        （KG 不完备，未命中不等于反例）。X 必须是最小绑定谓词合取
        （gar_form.md §3）——整段问句不是合法前提，只能作 gloss。"""
        prim = RulePrimitive(query=gtext, target=target, premise=gtext,
                             operator="retrieve", analysis_type=analysis_type)
        # X 最小化：能拆 driver/phenomenon 就拆成两个话题谓词
        # （"the effect of X on Y"），拆不出用断言核心单谓词
        from graphrag.agq.constructor import _split_x_y
        _x, _y = _split_x_y(gtext)
        prim.x_predicates = claim_x_predicates(
            gtext, tickers,
            topics=[declarative_core(t) for t in (_x, _y)]
            if _x and _y else [declarative_core(gtext)])
        # 证据锚定窗口：chunk 决定性内容常在文中部（头截断曾让 LLM 看着
        # 评级刻度表判"评级要求"、答案与自身证据矛盾）——以断言内容词
        # 为锚取窗，核验/存证/引用全链路都看到同一窗
        claim_words = [v for w in Verifier._content_words(gtext)
                       for v in Verifier._word_variants(w)]
        rendered: List[str] = []
        quote_facts: List[dict] = []
        for f in facts[:10]:
            if f.get("source") == "vector":
                c = f.get("chunk") or {}
                txt = c.get("chunk_text")
                if not txt:
                    continue
                src = c.get("source_file") or ""
                page = c.get("page_id")
                loc = f"{src}#p{page}" if src and page is not None else str(src)
                win = _anchor_window(str(txt), claim_words, 340)
                rendered.append(f'[{len(rendered) + 1}] "{win}" ({loc})')
                quote_facts.append({"chunk_text": _anchor_window(
                                        str(txt), claim_words, 520),
                                    "source_file": c.get("source_file"),
                                    "page_id": c.get("page_id")})
            elif f.get("source") == "graph":
                t = f.get("triplet") or {}
                rel = t.get("relationship") or t.get("relation")
                ent, tgt = t.get("entity"), t.get("target")
                if not (ent and rel and tgt):
                    continue
                rendered.append(f"[{len(rendered) + 1}] ({ent})-[{rel}]->({tgt})")
                quote_facts.append({"sentence": f"({ent})-[{rel}]->({tgt})"})
        if not rendered:
            prim.status = CandidateStatus.UNKNOWN
            prim.evidence.unknown_reason = "no retrieval hits"
            return prim
        prompt = _EXIST_PROMPT.format(claim=gtext, facts="\n".join(rendered))
        try:
            # 判断类调用：开思考（与数值消歧同理——关思考时模型对结构化
            # 三元组证据过于字面，实测 holds_position→CEO 摆在眼前仍判不确认）
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
            m = re.search(r"\{.*\}", resp, re.S)
            data = json.loads(m.group(0)) if m else {}
            confirmed = bool(data.get("confirmed"))
            idx = data.get("fact_index")
        except Exception as e:
            prim.status = CandidateStatus.UNKNOWN
            prim.evidence.unknown_reason = f"existence check failed: {e}"
            return prim
        if confirmed:
            prim.status = CandidateStatus.SUPPORTED
            if isinstance(idx, int) and 1 <= idx <= len(quote_facts):
                prim.evidence.support_instances = [quote_facts[idx - 1]]
            else:
                prim.evidence.support_instances = quote_facts[:1]
            prim.evidence.support = 1.0
            prim.evidence.confidence = 1.0
        else:
            prim.status = CandidateStatus.UNKNOWN
            prim.evidence.unknown_reason = (
                "retrieved evidence does not directly confirm the claim")
        return prim

    @staticmethod
    def _extract_amounts(text: str) -> List[Dict[str, Any]]:
        """从文本抽金额提及：{value(USD,float), span}。括号表负数。"""
        out = []
        for m in _AMOUNT_RE.finditer(text):
            raw = m.group(1) or m.group(3)
            scale = (m.group(2) or m.group(4) or "").lower()
            try:
                v = float(raw.replace(",", "")) * _AMOUNT_SCALE.get(scale, 1.0)
            except ValueError:
                continue
            if v == 0:
                continue
            seg = m.group(0)
            if "($" in seg or ("(" in seg and "$" in seg):
                v = -v
            out.append({"value": v, "span": (m.start(), m.end())})
        return out

    def _verify_narrative_amount(self, gtext: str, target: str,
                                 prim: RulePrimitive, facts: List[dict],
                                 analysis_type) -> RulePrimitive:
        """C 通道：数值目标的 chunk 金额回退核验。

        指标表只绑表格行，金牌数值可能只在叙述句（已知抽取缺口）。
        从 Ret 的 chunk 事实抽金额窗口，按目标内容词预筛（≥2 个词命中，
        召回优先），LLM 仲裁唯一答案；无候选/LLM 判 null/LLM 不可用
        都 UNKNOWN——单见证叙述来源，置信度 0.8 档（< 重复证据 1.0）。"""
        fb = RulePrimitive(query=gtext, target=target, premise=gtext,
                           operator="compare", analysis_type=analysis_type)
        fb.scope = dict(prim.scope)
        keywords = prim.scope.get("metric_keywords", "")
        tickers = prim.scope.get("tickers") or []
        # 形式合法化：C 通道是数值求值查询的 chunk 兜底，X 沿用指标表
        # 绑定谓词（展示/审计用；判定走下面的 LLM 金额仲裁）
        fb.x_predicates = _metric_x_predicates(fb.scope, tickers)
        fb.variables = _metric_variables(fb.scope)
        year = prim.scope.get("year") or (
            (prim.scope.get("years") or [None])[-1])
        # 预筛话题词：目标全文内容词，去掉 ticker（公司名不区分表格/叙述）
        goal_words = [w for w in Verifier._content_words(gtext)
                      if not any(t and (t.lower() in w or w in t.lower())
                                 for t in tickers)]
        need = min(2, len(goal_words))

        # 词法锁定（主通道）：数值/专名的词面锚点极强，向量 top-k 会被
        # chunk 内其他内容稀释（实测金牌 chunk 排在 top-10 之外）。
        # 降级阶梯：指标短语∧话题词 → 指标短语 → 目标内容词全合取
        lex_facts: List[dict] = []
        if hasattr(self.retriever, "lexical_scan") and tickers:
            kw = str(keywords or "").lower().strip()
            kw_alts = [a for a in dict.fromkeys(
                [kw, kw.replace("-", " "), kw.replace("-", "")]) if a]
            topic_alts = []
            for w in self.verifier._premise_context_words(prim):
                topic_alts.extend(Verifier._word_variants(w))
            topic_alts = [a for a in dict.fromkeys(topic_alts) if a]
            ladder: List[List[List[str]]] = []
            if kw_alts and topic_alts:
                ladder.append([kw_alts, topic_alts])
            if kw_alts:
                ladder.append([kw_alts])
            if goal_words:
                ladder.append([[w] for w in goal_words[:4]])
            lex_facts = self.retriever.lexical_scan(
                ladder, tickers=tickers,
                years=[int(year)] if year else None)
            if lex_facts:
                print(f"  {self._pfx()}[Ret] lexical scan: {len(lex_facts)} "
                      f"chunks locked", flush=True)

        candidates: List[Dict[str, Any]] = []
        seen_chunks = set()
        for f in lex_facts + list(facts):
            if f.get("source") == "vector":
                c = f.get("chunk") or {}
            elif f.get("channel") == "lexical":
                c = f  # 词法扫描事实的 chunk 字段在顶层
            else:
                continue
            text = c.get("chunk_text")
            # chunk_id 在该索引里非唯一（同值重复），去重用全局行号
            ckey = c.get("chunk_row")
            if ckey is None:
                ckey = (c.get("source_file"), c.get("page_id"))
            if not text or ckey in seen_chunks:
                continue
            body = " ".join(str(text).lower().split())
            hits = sum(1 for w in goal_words
                       if any(re.search(r"\b" + re.escape(wv) + r"\b", body)
                              for wv in Verifier._word_variants(w)))
            if hits < need:
                continue
            amounts = self._extract_amounts(str(text))
            if not amounts:
                continue
            seen_chunks.add(ckey)
            # 每个候选 chunk 取"话题词密度最高"的金额窗口
            best = None
            for a in amounts:
                s, e = a["span"]
                win = str(text)[max(0, s - _AMOUNT_WINDOW):e + _AMOUNT_WINDOW]
                wbody = " ".join(win.lower().split())
                score = sum(1 for w in goal_words
                            if any(re.search(r"\b" + re.escape(wv) + r"\b",
                                             wbody)
                                   for wv in Verifier._word_variants(w)))
                if best is None or score > best[0]:
                    best = (score, win, a)
            candidates.append({
                "window": " ".join(best[1].split()),
                "amounts": [x["value"] for x in amounts],
                "source_file": c.get("source_file"),
                "page_id": c.get("page_id"),
            })
            if len(candidates) >= 8:
                break
        if not candidates:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative fallback: no amount-bearing chunk matches the "
                "goal topic")
            return fb
        if self.llm is None:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative fallback: LLM unavailable for amount arbitration")
            return fb

        rendered = []
        for i, cand in enumerate(candidates, 1):
            amts = ", ".join(f"{v:,.0f}" for v in cand["amounts"][:6])
            rendered.append(f'[{i}] amounts=[{amts}]\n"{cand["window"]}" '
                            f'({cand["source_file"]}#p{cand["page_id"]})')
        prompt = _NARRATIVE_AMOUNT_PROMPT.format(
            goal=gtext, keywords=keywords,
            ticker=tickers[0] if tickers else "?",
            year=year or "?", passages="\n".join(rendered))
        try:
            # 判断类调用：开思考（与存在性核验/数值消歧同档）
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
            m = re.search(r"\{.*\}", resp, re.S)
            data = json.loads(m.group(0)) if m else {}
            idx = data.get("passage")
            amount = data.get("amount")
        except Exception as e:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = f"narrative fallback failed: {e}"
            return fb
        # 仲裁结果必须回指候选之一，且金额确实抽自该窗口（防 LLM 编数）
        if not (isinstance(idx, int) and 1 <= idx <= len(candidates)
                and isinstance(amount, (int, float)) and amount):
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative fallback: no passage states the sought amount "
                "(LLM arbitration)")
            return fb
        chosen = candidates[idx - 1]
        if not any(abs(float(amount) - v) < 1.0 for v in chosen["amounts"]):
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative fallback: LLM amount not grounded in the chosen "
                "passage (rejected)")
            return fb
        fb.status = CandidateStatus.SUPPORTED
        fb.evidence.support_instances = [{
            "sentence": chosen["window"],
            "source_file": chosen["source_file"],
            "page_id": chosen["page_id"]}]
        fb.evidence.computed = {
            "kind": "narrative_lookup", "ticker": tickers[0] if tickers else None,
            "keywords": keywords, "year": year, "value": float(amount),
            "strong": False, "discovery": "chunk_fallback"}
        fb.evidence.confidence = 0.8
        fb.evidence.coverage = 1.0
        return fb

    def _verify_narrative_mechanism(self, gtext: str, target: str,
                                    tickers: List[str], facts: List[dict],
                                    analysis_type) -> RulePrimitive:
        """B 通道：chunk 载体的机制关联核验（association/general 兜底）。

        图候选全部 UNKNOWN 且死因是"机制不在图边/目标无节点"时，
        在叙述 chunk 里找 X→Y 的机制陈述：词法锁定 X∧Y 共现 chunk
        （评级词∧出售词这类强锚点），LLM 判定有无显式机制链接。
        文本判定，置信度封顶 0.5（associative/interpretive），不得
        升级为边级规则；连机制陈述都找不到也是信息（诚实缺席）。"""
        from graphrag.agq.constructor import _split_x_y
        fb = RulePrimitive(query=gtext, target=target, premise=gtext,
                           operator="narrative_correlate",
                           analysis_type=analysis_type)
        x, y = _split_x_y(gtext)
        # 形式合法化：X = 公司/年份绑定 + X/Y 话题谓词（chunk 载体）
        fb.x_predicates = claim_x_predicates(
            gtext, tickers,
            topics=[declarative_core(t) for t in (x, y)]
            if x and y else [declarative_core(gtext)])
        if not x or not y:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative mechanism: cannot decompose driver/phenomenon "
                "from the goal text")
            return fb
        x_words = Verifier._content_words(x)
        y_words = Verifier._content_words(y)

        # 词法共现锁定（召回优先）：x 组任意词 ∧ y 组任意词
        groups = []
        if x_words:
            groups.append([v for w in x_words
                           for v in Verifier._word_variants(w)])
        if y_words:
            groups.append([v for w in y_words
                           for v in Verifier._word_variants(w)])
        lex: List[dict] = []
        if groups and hasattr(self.retriever, "lexical_scan"):
            years = [int(v) for v in re.findall(r"\b(20[12]\d)\b", gtext)]
            lex = self.retriever.lexical_scan(
                [groups], tickers=tickers or None,
                years=years or None, limit=40)
        print(f"  {self._pfx()}[B] x={x_words} y={y_words} lex={len(lex)}",
              flush=True)

        # 候选合并（词法 + 向量），按 X/Y 内容词覆盖度排序取 top-8
        pool: List[dict] = []
        seen = set()
        for f in lex + list(facts):
            if f.get("source") == "vector":
                c = f.get("chunk") or {}
            elif f.get("channel") == "lexical":
                c = f
            else:
                continue
            text = c.get("chunk_text")
            # chunk_id 在该索引里非唯一（同值重复），去重用全局行号
            key = c.get("chunk_row")
            if key is None:
                key = (c.get("source_file"), c.get("page_id"))
            if not text or key in seen:
                continue
            seen.add(key)
            body = " ".join(str(text).lower().split())
            xhits = {w for w in x_words
                     if any(re.search(r"\b" + re.escape(v) + r"\b", body)
                            for v in Verifier._word_variants(w))}
            yhits = {w for w in y_words
                     if any(re.search(r"\b" + re.escape(v) + r"\b", body)
                            for v in Verifier._word_variants(w))}
            if not xhits or not yhits:
                continue
            pool.append({"chunk": c, "text": str(text),
                         "score": len(xhits) + len(yhits)})
        pool.sort(key=lambda d: -d["score"])
        candidates = pool[:8]
        print(f"  {self._pfx()}[B] pool={len(pool)} "
              f"candidates={len(candidates)}", flush=True)
        if not candidates:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative mechanism: no filing passage co-mentions the "
                "driver and the phenomenon (mechanism not narrated either)")
            return fb
        if self.llm is None:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative mechanism: LLM unavailable for mechanism judgment")
            return fb

        # 渲染同样用锚定窗口（X∧Y 共现点多在文中部，头截断会漏）
        xy_words = [v for w in (x_words + y_words)
                    for v in Verifier._word_variants(w)]
        rendered = []
        for i, cand in enumerate(candidates, 1):
            win = _anchor_window(cand["text"], xy_words, 600)
            c = cand["chunk"]
            rendered.append(f'[{i}] "{win}" '
                            f'({c.get("source_file")}#p{c.get("page_id")})')
        prompt = _MECHANISM_PROMPT.format(
            x=x, y=y, goal=gtext, passages="\n".join(rendered))
        try:
            # 判断类调用：开思考
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
            m = re.search(r"\{.*\}", resp, re.S)
            data = json.loads(m.group(0)) if m else {}
            found = bool(data.get("mechanism_found"))
            idx = data.get("passage")
            direction = str(data.get("direction") or "unclear")
        except Exception as e:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = f"narrative mechanism failed: {e}"
            return fb
        if not (found and isinstance(idx, int)
                and 1 <= idx <= len(candidates)):
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "passages co-mention driver and phenomenon but none states "
                "a mechanism (LLM judgment)")
            return fb
        chosen = candidates[idx - 1]
        c = chosen["chunk"]
        fb.status = CandidateStatus.SUPPORTED
        fb.evidence.support_instances = [{
            "sentence": " ".join(chosen["text"].split())[:500],
            "source_file": c.get("source_file"),
            "page_id": c.get("page_id")}]
        fb.evidence.computed = {
            "kind": "narrative_mechanism", "x": x, "y": y,
            "direction": direction, "carrier": "chunk"}
        fb.evidence.confidence = 0.5  # 文本判定,封顶 associative
        fb.evidence.coverage = 1.0
        return fb

    def _verify_narrative_bridge(self, gtext: str, target: str,
                                 tickers: List[str], facts: List[dict],
                                 analysis_type) -> RulePrimitive:
        """B2 通道：跨 chunk 推断桥（B 通道无显式机制后的最后兜底）。

        diagnostic 题的答案常是"两块各自属实的证据 + 一条推断链"
        （filing 从不直说机制，gold answer 本身也是这么构造的）。
        X 侧 / Y 侧分别词法锁定独立证据 chunk，LLM 判定能否搭一条
        有依据的影响链；桥必须显式标注为推断，置信度封顶 0.4
        （< B 通道单段机制陈述 0.5）；LLM 可拒搭（bridgeable=false
        保持 UNKNOWN——宁可不答也不硬连）。"""
        from graphrag.agq.constructor import _split_x_y
        fb = RulePrimitive(query=gtext, target=target, premise=gtext,
                           operator="narrative_bridge",
                           analysis_type=analysis_type)
        x, y = _split_x_y(gtext)
        # 形式合法化：桥是双 chunk 求值查询——t0 锁 X 侧证据、t1 锁 Y 侧，
        # t0.ticker = t1.ticker 连接谓词约束同一公司；拆不出 X/Y 时退化
        # 为单变量的断言核心谓词
        if x and y:
            fb.variables = ["t0", "t1"]
            fb.x_predicates = [
                Predicate("sim_const", "t0", "chunk_text",
                          const=declarative_core(x)),
                Predicate("sim_const", "t1", "chunk_text",
                          const=declarative_core(y)),
            ]
            if tickers:
                fb.x_predicates.append(Predicate(
                    "eq_var", "t0", "ticker",
                    other_var="t1", other_attr="ticker"))
        else:
            fb.x_predicates = claim_x_predicates(
                gtext, tickers, topics=[declarative_core(gtext)])
        if not x or not y:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative bridge: cannot decompose driver/phenomenon "
                "from the goal text")
            return fb
        x_words = Verifier._content_words(x)
        y_words = Verifier._content_words(y)
        years = [int(v) for v in re.findall(r"\b(20[12]\d)\b", gtext)]

        def _side(words: List[str]) -> List[dict]:
            """单侧证据：词法扫描（主）+ Ret 池（辅），按侧词覆盖度取 top-3。"""
            variants = [v for w in words for v in Verifier._word_variants(w)]
            if not variants:
                return []
            hits: List[dict] = []
            if hasattr(self.retriever, "lexical_scan"):
                hits = self.retriever.lexical_scan(
                    [[variants]], tickers=tickers or None,
                    years=years or None, limit=40)
            out: List[dict] = []
            seen = set()
            for f in list(hits) + list(facts):
                if f.get("source") == "vector":
                    c = f.get("chunk") or {}
                elif f.get("channel") == "lexical":
                    c = f
                else:
                    continue
                text = c.get("chunk_text")
                key = c.get("chunk_row")
                if key is None:
                    key = (c.get("source_file"), c.get("page_id"))
                if not text or key in seen:
                    continue
                seen.add(key)
                body = " ".join(str(text).lower().split())
                cover = sum(1 for w in words
                            if any(re.search(r"\b" + re.escape(v) + r"\b", body)
                                   for v in Verifier._word_variants(w)))
                if cover:
                    out.append({"chunk": c, "text": str(text), "cover": cover})
            out.sort(key=lambda d: -d["cover"])
            return out[:3]

        x_cands, y_cands = _side(x_words), _side(y_words)
        print(f"  {self._pfx()}[B2] x={x_words} y={y_words} "
              f"x_chunks={len(x_cands)} y_chunks={len(y_cands)}", flush=True)
        if not x_cands or not y_cands:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative bridge: cannot ground both sides separately "
                "(no X-side or Y-side passage found)")
            return fb
        if self.llm is None:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative bridge: LLM unavailable for bridge judgment")
            return fb

        def _render(cands: List[dict], words: List[str]) -> str:
            variants = [v for w in words for v in Verifier._word_variants(w)]
            lines = []
            for i, cand in enumerate(cands, 1):
                win = _anchor_window(cand["text"], variants, _BRIDGE_WINDOW)
                c = cand["chunk"]
                lines.append(f'[{i}] "{win}" '
                             f'({c.get("source_file")}#p{c.get("page_id")})')
            return "\n".join(lines)

        prompt = _BRIDGE_PROMPT.format(
            x=x, y=y, goal=gtext,
            x_passages=_render(x_cands, x_words),
            y_passages=_render(y_cands, y_words))
        try:
            # 判断类调用：开思考
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
            m = re.search(r"\{.*\}", resp, re.S)
            data = json.loads(m.group(0)) if m else {}
            bridgeable = bool(data.get("bridgeable"))
            xi, yi = data.get("x_passage"), data.get("y_passage")
            bridge = str(data.get("bridge") or "").strip()
            direction = str(data.get("direction") or "unclear")
        except Exception as e:
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = f"narrative bridge failed: {e}"
            return fb
        if not (bridgeable
                and isinstance(xi, int) and 1 <= xi <= len(x_cands)
                and isinstance(yi, int) and 1 <= yi <= len(y_cands)
                and len(bridge) >= 30):
            fb.status = CandidateStatus.UNKNOWN
            fb.evidence.unknown_reason = (
                "narrative bridge: no defensible inference connects the "
                "two sides (LLM judgment)")
            return fb
        xc, yc = x_cands[xi - 1], y_cands[yi - 1]
        fb.status = CandidateStatus.SUPPORTED
        fb.evidence.support_instances = [
            {"sentence": _anchor_window(xc["text"], [
                v for w in x_words for v in Verifier._word_variants(w)],
                _BRIDGE_WINDOW),
             "source_file": xc["chunk"].get("source_file"),
             "page_id": xc["chunk"].get("page_id")},
            {"sentence": _anchor_window(yc["text"], [
                v for w in y_words for v in Verifier._word_variants(w)],
                _BRIDGE_WINDOW),
             "source_file": yc["chunk"].get("source_file"),
             "page_id": yc["chunk"].get("page_id")}]
        fb.evidence.computed = {
            "kind": "narrative_bridge", "x": x, "y": y,
            "bridge": bridge, "direction": direction}
        fb.evidence.confidence = 0.4  # 双侧文本推断,封顶 associative
        fb.evidence.coverage = 1.0
        return fb

    def _fact_primitive(self, goal: Dict[str, Any], gtext: str, target: str,
                        analysis_type) -> RulePrimitive:
        """事实型子目标封装为 fact_lookup 基元（图元素直查，跳过 Ind）。"""
        scope: Dict[str, Any] = {"entity": str(goal["entity"])}
        if goal.get("relationship"):
            scope["relationship"] = str(goal["relationship"])
        if goal.get("target_hint"):
            scope["target_hint"] = str(goal["target_hint"])
        # 事实型也是求值查询：X = 主语绑定（+ 关系/目标提示），
        # 答案 = 满足 X 的边上的图元素本身（无 p₀）
        x_predicates = [Predicate("eq_const", "t", "entity",
                                  const=scope["entity"])]
        if scope.get("relationship"):
            x_predicates.append(Predicate("sim_const", "t", "relationship",
                                          const=scope["relationship"]))
        if scope.get("target_hint"):
            x_predicates.append(Predicate("sim_const", "t", "target",
                                          const=scope["target_hint"]))
        return RulePrimitive(
            query=gtext,
            target=target,
            premise=gtext,
            x_predicates=x_predicates,
            scope=scope,
            graph_pattern={},
            operator="fact_lookup",
            analysis_type=analysis_type,
            validity={},
        )

    def _forecast_primitive(self, goal: Dict[str, Any], gtext: str, target: str,
                            tickers: List[str],
                            analysis_type) -> RulePrimitive:
        """预测型子目标封装为 forecast 基元（回测验证 + 外推，跳过 Ind）。"""
        scope: Dict[str, Any] = {"metric_keywords": str(goal["metric_keywords"]),
                                 "tickers": tickers}
        if goal.get("year") is not None:
            try:
                scope["year"] = int(goal["year"])
            except (TypeError, ValueError):
                pass
        return RulePrimitive(
            query=gtext,
            target=target,
            premise=gtext,
            scope=scope,
            graph_pattern={},
            operator="forecast",
            analysis_type=analysis_type,
            validity={"min_windows": 3, "max_median_ape": 0.25},
        )

    def _prescribe_primitive(self, goal: Dict[str, Any], gtext: str, target: str,
                             tickers: List[str],
                             analysis_type) -> RulePrimitive:
        """处方型子目标封装为 prescribe 基元（行动集搜索，跳过 Ind）。"""
        scope: Dict[str, Any] = {"metric_keywords": str(goal["metric_keywords"])}
        direction = str(goal.get("direction", "")).lower()
        scope["direction"] = direction if direction == "decrease" else "increase"
        scope["tickers"] = tickers
        return RulePrimitive(
            query=gtext,
            target=target,
            premise=gtext,
            scope=scope,
            graph_pattern={},
            operator="prescribe",
            analysis_type=analysis_type,
            validity={"min_support": 3},
        )

    def _metric_primitive(self, goal: Dict[str, Any], gtext: str, target: str,
                          tickers: List[str],
                          analysis_type) -> RulePrimitive:
        """数值型子目标直接封装为 compare 基元（跳过 Ind 构造）。"""
        scope: Dict[str, Any] = {}
        if goal.get("metric_keywords"):
            scope["metric_keywords"] = str(goal["metric_keywords"])
        if goal.get("metric_keywords_b"):
            scope["metric_keywords_b"] = str(goal["metric_keywords_b"])
        years = goal.get("years")
        year = goal.get("year")
        if not years and year is None:
            # Plan 漏给年份时的兜底：从子目标文本正则抓（"from 2022 to 2023"）
            found = sorted({int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b",
                                                       gtext)})
            if len(found) >= 2:
                years = found[:2]
            elif found:
                year = found[0]
        if isinstance(years, list) and len(years) == 2:
            try:
                scope["years"] = sorted(int(y) for y in years)
            except (TypeError, ValueError):
                pass
        if year is not None:
            try:
                scope["year"] = int(year)
            except (TypeError, ValueError):
                pass
        scope["tickers"] = tickers
        return RulePrimitive(
            query=gtext,
            target=target,
            premise=gtext,
            x_predicates=_metric_x_predicates(scope, tickers),
            variables=_metric_variables(scope),
            scope=scope,
            graph_pattern={},
            operator="compare",
            analysis_type=analysis_type,
            validity={"min_confidence": 0.5},
        )

    def _run_ind_loop(self, query_text: str, target: str, analysis_type,
                      relation_hints: List[str], tickers: List[str],
                      objects: List[str],
                      context_facts: Optional[List[str]] = None,
                      grounding_text: Optional[str] = None,
                      pointer_text: Optional[str] = None) -> tuple:
        """Ind→Ver 迭代（单个子目标）：构造—核查—反馈修正，预算内终止。

        context_facts：上游子问题的已验证结论（depends_on 波次注入），
        透传给 Ind 作为已知 X 侧事实。
        grounding_text：实例接地段（调用方已算则透传，否则本方法自算）。
        pointer_text：Plan 层 X/Y 查询指针段（子问题级，只算一次）。"""
        verified: List[RulePrimitive] = []
        feedback: List[Dict[str, Any]] = []
        parents: List[int] = []
        rounds_trace: List[Dict[str, Any]] = []
        # 跨轮候选指纹去重：已验证过的候选（同算子+同模式+同谓词+同数值
        # 入参）不再重复验证——LLM 常在新轮原样重提旧候选，白烧消歧调用
        seen_fps = set()
        motif_menu = (self.graph_meta.motif_menu()
                      if self.graph_meta is not None else None)
        # meta graph 菜单：锚定类型对（主语侧有 ticker 即 ORG；目标现象按
        # 指标词推断 FIN_METRIC）之间的真实类型路径——1-hop 关系、2-hop 链、
        # 死胡同——把 Ind 的 motif 生成约束在 schema 可实例化的空间里
        schema_menu = None
        if self.graph_meta is not None and tickers:
            dst_type = ("FIN_METRIC"
                        if _METRIC_WORD_RE.search(f"{query_text} {target}")
                        else None)
            schema_menu = (self.graph_meta.type_path_menu("ORG", dst_type)
                           or None)
        # 实例接地：话题→真实节点名（词表/类型菜单管不到实例存在性，
        # LLM 编节点名是"类型合法、实例为空"motif 的根源）。
        # 调用方（_run_goal 的无节点路由）已算过就直接用
        grounding = grounding_text
        if grounding is None:
            grounding = self._topic_grounding(query_text, target,
                                              objects)[0] or None
        # 规则资产回路：同 ticker+话题的已验证规则作 Ind 先验（GROUND
        # TRUTH，不得重新假设）；结构性死路指纹在候选核查前剔除
        verified_rules: Optional[List[str]] = None
        dead_fps = set()
        if self.rule_store is not None:
            from graphrag.agq.rulestore import fingerprint_of
            assets = self.rule_store.query_positive(
                tickers, f"{query_text} {target}", limit=5)
            verified_rules = [a["summary"] for a in assets] or None
            if verified_rules:
                print(f"  {self._pfx()}[Store] {len(assets)} verified rule "
                      f"asset(s) injected as priors", flush=True)
                with self._rs_lock:
                    self._rs_stats["reused"] += len(assets)
            dead_fps = self.rule_store.dead_fingerprints()
        # 链式行走状态：前提有证据但链路未闭合的候选（深挖触发）+
        # 当前锚点（漂移闸用）
        partial_hits: List[RulePrimitive] = []
        chain_anchors: List[str] = []
        round_i = 0
        for round_i in range(1, self.max_rounds + 1):
            print(f"  [Ind→Ver] round {round_i}/{self.max_rounds}", flush=True)
            candidates = self.constructor.construct(
                query=query_text,
                target=target,
                analysis_type=analysis_type,
                relation_hints=relation_hints,
                feedback=feedback or None,
                parents=parents,
                motif_menu=motif_menu,
                schema_menu=schema_menu,
                grounding=grounding,
                context_facts=context_facts,
                verified_rules=verified_rules,
                pointer_text=pointer_text,
            )
            if not candidates:
                # LLM 网关故障的模板降级：方向对立假设（reduces/increases），
                # 保证"假设→验证"过程不缺席，验证器负责杀错方向
                candidates = self.constructor.fallback_hypotheses(
                    query=query_text, goal_text=query_text, target=target,
                    analysis_type=analysis_type,
                    relation_hints=relation_hints, parents=parents)
                if candidates:
                    print(f"    [Ind] LLM unavailable -> {len(candidates)} "
                          f"template directional hypotheses", flush=True)
            self._bind_patterns(candidates, objects)
            # compare 候选需要 ticker 入参（来自 Int 的 ticker 提取）
            for c in candidates:
                if c.scope.get("metric_keywords") and "tickers" not in c.scope:
                    c.scope["tickers"] = tickers
            if not candidates:
                print("    no candidates constructed, stop", flush=True)
                break

            feedback = []
            for c in candidates:
                fp = _cand_fingerprint(c)
                if repr(fp) in dead_fps:
                    # 负资产：同指纹 motif 已在历史运行中验证为结构性
                    # 死路（机制不在图边/前提不在匹配域），不再烧核查
                    print(f"    {self._pfx()}[skip] dead-end motif "
                          f"(verified absent in prior runs): "
                          f"{c.premise[:55]}", flush=True)
                    with self._rs_lock:
                        self._rs_stats["dead_skipped"] += 1
                    continue
                if fp in seen_fps:
                    print(f"    {self._pfx()}[skip] duplicate candidate (already "
                          f"verified): {c.premise[:55]}", flush=True)
                    continue
                seen_fps.add(fp)
                c.gid = getattr(self._tls, "gid", None)
                self.verifier.verify(c)
                print(f"    {self._pfx()}[{c.status.value}] {c.premise[:60]}",
                      flush=True)
                if c.status == CandidateStatus.SUPPORTED:
                    verified.append(c)
                elif (c.evidence.unknown_reason or "").startswith(
                        "premise evidenced but its link to target"):
                    # 链式行走的触发：X 侧真实存在（前提有证据），
                    # 只是链路没闭合——中间节点是深挖的新锚点
                    partial_hits.append(c)
                hint = self.verifier.revision_hint(c)
                if hint:
                    # 反馈带数据：附真实匹配样本，Ind 看着数据改 motif
                    feedback.append(self._feedback_entry(c, hint))

            self._resolve_direction_conflicts(candidates, verified)

            parents = [c.id for c in candidates]
            rounds_trace.append({
                "round": round_i,
                "candidates": [c.to_dict() for c in candidates],
            })

            # 终止条件：有已验证结论且无待修正方向，或反馈为空
            if verified and not feedback:
                break

        # ---- 链式行走（深挖）：前提有证据但链路未闭合的规则，其中间
        # 节点转为新锚点，以新锚点为起点继续向 Y 假设下一跳——多跳机制
        # 不用一次猜全，每跳独立可验证，链只和最弱跳一样强。
        # 预算分账：深挖轮与正常轮共享总轮数硬顶 10（深挖最多 3 轮）----
        CHAIN_BUDGET = 3
        MAX_TOTAL_ROUNDS = 10
        chain_round = 0
        while round_i < MAX_TOTAL_ROUNDS and chain_round < CHAIN_BUDGET:
            new_anchors = self._chain_anchors(
                partial_hits,
                exclude={str(o).lower() for o in objects} | set(chain_anchors))
            if not new_anchors:
                break
            chain_round += 1
            round_i += 1
            chain_anchors = new_anchors
            print(f"  {self._pfx()}[Chain] round {chain_round}/{CHAIN_BUDGET}: "
                  f"digging from {chain_anchors}", flush=True)
            self._run_chain_round(
                round_i, query_text, target, analysis_type, tickers,
                chain_anchors, partial_hits, verified, partial_hits,
                seen_fps, dead_fps, rounds_trace, parents,
                motif_menu, schema_menu, grounding, context_facts,
                verified_rules, pointer_text)
        return verified, rounds_trace

    def _run_chain_round(self, round_i: int, query_text: str, target: str,
                         analysis_type, tickers: List[str],
                         anchors: List[str],
                         partials_for_ctx: List[RulePrimitive],
                         verified: List[RulePrimitive],
                         partial_hits: List[RulePrimitive],
                         seen_fps: set, dead_fps: set,
                         rounds_trace: List[Dict[str, Any]],
                         parents: List[int],
                         motif_menu, schema_menu, grounding,
                         context_facts, verified_rules,
                         pointer_text=None) -> None:
        """深挖轮：从新锚点出发构造下一跳候选（漂移闸把守在链上）。"""
        chain_ctx = self._chain_context_lines(partials_for_ctx, anchors,
                                              target)
        candidates = self.constructor.construct(
            query=query_text, target=target, analysis_type=analysis_type,
            relation_hints=self._relation_hints(anchors),
            parents=parents, motif_menu=motif_menu, schema_menu=schema_menu,
            grounding=grounding, context_facts=context_facts,
            verified_rules=verified_rules, chain_context=chain_ctx,
            pointer_text=pointer_text)
        if not candidates:
            print(f"    {self._pfx()}[Chain] no candidates constructed, stop",
                  flush=True)
            return
        self._bind_patterns(candidates, anchors)
        for c in candidates:
            if c.scope.get("metric_keywords") and "tickers" not in c.scope:
                c.scope["tickers"] = tickers
        for c in candidates:
            fp = _cand_fingerprint(c)
            if repr(fp) in dead_fps or fp in seen_fps:
                continue
            if not self._drift_ok(c, anchors):
                print(f"    {self._pfx()}[drift-gate] dropped (off-chain): "
                      f"{c.premise[:55]}", flush=True)
                continue
            seen_fps.add(fp)
            c.gid = getattr(self._tls, "gid", None)
            self.verifier.verify(c)
            print(f"    {self._pfx()}[{c.status.value}] {c.premise[:60]}",
                  flush=True)
            if c.status == CandidateStatus.SUPPORTED:
                verified.append(c)
            elif (c.evidence.unknown_reason or "").startswith(
                    "premise evidenced but its link to target"):
                partial_hits.append(c)
        rounds_trace.append({
            "round": round_i, "chain": True, "anchors": list(anchors),
            "candidates": [c.to_dict() for c in candidates],
        })

    def _feedback_entry(self, c: RulePrimitive,
                        hint: Dict[str, Any]) -> Dict[str, Any]:
        """反馈带数据：修正提示之外附真实匹配样本（锚窗摘录 + 出处）——
        Ind 看着数据改 motif，而不是对着一句死因文本瞎换词。"""
        entry: Dict[str, Any] = {"premise": c.premise,
                                 "status": c.status.value, "hint": hint}
        words = [v for w in Verifier._content_words(c.premise or "")
                 for v in Verifier._word_variants(w)]
        samples = []
        for inst in (c.evidence.support_instances or [])[:2]:
            text = inst.get("chunk_text") or inst.get("sentence")
            if not text:
                continue
            sample: Dict[str, Any] = {
                "text": _anchor_window(str(text), words, 200)}
            src = inst.get("source_file")
            if src:
                page = inst.get("page_id")
                sample["source"] = (f"{src}#p{page}"
                                    if page is not None else str(src))
            samples.append(sample)
        if samples:
            entry["samples"] = samples
        return entry

    def _chain_anchors(self, partials: List[RulePrimitive],
                       exclude: set, limit: int = 3) -> List[str]:
        """从"前提有证据但链路未闭合"的候选里抽新锚点：前提命中实例的
        motif 中间节点 / 末端 dst——须是真实图节点（有出边）才有资格
        当锚点（死节点挖不出下一跳）；按实例频次排序，排除老锚点。"""
        from collections import Counter
        cnt: Counter = Counter()
        for c in partials:
            for inst in (c.evidence.support_instances or [])[:5]:
                if not inst.get("_premise_match"):
                    continue
                tup = inst.get("_motif_tuple") or []
                nodes = [str(r.get("_nbr")) for r in tup[:-1]
                         if r.get("_nbr")]
                if not nodes and inst.get("_dst"):
                    nodes = [str(inst["_dst"])]
                for n in nodes:
                    cnt[n] += 1
        out: List[str] = []
        for name, _ in cnt.most_common():
            if name.lower() in exclude:
                continue
            if not self.store.get_neighbors(name):
                continue
            out.append(name)
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _chain_context_lines(partials: List[RulePrimitive],
                             anchors: List[str], target: str) -> List[str]:
        """链上下文：已证实的前序跳（含死因）+ 新锚点 + 落点 Y。"""
        lines = []
        for c in partials[-3:]:
            reason = (c.evidence.unknown_reason or "supported").split(" (")[0]
            lines.append(f"evidenced hop: {c.premise[:90]} [{reason}]")
        lines.append("NEW ANCHORS (real KG nodes with out-edges; bind "
                     "graph_pattern.source to one): "
                     + ", ".join(f"'{a}'" for a in anchors))
        lines.append(f"TARGET Y (the chain must eventually land here): "
                     f"{target}")
        return lines

    def _drift_ok(self, c: RulePrimitive, anchors: List[str]) -> bool:
        """漂移闸：深挖轮候选的 X 话题词必须与当前锚点有内容词重合
        （链从锚点出发）；防止 LLM 抛开链去回答别的问题。"""
        a_words = set()
        for a in anchors:
            a_words |= set(Verifier._content_words(a.replace("_", " ")))
        if not a_words:
            return True
        c_words = set(Verifier._content_words(c.premise or ""))
        for p in c.x_predicates or []:
            if p.const:
                c_words |= set(Verifier._content_words(str(p.const)))
        return bool(c_words & a_words)

    def _resolve_direction_conflicts(self, candidates: List[RulePrimitive],
                                     verified: List[RulePrimitive]) -> None:
        """同轮对立方向冲突消解：同一 X 的正反方向 p₀ 双双成立，
        说明证据不含可判定的方向信息（双线索文本），两条都降级 UNKNOWN——
        规则集不能自相矛盾（ inconsistent GARs 不得同入答案）。"""
        from graphrag.agq.verifier import _DIRECTION_REL

        by_dir: Dict[tuple, tuple] = {}
        for c in candidates:
            if c.status != CandidateStatus.SUPPORTED:
                continue
            yp = c.y_predicate
            if yp is None or yp.attr != "relationship" or yp.const is None:
                continue
            d = _DIRECTION_REL.get(str(yp.const).lower(), 0)
            if not d:
                continue
            # X 签名：谓词集合相同的两条规则才是"同一问题的对立方向"
            key = tuple(sorted(p.fol() for p in c.x_predicates))
            prev = by_dir.get(key)
            if prev and prev[0] == -d:
                for bad in (prev[1], c):
                    bad.status = CandidateStatus.UNKNOWN
                    bad.evidence.unknown_reason = (
                        "direction conflict: opposite directions both "
                        "evidenced; direction undetermined")
                    if bad in verified:
                        verified.remove(bad)
                    print(f"    [conflict] demoted: {bad.premise[:60]}",
                          flush=True)
                continue
            by_dir.setdefault(key, (d, c))

    def _bind_patterns(self, candidates: List[RulePrimitive], objects: List[str]) -> None:
        """数据绑定：LLM 提出的图模式通常只有关系名，
        这里把源点绑定到 KG 中实际持有该关系的对象节点；
        多个节点都持有该关系时，选匹配边数最多（证据范围最大）的，
        都找不到时退化为第一个可解析节点。"""
        # LLM 自带的 source 也要过 find_node 归一（大小写/空格）——
        # 'AIG' 这种大写名直接匹配会查不到邻居（结构零匹配）；
        # 与 objects 无关，先于 nodes 早退执行
        for c in candidates:
            src_raw = (c.graph_pattern or {}).get("source")
            if src_raw:
                resolved = self.store.find_node(str(src_raw))
                if resolved and resolved != src_raw:
                    c.graph_pattern["source"] = resolved
        nodes = []
        for obj in objects:
            node = self.store.find_node(obj)
            if node and node not in nodes:
                nodes.append(node)
        if not nodes:
            return
        # 每个节点只扫一次邻居，按关系统计证据量
        rel_count = {}
        for node in nodes:
            counts: Dict[str, int] = {}
            for _n, rel, _d in self.store.get_neighbors(node):
                counts[rel] = counts.get(rel, 0) + 1
            rel_count[node] = counts
        for c in candidates:
            if "source" in c.graph_pattern:
                continue
            if "edges" in c.graph_pattern:
                # 多边 motif：解析/绑定第一条边的 src——
                # LLM 给的名字经 find_node 归一（大小写/空格），
                # 缺失或解析失败时按该边关系选证据量最大的节点
                edges = c.graph_pattern["edges"]
                if edges:
                    rel0 = edges[0].get("relationship")
                    src0 = edges[0].get("src")
                    resolved = self.store.find_node(src0) if src0 else None
                    if resolved:
                        edges[0]["src"] = resolved
                    else:
                        bound0 = nodes[0]
                        if rel0:
                            best = max(nodes, key=lambda n: rel_count[n].get(rel0, 0))
                            if rel_count[best].get(rel0, 0) > 0:
                                bound0 = best
                        edges[0]["src"] = bound0
                continue
            rel = c.graph_pattern.get("relationship")
            bound = nodes[0]
            if rel:
                best = max(nodes, key=lambda n: rel_count[n].get(rel, 0))
                if rel_count[best].get(rel, 0) > 0:
                    bound = best
            c.graph_pattern["source"] = bound

    def _topic_grounding(self, gtext: str, target: str,
                         objects: List[str], per_topic: int = 6) -> tuple:
        """实例接地：把子目标的话题（X/驱动、Y/现象、target）映射到锚实体
        邻边里**真实存在的节点名**，供 Ind 引用而非编造。

        返回 (prompt_text, empty_labels)：empty_labels 是零节点命中的话题
        标签（"X/driver"/"Y/phenomenon"/"target"），供无节点路由规则
        fail-fast——这些话题的图模式注定实例为空，不值得烧 Ind→Ver 轮次。"""
        from graphrag.agq.constructor import _split_x_y
        anchors = [self.store.find_node(o) for o in (objects or [])[:3]]
        anchors = [a for a in anchors if a]
        if not anchors:
            return "", []
        x, y = _split_x_y(gtext)
        topics: List[tuple] = [("X/driver", x), ("Y/phenomenon", y)]
        if target and (not y or target.lower() != y.lower()):
            topics.append(("target", target))
        # 锚邻居收集一次（去重）：(name, rel, direction)
        nbrs: List[tuple] = []
        seen = set()
        for a in anchors:
            for name, rel, direction in self.store.get_neighbors(a):
                k = (name, rel, direction)
                if k not in seen:
                    seen.add(k)
                    nbrs.append((name, rel, direction))
        lines = ["GROUNDING — real KG node names around the anchor entity "
                 "(cite these exact names in entity/target ≈ predicates; "
                 "do NOT invent node names). If a topic's real node is "
                 "DIRECTLY connected to the anchor (any via-relation below), "
                 "prefer a SINGLE-EDGE candidate binding t.target ≈ that "
                 "exact node name plus t.chunk_text topic predicates — "
                 "that chunk-carrier shape actually matches; only use 2-hop "
                 "chains when no direct node exists for the topic:"]
        per_topic_matches: List[tuple] = []
        empty_labels: List[str] = []
        for label, phrase in topics:
            words = [w for w in Verifier._content_words(phrase or "")
                     if len(w) >= 4]
            if not words:
                continue
            scored = []
            for name, rel, direction in nbrs:
                low = " ".join(str(name).lower().split())
                hits = sum(1 for w in words if any(
                    re.search(r"\b" + re.escape(v) + r"\b", low)
                    for v in Verifier._word_variants(w)))
                if hits:
                    scored.append((hits, name, rel, direction))
            scored.sort(key=lambda t: (-t[0], t[1]))
            per_topic_matches.append((label, scored))
            if scored:
                show = ", ".join(f"'{n}' [via {r}({d})]"
                                 for _h, n, r, d in scored[:per_topic])
                more = (f" (+{len(scored) - per_topic} more)"
                        if len(scored) > per_topic else "")
                lines.append(f"- {label} {phrase!r}: {show}{more}")
            else:
                empty_labels.append(label)
                lines.append(
                    f"- {label} {phrase!r}: NO graph node matches — do NOT "
                    f"bind entity/target predicates to invented names for "
                    f"it; carry this topic via t.chunk_text predicates "
                    f"(chunk carrier) instead")
        # 联合检查：两话题无共同节点时禁止合并成一个编造的节点名
        for i in range(len(per_topic_matches)):
            for j in range(i + 1, len(per_topic_matches)):
                li, si = per_topic_matches[i]
                lj, sj = per_topic_matches[j]
                if not si or not sj:
                    continue
                joint = ({n for _h, n, _r, _d in si}
                         & {n for _h, n, _r, _d in sj})
                if not joint:
                    lines.append(
                        f"- WARNING: no single node matches both {li} and "
                        f"{lj} topics — never merge them into one invented "
                        f"node name; link them via chunk_text or a real "
                        f"shared node from the lists above")
        text = "\n".join(lines) if len(lines) > 1 else ""
        return text, empty_labels

    def _relation_hints(self, objects: List[str], limit: int = 30) -> List[str]:
        """从问题涉及实体的邻边收集 KG 真实关系词表（Ind 的目标约束）。

        带方向标注："rel(out)" 表示实体作为源点，"rel(in)" 表示作为目标；
        帮助 Ind 选择语义方向正确的关系。"""
        rels = set()
        for obj in objects[:5]:
            node = self.store.find_node(obj)
            if not node:
                continue
            for _name, rel, direction in self.store.get_neighbors(node):
                rels.add(f"{rel}({direction})")
                if len(rels) >= limit:
                    return sorted(rels)
        return sorted(rels)

    def _graph_facts(self, objects: List[str], limit: int = 10) -> List[dict]:
        """图结构检索：以问题中的对象为种子做 1-hop 扩展（骨架实现）。

        与子目标文本无关（种子绑定），在目标循环外取一次，各子目标共享。"""
        seeds = [self.store.find_node(o) for o in objects[:3]]
        seeds = [s for s in seeds if s]
        if not seeds:
            return []
        triplets = self.graph_searcher.expand_from_entities(seeds, depth=1, max_nodes=20)
        return [{"source": "graph", "triplet": t} for t in triplets[:limit]]

    def _entity_facts(self, gtext: str, objects: List[str],
                      limit: int = 8) -> List[dict]:
        """目标文本点名的实体的直接邻边（存在性核验的图证据）。

        通用种子 1-hop（_graph_facts）会被大度节点挤占证据窗口：
        cisco 有 70 条邻边，robbins 的 holds_position 边排不进前 10，
        实测 Cisco 题存在性核验因此漏判。这里按"实体名出现在子目标
        文本里"精确取该节点的邻边，并按与目标文本的内容词重合排序——
        角色词（executive）重合的 holds_position 边排在前面。"""
        low = gtext.lower()
        qwords = set(Verifier._content_words(gtext))
        scored = []
        for o in objects:
            if str(o).lower() not in low:
                continue
            node = self.store.find_node(o)
            if not node:
                continue
            for nbr, rel, direction in self.store.get_neighbors(node):
                if direction == "out":
                    t = {"entity": node, "relationship": rel, "target": nbr}
                else:
                    t = {"entity": nbr, "relationship": rel, "target": node}
                score = len(qwords & set(Verifier._content_words(
                    f"{t['entity']} {rel} {nbr}")))
                scored.append((score, t))
        scored.sort(key=lambda kv: kv[0], reverse=True)
        return [{"source": "graph", "triplet": t} for _s, t in scored[:limit]]

    def _vector_facts(self, query_text: str, limit: int = 5,
                      tickers: Optional[List[str]] = None,
                      context: Optional[List[str]] = None) -> List[dict]:
        """chunk 向量检索（若注入了 retriever）；按子目标文本调用。

        tickers 锁公司（近重复财报里不过滤会被淹）；子目标文本里的
        四位年份作为软偏好（如 "2023 filing" → 2023 优先）。
        context：上游子问题的已验证结论（依赖波次注入）——拼进检索
        查询，让"this growth relates to ..."这类回指能看到上游算出的
        具体数值；年份软偏好仍只取子目标自身的年份（context 里的年份
        是上游绑定，不偏移本题的检索窗口）。"""
        if self.retriever is None:
            return []
        years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", query_text)]
        search_text = query_text
        # 公司名词面缺失时（问句 / "X (2022 filing)" 式短语），向量嵌入落入
        # 跨公司模板区（743 家年报的同类 boilerplate 同语义），ticker 过滤
        # 后归零（实证 0/80）。把 ticker 后缀进查询，语义落回本公司街区
        # （实证关键 chunk 升至第 2 名；前缀式反而劣化，后缀式最佳）。
        if tickers and not any(
                re.search(r"\b" + re.escape(str(t)) + r"\b", query_text,
                          re.IGNORECASE)
                for t in tickers):
            search_text = query_text + " " + " ".join(str(t) for t in tickers)
        if context:
            search_text = (search_text + " | verified context: "
                           + "; ".join(context[:3]))
        try:
            kwargs = {"tickers": tickers} if tickers else {}
            if years:
                kwargs["years"] = sorted(set(years))
            # BGE-M3 编码非线程安全且是 CPU 型：串行化检索调用
            with self._retriever_lock:
                rows = self.retriever(search_text, top_k=limit, **kwargs)
            return [{"source": "vector", "chunk": r} for r in rows[:limit]]
        except Exception as e:
            print(f"  [Ret] vector retrieval failed: {e}", flush=True)
            return []

    def _xy_facts(self, gtext: str, subq_xy: Optional[Dict[str, Any]],
                  tickers: List[str], per_query: int = 3) -> List[dict]:
        """问句式目标的 X/Y 短语检索（门 2 修复）。

        "how did X influence Y" 这类问句词面无实体，向量检索落入跨公司
        模板区（743 家年报的评级模板话同语义，oversample-80 里本公司
        占 0 条，过滤后为空）；而拆出来的 X/Y 是名词短语、带实体、带
        年份，天然是好的检索查询（实证第 2 名命中关键 chunk）。
        非问句目标不启用——其自身文本已是良好查询。"""
        if not subq_xy or not _INTERROGATIVE_GOAL_RE.match(gtext or ""):
            return []
        queries = [str(q) for q in (subq_xy.get("x") or [])[:2]]
        if subq_xy.get("y"):
            queries.append(str(subq_xy["y"]))
        facts: List[dict] = []
        for q in queries:
            # 各短语自带年份（"(2022 filing)"）由 _vector_facts 提取为
            # 软偏好；不带 context——名词短语保持干净，回指词已被
            # Plan 解析进 X/Y 槽位
            facts.extend(self._vector_facts(q, limit=per_query,
                                            tickers=tickers))
        return facts
