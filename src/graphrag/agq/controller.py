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
from graphrag.agq.primitive import Predicate, RulePrimitive
from graphrag.agq.synthesizer import Synthesizer
from graphrag.agq.types import CandidateStatus, TypedAnswer
from graphrag.agq.verifier import Verifier
from graphrag.generation.llm_client import LLMClient
from graphrag.kg.store import KGStore
from graphrag.retrieval.graph_search import GraphSearcher

# 子目标文本的 "Sub-question N (kind): " 前缀（LLM 模仿 Plan subquestions
# 结构的产物），分派时统一剥除
_SUBQ_PREFIX_RE = re.compile(
    r"^\s*sub[\s-]*question\s*\d+\s*(?:\([^)]*\))?\s*[:：]\s*", re.IGNORECASE)


_EXIST_PROMPT = """You are verifying a single factual claim against retrieved evidence.

Claim: {claim}

Retrieved evidence:
{facts}

Does any piece of evidence DIRECTLY confirm the claim (the claim may be
paraphrased; indirect/topical relevance does NOT count)?
Answer with ONLY a JSON object:
{{"confirmed": true/false, "fact_index": <1-based index of the confirming evidence, or null>}}"""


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
        int_result = self.planner.understand(query, dataset_context=dataset_context)
        analysis_type = Planner.analysis_type_of(int_result)
        target = int_result.get("target", query)
        if not isinstance(target, str):
            target = json.dumps(target, ensure_ascii=False)
        trace["int"] = int_result
        print(f"[Int] type={analysis_type.value}, target={str(target)[:60]}, "
              f"tickers={int_result.get('tickers')}", flush=True)
        # Y/X 候选显式展示（诊断型必须看清 Y 是什么）
        if int_result.get("y"):
            print(f"[Int] Y（待解释/待查现象）: {str(int_result['y'])[:100]}",
                  flush=True)
        if int_result.get("x_hints"):
            print(f"[Int] X 候选（题干给定驱动因素）: "
                  f"{int_result['x_hints']}", flush=True)

        # ---- Plan ----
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
        # 子问题拆分（Plan 的职责）：X/Y 槽位与依赖关系在此展示
        if len(subs) > 1:
            print(f"[Plan] 复合问题拆分（{len(subs)} 个子问题）:", flush=True)
            for sq in subs:
                dep = sq.get("depends_on") or []
                rel = (f"  ⇐ 依赖 {dep}（上游 Y 作为本题 X）" if dep
                       else "  （独立，可并行）")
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
            print(f"[Plan] 依赖波次: "
                  + " → ".join(f"wave{w}({len(wave_jobs[w])} goals)"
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
        for wi in sorted(wave_jobs):
            wjobs = wave_jobs[wi]
            ctx = list(derived_facts) if (wi > 0 and derived_facts) else None
            if ctx:
                print(f"[Wave {wi}] 注入上游已验证结论 {len(ctx)} 条:", flush=True)
                for f in ctx:
                    print(f"    ⇐ {f[:110]}", flush=True)
            if self.goal_workers > 1 and len(wjobs) > 1:
                with ThreadPoolExecutor(max_workers=min(self.goal_workers,
                                                        len(wjobs))) as ex:
                    wres = list(ex.map(
                        lambda j: self._run_goal(
                            j[0], n_jobs, j[1], target, tickers, objects,
                            _atype_of(j[1]), relation_hints, graph_facts,
                            bindings, context_facts=ctx),
                        wjobs))
            else:
                wres = [self._run_goal(gi, n_jobs, goal, target, tickers, objects,
                                       _atype_of(goal), relation_hints,
                                       graph_facts, bindings, context_facts=ctx)
                        for gi, goal in wjobs]
            results.extend(wres)
            for _g, verified, _f in wres:
                derived_facts.extend(_derived_fact(p) for p in verified)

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

        # ---- Syn ----
        # 全局图邻域上下文：以过程中识别的实体为种子做 query-aware k-hop
        # 扩展（深度 2 + 问题内容词排序），与 verified 结论（推理产出的
        # 知识，一等公民）、各目标的 top-k chunk 一起喂给 Syn——
        # 开放型/关系型子问题的组装材料
        nbr_facts = self._neighborhood_facts(query, objects)
        if nbr_facts:
            print(f"[Ret] graph neighborhood: {len(nbr_facts)} edges "
                  f"(query-aware k-hop)", flush=True)
        trace["graph_context"] = nbr_facts
        answer = self.synthesizer.synthesize(
            query, analysis_type, all_verified, ret_facts,
            graph_context=nbr_facts
        )
        goal_facts = {g["goal"]: g["ret_facts"] for g in trace["goals"]
                      if g.get("ret_facts")}
        # anchor 不是查询目标，不参与按子目标的渲染
        syn_goals = [g for g in goals if g.get("kind") != "anchor"]
        text = self.synthesizer.render_text(query, answer, goals=syn_goals,
                                            goal_facts=goal_facts,
                                            graph_context=nbr_facts)
        trace["answer"] = answer.to_dict()
        trace["answer_text"] = text
        trace["elapsed"] = time.time() - t0
        print(f"[Syn] confidence={answer.confidence.value}, "
              f"{len(all_verified)} verified, {trace['elapsed']:.1f}s")
        return trace

    def _run_goal(self, gi: int, n_goals: int, goal: Dict[str, Any],
                  target: str, tickers: List[str], objects: List[str],
                  analysis_type, relation_hints: List[str],
                  graph_facts: List[dict],
                  bindings: Optional[Dict[str, Any]] = None,
                  context_facts: Optional[List[str]] = None) -> tuple:
        """单个子目标的分派执行（线程内运行，只用局部状态）。

        返回 (gtrace, verified_prims, ret_facts)；
        跨子目标的事实去重由调用方合并时做。
        context_facts：上游子问题的已验证结论（依赖波次注入）——
        Ret 用它增强检索查询，Ind 把它当作已知 X 侧 ground truth。"""
        # LLM 有时给子目标文本加 "Sub-question 2 (numeric_lookup): " 前缀
        # （模仿 Plan 的 subquestions 结构）——剥掉，否则前缀词会污染
        # premise 语境词表（'sub-question'/'numeric'/'lookup' 被当成区分词）
        gtext = _SUBQ_PREFIX_RE.sub("", str(goal.get("goal", ""))).strip()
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
        gtrace: Dict[str, Any] = {"goal": gtext, "type": gtype, "kind": gkind,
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
            print(f"  [{tag}{prim.status.value}] {prim.premise[:60]}", flush=True)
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
                _collect(self._vector_facts(gtext, tickers=tickers))
                fb = self._verify_existence(gtext, target, gtrace["ret_facts"],
                                            analysis_type)
                _check(fb, tag="fallback→")
        elif gkind in ("numeric_lookup", "comparison"):
            prim = self._metric_primitive(goal, gtext, target, tickers,
                                          analysis_type)
            if bindings and bindings.get("values"):
                prim.scope["anchor_values"] = bindings["values"]
            _check(self._verify_one(prim))
        elif gkind == "association" and gscope == "general":
            v, rounds = self._run_ind_loop(
                gtext, target, analysis_type, relation_hints, tickers, objects,
                context_facts=context_facts)
            verified.extend(v)
            gtrace["rounds"] = rounds
        else:
            # 存在性关联：Ret 检索 + 存在性核验（一条直接确认的记录即成立）
            _collect(self._vector_facts(gtext, tickers=tickers,
                                        context=context_facts) + graph_facts)
            print(f"  [Ret] {len(gtrace['ret_facts'])} facts", flush=True)
            _check(self._verify_existence(gtext, target, gtrace["ret_facts"],
                                          analysis_type))
        return gtrace, verified, facts_out

    def _verify_one(self, prim: RulePrimitive) -> RulePrimitive:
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
                          analysis_type) -> RulePrimitive:
        """存在性核验：检索事实中是否有一条直接确认该单点事实断言。

        存在性断言（"Robbins 是 Cisco 的 CEO"）一条匹配记录即成立，
        不走 Ind、不算 support/confidence；无直接确认时保持 UNKNOWN
        （KG 不完备，未命中不等于反例）。"""
        prim = RulePrimitive(query=gtext, target=target, premise=gtext,
                             operator="retrieve", analysis_type=analysis_type)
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
                rendered.append(f'[{len(rendered) + 1}] "{str(txt)[:300]}" ({loc})')
                quote_facts.append({"chunk_text": str(txt)[:400],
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
            resp = self.llm.chat([{"role": "user", "content": prompt}])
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
                      context_facts: Optional[List[str]] = None) -> tuple:
        """Ind→Ver 迭代（单个子目标）：构造—核查—反馈修正，预算内终止。

        context_facts：上游子问题的已验证结论（depends_on 波次注入），
        透传给 Ind 作为已知 X 侧事实。"""
        verified: List[RulePrimitive] = []
        feedback: List[Dict[str, Any]] = []
        parents: List[int] = []
        rounds_trace: List[Dict[str, Any]] = []
        motif_menu = (self.graph_meta.motif_menu()
                      if self.graph_meta is not None else None)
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
                context_facts=context_facts,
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
                self.verifier.verify(c)
                print(f"    [{c.status.value}] {c.premise[:60]}", flush=True)
                if c.status == CandidateStatus.SUPPORTED:
                    verified.append(c)
                hint = self.verifier.revision_hint(c)
                if hint:
                    feedback.append({"premise": c.premise, "status": c.status.value,
                                     "hint": hint})

            self._resolve_direction_conflicts(candidates, verified)

            parents = [c.id for c in candidates]
            rounds_trace.append({
                "round": round_i,
                "candidates": [c.to_dict() for c in candidates],
            })

            # 终止条件：有已验证结论且无待修正方向，或反馈为空
            if verified and not feedback:
                break
        return verified, rounds_trace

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

    def _neighborhood_facts(self, query: str, objects: List[str],
                            depth: int = 2, top_k: int = 12) -> List[dict]:
        """query-aware k-hop 图邻域（Syn 的组装材料）。

        与 _graph_facts 的区别：深度 2、按边（端点+关系+chunk_text）与
        问题的内容词重合排序取 top-k，只保留有重合的边——
        种子绑定 1-hop 的散装噪声（supply→receivable 之流）不进 Syn。"""
        seeds = []
        for o in objects[:6]:
            node = self.store.find_node(o)
            if node and node not in seeds:
                seeds.append(node)
        if not seeds:
            return []
        triplets = self.graph_searcher.expand_from_entities(
            seeds, depth=depth, max_nodes=300)
        qwords = set(Verifier._content_words(query))
        seen = set()
        scored = []
        for t in triplets:
            key = (t.get("entity"), t.get("relation"), t.get("target"))
            if key in seen:
                continue
            seen.add(key)
            meta = t.get("metadata") or {}
            text = (f"{t.get('entity')} {t.get('relation')} {t.get('target')} "
                    f"{meta.get('chunk_text') or ''}")
            score = len(qwords & set(Verifier._content_words(text)))
            scored.append((score, t))
        scored.sort(key=lambda kv: kv[0], reverse=True)
        return [{"source": "graph", "triplet": t}
                for s, t in scored[:top_k] if s > 0]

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
        if context:
            search_text = (query_text + " | verified context: "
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
