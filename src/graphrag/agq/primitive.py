"""分析规则基元（Analysis Rule Primitive）。

规则形式与以下两篇论文的 preliminaries 对齐：

- Fan, Fu, Jin, Lu, Tian. Discovering Association Rules from Big Graphs.
  PVLDB 15(7), 2022. —— GAR：φ = Q[x̄](X → p₀)，X 是谓词合取，p₀ 是单个谓词；
- Deng, Fan, Lu, Luo, Zhu. Deep and Collective Entity Resolution in Parallel.
  ICDE 2022. —— 谓词语法 p ::= t.A = c | t.A = s.B | t.A ≈ s.B（MD）。

我们的 KG 是一个三元组表（边关系）：
    R(triplet_id, entity, entity_type, relationship, target, target_type,
      start_date, end_date, ticker, year, source_file, page_id,
      chunk_id, chunk_text)
元组变量 t, s 遍历 R 的行（每行 = 一条边）；图模式的拓扑边就是
等值连接谓词 t.target = s.entity。

一条分析规则是一个 GAR：
    φ = Q[x̄](X → p₀)
- Q[x̄]：图模式（元组变量 + 连接谓词 + 边标签约束 t.relationship = c）；
- X：前提，属性谓词的合取（t.A = c / t.A ≈ c / t.A = s.B / t.A ≈ s.B / t.A）；
- p₀：结论，单个谓词（方向假设就是 p₀ 里的方向关系常量，
  如 t.relationship = 'negatively_impacts'）。

语义（Fan et al. §2）：赋值 h 把变量映射为 R 的行；h ⊨ X 当且仅当
X 的全部谓词成立；support = |{h ⊨ X ∧ p₀}|（归一化为占匹配域的比例），
confidence = |X ∧ p₀| / |X|。

μ = ⟨g, ϕ, Ω, ν, Π, s⟩（论文 2.5.2）：GAR 只规定"考察什么关系"；
分析算子 ν 及成立条件 validity 规定"如何计算"和"何时能够进入答案"。
"""
import itertools
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from graphrag.agq.types import AnalysisType, CandidateStatus

_id_counter = itertools.count(1)

#: R 的属性表（KG 三元组表 schema；构造提示与谓词求值共用的唯一事实源）
EDGE_ATTRS = (
    "entity", "entity_type", "relationship", "target", "target_type",
    "ticker", "year", "start_date", "end_date", "source_file", "page_id",
    "chunk_id", "chunk_text",
)


# ---- ψ 求值查询的 X 构造（形式合法化）----
#
# Fan et al.（PVLDB 2020 §2 / PVLDB 2024 §2）：GAR 的 X 只能是 Q[x̄] 上
# 谓词的合取——attribute / edge / ML / variable / constant 五种 literal，
# 一段自然语言问句不是合法 X。检索/叙述通道的 ψ 基元（无 p₀ 的求值查询）
# 在此把整段问句降级为 gloss，X 由最小绑定谓词合取给出（ticker/year
# 常量谓词 + chunk_text 话题相似谓词）。这些谓词只参与展示/审计/接地，
# 判定仍走各通道自己的核验（LLM 判定/读值），不经图匹配——与
# controller._metric_x_predicates 对数值查询的处理语义一致。

#: 来源限定语不是前提的一部分（"described in AIG's 2022 filing"）
PROVENANCE_RE = re.compile(
    r"\s*(?:as\s+)?(?:described|disclosed|reported|stated|shown) in .+$",
    re.IGNORECASE)

#: 疑问框架（whether/if/wh-词+助动词）——剥掉后才是断言核心
_WH_FRAME_RE = re.compile(
    r"^\s*(?:whether|if)\s+|^\s*(?:what|how|why|when|where|which|who|whom)"
    r"\s+(?:was|were|is|are|did|does|do|could|would|might|can|should|"
    r"has|have|had)\s+", re.IGNORECASE)

#: 尾巴上的关系从句/补充说明不属于话题锚（"..., which were reported
#: at $35 million after these hedging adjustments"）——话题谓词要最小
_REL_TAIL_RE = re.compile(
    r",?\s+(?:which|that)\s+(?:were|was|is|are|has|have|had)\b.*$"
    r"|,?\s+after\s+.*$", re.IGNORECASE)

_CLAIM_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def declarative_core(text: str) -> str:
    """剥疑问框架/关系从句尾巴/来源限定语，留断言核心（chunk_text
    话题谓词的常量）。

    "whether AIG sold Validus Re in 2023" → "AIG sold Validus Re in 2023"
    """
    s = _WH_FRAME_RE.sub("", (text or "").strip())
    s = _REL_TAIL_RE.sub("", s)
    return PROVENANCE_RE.sub("", s).strip(" .?,")


def claim_x_predicates(gtext: str, tickers: Optional[List[str]] = None,
                       topics: Optional[List[str]] = None,
                       var: str = "t") -> List["Predicate"]:
    """ψ 求值查询的最小 X：ticker/year 常量谓词 + 话题相似谓词的合取。

    年份只在恰好一个不同年份出现时绑定——单行 year 只能取一值，
    跨年叙述（X 侧 2022 / Y 侧 2023）绑两个 year 谓词是形式矛盾。
    """
    preds: List[Predicate] = []
    if tickers:
        preds.append(Predicate("eq_const", var, "ticker",
                               const=str(tickers[0])))
    years = {int(y) for y in _CLAIM_YEAR_RE.findall(gtext or "")}
    if len(years) == 1:
        preds.append(Predicate("eq_const", var, "year", const=years.pop()))
    for topic in topics or []:
        t = str(topic).strip(" .?,")
        if t:
            preds.append(Predicate("sim_const", var, "chunk_text", const=t))
    return preds


def _fmt_const(c: Any) -> str:
    """常量渲染：字符串加引号，数值原样。"""
    return f"'{c}'" if isinstance(c, str) else str(c)


@dataclass
class Predicate:
    """GAR/MD 谓词。

    kind 五种形态：
      eq_const    t.A = c       常量谓词
      eq_var      t.A = s.B     变量谓词（连接/拓扑约束）
      sim_const   t.A ≈ c       相似谓词（对常量的近似匹配，ML 谓词的骨架实现）
      sim_var     t.A ≈ s.B     相似连接谓词
      attr_exists t.A           属性存在谓词
    """

    kind: str
    var: str                       # 元组变量（t, s, t0, t1, ...）
    attr: str                      # R 的属性（见 EDGE_ATTRS）
    const: Any = None              # c（eq_const / sim_const）
    other_var: Optional[str] = None   # s（eq_var / sim_var）
    other_attr: Optional[str] = None  # B（eq_var / sim_var）
    sim: Optional[str] = None      # 相似度量名（token / edit / lexdir / embed）

    def fol(self) -> str:
        a = f"{self.var}.{self.attr}"
        if self.kind == "eq_const":
            return f"{a} = {_fmt_const(self.const)}"
        if self.kind == "eq_var":
            return f"{a} = {self.other_var}.{self.other_attr}"
        if self.kind == "sim_const":
            op = f"≈{self.sim}" if self.sim and self.sim != "token" else "≈"
            return f"{a} {op} {_fmt_const(self.const)}"
        if self.kind == "sim_var":
            op = f"≈{self.sim}" if self.sim else "≈"
            return f"{a} {op} {self.other_var}.{self.other_attr}"
        return a  # attr_exists

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "var": self.var, "attr": self.attr}
        if self.const is not None:
            d["const"] = self.const
        if self.other_var is not None:
            d["other_var"] = self.other_var
            d["other_attr"] = self.other_attr
        if self.sim:
            d["sim"] = self.sim
        return d

    @staticmethod
    def from_dict(raw: Any) -> Optional["Predicate"]:
        """从 JSON 形态构造谓词。

        接受两种输入：
        - 已序列化形态 {"kind", "var", "attr", ...}；
        - LLM 输出形态 {"var", "attr", "op": "="|"≈", "const": c}
          或 {"var", "attr", "op": "="|"≈", "other_var": "s", "other_attr": "B"}；
          无 op 时视为属性存在谓词。
        """
        if not isinstance(raw, dict):
            return None
        var = raw.get("var")
        attr = raw.get("attr")
        if not var or not attr:
            return None
        kind = raw.get("kind")
        if kind not in ("eq_const", "eq_var", "sim_const", "sim_var",
                        "attr_exists"):
            op = str(raw.get("op") or "").strip()
            has_other = raw.get("other_var") is not None
            has_const = raw.get("const") is not None
            if op in ("~", "≈", "sim"):
                kind = "sim_var" if has_other else (
                    "sim_const" if has_const else None)
            elif op in ("=", "==", ""):
                kind = ("eq_var" if has_other else
                        "eq_const" if has_const else "attr_exists")
            else:
                return None
            if kind is None:
                return None
        return Predicate(
            kind=kind, var=str(var), attr=str(attr),
            const=raw.get("const"),
            other_var=(str(raw["other_var"])
                       if raw.get("other_var") is not None else None),
            other_attr=(str(raw["other_attr"])
                        if raw.get("other_attr") is not None else None),
            sim=(str(raw["sim"]) if raw.get("sim") else None),
        )


@dataclass
class EvidenceTrail:
    """Π：证据轨迹（Ver 核查时回填）。"""

    support_instances: List[dict] = field(default_factory=list)  # 支持实例
    counterexamples: List[dict] = field(default_factory=list)    # 明确反例
    unknown_reason: Optional[str] = None                         # 证据未知的原因
    support: float = 0.0        # 支持度 |X ∧ p₀| / |匹配域|
    confidence: float = 0.0     # 置信度 |X ∧ p₀| / |X|
    coverage: float = 0.0       # 证据覆盖度（对象范围匹配比例）
    computed: Optional[dict] = None  # 算子计算值（compare 的 diff/ratio 等）
    repair_note: Optional[str] = None  # Ver 形式修复记录（方向词归位等）

    def to_dict(self) -> dict:
        return {
            "support_instances": self.support_instances,
            "counterexamples": self.counterexamples,
            "unknown_reason": self.unknown_reason,
            "support": self.support,
            "confidence": self.confidence,
            "coverage": self.coverage,
            "computed": self.computed,
            "repair_note": self.repair_note,
        }


@dataclass
class RulePrimitive:
    """分析规则基元 μ = ⟨g, ϕ, Ω, ν, Π, s⟩，ϕ = Q[x̄](X → p₀)。"""

    # g = ⟨qi, Y⟩：问题语境
    query: str                 # 原始问题（或其子目标）
    target: str                # Y：分析目标（NL 摘要）

    # ϕ = Q[x̄](X → p₀)：GAR 骨架
    premise: str               # X 的 NL 摘要（展示兜底/gloss，不参与判定）
    x_predicates: List[Predicate] = field(default_factory=list)   # X：谓词合取
    y_predicate: Optional[Predicate] = None                       # p₀：结论谓词
    variables: List[str] = field(default_factory=lambda: ["t"])   # x̄：元组变量
    graph_pattern: Dict[str, Any] = field(default_factory=dict)  # Q[x̄] 的可执行形态

    # Ω = ⟨O, M, T, C⟩：适用范围
    scope: Dict[str, Any] = field(default_factory=dict)  # objects/metrics/time/constraints

    # ν：分析语义
    operator: str = "aggregate"          # 分析算子名（见 operators.py）
    analysis_type: AnalysisType = AnalysisType.DIAGNOSTIC
    validity: Dict[str, Any] = field(default_factory=dict)  # 成立条件（min_support 等）

    # Π：证据轨迹
    evidence: EvidenceTrail = field(default_factory=EvidenceTrail)

    # s：生命周期状态
    status: CandidateStatus = CandidateStatus.PROPOSED

    # motif（型+例）：核查时由 Ver 回填——本规则在图上的匹配实例集
    motif: Optional["Motif"] = field(default=None, repr=False, compare=False)

    # 管理信息
    id: int = field(default_factory=lambda: next(_id_counter))
    parents: List[int] = field(default_factory=list)  # 由哪些基元扩展而来（推理链）

    def premise_fol(self) -> str:
        """X 的谓词渲染：t.entity ≈ 'hedging' ∧ t.year = 2021。

        无谓词时退化为 NL premise（gloss）——兜底路径；各通道构造点
        应保证 X 非空（claim_x_predicates / _metric_x_predicates），
        问句原文永远不是合法 X。"""
        if self.x_predicates:
            return " ∧ ".join(p.fol() for p in self.x_predicates)
        return self.premise

    def target_fol(self) -> str:
        """p₀ 的谓词渲染；无谓词时返回空串（NL target 走 gloss）。"""
        return self.y_predicate.fol() if self.y_predicate else ""

    def gar_str(self) -> str:
        """形式化渲染，区分两类对象：

        - 规则（泛化性断言，有 p₀）：φ = Q[x̄](X → p₀)，Q 展开为
          连接/标签谓词——要过 support/confidence 两道关；
        - 求值查询（存在性/事实断言，无 p₀）：ψ = Q[x̄](X)，答案是
          满足 X 的赋值 h 本身（读值/读实体/读关系），X 必要且充分。
        """
        x = self.premise_fol()
        vars_ = ", ".join(self.variables)
        q = self._pattern_predicates()
        if self.y_predicate is not None:
            head = f"φ = Q[{vars_}]({x} → {self.y_predicate.fol()})"
        else:
            head = f"ψ = Q[{vars_}]({x}) → answer = h(x̄) (the assignment satisfying X itself)"
        return f"{head}\n    Q[{vars_}] = {q}" if q else head

    def _pattern_predicates(self) -> str:
        """把 graph_pattern 的可执行形态翻译为 Q 的谓词合取（展示用）。

        单边 {source, relationship, target_type} →
            t.entity = 'src' ∧ t.relationship = 'rel' ∧ t.target_type = 'T'
        多边 {edges: [...]} → 每边一个元组变量 t_i，dst_var 连接翻译为
        等值连接谓词 t_i.target = t_j.entity。
        """
        pat = self.graph_pattern or {}
        preds: List[str] = []
        edges = pat.get("edges") or []
        if edges:
            var_of: Dict[str, str] = {}   # dst_var 名 -> 元组变量
            for i, e in enumerate(edges):
                t = f"t{i}"
                if e.get("src"):
                    preds.append(f"{t}.entity = '{e['src']}'")
                elif e.get("src_var") and e["src_var"] in var_of:
                    preds.append(f"{var_of[e['src_var']]}.target = {t}.entity")
                if e.get("relationship"):
                    preds.append(f"{t}.relationship = '{e['relationship']}'")
                if e.get("dst_type"):
                    preds.append(f"{t}.target_type = '{e['dst_type']}'")
                if e.get("dst_var"):
                    var_of[e["dst_var"]] = t
            return " ∧ ".join(preds)
        t = "t"
        if pat.get("source"):
            preds.append(f"{t}.entity = '{pat['source']}'")
        if pat.get("relationship"):
            preds.append(f"{t}.relationship = '{pat['relationship']}'")
        if pat.get("target_type"):
            preds.append(f"{t}.target_type = '{pat['target_type']}'")
        return " ∧ ".join(preds)

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "query": self.query,
            "target": self.target,
            "y_predicate": self.y_predicate.to_dict() if self.y_predicate else None,
            "target_fol": self.target_fol(),
            "premise": self.premise,
            "x_predicates": [p.to_dict() for p in self.x_predicates],
            "premise_fol": self.premise_fol(),
            "gar": self.gar_str(),
            "variables": self.variables,
            "graph_pattern": self.graph_pattern,
            "scope": self.scope,
            "operator": self.operator,
            "analysis_type": self.analysis_type.value,
            "validity": self.validity,
            "evidence": self.evidence.to_dict(),
            "status": self.status.value,
            "parents": self.parents,
        }
        if self.motif is not None:
            # motif 概要进 trace（实例本体已在 evidence.support_instances，
            # 不重复序列化 2000 条匹配）
            d["motif"] = self.motif.summary()
        return d


@dataclass
class Motif:
    """motif = 规则（"型"）+ 匹配实例（"例"），两者绑成一等对象。

    型：(X)-[transfer]->(Y)——规则给出的可解释骨架（graph_pattern +
    X/p₀ 谓词，由 rule 引用承载）；例：张三给李四转账——赋值 h 映射
    出的具体边行记录。型与例绑在一起传递：验证（support/confidence
    的输入）、反馈（样本回填 Ind）、深挖（新锚点从例里抽）、展示
    （前端子图 + 实例列表）消费的是同一个 motif，不再是"规则和
    实例各跑各的"。
    """
    rule: "RulePrimitive"          # 型：规则（图模式 + 谓词约束）
    instances: List[dict]          # 例：匹配实例（截断到 limit 的子集）
    n_total: int = 0               # 匹配总数（截断前的真实规模）
    stats: Dict[str, Any] = field(default_factory=dict)  # per-hop 结构/话题统计

    def summary(self) -> dict:
        """trace/报告用概要（实例列表不内嵌，证据走 evidence 通道）。"""
        return {"n_total": self.n_total,
                "n_instances": len(self.instances),
                "stats": self.stats}
