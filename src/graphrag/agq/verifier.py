"""图上核查（Ver）：把规则基元编译为图查询 + 分析算子，三值判定。

对应论文 2.5.3：
- 子图匹配找到满足图模式的实例；
- KG 不完备时区分 支持 / 明确反例 / 证据未知 三值判定；
- 结合支持度、置信度、证据覆盖度及类型特定成立条件确定候选状态与可信等级；
- 从反例分布提取修正约束（增加条件 / 划分群体 / 调整时间范围 / 终止分支）。
"""
import json
import math
import re
from typing import Any, Dict, List, Optional

from graphrag.agq.operators import get_operator
from graphrag.agq.primitive import Motif, Predicate, RulePrimitive
from graphrag.agq.types import CandidateStatus, Confidence
from graphrag.kg.store import KGStore

# 打标时忽略的停用词（词法级，保持骨架透明可审计）
_STOPWORDS = {
    "what", "which", "when", "where", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "between", "among", "into", "onto", "upon", "over", "under", "after",
    "before", "during", "their", "there", "here", "have", "has", "had",
    "been", "was", "were", "are", "is", "be", "by", "of", "in", "on", "at",
    "to", "or", "but", "if", "than", "then", "so", "such", "did", "does",
    "do", "done", "its", "it", "as", "due", "not", "no", "an",
    "change", "changed", "changes",  # 目标里太泛的词，单靠它命中没有意义
}

# 证据语境守卫的通用词（不构成"区分性语境"）
_CONTEXT_STOP = {
    "recognized", "recorded", "reported", "disclosed", "total", "amount",
    "value", "year", "years", "company", "filing", "filings", "percentage",
    "percent", "increase", "increased", "decrease", "decreased", "impact",
    "impacted", "influence", "influenced", "related", "resulting", "net",
}

# 方向关系常量表：结论谓词 p₀ = t.relationship = c 中 c 的方向语义。
# 对立方向假设（同 X，p₀ 分别取负向/正向关系）要能被杀掉：
# 行的 relationship 与 c 相等 → 直接命中；否则回退 chunk_text 的
# 同向表层线索；只出现反向线索 → 记 _contradicts
# （词法级反例，启用 REFUTED 路径；NLI 级判定留作后续升级）。
_DIRECTION_REL = {
    "negatively_impacts": -1, "decrease": -1, "reduces": -1,
    "impairs": -1, "declines": -1, "lowers": -1,
    "increase": 1, "increases": 1, "positively_impacts": 1,
    "improves": 1, "raises": 1, "grows": 1,
}
_DIRECTION_CUES = {
    -1: {"reduce", "reduced", "reduction", "decrease", "decreased", "decline",
         "declined", "lower", "loss", "losses", "offset", "mitigate",
         "mitigated", "down", "drop", "dropped", "negative", "adverse",
         "impairment", "impair"},
    1: {"increase", "increased", "rise", "rose", "higher", "growth", "gain",
        "gains", "up", "improve", "improved", "positive", "benefit", "boost",
        "boosted"},
}

DISAMBIG_PROMPT = """You are disambiguating financial metric values extracted from filings.

Premise to verify: "{premise}"
Metric: "{keywords}" — {ticker}, year {year}

The metric name matched several DIFFERENT value clusters in the filings
(different tables/contexts share the same row label). Two source lines
are shown per cluster.

{clusters}

Which cluster's source lines describe the SAME thing the premise is about
(same business event / award type / segment / subject)?
Respond with ONLY the cluster number, or -1 if none match."""


def _anchor_window(text: str, words: List[str], width: int,
                   lead: int = 60) -> str:
    """关键词锚定窗口（替代头截断的证据摘录）。

    filing chunk 常达数千字符，决定性内容常在文中部（实测：评级触发
    条款排在评级刻度表之后 1000+ 字符）；头截断让下游 LLM 永远只看到
    开头，答非所证。选"锚词覆盖最多"的窗口（平局取靠前）；命中点距
    窗左缘 lead 字符以内，窗口再被下游截到 ~200 字时关键词仍在窗内。
    无命中退回头截断。"""
    body = " ".join(str(text).split())
    low = body.lower()
    hits: List[tuple] = []
    for w in words:
        wl = str(w).lower().strip()
        if len(wl) < 3:
            continue
        start = 0
        while True:
            i = low.find(wl, start)
            if i < 0 or len(hits) > 400:
                break
            hits.append((i, wl))
            start = i + len(wl)
    if not hits:
        return body[:width]
    best_start, best_score = 0, -1
    for pos, _ in hits:
        s = max(0, pos - lead)
        score = len({w for p, w in hits if s <= p < s + width})
        if score > best_score:
            best_start, best_score = s, score
    if best_start > 0:
        # 对齐词边界，避免半截单词开头的摘录
        sp = body.find(" ", best_start, best_start + 30)
        if 0 < sp:
            best_start = sp + 1
    return body[best_start:best_start + width]


# 证据语义审计（第三道关）：词法打标只数词不读意——泛风险段同时撞中
# 前提词与目标词即被误判"成立"（实测：'评级要求→影响资产出售'的引证
# 是分红/气候段）。SUPPORTED 规则的 top 证据由 LLM 复核是否真表达了
# 断言；明确判否才降级 UNKNOWN（审计器不可用/故障不拦截）。
_AUDIT_PROMPT = """You are auditing whether quoted evidence actually EXPRESSES a claimed rule.

Claimed rule: {premise}
Target: {target}

Top evidence instances cited for this rule:
{passages}

Rules:
- expressed=true ONLY if at least one passage actually states (or clearly
  paraphrases) the claimed relation between premise and target.
- A passage that merely contains some of the same words but talks about
  something else does NOT count. Generic risk-factor boilerplate that does
  not assert the claimed relation does NOT count.
Answer with ONLY a JSON object:
{{"expressed": true/false, "reason": "<short explanation>"}}"""


class Verifier:
    """在 KG 上核查分析规则基元。

    metric_store（可选）：指标表查询接口；注入后 compare 类候选
    走结构化数值核查（论文中"分析算子规定如何计算"的数值来源）。
    action_builder（可选）：ActionSetBuilder；注入后 prescribe 类候选
    走历史面板效应估计（处方型行动集搜索）。
    llm（可选）：多簇消歧的选簇模型；不注入则多簇一律计数投票。"""

    def __init__(self, store: KGStore, debug: bool = False,
                 metric_store: Optional[Any] = None,
                 graph_meta: Optional[Any] = None,
                 llm: Optional[Any] = None,
                 action_builder: Optional[Any] = None,
                 formulas: Optional[Any] = None) -> None:
        self.store = store
        self.debug = debug
        self.metric_store = metric_store
        self.graph_meta = graph_meta
        self.llm = llm
        self.action_builder = action_builder
        self.formulas = formulas

    # ---- 话题谓词下推（修匹配域稀释：先任意截断后打标的顺序缺陷）----

    def _pushdown_preds(self, primitive: RulePrimitive,
                        var: str) -> List[Any]:
        """挑出可下推到匹配阶段的谓词（指定元组变量）：
        sim_const（chunk_text/target/entity——子串包含，微秒级）与
        eq_const(year/ticker——精确过滤）。方向/类型/连接谓词不下推。"""
        out = []
        want = {var.lower()}
        if var.lower() == "t":
            want.add("t0")  # 单边规则的变量可能是 t 或 t0
        for p in primitive.x_predicates or []:
            if str(p.var).lower() not in want:
                continue
            if p.kind == "sim_const" and p.attr in ("chunk_text", "target",
                                                    "entity"):
                out.append(p)
            elif p.kind == "eq_const" and p.attr in ("year", "ticker"):
                out.append(p)
        return out

    @staticmethod
    def _word_variants(w: str) -> List[str]:
        """词形变体（召回用，带词边界）：rating→ratings，agency→agencies，
        避免子串匹配把 'rating' 吃进 'operating/generating'。"""
        vs = {w, w + "s", w + "es"}
        if w.endswith("y") and len(w) > 3:
            vs.add(w[:-1] + "ies")
        if w.endswith("s") and len(w) > 3:
            vs.add(w[:-1])
        return sorted(vs)

    def _passes_pushdown(self, record: dict, preds: List[Any]) -> bool:
        """召回优先的廉价预过滤（宁宽勿严，精细判定由打标阶段兜底）：
        - sim_const：常量的内容词**任一**变体带词边界命中即过
          （变体容忍单复数，词边界防 'rating'⊂'operating' 类误命中；
          多谓词合取保证精度）；
        - eq_const(year/ticker)：行值存在且不符才滤掉，缺失放行。"""
        for p in preds:
            if p.kind == "sim_const":
                v = self._row_value(record, p.attr)
                body = self._norm(v)
                if not body:
                    return False
                words = self._content_words(str(p.const))
                hit = False
                for w in words:
                    if any(re.search(r"\b" + re.escape(wv) + r"\b", body)
                           for wv in self._word_variants(w)):
                        hit = True
                        break
                if words and not hit:
                    return False
            else:  # eq_const year/ticker
                v = self._row_value(record, p.attr)
                if v is None:
                    continue
                sv = str(v)
                if sv.endswith(".0"):
                    sv = sv[:-2]
                if p.attr == "year":
                    if not (sv == str(p.const) or sv.startswith(str(p.const))):
                        return False
                elif self._norm(v) != self._norm(p.const):
                    return False
        return True

    def match_motif(self, primitive: RulePrimitive,
                    limit: int = 2000, edge_cap: int = 300) -> Motif:
        """motif（多变量图模式）连接匹配 → Motif（型+例一等对象）。

        graph_pattern.edges 为 1-2 条边的路径模式：
            [{"src": <实体名>, "relationship": r1, "dst_var": "x", "dst_type": T?},
             {"src_var": "x", "relationship": r2, "dst_type": T?} ...]
        第一条边从具体实体出发（controller 已绑定 src），后续边从
        src_var 引用的上一跳邻居继续。dst_var 把邻居节点绑定为变量。

        返回 Motif：规则引用（primitive）+ 扁平化实例（每例把路径上
        各边的 chunk_text 拼接，|| 分隔）+ 匹配总数 + per-hop 统计。
        edge_cap 限制每条边的每节点扩展数，防止高扇出爆炸。
        """
        edges = primitive.graph_pattern.get("edges") or []
        if not edges:
            return Motif(rule=primitive, instances=[], n_total=0,
                         stats={"structural": 0, "topic_pass": 0, "hops": []})

        first = edges[0]
        srcs = [first["src"]] if first.get("src") else first.get("sources", [])
        instances = []
        n_first = 0
        # per-hop 匹配统计：聚合值（兼容调用方）+ 逐跳明细 hops
        # （死因定位：死在哪一跳、结构死还是话题死——聚合值分不清
        # "中间节点无出边"和"有出边但无目标话题"两种死法）
        hop_stats = [{"structural": 0, "topic_pass": 0} for _ in edges]
        stats = {"structural": 0, "topic_pass": 0, "hops": hop_stats}
        # 话题谓词下推：边 i 的谓词变量是 t{i}（_pattern_predicates 的约定），
        # 扩展每条边时即过滤，cap 只作用于话题相关子集
        first_preds = self._pushdown_preds(primitive, "t0")
        for src in srcs:
            for rec in self._edge_records(src, first, edge_cap, first_preds,
                                          hop_stats[0]):
                n_first += 1
                inst = {"_tuple": [rec]}
                if first.get("dst_var"):
                    inst[first["dst_var"]] = rec["_nbr"]
                instances.append(inst)

        for j, edge in enumerate(edges[1:], 1):
            preds_j = self._pushdown_preds(primitive, f"t{j}")
            joined = []
            for inst in instances:
                src_name = inst.get(edge.get("src_var"))
                if not src_name:
                    continue
                for rec in self._edge_records(src_name, edge, edge_cap,
                                              preds_j, hop_stats[j]):
                    ni = dict(inst)
                    ni["_tuple"] = inst["_tuple"] + [rec]
                    if edge.get("dst_var"):
                        ni[edge["dst_var"]] = rec["_nbr"]
                    joined.append(ni)
            instances = joined
            if not instances:
                break

        stats["structural"] = sum(h["structural"] for h in hop_stats)
        stats["topic_pass"] = sum(h["topic_pass"] for h in hop_stats)
        n_total = len(instances)
        flats = [self._flatten_motif(inst, edges) for inst in instances[:limit]]
        return Motif(rule=primitive, instances=flats, n_total=n_total,
                     stats=stats)

    def _edge_records(self, src: str, spec: Dict[str, Any],
                      cap: int, preds: Optional[List[Any]] = None,
                      stats: Optional[Dict[str, int]] = None) -> List[dict]:
        """单条 motif 边的邻居扩展：关系过滤 + dst_type 软过滤 +
        话题谓词下推（preds，在 cap 计数前应用）。

        stats：匹配统计（structural=过了结构过滤的边数，topic_pass=过了
        话题下推的边数），用于区分"结构没有"与"话题没有"两种零匹配。"""
        rel_filter = spec.get("relationship")
        dst_type = spec.get("dst_type")
        records = []
        for nbr_name, rel, direction in self.store.get_neighbors(src):
            if rel_filter and rel != rel_filter:
                continue
            if direction == "in":
                edge = self.store.get_edge_metadata(nbr_name, src,
                                                    relation=rel) or {}
                real_src, real_dst = nbr_name, src
            else:
                edge = self.store.get_edge_metadata(src, nbr_name,
                                                    relation=rel) or {}
                real_src, real_dst = src, nbr_name
            if dst_type:
                tt = edge.get("target_type")
                if tt is not None and tt != dst_type:
                    continue
            if stats is not None:
                stats["structural"] += 1
            record = dict(edge)
            record["relationship"] = rel
            record["_src"] = real_src
            record["_dst"] = real_dst
            record["_nbr"] = nbr_name
            record["_direction"] = direction
            if preds and not self._passes_pushdown(record, preds):
                continue
            if stats is not None:
                stats["topic_pass"] += 1
            records.append(record)
            if len(records) >= cap:
                break
        return records

    @staticmethod
    def _flatten_motif(inst: dict, edges: List[dict]) -> dict:
        """把路径实例拍平成单边形状：文本拼接供打标，首边出处供引文。"""
        tuple_recs = inst["_tuple"]
        texts = [str(r.get("chunk_text") or "") for r in tuple_recs]
        flat = {
            "relationship": "+".join(str(e.get("relationship")) for e in edges),
            "target": tuple_recs[-1].get("_nbr"),
            "chunk_text": " || ".join(t for t in texts if t),
            "source_file": tuple_recs[0].get("source_file"),
            "page_id": tuple_recs[0].get("page_id"),
            "_src": tuple_recs[0].get("_src"),
            "_dst": tuple_recs[-1].get("_dst"),
            "_motif_tuple": tuple_recs,
        }
        return flat

    def match_instances(self, primitive: RulePrimitive,
                        limit: int = 2000) -> Motif:
        """图模式匹配（单边）：按 graph_pattern 中的关系找实例边 → Motif。

        当前骨架支持单关系路径模式：
            {"source": <实体名或 None>, "relationship": <关系名>, "target_type": <可选>}
        与 match_motif 同返回 Motif（型+例）；实例列表截断到 limit，
        n_total 是话题相关总体（用于证据覆盖度 coverage 估计）。
        """
        pattern = primitive.graph_pattern
        if not pattern:
            return Motif(rule=primitive, instances=[], n_total=0,
                         stats={"structural": 0, "topic_pass": 0})

        instances = []
        total = 0
        source = pattern.get("source")
        relationship = pattern.get("relationship")
        target_type = pattern.get("target_type")

        pd_preds = self._pushdown_preds(primitive, "t")
        stats = {"structural": 0, "topic_pass": 0}
        candidates = [source] if source else self._find_sources_by_pattern(pattern)
        for src in candidates:
            # get_neighbors 返回 (名称, 关系, 方向) 三元组，方向为 out/in
            for nbr_name, rel, direction in self.store.get_neighbors(src):
                if relationship and rel != relationship:
                    continue
                # 快路径：无类型过滤、无话题下推且实例已满时，只计数不查元数据
                if not target_type and not pd_preds and len(instances) >= limit:
                    total += 1
                    stats["structural"] += 1
                    stats["topic_pass"] += 1
                    continue
                # 元数据按真实边方向查询：入边的实际端点是 (nbr -> src)
                if direction == "in":
                    edge = self.store.get_edge_metadata(nbr_name, src,
                                                        relation=rel) or {}
                    real_src, real_dst = nbr_name, src
                else:
                    edge = self.store.get_edge_metadata(src, nbr_name,
                                                        relation=rel) or {}
                    real_src, real_dst = src, nbr_name
                # target_type 过滤（schema 先验缩窄证据范围）。
                # 软过滤：边缺类型元数据（None）时保留——当前图 pickle 未回填
                # target_type，硬过滤会把 motif 菜单引导的候选全部误杀
                if target_type:
                    tt = edge.get("target_type")
                    if tt is not None and tt != target_type:
                        continue
                stats["structural"] += 1
                record = dict(edge)
                record["relationship"] = rel
                record["_src"] = real_src
                record["_dst"] = real_dst
                record["_direction"] = direction
                # 话题谓词下推：先过滤再计数——total 是话题相关总体
                # （matched=0 从此是诚实的"图里没有"），cap 只截相关子集
                if pd_preds and not self._passes_pushdown(record, pd_preds):
                    continue
                stats["topic_pass"] += 1
                total += 1
                if len(instances) >= limit:
                    continue
                instances.append(record)
        return Motif(rule=primitive, instances=instances, n_total=total,
                     stats=stats)

    def _find_sources_by_pattern(self, pattern: Dict[str, Any]) -> List[str]:
        """按实体类型找候选源点（骨架：当前仅支持显式 source 列表）。"""
        return pattern.get("sources", [])

    def _instance_text(self, inst: dict) -> str:
        """实例可检索文本：关系 + 目标点名 + chunk 原文。"""
        parts = [
            str(inst.get("relationship") or ""),
            str(inst.get("target") or ""),
            str(inst.get("chunk_text") or ""),
        ]
        return " ".join(parts).lower()

    @staticmethod
    def _content_words(text: str) -> List[str]:
        """提取内容词：长度≥3 的词、含数字的词（年份）、大写缩写（如 AI）。"""
        words = []
        for tok in re.findall(r"[A-Za-z0-9%$.'-]+", text):
            low = tok.lower().strip(".'-")
            if not low or low in _STOPWORDS:
                continue
            if any(ch.isdigit() for ch in low) or len(low) >= 3 or tok.isupper():
                words.append(low)
        # 去重保持顺序
        return list(dict.fromkeys(words))

    def _tag_instances(self, instances: List[dict], premise: str, target: str,
                       predicates: Optional[List[Any]] = None,
                       y_predicate: Optional[Any] = None) -> None:
        """前提/目标打标：先整句词袋兜底，再按谓词合取覆盖。

        有谓词的一侧按**合取语义**打标（Fan et al. §2：h ⊨ X 当且仅当
        X 的全部谓词成立；>3 个谓词容 1 个失手，防 OCR 噪声）。
        无谓词时退回整句内容词重合：命中数 ≥ max(2, ceil(0.5 * 词数))。
        命中明细写入 _premise/_target_pred_detail 供证据审计。
        这是骨架级的透明近似，相似谓词 ≈ 目前用词法重合求值，
        后续可换成嵌入相似度或 LLM/NLI 判定（接口不变）。
        """
        for tag, text in (("_premise", premise), ("_target", target)):
            words = self._content_words(text)
            need = min(len(words), max(2, math.ceil(0.5 * len(words)))) if words else 0
            for inst in instances:
                body = self._instance_text(inst)
                hits = [w for w in words
                        if re.search(r"\b" + re.escape(w) + r"\b", body)]
                inst[f"{tag}_match"] = bool(need) and len(hits) >= need
                inst[f"{tag}_hits"] = hits
        if predicates:
            self._tag_side_predicates(instances, "_premise", predicates)
        if y_predicate is not None:
            self._tag_side_predicates(instances, "_target", [y_predicate])

    # ---- 谓词求值（h ⊨ p）----

    # 属性回退：边记录的端点名存在 _src/_dst/_nbr 而不是 entity/target 键
    _ATTR_FALLBACK = {"entity": ("_src",), "target": ("_dst", "_nbr")}

    @staticmethod
    def _norm(v: Any) -> str:
        return re.sub(r"\s+", " ", str(v or "").strip().lower())

    def _row_of(self, inst: dict, var: Any) -> dict:
        """解析元组变量到实例的边行：t/t0 -> tuple[0]，s/t1 -> tuple[1]。

        单边实例自身即边行；多边 motif 实例的 _motif_tuple 按位置取。"""
        tpl = inst.get("_motif_tuple")
        if not tpl:
            return inst
        v = str(var or "t").lower()
        idx = 0
        if v in ("s", "t1", "u1"):
            idx = 1
        elif v.startswith("t") and v[1:].isdigit():
            idx = int(v[1:])
        return tpl[min(idx, len(tpl) - 1)]

    def _row_value(self, row: dict, attr: str) -> Any:
        v = row.get(attr)
        if v is None:
            for alt in self._ATTR_FALLBACK.get(attr, ()):
                if row.get(alt) is not None:
                    return row[alt]
        return v

    def _eval_direction(self, inst: dict, row: dict,
                        rel_const: str) -> tuple:
        """方向关系谓词求值：t.relationship = 'negatively_impacts'。

        KG 关系等值直接命中；关系中性时回退 chunk_text 词法方向线索；
        仅反向线索记反例（contradicts=True）。"""
        direction = _DIRECTION_REL[rel_const]
        rel = self._norm(row.get("relationship"))
        if rel == rel_const:
            return True, [rel_const], False
        body = self._instance_text(inst)
        body_words = set(re.findall(r"[a-z]+", body))
        dir_hits = sorted(_DIRECTION_CUES[direction] & body_words)
        opp_hits = sorted(_DIRECTION_CUES[-direction] & body_words)
        if dir_hits:
            return True, dir_hits, False
        return False, [], bool(opp_hits)

    def _eval_eq_const(self, inst: dict, row: dict, attr: str,
                       const: Any) -> tuple:
        """常量谓词 t.A = c：年份/页码数值等值，ticker/关系/类型归一等值，
        实体/目标名归一包含；行值缺失时年份回退文本词搜。"""
        s = str(const)
        v = self._row_value(row, attr)
        if attr in ("year", "start_date", "end_date", "page_id"):
            if v is not None:
                sv = str(v)
                if sv.endswith(".0"):
                    sv = sv[:-2]
                if sv == s or sv.startswith(s):
                    return True, [s]
            body = self._instance_text(inst)
            if re.search(r"\b" + re.escape(s) + r"\b", body):
                return True, [s]
            return False, []
        vn, cn = self._norm(v), self._norm(const)
        if not cn:
            return False, []
        if attr in ("ticker", "relationship", "entity_type", "target_type"):
            return (bool(vn) and vn == cn), [cn] if vn == cn else []
        ok = bool(vn) and (vn == cn or cn in vn or vn in cn)
        return ok, [cn] if ok else []

    def _eval_sim_const(self, row: dict, attr: str, const: Any) -> tuple:
        """相似谓词 t.A ≈ c：常量内容词对行属性文本的词法重合
        （≈ 的骨架实现：token 度量；embed/NLI 级留作升级位）。"""
        words = self._content_words(str(const))
        if not words:
            return False, []
        v = self._row_value(row, attr)
        body = self._norm(v) if v is not None else ""
        if attr == "chunk_text":
            body = self._norm(row.get("chunk_text"))
        hits = [w for w in words
                if re.search(r"\b" + re.escape(w) + r"\b", body)]
        need = min(len(words), max(2, math.ceil(0.5 * len(words))))
        return len(hits) >= need, hits

    def _eval_pred(self, inst: dict, pred: Any) -> tuple:
        """单谓词求值 h ⊨ p。返回 (matched, hits, contradicts)。"""
        row = self._row_of(inst, pred.var)
        if pred.kind == "attr_exists":
            return self._row_value(row, pred.attr) is not None, [], False
        if pred.kind == "eq_var":
            other = self._row_of(inst, pred.other_var)
            a = self._norm(self._row_value(row, pred.attr))
            b = self._norm(self._row_value(other, pred.other_attr or ""))
            ok = bool(a) and a == b
            return ok, [a] if ok else [], False
        if pred.kind == "sim_var":
            other = self._row_of(inst, pred.other_var)
            aw = set(self._content_words(
                str(self._row_value(row, pred.attr) or "")))
            bw = set(self._content_words(
                str(self._row_value(other, pred.other_attr or "") or "")))
            hits = sorted(aw & bw)
            need = min(len(aw), max(1, math.ceil(0.5 * len(aw)))) if aw else 0
            return bool(need) and len(hits) >= need, hits, False
        # eq_const / sim_const；方向关系常量走方向求值
        if (pred.kind == "eq_const" and pred.attr == "relationship"
                and self._norm(pred.const) in _DIRECTION_REL):
            return self._eval_direction(inst, row, self._norm(pred.const))
        if pred.kind == "eq_const":
            ok, hits = self._eval_eq_const(inst, row, pred.attr, pred.const)
            return ok, hits, False
        ok, hits = self._eval_sim_const(row, pred.attr, pred.const)
        return ok, hits, False

    def _tag_side_predicates(self, instances: List[dict], tag: str,
                             predicates: List[Any]) -> None:
        """单侧（X 或 p₀）的谓词合取打标，覆盖整句词袋结果。

        h ⊨ X 当且仅当全部谓词成立（>3 个谓词容 1 失手）；
        p₀ 方向谓词只命中反向线索的实例记 _contradicts（词法级反例，
        供 REFUTED 判定）。"""
        for inst in instances:
            detail = []
            n_matched = 0
            all_hits: List[str] = []
            contradicts = False
            for pred in predicates:
                ok, hits, contra = self._eval_pred(inst, pred)
                n_matched += ok
                all_hits.extend(hits)
                contradicts = contradicts or contra
                detail.append({"predicate": pred.fol(), "matched": ok,
                               "hits": hits})
            n = len(predicates)
            allowed_miss = 1 if n > 3 else 0
            inst[f"{tag}_match"] = n_matched >= n - allowed_miss
            inst[f"{tag}_hits"] = list(dict.fromkeys(all_hits))
            inst[f"{tag}_pred_detail"] = detail
            # 反例的语义（Fan et al. §2）：h ⊨ X 且 h ⊭ p₀（显式矛盾）。
            # 不满足 X 的实例不在规则总体内，其反向线索不构成反例
            if contradicts and tag == "_target" and inst.get("_premise_match"):
                inst["_contradicts"] = True

    def verify(self, primitive: RulePrimitive) -> RulePrimitive:
        """核查单个基元：匹配 → 打标 → 计算 → 判定 → 回填证据与状态。

        compare/contribute 且带 metric_keywords 的候选走指标表数值核查，
        prescribe 候选走行动集效应估计，其余走图模式匹配 + 词法打标。"""
        if primitive.operator == "prescribe":
            return self._verify_prescribe(primitive)
        if primitive.operator == "forecast":
            return self._verify_predict(primitive)
        if primitive.operator == "fact_lookup":
            return self._verify_fact(primitive)
        if (primitive.operator in ("compare", "contribute")
                and primitive.scope.get("metric_keywords")):
            return self._verify_metric(primitive)
        return self._verify_graph(primitive)

    def _verify_prescribe(self, primitive: RulePrimitive) -> RulePrimitive:
        """处方型核查：在历史面板上搜索行动集 argmax P(Y | do(a), X)。

        成立条件：至少一个行动方向一致且处理组样本 ≥ min_support。
        观测数据 + 简单差分估计，无随机化/混杂控制——SUPPORTED 也只授
        CONTRIBUTORY 级（见 confidence_for），表述不得升级为因果。"""
        if self.action_builder is None or not self.action_builder.available():
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = "action events not available"
            return primitive
        scope = primitive.scope
        keywords = scope.get("metric_keywords")
        if not keywords:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "prescriptive verification needs metric_keywords (Y)")
            return primitive
        direction = scope.get("direction", "increase")
        min_support = int(primitive.validity.get("min_support", 3))
        result = self.action_builder.build(
            keywords, direction=direction, min_support=min_support)
        comp = {"kind": "prescribe", "keywords": keywords, "direction": direction,
                "n_pairs": result["n_pairs"], "actions": result["actions"]}
        primitive.evidence.computed = comp
        effective = [a for a in result["actions"]
                     if a["direction_ok"] and a["n_treated"] >= min_support]
        if not effective:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "no action with sufficient historical support found for Y"
                if result["actions"] else
                "no historical action/outcome pairs for this metric")
            return primitive
        primitive.status = CandidateStatus.SUPPORTED
        best = effective[0]
        primitive.evidence.support = best["n_companies"] / max(
            best["n_treated"] + best["n_control"], 1)
        primitive.evidence.confidence = min(abs(best["effect"]), 1.0)
        # 引文：最强行动的披露实例（含其后一年 ΔY%）
        primitive.evidence.support_instances = [
            {"chunk_text": e["chunk_text"], "source_file": e.get("source_file"),
             "_action": best["action"],
             "_effect": f"{e['ticker']} {e['year']}: ΔY {e['delta_pct']:+.1%}"}
            for e in best.get("examples", [])
        ]
        if self.debug:
            print(f"    [Ver] id={primitive.id} prescribe {keywords!r} "
                  f"{direction}: top={best['action']} effect={best['effect']:+.2f} "
                  f"n_co={best['n_companies']} -> SUPPORTED")
        return primitive

    def _verify_predict(self, primitive: RulePrimitive) -> RulePrimitive:
        """预测型核查：滚动回测验证预测方法，达标才允许出预测值。

        验证对象是方法不是值——Y 未发生，图核查无从谈起。
        成立条件：回测窗口数 ≥ min_windows 且 median APE ≤ max_median_ape；
        SUPPORTED 也只授 CONTRIBUTORY（历史准≠未来准）。"""
        from graphrag.agq.forecast import backtest_and_forecast
        if self.metric_store is None:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = "metric store not available"
            return primitive
        scope = primitive.scope
        tickers = scope.get("tickers") or []
        keywords = scope.get("metric_keywords")
        if not tickers or not keywords:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "forecast needs tickers + metric_keywords")
            return primitive
        series = self.metric_store.series_for(tickers[0], keywords)
        min_history = int(primitive.validity.get("min_history", 3))
        if len(series) < min_history + 1:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                f"insufficient history ({len(series)} points < {min_history + 1})")
            return primitive
        target_year = scope.get("year")
        latest_year = series[-1][0]
        if target_year is not None and int(target_year) <= latest_year:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                f"year {target_year} already observed (latest={latest_year}), "
                "use numeric_lookup instead")
            return primitive
        result = backtest_and_forecast(series, min_history=min_history)
        if result is None:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = "backtest produced no windows"
            return primitive
        comp = {"kind": "forecast", "ticker": tickers[0], "keywords": keywords,
                "history": [list(p) for p in series], **result}
        primitive.evidence.computed = comp
        # 回测窗口作为证据轨迹（可复现：每窗 pred vs actual）
        primitive.evidence.support_instances = [
            {"sentence": (f"backtest {w['origin']}: pred={w['pred']:,.0f} "
                          f"actual={w['actual']:,.0f} ape={w['ape']:.0%}")}
            for w in result["windows"]
        ]
        min_windows = int(primitive.validity.get("min_windows", 3))
        max_ape = float(primitive.validity.get("max_median_ape", 0.25))
        if result["n_windows"] >= min_windows and result["median_ape"] <= max_ape:
            primitive.status = CandidateStatus.SUPPORTED
            primitive.evidence.confidence = 1.0 - result["median_ape"]
        else:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                f"backtest not trustworthy (median APE "
                f"{result['median_ape']:.0%} > {max_ape:.0%} or windows "
                f"{result['n_windows']} < {min_windows})")
        if self.debug:
            print(f"    [Ver] id={primitive.id} forecast {keywords!r} "
                  f"{tickers[0]}: {result['method']} -> {result['predicted_year']}="
                  f"{result['predicted_value']:,.0f} medianAPE="
                  f"{result['median_ape']:.0%} -> {primitive.status.value}")
        return primitive

    def _verify_fact(self, primitive: RulePrimitive) -> RulePrimitive:
        """事实型核查：答案就是图谱中已有的实体/关系/属性，直接查找。

        从 entity 节点扫描邻边（双向），按 relationship/target_hint 过滤；
        命中 ≥1 条即 SUPPORTED（图记录 + 源 chunk 可追溯 → REPRODUCIBLE），
        未命中 UNKNOWN（KG 不完备，不否认事实存在）。"""
        scope = primitive.scope
        entity = scope.get("entity")
        if not entity:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = "fact_lookup needs an entity"
            return primitive
        node = self.store.find_node(entity)
        if not node:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = f"entity {entity!r} not in KG"
            return primitive
        rel_hint = scope.get("relationship")
        if rel_hint and self.graph_meta is not None:
            rel_hint = self.graph_meta.canonicalize_relation(rel_hint)
        tgt_words = re.findall(r"[a-z0-9]+",
                               str(scope.get("target_hint") or "").lower())
        matches = []
        broadened = False
        # 先试关系提示，滤光时放宽重扫一次（hint 归一后可能不在图词表）。
        # 放宽必须有目标词约束——否则会把任意邻居错当答案（宁 UNKNOWN 不错答）
        passes = [rel_hint, None] if (rel_hint and tgt_words) else [rel_hint]
        for pass_rel in passes:
            for nbr, rel, direction in self.store.get_neighbors(node):
                if pass_rel and rel != pass_rel:
                    continue
                if tgt_words and not all(w in nbr.lower() for w in tgt_words):
                    continue
                if direction == "in":
                    edge = self.store.get_edge_metadata(nbr, node,
                                                        relation=rel) or {}
                    src, dst = nbr, node
                else:
                    edge = self.store.get_edge_metadata(node, nbr,
                                                        relation=rel) or {}
                    src, dst = node, nbr
                loc = edge.get("source_file") or ""
                page = edge.get("page_id")
                if loc and page is not None:
                    loc = f"{loc}#p{page}"
                attr = ", ".join(str(edge[k]) for k in ("ticker", "year")
                                 if edge.get(k) is not None)
                sent = f"({src})-[{rel}]->({dst})"
                if attr:
                    sent += f" [{attr}]"
                if loc:
                    sent += f" ({loc})"
                matches.append({
                    "sentence": sent,
                    "entity": src, "relationship": rel, "target": dst,
                    "chunk_text": str(edge.get("chunk_text") or "")[:400],
                    "source_file": edge.get("source_file"),
                    "page_id": edge.get("page_id"),
                })
                if len(matches) >= 5:
                    break
            if matches:
                if rel_hint and pass_rel is None:
                    broadened = True
                break
            if pass_rel is None:
                break
        if not matches:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "no matching edge in KG (fact may still exist, KG incomplete)")
            return primitive
        primitive.status = CandidateStatus.SUPPORTED
        primitive.evidence.support = 1.0
        primitive.evidence.confidence = 1.0
        primitive.evidence.support_instances = matches
        primitive.evidence.computed = {
            "kind": "fact",
            "entity": node,
            "relationship": rel_hint,
            "rel_filter_broadened": broadened,
            "answers": [m["target"] for m in matches],
        }
        if self.debug:
            print(f"    [Ver] id={primitive.id} fact {entity!r} rel={rel_hint!r} "
                  f"-> {len(matches)} edges: {matches[0]['sentence'][:80]}")
        return primitive

    def _verify_metric(self, primitive: RulePrimitive) -> RulePrimitive:
        """指标表数值核查：compare_years 出数，strong 才判 SUPPORTED。

        strong（两年都有重复证据）对应 REPRODUCIBLE 级的最低要求；
        弱证据（单次出现）判 UNKNOWN 而不是猜 —— 诚实缺失优于错误数值。"""
        if self.metric_store is None:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = "metric store not available"
            return primitive

        scope = primitive.scope
        tickers = scope.get("tickers") or []
        keywords = scope["metric_keywords"]
        keywords_b = scope.get("metric_keywords_b")
        years = scope.get("years") or []
        year = scope.get("year")
        if not tickers:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "metric verification needs a ticker (Int 未提取到)")
            return primitive

        # 目标-指标一致性守卫：keywords 与目标现象零内容词重合 = 无根据
        # 绑定（"financial outcomes from asset sales" 绑 "net investment
        # income"），数字再真也答非所问——拒绑，诚实 UNKNOWN。
        # 有金额锚点时放行：值锚定反查路径自带前提词重合挑选。
        if not scope.get("anchor_values") and \
                not self._metric_goal_consistent(primitive):
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                f"metric-goal mismatch: {keywords!r} shares no content "
                f"words with the goal phenomenon (ungrounded binding, "
                f"refusing to answer a different question)")
            if self.debug:
                print(f"    [Ver] id={primitive.id} metric-goal mismatch: "
                      f"{keywords!r} vs goal {primitive.premise[:60]!r}")
            return primitive

        picks: List[dict] = []  # 消歧事件（本调用的局部状态，线程安全）
        picker = self._make_picker(primitive, picks)
        if keywords_b and year:
            # 占比模式："X 占 Y 的百分比"
            cmp = self.metric_store.ratio_of(
                tickers[0], keywords, keywords_b, int(year), picker=picker)
            if cmp is None:
                cmp = self.metric_store.ratio_of(
                    tickers[0], keywords, keywords_b, int(year),
                    unit="percent", picker=picker)
        elif len(years) == 2:
            cmp = self.metric_store.compare_years(
                tickers[0], keywords, int(years[0]), int(years[1]), picker=picker)
            # 百分比类指标（discount rate / margin …）不走 USD：
            # USD 查不到时回退 percent 再查一次
            if cmp is None:
                cmp = self.metric_store.compare_years(
                    tickers[0], keywords, int(years[0]), int(years[1]),
                    unit="percent", picker=picker)
        elif year:
            # 单年取值：numeric_lookup 子目标的直接核查
            cmp = self._lookup(tickers[0], keywords, int(year), picker=picker)
            if cmp is None:
                cmp = self._lookup(tickers[0], keywords, int(year),
                                   unit="percent", picker=picker)
        else:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "metric verification needs years=[a,b], (metric_keywords_b + year), "
                "or a single year")
            return primitive
        if cmp is None and self.formulas is not None:
            # 公式库分解：推导指标（profit margin 等表里不存在的行标签）
            # 按 ratio/sum/compare 分解为成分指标再查
            cmp = self._verify_formula(primitive, tickers[0], keywords,
                                       years, year, picker)
            if cmp is not None and self.debug:
                print(f"    [Ver] id={primitive.id} formula "
                      f"{cmp.get('formula')!r} decomposed")
        if cmp is None and scope.get("anchor_values"):
            # 值锚定指标发现兜底：问题自带金额锚点（"reported at $35M"）时，
            # 关键词查不到不代表数据不在——用 锚值×年份 反查行，
            # 再按词重合挑出与前提同指的指标名
            ay = year or (years[-1] if years else None)
            cmp = self._value_anchored_lookup(primitive, tickers[0], ay,
                                              scope["anchor_values"])
            if cmp is not None and self.debug:
                print(f"    [Ver] id={primitive.id} value-anchored: "
                      f"{cmp['keywords']!r} = {cmp['value']:,.2f}")
        if cmp is None:
            primitive.status = CandidateStatus.UNKNOWN
            if any(p.get("chosen") == "none" for p in picks):
                primitive.evidence.unknown_reason = (
                    "no value cluster matches premise context (LLM disambiguation)")
            else:
                primitive.evidence.unknown_reason = "metric not found in metric table"
            if picks:
                primitive.evidence.computed = {"disambiguation": list(picks)}
            if self.debug:
                self._vlog(primitive,
                           f"id={primitive.id} metric={keywords!r} "
                           f"{tickers[0]} {years or year} -> None")
            return primitive
        if picks:
            cmp["disambiguation"] = list(picks)

        primitive.evidence.computed = cmp
        primitive.evidence.support_instances = [
            {"sentence": s} for s in cmp.get("evidence", [])
        ]
        primitive.evidence.coverage = 1.0
        if self.debug:
            if cmp.get("kind") == "ratio":
                desc = (f"{cmp['value_num']:,.0f} / {cmp['value_den']:,.0f} "
                        f"= {cmp['percentage']:.2f}%")
            elif cmp.get("kind") == "lookup":
                desc = f"{cmp['value']:,.0f}"
            else:
                desc = f"{cmp['value_a']:,.0f} / {cmp['value_b']:,.0f}"
            self._vlog(primitive,
                       f"id={primitive.id} metric={keywords!r} "
                       f"{tickers[0]} {years or year} -> {desc} "
                       f"strong={cmp['strong']}")

        narrative_failed = (
            cmp.get("narrative_a") is False or cmp.get("narrative_b") is False
            or cmp.get("narrative") is False
        )
        context_failed, context_words = self._evidence_context_check(primitive, cmp)
        # LLM 消歧选中（多簇里挑出了唯一与前提同指的簇）等价于一次独立见证：
        # 单次出现的值也能成立，但置信度降档（0.8 < 重复证据的 1.0）。
        # 消歧事件全量留在证据轨迹（disambiguation）里可审计。
        picker_confirmed = bool(picks) and all(
            isinstance(p.get("chosen"), (int, float)) for p in picks)
        # 值锚定发现（问题自带金额锚点直接定位行）同样算一次独立见证，
        # 与消歧选中同档（0.8 < 重复证据 1.0），discovery 标记留痕
        strong_enough = (cmp["strong"] or picker_confirmed
                         or bool(cmp.get("discovery")))
        if strong_enough and not cmp.get("scale_suspect") and not narrative_failed \
                and not context_failed:
            primitive.status = CandidateStatus.SUPPORTED
            primitive.evidence.confidence = 1.0 if cmp["strong"] else 0.8
        elif cmp.get("scale_suspect"):
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "scale mismatch between years (>100x gap, extraction inconsistency)")
        elif narrative_failed:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "narrative cross-check failed (table value not confirmed by text)")
        elif context_failed:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                f"evidence context mismatch (premise context words "
                f"{context_words} absent from evidence sentences)")
        else:
            primitive.status = CandidateStatus.UNKNOWN
            primitive.evidence.unknown_reason = (
                "weak metric evidence (single occurrence, not reproduced)")
        return primitive

    @staticmethod
    def _stem_overlap(a: str, b: str, min_prefix: int = 5) -> bool:
        """词干级重合：两词都不短于 min_prefix 且前 min_prefix 字符相同
        （profit/profitability、invest/investment、sale/sales 归一类）。"""
        return min(len(a), len(b)) >= min_prefix and a[:min_prefix] == b[:min_prefix]

    def _metric_goal_consistent(self, primitive: RulePrimitive) -> bool:
        """目标-指标一致性守卫：metric_keywords 必须与目标现象（premise）
        共享至少一个内容词（精确 / 单复数变体 / 词干重合）。

        答非所问防护：目标 "financial outcomes from asset sales" 绑到
        "net investment income" 这种零重合绑定是 LLM 的无根据猜测——
        数字再真也不是答案，拒绑（UNKNOWN，诚实缺失优于错误数值）。"""
        kw_words: List[str] = []
        for kw in (primitive.scope.get("metric_keywords"),
                   primitive.scope.get("metric_keywords_b")):
            if kw:
                for w in self._content_words(str(kw)):
                    kw_words.append(w)
                    if "-" in w:
                        kw_words.extend(p for p in w.split("-") if len(p) >= 3)
        if not kw_words:
            return True  # 无关键词无从判，放行（调用方已保证主关键词在场）
        goal_words = set(self._content_words(primitive.premise or ""))
        for w in list(goal_words):
            if "-" in w:
                goal_words.update(p for p in w.split("-") if len(p) >= 3)
        for k in kw_words:
            if k in goal_words:
                return True
            if any(v in goal_words for v in self._word_variants(k)):
                return True
            if any(self._stem_overlap(k, g) for g in goal_words):
                return True
        return False

    def _premise_context_words(self, primitive: RulePrimitive) -> List[str]:
        """前提里的区分性语境词：剔除指标关键词、ticker、年份、通用词。

        例："AIG recognized a net pre-tax loss from the Validus Re sale in 2023"
        （keywords="net pre-tax loss"）→ ["validus", "sale"]。"""
        kw_words = set()
        for kw in (primitive.scope.get("metric_keywords"),
                   primitive.scope.get("metric_keywords_b")):
            if kw:
                kw_words |= set(re.findall(r"[a-z0-9]+", kw.lower()))
        tickers = {str(t).lower() for t in primitive.scope.get("tickers", [])}
        words = []
        for w in self._content_words(primitive.premise):
            # 所有格归一："MetLife's" -> "metlife"
            w = w[:-2] if w.endswith("'s") else w
            if (w in kw_words or w in _CONTEXT_STOP or w in tickers
                    or w.isdigit()):
                continue
            # 公司名与 ticker 互含（metlife⊃met、caterpillar⊃cat）：
            # 公司自身语境不是区分词——证据表格行本就不会重复公司名
            if any(t and (t in w or w in t) for t in tickers):
                continue
            # 连字符词的各部分都在关键词里（如 "pre-tax" ⊂ "net pre-tax loss"），跳过
            if "-" in w and set(w.split("-")) <= kw_words:
                continue
            words.append(w)
        return words

    def _evidence_context_check(self, primitive: RulePrimitive,
                                cmp: dict) -> tuple:
        """证据语境守卫：strong 数值若来自与前提语境完全无关的表格
        （如用投资收益表冒充出售损失），判 mismatched。

        透明近似：前提的区分性语境词至少有一个以子串形式出现在证据句中；
        只在有语境词且有证据句时生效，错杀方向是 UNKNOWN（诚实缺失）。
        局限：证据句只采样了前 3 条匹配行。"""
        ctx = self._premise_context_words(primitive)
        sentences = cmp.get("evidence") or []
        if not ctx or not sentences:
            return False, ctx
        body = " || ".join(str(s).lower() for s in sentences)
        return not any(w in body for w in ctx), ctx

    def _make_picker(self, primitive: RulePrimitive, picks: List[dict]):
        """构造多簇消歧钩子：前提无区分性语境词或无 LLM 时返回 None
        （回退计数投票）。消歧事件记入 picks（调用方局部列表）供证据轨迹审计。"""
        ctx = self._premise_context_words(primitive)
        if not ctx or self.llm is None or self.metric_store is None:
            return None
        premise = primitive.premise
        cache: Dict[tuple, Any] = {}

        def picker(clusters: List[dict], info: dict):
            key = (info["ticker"], info["keywords"], info["year"])
            if key not in cache:
                cache[key] = self._llm_pick(premise, clusters[:8], info)
            decision = cache[key]
            picks.append({
                "keywords": info["keywords"], "year": info["year"],
                "n_clusters": len(clusters),
                "chosen": (decision["value"] if isinstance(decision, dict)
                           else decision),
            })
            return decision

        return picker

    def _llm_pick(self, premise: str, clusters: List[dict], info: dict):
        """LLM 从候选簇中选出与前提同指的一簇。

        返回簇 dict（选中）/ "none"（明确无匹配）/ None（失败回退投票）。
        证据句是整行 OCR 文本（一行里挤了多张表），截取窗口要**围绕指标
        关键词出现的位置**，而不是行首——行首 140 字符常常是另一张表的
        内容（实测 AIG net pre-tax loss 的 6 簇全部被误判 none 就是因为
        snippet 里看不到 Validus 语境）。"""
        def _window(text: str, width: int = 160) -> str:
            low = text.lower()
            for w in str(info.get("keywords", "")).split():
                i = low.find(w)
                if i >= 0:
                    start = max(0, i - 60)
                    return text[start:start + width]
            return text[:width]

        lines = []
        for i, c in enumerate(clusters):
            sents = self.metric_store.evidence_of(c["positions"], limit=2)
            snippet = "\n".join(f"    | {_window(str(s))}" for s in sents)
            lines.append(f"[{i}] value {c['value']:,.2f} (appears {c['count']}x)\n{snippet}")
        prompt = DISAMBIG_PROMPT.format(
            premise=premise, keywords=info["keywords"],
            ticker=info["ticker"], year=info["year"],
            clusters="\n".join(lines))
        try:
            # 判断类调用：强制开思考（全局关思考是为结构化抽取防 content
            # 被思考 token 挤空；消歧是多选一判断，实测关思考会保守化——
            # 5/5 判 none，开思考能稳定选对簇）
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
        except Exception as e:
            print(f"    [Ver] disambiguation LLM failed: {e}, fallback to voting")
            return None
        m = re.search(r"-?\d+", resp or "")
        if not m:
            return None
        idx = int(m.group())
        if idx == -1:
            if self.debug:
                print(f"    [Ver] disambiguation {info['keywords']!r} {info['year']}: "
                      f"LLM -> none of {len(clusters)} clusters match")
            return "none"
        if 0 <= idx < len(clusters):
            if self.debug:
                print(f"    [Ver] disambiguation {info['keywords']!r} {info['year']}: "
                      f"LLM -> cluster {idx} value {clusters[idx]['value']:,.2f} "
                      f"(count {clusters[idx]['count']})")
            return clusters[idx]
        return None

    def _lookup(self, ticker: str, keywords: str, year: int,
                unit: str = "USD", picker=None) -> Optional[dict]:
        """单年单指标核查：value_for + 叙述交叉验证 + 证据原句。

        与 compare_years 同一套诚实规则：strong（多处重复）且叙述路径
        不矛盾才判 SUPPORTED；弱证据（单次出现）保留计算值但判 UNKNOWN。
        """
        v = self.metric_store.value_for(ticker, keywords, year, unit=unit,
                                        picker=picker)
        if v is None:
            return None
        narrative = self.metric_store._narrative_confirms(
            ticker, keywords, year, v["value"])
        evidence = self.metric_store.evidence_of(v["positions"])
        return {
            "kind": "lookup",
            "ticker": ticker, "keywords": keywords,
            "unit": unit,
            "year": year, "value": v["value"],
            "n_matched": v["n_matched"],
            "strong": v["strong"],
            "scale_suspect": False,
            "narrative": narrative,
            "evidence": evidence,
        }

    def _verify_formula(self, primitive: RulePrimitive, ticker: str,
                        keywords: str, years: List, year,
                        picker=None) -> Optional[dict]:
        """公式库分解核查：推导指标拆成成分指标再查表。

        - ratio：margin = profit/revenue（组合按顺序尝试，首个命中即停）；
        - sum：net effect = Σ 部件（hedging gains 各成分）；
        - lookup/compare：披露值/两年对比，用公式别名归一关键词。
        成分取值与 value_for 同一套聚类投票；返回的 computed 带
        formula 字段（用了哪个公式、哪些成分）供审计。
        """
        f = self.formulas.match(keywords)
        if f is None:
            return None
        from graphrag.metrics.store import MetricStore
        ftype = f.get("type")
        eff_year = year or (years[-1] if years else None)
        df = self.metric_store._load_slim()
        base = df["ticker"].astype(str).str.upper() == ticker.upper()
        if eff_year is not None:
            base &= df["period_year"] == float(eff_year)
        sub_all = df[base]

        def _cluster_value(kw: str, unit: str = "USD"):
            mask = sub_all["unit"] == unit
            mask &= MetricStore._word_mask(sub_all["metric"], kw)
            sub = sub_all[mask]
            if sub.empty:
                return None
            clusters = self.metric_store._cluster_rows(sub)
            if not clusters:
                return None
            best = clusters[0]
            return {"value": best["value"], "strong": best["count"] >= 2,
                    "positions": best["positions"], "keywords": kw}

        def _first_match(names, unit_preference=("USD", "percent")):
            for kw in names:
                for unit in unit_preference:
                    r = _cluster_value(kw, unit)
                    if r is not None:
                        r["unit"] = unit
                        return r
            return None

        if ftype == "ratio":
            for num_kw in f.get("numerator", []):
                rn = None
                for unit in ("USD", "percent"):
                    rn = _cluster_value(num_kw, unit)
                    if rn:
                        rn["unit"] = unit
                        break
                if rn is None:
                    continue
                for den_kw in f.get("denominator", []):
                    rd = _cluster_value(den_kw, rn["unit"])
                    if rd is None or not rd["value"]:
                        continue
                    positions = rn["positions"] + rd["positions"]
                    return {
                        "kind": "ratio", "ticker": ticker,
                        "unit": rn["unit"],
                        "numerator": num_kw, "denominator": den_kw,
                        "year": eff_year,
                        "value_num": rn["value"], "value_den": rd["value"],
                        "ratio": rn["value"] / rd["value"],
                        "percentage": rn["value"] / rd["value"] * 100,
                        "n_matched": 2,
                        "strong": rn["strong"] and rd["strong"],
                        "scale_suspect": abs(rn["value"] / rd["value"]) > 1.5,
                        "narrative_a": None, "narrative_b": None,
                        "formula": f["name"],
                        "evidence": self.metric_store.evidence_of(positions),
                    }
            return None
        if ftype == "sum":
            total, parts, positions = 0.0, [], []
            for part_kw in f.get("parts", []):
                r = _first_match([part_kw])
                if r is not None:
                    total += r["value"]
                    parts.append({"keywords": part_kw, "value": r["value"],
                                  "unit": r["unit"]})
                    positions.extend(r["positions"])
            if not parts:
                return None
            return {
                "kind": "lookup", "ticker": ticker, "keywords": f["name"],
                "unit": parts[0]["unit"], "year": eff_year,
                "value": total, "n_matched": len(parts),
                "strong": len(parts) >= 2,
                "scale_suspect": False, "narrative": None,
                "formula": f["name"], "parts": parts,
                "evidence": self.metric_store.evidence_of(positions),
            }
        if ftype in ("lookup", "compare"):
            names = [f["name"]] + list(f.get("aliases") or [])
            if ftype == "compare" and len(years) == 2:
                for kw in names:
                    cmp = self.metric_store.compare_years(
                        ticker, kw, int(years[0]), int(years[1]), picker=picker)
                    if cmp is None:
                        cmp = self.metric_store.compare_years(
                            ticker, kw, int(years[0]), int(years[1]),
                            unit="percent", picker=picker)
                    if cmp is not None:
                        cmp["formula"] = f["name"]
                        return cmp
            elif eff_year is not None:
                r = _first_match(names)
                if r is not None:
                    return {
                        "kind": "lookup", "ticker": ticker,
                        "keywords": r["keywords"], "unit": r["unit"],
                        "year": eff_year, "value": r["value"],
                        "n_matched": 1, "strong": r["strong"],
                        "scale_suspect": False, "narrative": None,
                        "formula": f["name"],
                        "evidence": self.metric_store.evidence_of(r["positions"]),
                    }
            return None
        return None

    def _value_anchored_lookup(self, primitive: RulePrimitive, ticker: str,
                               year: Optional[int],
                               values: List[float]) -> Optional[dict]:
        """值锚定指标发现：锚值×年份反查行，按词重合挑与前提同指的指标。

        问题自带金额锚点（"reported at $35 million in 2021"）时，关键词
        失配不代表数据缺失——锚值直接定位行，命中行按指标名分组后取
        与前提内容词重合最多的组。锚值本身来自题干，方向天然正确，
        发现结果标 discovery=True（与消歧选中同档置信 0.8）。"""
        rows = self.metric_store.rows_by_value(values, ticker=ticker, year=year,
                                               tol=0.005)
        if rows.empty and year is not None:
            rows = self.metric_store.rows_by_value(values, ticker=ticker,
                                                   tol=0.005)
        if rows.empty:
            return None
        premise_words = set(self._content_words(primitive.premise))
        best = None
        for metric, grp in rows.groupby("metric"):
            mw = set(self._content_words(str(metric)))
            if not mw:
                continue
            overlap = len(premise_words & mw)
            need = max(2, math.ceil(0.5 * len(mw)))
            if overlap >= need and (best is None or overlap > best[1]):
                best = (str(metric), overlap, grp)
        if best is None:
            return None
        metric, _overlap, grp = best
        positions = grp.index.tolist()
        return {
            "kind": "lookup",
            "ticker": ticker, "keywords": metric,
            "unit": str(grp["unit"].iloc[0]),
            "year": year,
            "value": float(grp["value"].iloc[0]),
            "n_matched": len(grp),
            "strong": len(grp) >= 2,
            "scale_suspect": False,
            "narrative": None,
            "discovery": True,
            "evidence": self.metric_store.evidence_of(positions),
        }

    def _vlog(self, primitive: RulePrimitive, msg: str) -> None:
        """Ver 调试打印统一入口：带 goal 前缀（[G3] [Ver] ...），
        目标级并行下每行可归因到子目标。"""
        gid = getattr(primitive, "gid", None)
        pfx = f"[{gid}] " if gid else ""
        print(f"    {pfx}[Ver] {msg}", flush=True)

    def _rank_instances(self, instances: List[dict]) -> List[dict]:
        """第二道关（存在性筛选）：匹配实例按与前提/目标的相关性排序。

        双命中（前提∧目标都命中）的实例是规则最完整的目击者，排最前；
        其次前提命中的；其余按命中词数。排序后前 k 个作为
        support_instances 进入证据轨迹和 Syn 的引文。"""
        def key(inst: dict):
            both = bool(inst.get("_premise_match") and inst.get("_target_match"))
            prem = bool(inst.get("_premise_match"))
            hits = (len(inst.get("_premise_hits") or [])
                    + len(inst.get("_target_hits") or []))
            return (both, prem, hits)

        return sorted(instances, key=key, reverse=True)

    def _audit_expressed(self, primitive: RulePrimitive) -> Optional[str]:
        """第三道关（证据语义审计）：top 证据是否真表达了规则断言。

        词法打标只数词不读意：泛风险段同时撞中前提词和目标词即被误判
        成立（实测：'评级要求→负面影响→资产出售收入'的引证是分红/气候
        段）。LLM 复核 top-3 实例（锚定窗口摘录）；明确判否返回降级
        原因；无文本实例 / LLM 不可用 / 审计故障不拦截（返回 None，
        保持原判）——审计是复核岗，不在岗不放水也不误杀。"""
        if self.llm is None:
            return None
        texts = []
        for inst in (primitive.evidence.support_instances or [])[:3]:
            t = inst.get("chunk_text") or inst.get("sentence")
            if t:
                texts.append(str(t))
        if not texts:
            return None
        words = [v for w in (self._content_words(primitive.premise)
                             + self._content_words(str(primitive.target or "")))
                 for v in self._word_variants(w)]
        rendered = []
        for i, t in enumerate(texts, 1):
            win = _anchor_window(t, words, 400) if len(t) > 400 else t
            rendered.append(f'[{i}] "{win}"')
        prompt = _AUDIT_PROMPT.format(
            premise=primitive.premise, target=primitive.target or "",
            passages="\n".join(rendered))
        try:
            # 判断类调用：开思考
            resp = self.llm.chat([{"role": "user", "content": prompt}],
                                 disable_thinking=False,
                                 timeout=40.0)  # 尾延迟封顶，超时自动关思考重试
            m = re.search(r"\{.*\}", resp, re.S)
            data = json.loads(m.group(0)) if m else {}
            expressed = data.get("expressed")
            reason = str(data.get("reason") or "").strip()
        except Exception:
            return None
        if expressed is False:
            base = "evidence audit: top instances do not express the asserted relation"
            return f"{base} ({reason[:120]})" if reason else base
        return None

    def _repair_direction_form(self, primitive: RulePrimitive) -> None:
        """方向假设的形式修复（p₀ 是结论位，方向词只能在那里）。

        缺陷 A（结论退化，"形同虚设"）：p₀ 是类型谓词（t?.target_type=...）
        或话题谓词（t?.target≈...），而方向关系被钉死在 X 谓词或模式边里
        ——规则不可证伪：类型检查当结论，方向在构造时就假定成立。修复：
        方向挪回 p₀（t_k.relationship = <方向>），话题型 p₀ 并入 X（去重），
        X 与模式边中的方向约束移除。
        缺陷 B（多边循环预过滤）：p₀ 测方向关系，模式边按同关系过滤——
        匹配域全是同向边，置信度恒 1。修复：放开模式边的关系约束。
        修复全程记 evidence.repair_note（可审计）。
        """
        yp = primitive.y_predicate
        if yp is None:
            return
        edges = primitive.graph_pattern.get("edges") or []

        def _x_direction() -> Optional[Predicate]:
            for p in primitive.x_predicates:
                if (p.attr == "relationship" and p.kind == "eq_const"
                        and self._norm(p.const) in _DIRECTION_REL):
                    return p
            return None

        def _edge_direction() -> Optional[dict]:
            for e in edges:
                if self._norm(e.get("relationship")) in _DIRECTION_REL:
                    return e
            return None

        notes: List[str] = []

        # ---- 缺陷 A：结论退化 ----
        if yp.attr in ("target_type", "entity_type", "target"):
            x_dir = _x_direction()
            e_dir = _edge_direction()
            if x_dir is not None or e_dir is not None:
                if x_dir is not None:
                    direction = self._norm(x_dir.const)
                    var = x_dir.var
                    primitive.x_predicates.remove(x_dir)
                else:
                    direction = self._norm(e_dir.get("relationship"))
                    # 边 i ↔ 元组变量 t{i}（_pattern_predicates 的约定）
                    var = f"t{edges.index(e_dir)}"
                # 话题型 p₀（t?.target ≈ ...）是题群选择器，并入 X（去重）
                if yp.attr == "target":
                    dup = any(p.attr == "target" and p.var == yp.var
                              and str(p.const) == str(yp.const)
                              for p in primitive.x_predicates)
                    if not dup:
                        primitive.x_predicates.append(yp)
                        notes.append(f"topic {yp.fol()} moved into X")
                for e in edges:
                    if self._norm(e.get("relationship")) == direction:
                        e.pop("relationship", None)
                primitive.y_predicate = Predicate(
                    kind="eq_const", var=var, attr="relationship",
                    const=direction)
                notes.append(
                    f"degenerate consequent {yp.fol()} replaced: direction "
                    f"{var}.relationship = '{direction}' moved back to p₀")
                yp = primitive.y_predicate

        # ---- 缺陷 B：p₀ 测方向，模式边同关系预过滤 ----
        if yp.attr == "relationship" and self._norm(yp.const) in _DIRECTION_REL:
            for e in edges:
                if self._norm(e.get("relationship")) == self._norm(yp.const):
                    e.pop("relationship", None)
                    notes.append(
                        f"anti-circularity: edge relationship "
                        f"{yp.const!r} freed (p₀ tests direction)")

        if notes:
            primitive.evidence.repair_note = "; ".join(notes)
            print(f"    [Ver] form repair id={primitive.id}: "
                  f"{primitive.evidence.repair_note}", flush=True)

    def _verify_graph(self, primitive: RulePrimitive) -> RulePrimitive:
        """图模式核查：匹配 → 打标 → 计算 → 判定 → 回填证据与状态。

        匹配前先把 LLM 写的关系短语归一到 KG 真实关系名（schema 先验）。
        多边 motif（graph_pattern.edges）走连接匹配，单边走传统路径。"""
        rel = primitive.graph_pattern.get("relationship")
        if rel and self.graph_meta is not None:
            canon = self.graph_meta.canonicalize_relation(rel)
            if canon != rel and self.debug:
                print(f"    [Ver] relationship canonicalized: {rel!r} -> {canon!r}")
            primitive.graph_pattern["relationship"] = canon
        for edge in primitive.graph_pattern.get("edges") or []:
            erel = edge.get("relationship")
            if erel and self.graph_meta is not None:
                edge["relationship"] = self.graph_meta.canonicalize_relation(erel)
        # 方向假设的形式修复：结论退化（p₀ 是类型/话题谓词而方向词被钉死在
        # X 或模式边里——不可证伪，"形同虚设"）则把方向词挪回 p₀；
        # 多边模式的循环预过滤也在这里放开（单边情形见下方既有防护）。
        self._repair_direction_form(primitive)
        # 循环论证防护（Fan et al. §3：p₀ 不得出现在 X 中，也不得被模式
        # 预绑定）：p₀ 测方向关系时若模式已按该关系过滤，匹配域全是同向边，
        # 置信度恒为 1，验证失去意义——放宽模式，让 X 谓词来选题群。
        yp = primitive.y_predicate
        pat_rel = self._norm(primitive.graph_pattern.get("relationship"))
        if (yp is not None and yp.attr == "relationship"
                and self._norm(yp.const) in _DIRECTION_REL
                and pat_rel in _DIRECTION_REL):
            primitive.graph_pattern.pop("relationship", None)
            if self.debug:
                print(f"    [Ver] anti-circularity: pattern relationship "
                      f"{pat_rel!r} dropped (p0 tests direction)")
        if primitive.graph_pattern.get("edges"):
            motif = self.match_motif(primitive)
        else:
            motif = self.match_instances(primitive)
        # motif（型+例）回填给规则基元：规则与它的匹配从此绑在一起
        primitive.motif = motif
        instances, n_total, mstats = (motif.instances, motif.n_total,
                                      motif.stats)
        operator = get_operator(primitive.operator)

        if not instances:
            # KG 不完备：匹配不到不等于反例，判 UNKNOWN。
            # per-hop 死因定位（revision 反馈据此选路）：
            # 结构零 = 绑定/抽取问题（换绑定）；hop0 话题零 = 机制不在
            # 图边（换话题词或 chunk 载体）；hop i>0 话题零 = 中间节点有
            # 出边但无一条指向目标话题（目标节点可能根本不在图里——换
            # chunk 载体）；中间跳结构零 = schema 级死胡同（换路径）。
            reason = "no instances matched in KG (check source/relationship binding)"
            hops = mstats.get("hops")
            if hops and mstats.get("structural"):
                detail = "; ".join(
                    f"hop{i}: {h['structural']} structural/"
                    f"{h['topic_pass']} topic"
                    for i, h in enumerate(hops))
                zi = next((i for i, h in enumerate(hops)
                           if h["structural"] and not h["topic_pass"]), None)
                if zi == 0:
                    reason = (f"no instances after topic pushdown: "
                              f"{hops[0]['structural']} structural matches, "
                              f"0 pass topic predicates "
                              f"(mechanism not in graph edges) [{detail}]")
                elif zi is not None:
                    reason = (f"hop{zi} has {hops[zi]['structural']} "
                              f"out-edges but none on the target topic "
                              f"(the specific target node may not exist in "
                              f"the KG — switch to chunk carrier) [{detail}]")
                else:
                    dead = next((i for i, h in enumerate(hops)
                                 if i > 0 and not h["structural"]), None)
                    if dead is not None:
                        reason = (f"chain broken at hop{dead}: intermediate "
                                  f"nodes have no outgoing edges at all "
                                  f"(schema-level dead end) [{detail}]")
                    else:
                        reason = (f"pattern unmatched [{detail}] "
                                  f"(reroute path or switch to chunk carrier)")
            elif mstats.get("structural"):
                # 单边（match_instances）：结构有而话题零
                reason = (f"no instances after topic pushdown: "
                          f"{mstats['structural']} structural matches, "
                          f"0 pass topic predicates "
                          f"(mechanism not in graph edges)")
            if (rel and self.graph_meta is not None
                    and not self.graph_meta.relation_known(rel)):
                reason = f"relationship {rel!r} not in KG schema"
            primitive.evidence.unknown_reason = reason
            primitive.status = CandidateStatus.UNKNOWN
            if self.debug:
                print(f"    [Ver] id={primitive.id} op={primitive.operator} "
                      f"matched=0 (structural={mstats.get('structural')}, "
                      f"topic_pass={mstats.get('topic_pass')}) -> UNKNOWN")
            return primitive

        # 证据覆盖度 = 实际参与打标的实例 / 模式匹配总数
        primitive.evidence.coverage = len(instances) / n_total if n_total else 1.0

        self._tag_instances(instances, primitive.premise, primitive.target,
                            predicates=primitive.x_predicates or None,
                            y_predicate=primitive.y_predicate)
        result = operator.compute(instances, primitive.scope)
        primitive.evidence.support = (
            result.value.get("support", 0.0) if isinstance(result.value, dict) else 0.0
        )
        primitive.evidence.confidence = (
            result.value.get("confidence", 0.0) if isinstance(result.value, dict) else 0.0
        )
        # 第一道关（规则审判）：算子成立条件 + 反例分布 → SUPPORTED/REFUTED/UNKNOWN；
        # 第二道关（存在性筛选）：最相关的实例进入证据轨迹与 Syn 引文
        primitive.evidence.support_instances = self._rank_instances(instances)[:10]

        if operator.holds(result, primitive.validity):
            primitive.status = CandidateStatus.SUPPORTED
            # 第三道关（证据语义审计）：词法打标只数词不读意，LLM 复核
            # top 证据是否真表达了断言；明确判否才降级（审计不可用不拦）
            veto = self._audit_expressed(primitive)
            if veto:
                primitive.status = CandidateStatus.UNKNOWN
                primitive.evidence.unknown_reason = veto
        elif self._has_counterexample(instances, primitive):
            primitive.status = CandidateStatus.REFUTED
            primitive.evidence.counterexamples = self._counterexamples(instances, primitive)[:10]
        else:
            primitive.status = CandidateStatus.UNKNOWN
            n_premise = sum(1 for i in instances if i.get("_premise_match"))
            n_both = sum(1 for i in instances
                         if i.get("_premise_match") and i.get("_target_match"))
            if result.value is None:
                reason = "operator inputs unavailable (missing scope params)"
            elif n_premise == 0:
                reason = "premise evidence not found in matched scope"
            elif n_both == 0:
                reason = "premise evidenced but its link to target not evidenced"
            else:
                reason = "support/confidence below validity threshold"
            primitive.evidence.unknown_reason = reason

        if self.debug:
            suffix = (primitive.evidence.unknown_reason
                      or ("holds" if primitive.status == CandidateStatus.SUPPORTED
                          else "counterexamples found"
                          if primitive.status == CandidateStatus.REFUTED
                          else "-"))
            self._vlog(primitive,
                       f"id={primitive.id} op={primitive.operator} "
                       f"matched={len(instances)}/{n_total} result={result.value} "
                       f"-> {primitive.status.value} ({suffix})")
        return primitive

    def _has_counterexample(self, instances: List[dict], primitive: RulePrimitive) -> bool:
        return bool(self._counterexamples(instances, primitive))

    def _counterexamples(self, instances: List[dict], primitive: RulePrimitive) -> List[dict]:
        """反例：与前提显式矛盾的实例。

        开放世界假设下"目标未匹配 ≠ 反例"；词法打标无法检测矛盾，
        需要 NLI/LLM 级别的矛盾判定（预留 _contradicts 标记），
        因此骨架阶段该方法恒为空 —— REFUTED 不会由词法打标触发。"""
        return [i for i in instances if i.get("_contradicts")]

    def confidence_for(self, primitive: RulePrimitive) -> Confidence:
        """按类型化成立条件给出可信等级（表述强度不得超过它）。"""
        if primitive.status != CandidateStatus.SUPPORTED:
            return Confidence.INSUFFICIENT
        if primitive.operator in ("contribute", "prescribe", "forecast"):
            # 观测数据 + 无随机化/回测外推：封顶贡献性，永不授因果
            return Confidence.CONTRIBUTORY
        if primitive.operator in ("aggregate", "compare", "fact_lookup"):
            # 图记录/指标表直接可查，附源 chunk 可追溯：可复现级
            return Confidence.REPRODUCIBLE
        return Confidence.ASSOCIATIVE

    def revision_hint(self, primitive: RulePrimitive) -> Optional[Dict[str, Any]]:
        """从反例/未知分布提取修正约束，反馈给候选构造（论文 2.5.3）。

        返回结构化建议：refine（增加条件）/ partition（划分群体）/
        retime（调整时间范围）/ terminate（终止分支）。
        """
        if primitive.status == CandidateStatus.REFUTED:
            return {"action": "refine", "reason": "counterexamples found",
                    "counterexamples": primitive.evidence.counterexamples[:3]}
        if primitive.status == CandidateStatus.UNKNOWN:
            return {"action": "retime_or_partition",
                    "reason": primitive.evidence.unknown_reason}
        return None
