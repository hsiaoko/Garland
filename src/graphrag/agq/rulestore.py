"""规则资产库：验证过的 GAR 是企业的数字 AI 资产。

动机：规则不该是一次性的——Ind 现猜、Ver 现验、用完即弃意味着验证
成本反复烧、已确证的知识不沉淀、同一死胡同反复走。Fan et al. 的 GAR
框架里规则本就是"挖掘出来、存下来、反复用"的资产；RulePrimitive 的
μ = ⟨g, ϕ, Ω, ν, Π, s⟩ 结构（含证据轨迹 Π 与适用范围 Ω）天然就是
可序列化的资产单元。

资产分两类（controller 在 Syn 前入库）：
- 正资产：SUPPORTED 且过三道关的规则——下次同 ticker/话题的问题，
  作为 Ind 的已验证先验注入（GROUND TRUTH，不得重新假设）；
- 负资产：结构性死因（机制不在图边 / 前提不在匹配域 / 链路断在
  后一跳）——同指纹 motif 直接不进候选空间，省掉重复扫描。
  LLM 判定类死因（mechanism not narrated 等）有运行间方差，不入库。

每条资产带 kg_version（图构建戳；KG 重建后旧资产降权——不召回、
不剔除，但也不删除）、n_verified（被多少个不同问题独立验证过——
资产成色）、来源问题、时间戳。

存储：JSONL（嵌套证据、人可读、量小），同指纹合并原地更新，
save 时整体重写（先写临时文件再替换）。
"""
import json
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Optional


# ---- 指纹（与 controller._cand_fingerprint 同构，序列化形态）----

def fingerprint_of(d: Dict[str, Any]) -> str:
    """规则资产的稳定指纹：算子 + 图模式 + X/p₀ 谓词 + 数值入参。

    与 controller._cand_fingerprint 逐字段对齐（repr 化以便跨进程
    比较）；premise 措辞不同但形式相同的规则视为同一资产。"""
    xs = tuple(sorted(
        (p.get("kind"), str(p.get("var")), str(p.get("attr")),
         str(p.get("const")), str(p.get("other_var")),
         str(p.get("other_attr")))
        for p in (d.get("x_predicates") or []) if isinstance(p, dict)))
    y = d.get("y_predicate")
    yt = ((y.get("kind"), str(y.get("var")), str(y.get("attr")),
           str(y.get("const"))) if isinstance(y, dict) and y else None)
    pat = json.dumps(d.get("graph_pattern") or {}, sort_keys=True, default=str)
    scope = tuple(sorted(
        (k, str((d.get("scope") or {}).get(k)))
        for k in ("metric_keywords", "metric_keywords_b", "years", "year")))
    return repr((d.get("operator"), pat, xs, yt, scope))


# ---- 结构性死因（可复现的负资产；LLM 判定类死因不算）----

_STRUCT_DEATH_PREFIXES = (
    "no instances",                    # 图里无实例 / topic 下推后为空
    "premise evidence not found",      # 有匹配域但前提不在其中
    "topic edges exist but full pattern unmatched",  # 链路断在后一跳
    "hop1 has",                        # 中间节点无出边到目标
)


def is_structural_death(unknown_reason: Optional[str]) -> bool:
    r = (unknown_reason or "").strip().lower()
    return any(r.startswith(p) for p in _STRUCT_DEATH_PREFIXES)


# ---- 元信息抽取（召回索引：ticker + 话题词）----

_STOP = frozenset(
    "the a an and or of to in on for from by with as at is are was were "
    "did does do what how why when which who its it this that these those "
    "net effect into over under between within about their his her its "
    "been being be have has had not no yes".split())


def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]{3,}", (text or "").lower())
            if w not in _STOP}


def _extract_meta(d: Dict[str, Any]) -> tuple:
    """资产的召回索引：ticker 集合 + 话题词集合（谓词常量/premise 词）。"""
    tickers, words = set(), set()
    scope = d.get("scope") or {}
    for t in scope.get("tickers") or []:
        tickers.add(str(t).upper())
    pat = d.get("graph_pattern") or {}
    if pat.get("source"):
        tickers.add(str(pat["source"]).upper())
    for e in pat.get("edges") or []:
        if isinstance(e, dict) and e.get("src"):
            tickers.add(str(e["src"]).upper())
    for p in d.get("x_predicates") or []:
        if not isinstance(p, dict):
            continue
        if p.get("attr") == "ticker" and p.get("const"):
            tickers.add(str(p["const"]).upper())
        elif p.get("attr") in ("chunk_text", "target", "entity", "metric") \
                and p.get("const"):
            words |= _words(str(p["const"]))
    if scope.get("metric_keywords"):
        words |= _words(str(scope["metric_keywords"]))
    words |= _words(str(d.get("premise") or ""))
    return sorted(tickers), sorted(words)


class RuleStore:
    """规则资产库（JSONL 持久化 + 指纹合并 + ticker/话题召回）。

    kg_version：图构建戳（ask.py 用 graph_path 的 mtime 生成）；
    None 表示不校验（开发态）。跨版本资产不召回也不剔除，但保留。"""

    def __init__(self, path: str, kg_version: Optional[str] = None) -> None:
        self.path = path
        self.kg_version = kg_version
        self._assets: Dict[str, Dict[str, Any]] = {}
        self.load()

    # ---- 持久化 ----

    def load(self) -> None:
        self._assets.clear()
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    a = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fp = a.get("fp")
                if fp:
                    self._assets[f"{a.get('kind')}:{fp}"] = a

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".",
                                   suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for a in self._assets.values():
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)

    @property
    def size(self) -> int:
        return len(self._assets)

    # ---- 入库 ----

    def add(self, prim_dict: Dict[str, Any], question: str, kind: str,
            confidence_level: Optional[str] = None,
            goal: Optional[str] = None) -> bool:
        """入库（同指纹合并）。返回 True = 合并进已有资产，False = 新资产。"""
        fp = fingerprint_of(prim_dict)
        tickers, words = _extract_meta(prim_dict)
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        # 资产键 = 极性 + 形式指纹：同一 motif 的正/负结论不混记（理论上
        # 同版本静态图不会自相矛盾——结构性死因可复现，LLM 判定类死因
        # 本来就不入库）；若跨运行真的翻转，两条都留痕，正资产优先
        # （见 dead_fingerprints）
        key = f"{kind}:{fp}"
        old = self._assets.get(key)
        if old is not None:
            # 正资产成色升级：同指纹被更多不同问题独立验证
            if (question or "") not in (old.get("sources") or []):
                old["n_verified"] = int(old.get("n_verified") or 1) + 1
                old.setdefault("sources", []).append(question)
                old["sources"] = old["sources"][:10]
            if goal and goal not in (old.get("goal_examples") or []):
                old.setdefault("goal_examples", []).append(goal)
                old["goal_examples"] = old["goal_examples"][:10]
            old["last_seen"] = now
            old["kg_version"] = self.kg_version or old.get("kg_version")
            if confidence_level:
                old["confidence_level"] = confidence_level
            # 证据择优：新实例证据更足（有引文）则替换 primitive 快照
            old_ev = ((old.get("primitive") or {}).get("evidence") or {})
            new_ev = prim_dict.get("evidence") or {}
            if new_ev.get("support_instances") and (
                    not old_ev.get("support_instances")
                    or float(new_ev.get("support") or 0)
                    > float(old_ev.get("support") or 0)):
                old["primitive"] = prim_dict
            return True
        self._assets[key] = {
            "fp": fp,
            "kind": kind,
            "primitive": prim_dict,
            "tickers": tickers,
            "topic_words": words,
            "kg_version": self.kg_version,
            "n_verified": 1,
            "sources": [question] if question else [],
            "goal_examples": [goal] if goal else [],
            "confidence_level": confidence_level,
            "reason": ((prim_dict.get("evidence") or {}).get("unknown_reason")
                       if kind == "negative" else None),
            "first_seen": now,
            "last_seen": now,
        }
        return False

    # ---- 召回 ----

    def _version_ok(self, a: Dict[str, Any]) -> bool:
        return (not self.kg_version or not a.get("kg_version")
                or a["kg_version"] == self.kg_version)

    def query_positive(self, tickers: Optional[List[str]], text: str,
                       limit: int = 5) -> List[Dict[str, Any]]:
        """同 ticker + 话题重合的正资产（Ind 先验），带 summary 渲染行。"""
        q_words = _words(text)
        q_tickers = {str(t).upper() for t in (tickers or [])}
        scored = []
        for a in self._assets.values():
            if a.get("kind") != "positive" or not self._version_ok(a):
                continue
            score = 2 * len(q_tickers & set(a.get("tickers") or []))
            score += len(q_words & set(a.get("topic_words") or []))
            if score > 0:
                scored.append((score, a))
        scored.sort(key=lambda t: (-t[0], -int(t[1].get("n_verified") or 1)))
        out = []
        for _, a in scored[:limit]:
            gar = str((a.get("primitive") or {}).get("gar") or "")
            head = gar.splitlines()[0] if gar else str(
                (a.get("primitive") or {}).get("premise"))[:120]
            gloss = str((a.get("primitive") or {}).get("premise") or "")[:100]
            a = dict(a)
            a["summary"] = (
                f"{head}\n      gloss: {gloss}"
                f"  [verified x{a.get('n_verified') or 1}"
                f"{', ' + a['confidence_level'] if a.get('confidence_level') else ''}]")
            out.append(a)
        return out

    def dead_fingerprints(self) -> set:
        """同 KG 版本的负资产指纹集（候选剔除用）。

        同指纹有正资产时正资产优先——极端情况下规则跨运行翻转
        （理论上同版本静态图不会），宁可是候选白跑一轮核查，
        也不能把已验证成立的规则挡在候选空间外。"""
        pos = {a["fp"] for a in self._assets.values()
               if a.get("kind") == "positive" and self._version_ok(a)}
        return {a["fp"] for a in self._assets.values()
                if a.get("kind") == "negative" and self._version_ok(a)} - pos
