"""行动集构建（处方型查询的核心）：从历史数据搜索 argmax P(Y | do(a), X)。

对应论文 2.5.1 的处方型分支：确立 X（当前状态）与行动集 A 后，
在 A 上估计各行动对目标 Y 的效应，取因果强度最强的行动作为候选方案。

数据与估计策略（观测数据，无随机化，因此可信等级封顶 CONTRIBUTORY）：

- 候选行动 a：行动事件表（action_events.parquet）中的
  (relationship, target) 组合，实例为 (ticker, year)——某公司在某申报年
  披露了该行动；
- 处理组：行动发生年 t 的 (ticker, t)；对照组：同年窗内未采取该行动、
  且目标指标有值的公司-年；
- 效应：Y 从 t 到 t+1 的相对变化 r = (Y_{t+1} - Y_t) / |Y_t|
  （相对变化跨公司可比，量纲/换算误差在比值中抵消）；
  **行动年先于业绩变化年**，时间顺序保证效应方向性；
- ATE 估计（秩效应 / rank-biserial）：把全部 (处理组 ∪ 对照组) 的 r
  转秩，effect = 2U/(n_t·n_c) - 1 ∈ [-1, 1]——处理组随机优于对照组的
  概率净胜。有界、对离群值/符号翻转免疫（loss 类指标 (v0<0→v1>0) 的
  相对变化会把任何均值/中位数打爆，矩估计不可信）；
  方向一致（increase 时 effect>0 且 |effect| ≥ 0.2，
  **且处理组内 ≥60% 样本高于对照组中位数**）才计为有效行动；
- support 计**不同公司数**而非 (ticker, year) 对数——同一公司多年重复
  披露同一行动只算一个独立证据；
- 强度 = |effect| × log(1 + n_companies)；
- 护栏：|r| > 5 的样本视为换算错误剔除；独立公司数 < min_support 不出集；
- treated_median/control_median 作为描述性统计一并返回（仅供人读，
  不参与判定）。
"""
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

# 相对变化的离群上限（跨年 5 倍以上几乎必然是抽取/换算错误）
_MAX_ABS_RETURN = 5.0
# |Y_t| 过小会使相对变化爆炸，过滤
_MIN_BASE = 1e-6
# 有效行动的处理组内一致性下限（高于对照组中位数的样本比例）
_MIN_CONSISTENCY = 0.6
# 秩效应量的最小幅度（|rank-biserial|，避免"显著但微不足道"的行动）
_MIN_EFFECT = 0.2


def _median(values: List[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def _rank_biserial(r_t: List[float], r_c: List[float]) -> float:
    """rank-biserial 效应量：2U/(n_t·n_c) - 1 ∈ [-1, 1]。

    平均秩处理并列；纯 numpy 实现，避免 scipy 依赖。"""
    import numpy as np
    t = np.asarray(r_t)
    c = np.asarray(r_c)
    n_t, n_c = len(t), len(c)
    allv = np.concatenate([t, c])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    # 并列组平均秩
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[:n_t].sum() - n_t * (n_t + 1) / 2.0
    return 2.0 * u / (n_t * n_c) - 1.0


class ActionSetBuilder:
    """处方型行动集构建器。

    metric_store：MetricStore（面板值来源）；
    events_path：action_events.parquet（离线构建，见
    scripts/build_action_events.py）。"""

    def __init__(self, metric_store: Any, events_path: str) -> None:
        self.metric_store = metric_store
        self.events_path = Path(events_path)
        self._events: Optional[pd.DataFrame] = None

    def _load_events(self) -> pd.DataFrame:
        if self._events is None:
            self._events = pd.read_parquet(self.events_path)
        return self._events

    def available(self) -> bool:
        return self.events_path.exists()

    def build(
        self,
        keywords: str,
        direction: str = "increase",
        min_support: int = 3,
        max_actions: int = 10,
    ) -> Dict[str, Any]:
        """搜索行动集：返回按因果强度排序的候选行动列表。

        keywords：目标指标 Y 的关键词（同 MetricStore 的近似匹配）；
        direction：期望 Y 的变化方向（"increase" / "decrease"）。
        返回 {"keywords", "direction", "n_pairs", "actions": [...]}；
        actions 每项含 action/effect/n_companies/direction_ok/examples。"""
        panel = self.metric_store.panel_values(keywords)
        returns = self._year_returns(panel)
        events = self._load_events()
        out_actions: List[dict] = []
        if not returns or events.empty:
            return {"keywords": keywords, "direction": direction,
                    "n_pairs": len(returns), "actions": []}

        all_keys = set(returns)
        grouped = events.groupby(["relationship", "target"], sort=False)
        for (rel, target), grp in grouped:
            treated_keys = set(zip(grp["ticker"].astype(str), grp["year"].astype(int)))
            r_t = [returns[k] for k in treated_keys if k in returns]
            # support 计不同公司数：同一公司多年重复披露只算一个独立证据
            n_companies = len({k[0] for k in treated_keys if k in returns})
            if n_companies < min_support:
                continue
            r_c = [returns[k] for k in all_keys - treated_keys]
            if len(r_c) < min_support:
                continue
            effect = _rank_biserial(r_t, r_c)
            med_t, med_c = _median(r_t), _median(r_c)
            # 一致性：处理组样本中优于对照组中位数（按期望方向）的比例
            if direction == "increase":
                consistency = sum(1 for r in r_t if r > med_c) / len(r_t)
                direction_ok = (effect >= _MIN_EFFECT
                                and consistency >= _MIN_CONSISTENCY)
            else:
                consistency = sum(1 for r in r_t if r < med_c) / len(r_t)
                direction_ok = (effect <= -_MIN_EFFECT
                                and consistency >= _MIN_CONSISTENCY)
            strength = abs(effect) * math.log1p(n_companies)
            examples = self._examples(grp, returns, treated_keys)
            out_actions.append({
                "action": f"{rel} → {target}",
                "relationship": rel,
                "target": str(target),
                "effect": float(effect),
                "treated_median": float(med_t),
                "control_median": float(med_c),
                "n_treated": len(r_t),
                "n_companies": n_companies,
                "n_control": len(r_c),
                "consistency": consistency,
                "direction_ok": direction_ok,
                "strength": strength,
                "examples": examples,
            })
        # 方向一致的优先，按因果强度排序
        out_actions.sort(key=lambda a: (not a["direction_ok"], -a["strength"]))
        return {"keywords": keywords, "direction": direction,
                "n_pairs": len(returns), "actions": out_actions[:max_actions]}

    @staticmethod
    def _year_returns(panel: Dict[tuple, dict]) -> Dict[tuple, float]:
        """面板值 → 相邻年相对变化 R[(ticker, t)] = (Y_{t+1} - Y_t) / |Y_t|。

        基期过小或相对变化越界的剔除（换算错误护栏）。"""
        returns: Dict[tuple, float] = {}
        for (ticker, year), rec in panel.items():
            nxt = panel.get((ticker, year + 1))
            if nxt is None:
                continue
            v0, v1 = rec["value"], nxt["value"]
            if abs(v0) < _MIN_BASE:
                continue
            r = (v1 - v0) / abs(v0)
            if abs(r) > _MAX_ABS_RETURN:
                continue
            returns[(ticker, year)] = r
        return returns

    @staticmethod
    def _examples(grp: pd.DataFrame, returns: Dict[tuple, float],
                  treated_keys: set, limit: int = 3) -> List[dict]:
        """处理组中有 ΔY 证据的代表实例（引文用）。"""
        rows = []
        for rec in grp.to_dict("records"):
            key = (str(rec["ticker"]), int(rec["year"]))
            if key not in returns or key not in treated_keys:
                continue
            rows.append({
                "ticker": key[0], "year": key[1],
                "delta_pct": returns[key],
                "chunk_text": str(rec.get("sample_text") or ""),
                "source_file": rec.get("source_file"),
            })
            if len(rows) >= limit:
                break
        return rows
