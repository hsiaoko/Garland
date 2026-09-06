"""分析算子：规定各类型结论"如何计算"与"何时成立"。

对应论文 2.2.1 / 2.5.1：GAR 只规定"考察什么关系"，
分析算子规定计算方式和成立条件。每个算子：

- compute(instances, params) -> OperatorResult：对匹配实例做类型化计算；
- holds(result, validity) -> bool：按成立条件判断结论能否进入答案。
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List


@dataclass
class OperatorResult:
    """算子计算结果。"""

    value: Any                       # 计算值（聚合值/差异/相关系数/贡献率…）
    n_instances: int = 0             # 参与计算的实例数
    detail: Dict[str, Any] = field(default_factory=dict)  # 计算轨迹（可复现）


class AnalysisOperator:
    """分析算子基类。"""

    name = "base"
    analysis_types = ()  # 适用的分析类型

    def compute(self, instances: List[dict], params: Dict[str, Any]) -> OperatorResult:
        raise NotImplementedError

    def holds(self, result: OperatorResult, validity: Dict[str, Any]) -> bool:
        """成立条件：默认要求实例数达到 min_support。"""
        return result.n_instances >= validity.get("min_support", 1)


class AggregateOperator(AnalysisOperator):
    """聚合算子（描述类基础）：sum/avg/count/min/max。"""

    name = "aggregate"
    analysis_types = ("descriptive",)

    def compute(self, instances: List[dict], params: Dict[str, Any]) -> OperatorResult:
        field_name = params.get("field")
        if not field_name:
            return OperatorResult(value=len(instances), n_instances=len(instances),
                                  detail={"func": "count", "reason": "no field given"})
        func: Callable = params.get("func", "count")
        values = [i.get(field_name) for i in instances if i.get(field_name) is not None]
        if func == "count":
            value = len(values)
        elif not values:
            value = None
        elif func == "sum":
            value = sum(values)
        elif func == "avg":
            value = sum(values) / len(values)
        elif func == "min":
            value = min(values)
        elif func == "max":
            value = max(values)
        else:
            raise ValueError(f"unknown aggregate func: {func}")
        return OperatorResult(
            value=value, n_instances=len(values),
            detail={"func": func, "field": field_name, "n": len(values)},
        )


class CompareOperator(AnalysisOperator):
    """比较算子（描述类）：两组实例的差值/比率，用于趋势与同比。"""

    name = "compare"
    analysis_types = ("descriptive",)

    def compute(self, instances: List[dict], params: Dict[str, Any]) -> OperatorResult:
        field_name = params.get("field")
        split_by = params.get("split_by")
        if not field_name or not split_by or "a" not in params or "b" not in params:
            return OperatorResult(value=None, n_instances=0,
                                  detail={"reason": "field/split_by/a/b required"})
        group_a = [i[field_name] for i in instances
                   if i.get(split_by) == params["a"] and i.get(field_name) is not None]
        group_b = [i[field_name] for i in instances
                   if i.get(split_by) == params["b"] and i.get(field_name) is not None]
        sum_a, sum_b = sum(group_a), sum(group_b)
        diff = sum_b - sum_a
        ratio = diff / sum_a if sum_a else None
        return OperatorResult(
            value={"a": sum_a, "b": sum_b, "diff": diff, "ratio": ratio},
            n_instances=len(group_a) + len(group_b),
            detail={"split_by": split_by, "group_a": params["a"], "group_b": params["b"]},
        )


class CorrelateOperator(AnalysisOperator):
    """关联算子（诊断类）：候选前提 X 与目标 Y 的支持度/置信度。"""

    name = "correlate"
    analysis_types = ("diagnostic",)

    def compute(self, instances: List[dict], params: Dict[str, Any]) -> OperatorResult:
        n_total = len(instances)
        n_x = sum(1 for i in instances if i.get("_premise_match"))
        n_xy = sum(1 for i in instances if i.get("_premise_match") and i.get("_target_match"))
        support = n_xy / n_total if n_total else 0.0
        confidence = n_xy / n_x if n_x else 0.0
        return OperatorResult(
            value={"support": support, "confidence": confidence},
            n_instances=n_xy,
            detail={"n_total": n_total, "n_premise": n_x, "n_both": n_xy},
        )

    def holds(self, result: OperatorResult, validity: Dict[str, Any]) -> bool:
        # support 正下限：无下限时 5% 支持率也 holds（实测假阳），
        # GAR 惯例要求最小支持度；注意这只管"支持率过低"类假阳，
        # 词法打标虚高的假阳（support 0.2+ 但证据是泛指段）要靠
        # 证据语义审计（backlog），不是阈值能挡的
        return (result.value["support"] >= validity.get("min_support", 0.05)
                and result.value["confidence"] >= validity.get("min_confidence", 0.5))


class ContributeOperator(AnalysisOperator):
    """贡献算子（诊断类）：指标分解，候选因素对目标变化的贡献占比。"""

    name = "contribute"
    analysis_types = ("diagnostic",)

    def compute(self, instances: List[dict], params: Dict[str, Any]) -> OperatorResult:
        total_change = params.get("total_change")     # 目标总变化量（由 Ret 提供）
        factor_change = params.get("factor_change")  # 候选因素的变化量
        if total_change is None or factor_change is None or not total_change:
            return OperatorResult(value=None, n_instances=0,
                                  detail={"reason": "total/factor change unavailable"})
        ratio = factor_change / total_change
        return OperatorResult(
            value={"factor_change": factor_change, "total_change": total_change,
                   "contribution_ratio": ratio},
            n_instances=1,
            detail={},
        )

    def holds(self, result: OperatorResult, validity: Dict[str, Any]) -> bool:
        if result.value is None:
            return False
        return abs(result.value["contribution_ratio"]) >= validity.get("min_contribution", 0.1)


_REGISTRY = {
    op.name: op
    for op in (AggregateOperator(), CompareOperator(), CorrelateOperator(), ContributeOperator())
}


def get_operator(name: str) -> AnalysisOperator:
    if name not in _REGISTRY:
        raise ValueError(f"unknown operator: {name}, available: {list(_REGISTRY)}")
    return _REGISTRY[name]
