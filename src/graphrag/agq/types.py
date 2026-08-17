"""AGQ 核心类型定义。

对应论文 2.5.1：统一答案形态 (a_τ, E, C, ℓ)，
即"类型化结论 — 数据证据 — 计算过程 — 可信等级"。
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List


class AnalysisType(Enum):
    """事实型 + 四类分析（Gartner GAAM 分层扩展）。

    事实型：答案已在图谱中（实体/关系/属性），纯查找，无计算；
    四类分析型：结论需计算形成（见各通道）。"""

    FACTUAL = "factual"          # 事实：图谱中已有的实体/关系/属性，直接返回
    DESCRIPTIVE = "descriptive"    # 描述：聚合/比较/趋势（基础类型）
    DIAGNOSTIC = "diagnostic"      # 诊断：为什么发生（候选解释核查）
    PREDICTIVE = "predictive"      # 预测：将会发生什么（模型 + 历史回测）
    PRESCRIPTIVE = "prescriptive"  # 处方：如何促成结果（约束求解）


class CandidateStatus(Enum):
    """候选规则基元的三值判定 + 生命周期状态。

    KG 不完备时，未匹配到不能直接视为反例，故需要第三态 UNKNOWN。
    """

    PROPOSED = "proposed"      # 已构造，待核查
    SUPPORTED = "supported"    # 数据支持（满足类型化成立条件）
    REFUTED = "refuted"        # 存在关键反例，明确拒绝
    UNKNOWN = "unknown"        # 证据不足，暂不接受也不拒绝
    SUSPENDED = "suspended"    # 暂缓（预算耗尽或依赖未决）


class Confidence(Enum):
    """结论可信等级 ℓ：表述强度不得超过证据支持的等级。

    由强到弱：可复现 > 贡献性 > 关联性 > 证据不足。
    因果性（CAUSAL）需额外满足时间顺序、混杂控制、干预/反事实识别，
    当前骨架不主动授予该等级。
    """

    REPRODUCIBLE = "reproducible"  # 描述性结论，计算过程可复现
    CONTRIBUTORY = "contributory"  # 诊断：有指标分解/归因支撑
    ASSOCIATIVE = "associative"    # 诊断：仅支持度/置信度/稳定性支撑
    INSUFFICIENT = "insufficient"  # 证据不足，结论不进入答案


@dataclass
class TypedAnswer:
    """AGQ 统一答案四元组 (a_τ, E, C, ℓ)。"""

    analysis_type: AnalysisType
    conclusion: Any                    # a_τ：聚合值/差异/解释/预测值/方案
    evidence: List[dict] = field(default_factory=list)   # E：事实、聚合轨迹、支持实例、反例
    process: List[dict] = field(default_factory=list)    # C：规则基元链 + 算子执行记录（可重放）
    confidence: Confidence = Confidence.INSUFFICIENT     # ℓ：可信等级

    def to_dict(self) -> dict:
        return {
            "analysis_type": self.analysis_type.value,
            "conclusion": self.conclusion,
            "evidence": self.evidence,
            "process": self.process,
            "confidence": self.confidence.value,
        }
