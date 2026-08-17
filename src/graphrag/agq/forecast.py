"""预测型通道：滚动回测（backtest）+ 透明单变量预测方法。

对应论文 2.5.1 的预测型分支：确立 X（历史序列）后，Y（未来值）由算法
推出；**Y 未发生，无法做图核查**——验证对象是"产生预测的方法"而非
预测值本身：

- **时间隔离（红线）**：原点 t 的预测只用 t 之前的数据拟合，
  与 t 的真实值对比得误差；任何泄漏（用全段拟合回"测"历史）都会让
  误差虚假地小；
- 对每个候选方法做滚动原点回测，选 median APE 最小者出预测；
- 成立条件（供 Ver）：回测窗口数 ≥ min_windows 且 median APE ≤ 阈值；
- 可信等级封顶 CONTRIBUTORY：历史准不代表未来准。

方法集保持透明可审计（骨架原则）：naive / drift（平均绝对增量）/
linear（最小二乘外推）——全部符号安全（loss 类负值序列可用）。
"""
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple

# APE 上限：超过视为该窗口完全失准（截断防爆炸，median 本就稳健）
_MAX_APE = 5.0
_MIN_BASE = 1e-9

Series = List[Tuple[int, float]]


def _naive(hist: Series) -> Optional[float]:
    return hist[-1][1] if hist else None


def _drift(hist: Series) -> Optional[float]:
    """平均绝对增量外推：v_last + mean(Δv)。符号安全，对量纲一致敏感。"""
    if len(hist) < 2:
        return None
    deltas = [v1 - v0 for (_, v0), (_, v1) in zip(hist, hist[1:])]
    return hist[-1][1] + sum(deltas) / len(deltas)


def _linear(hist: Series) -> Optional[float]:
    """最小二乘线性外推到下一年。"""
    n = len(hist)
    if n < 2:
        return None
    xs = [y for y, _ in hist]
    ys = [v for _, v in hist]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if not sxx:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in hist)
    slope = sxy / sxx
    intercept = my - slope * mx
    return intercept + slope * (hist[-1][0] + 1)


METHODS: Dict[str, Callable[[Series], Optional[float]]] = {
    "naive": _naive,
    "drift": _drift,
    "linear": _linear,
}


def backtest(series: Series, method: Callable[[Series], Optional[float]],
             min_history: int = 3) -> List[dict]:
    """滚动原点回测：原点 t 只用 <t 的数据拟合，预测 t 并与真实值对比。

    series：[(year, value)] 按年升序。返回每窗口 {origin, pred, actual, ape}。
    """
    windows = []
    for i in range(min_history, len(series)):
        pred = method(series[:i])
        if pred is None:
            continue
        year, actual = series[i]
        ape = min(abs(pred - actual) / max(abs(actual), _MIN_BASE), _MAX_APE)
        windows.append({"origin": year, "pred": pred,
                        "actual": actual, "ape": ape})
    return windows


def backtest_and_forecast(series: Series, min_history: int = 3,
                          methods: Optional[Dict[str, Callable]] = None
                          ) -> Optional[Dict[str, Any]]:
    """每种方法回测，选 median APE 最小者；用全序列外推下一年。

    返回 {"method", "predicted_year", "predicted_value", "median_ape",
    "mape", "n_windows", "windows", "all_methods"}；序列不足返回 None。"""
    methods = methods or METHODS
    if len(series) < min_history + 1:
        return None
    best: Optional[Dict[str, Any]] = None
    summary: Dict[str, dict] = {}
    for name, fn in methods.items():
        windows = backtest(series, fn, min_history=min_history)
        if not windows:
            continue
        apes = [w["ape"] for w in windows]
        rec = {"median_ape": statistics.median(apes),
               "mape": sum(apes) / len(apes),
               "n_windows": len(windows), "windows": windows}
        summary[name] = rec
        if best is None or rec["median_ape"] < best["median_ape"]:
            best = {"method": name, **rec}
    if best is None:
        return None
    pred = methods[best["method"]](series)
    if pred is None:
        return None
    return {
        "method": best["method"],
        "predicted_year": series[-1][0] + 1,
        "predicted_value": pred,
        "median_ape": best["median_ape"],
        "mape": best["mape"],
        "n_windows": best["n_windows"],
        "windows": best["windows"],
        "all_methods": {k: {"median_ape": v["median_ape"],
                            "n_windows": v["n_windows"]}
                        for k, v in summary.items()},
    }
