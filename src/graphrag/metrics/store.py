"""指标表查询接口：为 AGQ 数值算子提供结构化入参。

用法：
    store = MetricStore("outputs/indexes/metrics.parquet")
    rows = store.query(ticker="TXN", metric_contains="revenue", year=2022)
    cmp = store.compare_years(ticker="AMD", keywords="deferred tax intangibles",
                              year_a=2022, year_b=2023)

性能设计：主查询走 metrics_slim.parquet（无 sentence 列，加载/过滤快一个
量级）；sentence 列只在需要证据原文时按行号回查全量表。

规则版抽取的指标名是近似值（就近实义词序列/表格行标签），匹配一律
子串包含（多词 AND、词序不限），调用方自行判断语义。
"""
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


class MetricStore:
    """指标表（metrics.parquet）的加载与查询。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.slim_path = self.path.with_name(self.path.stem + "_slim.parquet")
        self._slim: Optional[pd.DataFrame] = None
        self._full: Optional[pd.DataFrame] = None

    def _load_slim(self) -> pd.DataFrame:
        if self._slim is None:
            src = self.slim_path if self.slim_path.exists() else self.path
            df = pd.read_parquet(src)
            if "sentence" in df.columns:
                df = df.drop(columns=["sentence"])
            self._slim = df
        return self._slim

    def _load_full(self) -> pd.DataFrame:
        if self._full is None:
            self._full = pd.read_parquet(self.path)
        return self._full

    @staticmethod
    def _word_mask(series: pd.Series, words: str) -> pd.Series:
        """多个词全部出现（AND，词序不限）。

        连字符归一化为空格：LLM 常写 "grant-date fair value"，
        而指标表记作 "grant date"，不统一会漏配。"""
        mask = pd.Series(True, index=series.index)
        for word in words.lower().replace("-", " ").split():
            mask &= series.str.contains(word, na=False, regex=False)
        return mask

    def _sentences_of(self, positions: List[int], limit: int = 3) -> List[str]:
        """按行号从全量表取证据原句。"""
        full = self._load_full()
        return full["sentence"].iloc[positions[:limit]].tolist()

    def evidence_of(self, positions: List[int], limit: int = 3) -> List[str]:
        """证据串：表格行有章节标题时前缀 "§ section ||"（消歧/语境守卫用），
        无 section 列（旧表）或为空时退化为原句。"""
        full = self._load_full()
        has_sec = "section" in full.columns
        out = []
        for pos in positions[:limit]:
            s = str(full["sentence"].iloc[pos])
            sec = full["section"].iloc[pos] if has_sec else None
            if isinstance(sec, str) and sec:
                out.append(f"§ {sec} || {s}")
            else:
                out.append(s)
        return out

    def rows_by_value(
        self,
        values: List[float],
        ticker: Optional[str] = None,
        year: Optional[int] = None,
        tol: float = 0.02,
        limit: int = 50,
    ) -> pd.DataFrame:
        """值锚定反查：数值落在任一给定值 ±tol 内的行（可按 ticker/year 收窄）。

        供"问题自带金额锚点"的场景定位指标行——如问题明说
        "reported at $35 million in 2021"，$35M×2021 即定位锚点，
        命中行的 ticker/metric 都是可审计的证据，不靠猜。"""
        df = self._load_slim()
        mask = pd.Series(False, index=df.index)
        for tv in values:
            if tv:
                mask |= (df["value"] - tv).abs() / max(abs(tv), 1e-9) <= tol
        if ticker:
            mask &= df["ticker"].astype(str).str.upper() == ticker.upper()
        if year is not None:
            mask &= df["period_year"] == float(year)
        return df[mask].head(limit)

    def query(
        self,
        ticker: Optional[str] = None,
        metric_contains: Optional[str] = None,
        sentence_contains: Optional[str] = None,
        year: Optional[int] = None,
        filing_year: Optional[int] = None,
        unit: Optional[str] = None,
        segment_contains: Optional[str] = None,
        kind: Optional[str] = None,
        with_evidence: bool = False,
        limit: int = 50,
    ) -> List[dict]:
        """按条件过滤指标记录（全部条件可选，AND 语义）。

        - metric_contains：匹配指标名/行标签（近似，词序不限）；
        - sentence_contains：匹配原句全文（慢，触发全量表加载，慎用）；
        - year：归属年份（句内/表头）；filing_year：所属申报年份。
        """
        df = self._load_slim()
        mask = pd.Series(True, index=df.index)
        if ticker:
            mask &= df["ticker"].astype(str).str.upper() == ticker.upper()
        if metric_contains:
            mask &= self._word_mask(df["metric"], metric_contains)
        if year is not None:
            mask &= df["period_year"] == year
        if filing_year is not None:
            mask &= df["filing_year"] == filing_year
        if unit:
            mask &= df["unit"] == unit
        if segment_contains:
            mask &= df["segment"].astype(str).str.contains(
                segment_contains.lower(), na=False, regex=False
            )
        if kind:
            mask &= df["kind"] == kind
        if sentence_contains:
            full = self._load_full()
            mask &= self._word_mask(full["sentence"].str.lower(), sentence_contains)
        sub = df[mask].head(limit)
        records = sub.to_dict("records")
        if with_evidence:
            full = self._load_full()
            for rec, pos in zip(records, sub.index):
                rec["sentence"] = full["sentence"].iloc[pos]
        return records

    @staticmethod
    def _cluster_rows(sub: pd.DataFrame) -> List[dict]:
        """尾数聚类：v / 1000^k 归一到 [1, 1000) 为簇键，
        未换算原始值（"56,998"）与已换算值（5.6998e10）归同簇。

        返回 [{value, count, positions}]，按 count 降序、代表值绝对值降序；
        positions 只含本簇行号（证据句与簇一一对应，供消歧/取证）。"""
        clusters: Dict[float, List] = {}
        for pos, v in zip(sub.index.tolist(), sub["value"].tolist()):
            if not v:
                continue
            base = abs(v)
            while base >= 1000:
                base /= 1000.0
            clusters.setdefault(round(base, 6), []).append((pos, v))
        out = []
        for members in clusters.values():
            rep = max(members, key=lambda pv: abs(pv[1]))
            out.append({"value": rep[1], "count": len(members),
                        "positions": [p for p, _ in members]})
        out.sort(key=lambda c: (-c["count"], -abs(c["value"])))
        return out

    def value_for(
        self,
        ticker: str,
        keywords: str,
        year: int,
        unit: str = "USD",
        min_count: int = 2,
        picker=None,
    ) -> Optional[dict]:
        """单年单指标取值：尾数聚类 + 计数投票。

        返回 {value, strong, n_matched, positions}；strong=True 表示值在
        多处重复出现（≥min_count），否则回退到单次出现的最大绝对值（弱证据）。
        无匹配返回 None。

        picker（可选，消歧钩子）：多簇时调用 picker(clusters, info)——
        返回簇 dict 用它替代投票结果；返回 "none" 表示明确无匹配（→ None）；
        返回 None 回退计数投票。info 含 ticker/keywords/year/unit。
        """
        df = self._load_slim()
        mask = df["ticker"].astype(str).str.upper() == ticker.upper()
        mask &= df["unit"] == unit
        mask &= self._word_mask(df["metric"], keywords)
        mask &= df["period_year"] == float(year)
        sub = df[mask]
        if sub.empty:
            return None
        clusters = self._cluster_rows(sub)
        if not clusters:
            return None

        if picker is not None and len(clusters) >= 2:
            chosen = picker(clusters, {"ticker": ticker, "keywords": keywords,
                                       "year": year, "unit": unit})
            if chosen == "none":
                return None
            if isinstance(chosen, dict):
                return {"value": chosen["value"],
                        "strong": chosen["count"] >= min_count,
                        "n_matched": len(sub), "positions": chosen["positions"]}

        # 计数投票：clusters 已按 count/abs 排序，首个 strong 簇即胜者；
        # 无 strong 时退化为单次值中绝对值最大者（弱证据）
        best = clusters[0]
        strong = best["count"] >= min_count
        return {"value": best["value"], "strong": strong,
                "n_matched": len(sub), "positions": best["positions"]}

    def _narrative_confirms(
        self,
        ticker: str,
        keywords: str,
        year: int,
        value: float,
        tolerance: float = 0.02,
    ) -> Optional[bool]:
        """叙述路径交叉验证：同一 (ticker, 指标, 年份) 的正文叙述里
        是否存在 ±tolerance 内的同值数字。

        返回 True/False/None（无叙述证据 = 无意见）。
        叙述与表格是两条独立抽取路径，一致才是真的"可复现"。
        """
        df = self._load_slim()
        mask = df["ticker"].astype(str).str.upper() == ticker.upper()
        mask &= df["kind"] == "narrative"
        mask &= self._word_mask(df["metric"], keywords)
        mask &= df["period_year"] == float(year)
        vals = df.loc[mask, "value"]
        if vals.empty:
            return None
        return bool(((vals - value).abs() / max(abs(value), 1e-9) <= tolerance).any())

    def compare_years(
        self,
        ticker: str,
        keywords: str,
        year_a: int,
        year_b: int,
        unit: str = "USD",
        min_count: int = 2,
        picker=None,
    ) -> Optional[dict]:
        """两年同指标对比：返回 diff/ratio（compare 算子的直接入参）。

        任一年份无值则返回 None（诚实缺失，不猜）。
        每个胜出的值附带叙述路径交叉验证标记（narrative_a/b）。
        picker：多簇消歧钩子，见 value_for。
        """
        ra = self.value_for(ticker, keywords, year_a, unit, min_count, picker)
        rb = self.value_for(ticker, keywords, year_b, unit, min_count, picker)
        if ra is None or rb is None:
            return None
        a, b = ra["value"], rb["value"]
        diff = b - a
        # 方向是计算值的属性，由符号唯一决定（增/降/平）——下游渲染
        # 与 Syn 综合以此为准，题干的预设方向词（"increase"）无权覆盖
        direction = "increase" if diff > 0 else ("decrease" if diff < 0
                                                 else "flat")
        # 量级护栏：同一指标跨年差 100 倍以上，几乎必然是一侧换算缺失
        # （如 "60,841" 原始值 vs 5.38e10 已换算值），宁可缺失不猜数
        scale_suspect = (
            min(abs(a), abs(b)) > 0 and max(abs(a), abs(b)) / min(abs(a), abs(b)) > 100
        )
        narrative_a = self._narrative_confirms(ticker, keywords, year_a, a)
        narrative_b = self._narrative_confirms(ticker, keywords, year_b, b)
        evidence = self.evidence_of(ra["positions"] + rb["positions"])
        return {
            "kind": "compare",
            "ticker": ticker, "keywords": keywords,
            "unit": unit,
            "year_a": year_a, "value_a": a,
            "year_b": year_b, "value_b": b,
            "diff": diff, "ratio": diff / a if a else None,
            "direction": direction,
            "n_matched": ra["n_matched"] + rb["n_matched"],
            # 两年都有重复证据才算强结论（可复现级的最低要求）
            "strong": ra["strong"] and rb["strong"],
            "scale_suspect": scale_suspect,
            "narrative_a": narrative_a, "narrative_b": narrative_b,
            "evidence": evidence,
        }

    def series_for(
        self,
        ticker: str,
        keywords: str,
        unit: str = "USD",
    ) -> List[tuple]:
        """单公司单指标的时间序列：[(year, value)] 按年升序。

        每年内做与 value_for 相同的尾数聚类计数投票；
        剔除偏离序列中位量级 >100× 的点（换算错误护栏）。
        供预测型回测使用。"""
        df = self._load_slim()
        mask = df["ticker"].astype(str).str.upper() == ticker.upper()
        mask &= df["unit"] == unit
        mask &= self._word_mask(df["metric"], keywords)
        sub = df.loc[mask, ["period_year", "value"]].dropna()
        points = []
        for year, grp in sub.groupby("period_year"):
            clusters = self._cluster_rows(grp)
            if clusters:
                points.append((int(year), clusters[0]["value"]))
        points.sort()
        if points:
            import statistics
            med = statistics.median(abs(v) for _, v in points)
            if med > 0:
                points = [(y, v) for y, v in points
                          if v == 0 or med / 100 <= abs(v) <= med * 100]
        return points

    def panel_values(
        self,
        keywords: str,
        unit: str = "USD",
        min_count: int = 2,
    ) -> Dict[tuple, dict]:
        """面板取值：某指标跨全部 ticker、全部年份的值表。

        返回 {(ticker, period_year): {"value": v, "strong": bool}}，
        每个 (ticker, year) 内做与 value_for 相同的尾数聚类计数投票。
        供处方型行动集构建（跨公司 ΔY 比较）使用。"""
        df = self._load_slim()
        mask = df["unit"] == unit
        mask &= self._word_mask(df["metric"], keywords)
        sub = df.loc[mask, ["ticker", "period_year", "value"]].dropna()
        out: Dict[tuple, dict] = {}
        for (ticker, year), grp in sub.groupby(["ticker", "period_year"]):
            clusters = self._cluster_rows(grp)
            if not clusters:
                continue
            best = clusters[0]
            out[(str(ticker), int(year))] = {
                "value": best["value"],
                "strong": best["count"] >= min_count,
            }
        return out

    def ratio_of(
        self,
        ticker: str,
        numerator_keywords: str,
        denominator_keywords: str,
        year: int,
        unit: str = "USD",
        min_count: int = 2,
        picker=None,
    ) -> Optional[dict]:
        """单年两指标之比："X 占 Y 的百分比" 类问题的直接入参。
        picker：多簇消歧钩子，见 value_for。"""
        rn = self.value_for(ticker, numerator_keywords, year, unit, min_count, picker)
        rd = self.value_for(ticker, denominator_keywords, year, unit, min_count, picker)
        if rn is None or rd is None or not rd["value"]:
            return None
        a, b = rn["value"], rd["value"]
        ratio = a / b
        # 占比绝对值 >150% 通常是两侧量级不一致或指标不匹配
        scale_suspect = abs(ratio) > 1.5
        narrative_num = self._narrative_confirms(ticker, numerator_keywords, year, a)
        narrative_den = self._narrative_confirms(ticker, denominator_keywords, year, b)
        evidence = self.evidence_of(rn["positions"] + rd["positions"])
        return {
            "kind": "ratio",
            "ticker": ticker,
            "unit": unit,
            "numerator": numerator_keywords, "denominator": denominator_keywords,
            "year": year, "value_num": a, "value_den": b,
            "ratio": ratio, "percentage": ratio * 100,
            "n_matched": rn["n_matched"] + rd["n_matched"],
            "strong": rn["strong"] and rd["strong"],
            "scale_suspect": scale_suspect,
            "narrative_a": narrative_num, "narrative_b": narrative_den,
            "evidence": evidence,
        }
