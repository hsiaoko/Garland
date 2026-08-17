"""指标抽取层（规则版）：从 chunk 文本抽取结构化数值事实。

设计目标：为 AGQ 数值算子（aggregate/compare/contribute）提供结构化入参，
把埋在非结构化文本里的数字变成可查询的记录：

    "total revenue of $20.03 billion in 2022"
        -> {metric: "total revenue", value: 2.003e10, unit: "USD", period_year: 2022}

规则透明、可审计：每条记录保留原句（sentence）作为证据轨迹的一环。
局限（已知）：不处理表格对齐数字、极性（increase/decrease 由上游语义判定）、
OCR 断词（"m illion"）会漏抽 —— 规则版是 best-effort 的低成本覆盖。
"""
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

# ---------- 数值模式 ----------

_MULTIPLIERS = {
    "million": 1e6, "mm": 1e6, "m": 1e6,
    "billion": 1e9, "bn": 1e9, "b": 1e9,
    "trillion": 1e12, "t": 1e12,
}

# $ 20.03 billion / $257 million / $12.3B / $1,234.5 million dollars
_MONEY_RE = re.compile(
    r"\$\s*(?P<value>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<mult>million|billion|trillion|mm|bn|m|b|t)?\b"
    r"(?:\s*dollars)?",
    re.IGNORECASE,
)

# 12.3% / 12.3 percent / 12.3 per cent
_PERCENT_RE = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?:%|percent\b|per\s+cent\b)",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# Other segment / Embedded Processing and Other segment
_SEGMENT_RE = re.compile(
    r"\b([A-Z][A-Za-z&]*(?:\s+(?:[A-Z&][A-Za-z&]*|and|of))*)\s+[Ss]egment\b"
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")

# 指标名截取时跳过的虚词
_LEFT_STOP = {
    "of", "the", "in", "and", "or", "to", "a", "an", "was", "were", "is",
    "are", "by", "for", "on", "at", "from", "with", "we", "our", "their",
    "its", "as", "be", "been", "that", "this", "these", "those", "which",
    "approximately", "about", "around", "nearly", "roughly", "over", "than",
    "totaled", "totalled", "amounted", "amounting", "reached", "reaching",
    "grew", "increased", "decreased", "declined", "rose", "fell", "up",
    "down", "compared", "versus", "vs", "equal", "equaling", "equivalent",
    "contributed", "contributing", "generated", "generating", "recorded",
    "recording", "reported", "recognized", "recognised", "represented",
    "representing", "totaling", "consisting", "consisted",
    # 时间/副词/变化量名词单独出现时是噪声
    "fiscal", "year", "years", "quarter", "quarters", "thereafter",
    "respectively", "per", "increase", "decrease", "decline", "growth",
    "change", "changes", "reduction", "ended", "ending",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    # 相对时间词不是指标名（"year-ago period" 会抢在真实指标前面）
    "year-ago", "period", "periods", "ago", "current", "prior", "previous",
    # 量词/单位词不是指标名
    "million", "billion", "trillion", "mm", "bn", "dollars", "percent",
    # 符号词单独处理（见 _SIGN_RE），不作为指标名
    "negative", "minus",
}

_SIGN_RE = re.compile(r"(?:negative|minus)\s*$", re.IGNORECASE)

# ---------- 表格模式（| 分隔的 markdown 风格表格行）----------

# 单元格里的裸数字：3,104 / $ 20.03 / (326) / 64.4 % / (10)%
# （括号 = 会计负数；容忍 $ 和 % 旁边的空格 —— PDF 抽取常带）
_TABLE_NUM_RE = re.compile(r"^\(?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)?\s*%?$")
# 表格量级声明："(in millions)" / "dollars in billions"
_SCALE_RE = re.compile(r"(?:in|dollars\s+in)\s+(thousands|millions|billions)\b",
                       re.IGNORECASE)
_SCALES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
# 表格分隔行 |---|---|
_TABLE_SEP = re.compile(r"^[\s|\-:]+$")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december",
           "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
           "oct", "nov", "dec")


@dataclass
class MetricRecord:
    """一条结构化数值事实。"""

    metric: str            # 数值左侧就近的指标名词（小写）；表格行则为行标签
    value: float           # 归一化数值（million/billion 已换算）
    value_raw: str         # 原始数字字符串
    unit: str              # "USD" | "percent"
    period_year: Optional[int]  # 句内就近年份 / 表头年份（无则 None）
    segment: Optional[str]      # 句内提到的业务分部（无则 None）
    sentence: str          # 原句/原始表格行（证据轨迹）
    kind: str = "narrative"     # narrative（正文）| table（表格行）
    section: Optional[str] = None  # 表格前最近的章节标题行（多簇消歧语境）

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _metric_name(left_ctx: str, max_tokens: int = 6) -> str:
    """从数值左侧语境截取指标名：取最近的实义词序列（≤max_tokens 个）。

    先剥掉分部名（"the Other segment" 等），避免分部名被误当指标。"""
    left_ctx = _SEGMENT_RE.sub(" ", left_ctx)
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]*", left_ctx)
    picked = []
    for tok in reversed(tokens):
        low = tok.lower()
        if low in _LEFT_STOP:
            if picked:
                break          # 已收到实义词，遇到虚词即停
            continue           # 还没收到，跳过紧邻数字的虚词（of/the...）
        picked.append(low)
        if len(picked) >= max_tokens:
            break
    return " ".join(reversed(picked))


def _sign_of(left_ctx: str) -> float:
    """数值紧邻 "negative/minus" 时取负号（如 negative $22 million）。"""
    return -1.0 if _SIGN_RE.search(left_ctx) else 1.0


def _nearest_year(sentence: str, pos: int) -> Optional[int]:
    """句内年份归属：优先数值之后 20 字符内的年份（"VALUE in YEAR" 模式），
    否则取距离最近的。"""
    after, after_dist = None, None
    best, best_dist = None, None
    for m in _YEAR_RE.finditer(sentence):
        dist = abs(m.start() - pos)
        if best_dist is None or dist < best_dist:
            best, best_dist = int(m.group(0)), dist
        if 0 < m.start() - pos <= 20 and (after_dist is None or m.start() - pos < after_dist):
            after, after_dist = int(m.group(0)), m.start() - pos
    return after if after is not None else best


def _segment_of(sentence: str, pos: int) -> Optional[str]:
    """分部名归属：优先在数值之前结束的分部提及（"<Segment> segment ... $X"），
    否则取之后最近的。"""
    before, before_end = None, None
    after, after_dist = None, None
    for m in _SEGMENT_RE.finditer(sentence):
        name = re.sub(r"^(?:the|a|an)\s+", "", m.group(1), flags=re.IGNORECASE)
        name = (name + " segment").lower()
        if m.end() <= pos:
            if before_end is None or m.end() > before_end:
                before, before_end = name, m.end()
        else:
            dist = m.start() - pos
            if after_dist is None or dist < after_dist:
                after, after_dist = name, dist
    return before if before is not None else after


def _year_of_header_cell(cell: str) -> Optional[re.Match]:
    """表头年份单元格判定：裸年份（"2023"）或含年份的文本（"July 27, 2024"）。

    裸 4 位年份虽匹配 _TABLE_NUM_RE，但 _table_cell_value 会把纯年份排除在
    数据值之外——它唯一的语义就是表头。10-K 大量表头是 "| 2024 | 2023 |"
    形式，不认它会导致整表 period_year=None（无法按年查询）。"""
    c = cell.strip()
    m = _YEAR_RE.search(c)
    if not m:
        return None
    if _YEAR_RE.fullmatch(c):
        return m
    return None if _TABLE_NUM_RE.match(c) else m


def _table_cell_value(cell: str, scale: float) -> Optional[tuple]:
    """解析表格单元格数字：返回 (value, unit) 或 None。

    括号表示负数（会计惯例）；% 后缀为百分比；其余按表格量级声明换算。"""
    if not _TABLE_NUM_RE.match(cell):
        return None
    cleaned = (cell.replace("(", "").replace(")", "").replace("$", "")
               .replace("%", "").replace(",", "").strip())
    # 纯年份不是数值指标
    if _YEAR_RE.fullmatch(cleaned):
        return None
    neg = cell.startswith("(")
    unit = "percent" if cell.rstrip().endswith("%") else "USD"
    try:
        v = float(cleaned)
    except ValueError:
        return None
    if neg:
        v = -v
    return (v if unit == "percent" else v * scale), unit


def _merge_month_cells(cells: List[str]) -> List[str]:
    """表头里被拆开的日期合并：
    "July" | "29, 2023" 或 "July 27," | "2024" -> 一个含年份的单元格。"""
    merged = []
    i = 0
    while i < len(cells):
        c = cells[i]
        has_month = any(m in c.lower() for m in _MONTHS)
        if (has_month and not _YEAR_RE.search(c)
                and i + 1 < len(cells) and _YEAR_RE.search(cells[i + 1])):
            merged.append(c + " " + cells[i + 1])
            i += 2
        else:
            merged.append(c)
            i += 1
    return merged


def _rows_from_line(line: str) -> List[List[str]]:
    """把一行表格文本切成若干逻辑行的单元格列表。

    空单元格是行边界（财报表格每行常以 "| |" 起始）。同时兼容：
    - 多行表格（一行 = 一个逻辑行）；
    - 单行表格（整表挤在一行，PDF 抽丢失换行，如 CSCO 申报）。
    """
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    rows: List[List[str]] = []
    current: List[str] = []
    for c in cells:
        if c == "":
            if current:
                rows.append(current)
                current = []
        else:
            current.append(c)
    if current:
        rows.append(current)
    return rows


# 明确的非货币行标签：这些行不应用申报级默认量级
# （"60,841 employees" 继承 millions 会变成 6.08e10 的假收入级数字）
_NON_MONETARY_WORDS = {
    "employee", "employees", "store", "stores", "location", "locations",
    "site", "sites", "share", "shares", "unit", "units", "customer",
    "customers", "member", "members", "restaurant", "restaurants",
    "square", "feet", "footage", "hotel", "hotels", "room", "rooms",
}


def detect_scale(text: str) -> Optional[float]:
    """探测文本中的表格量级声明（"(in millions)" 等），无则 None。"""
    m = _SCALE_RE.search(text or "")
    return _SCALES[m.group(1).lower()] if m else None


def _extract_tables(text: str, default_scale: Optional[float] = None) -> List[MetricRecord]:
    """表格路径：| 分隔行。行标签为指标名，表头年份按"连续同单位块"对齐。

    对齐规则（宁可不归属也不错归属）：
    - 表头只有 1 个年份 → 该行所有数值归属它（单年表安全）；
    - 某连续数值块的个数 == 表头年份数 → 按序号对齐；
    - 否则 period_year=None。
    量级：chunk 内声明优先，否则用申报级默认（10-K 各表通常同一声明），
    都没有则不换算（scale=1）。
    """
    scale = detect_scale(text) or default_scale or 1.0
    chunk_declared = detect_scale(text) is not None

    records: List[MetricRecord] = []
    header_years: List[int] = []   # 有序年份列（最近一个表头行）
    section: Optional[str] = None  # 表格前最近的章节标题（Pension Benefits 等）
    for line in text.split("\n"):
        if "|" not in line:
            header_years = []      # 表格结束，表头失效
            # 章节标题候选：短、含字母的非表格行（如 "Pension Benefits"）；
            # 同名指标在不同章节（养老金/其他退休后福利）值不同，消歧靠它
            s = line.strip()
            if s and len(s) <= 120 and re.search(r"[A-Za-z]{3,}", s):
                section = s
            continue
        if _TABLE_SEP.match(line):
            continue
        for cells in _rows_from_line(line):
            cells = _merge_month_cells(cells)
            years = [int(m.group(0)) for c in cells
                     if (m := _year_of_header_cell(c))]
            label = next(
                (c for c in cells
                 if re.search(r"[A-Za-z]{3,}", c)
                 and not _YEAR_RE.search(c) and not _TABLE_NUM_RE.match(c)),
                "",
            )
            metric = _SEGMENT_RE.sub(" ", label).lower().strip()
            # 非货币行（员工数/门店数…）不应用申报级默认量级，
            # 否则 "60,841 employees" 会被放大成假的天文数字
            if (not chunk_declared and default_scale
                    and any(w in metric.split() for w in _NON_MONETARY_WORDS)):
                row_scale = 1.0
            else:
                row_scale = scale
            nums = [(i, v) for i, c in enumerate(cells)
                    if (v := _table_cell_value(c, row_scale))
                    # "2.0 | pts" 之类：数值后跟 pts/points 的是差异列，不是金额
                    and not (i + 1 < len(cells)
                             and cells[i + 1].lower().rstrip(".") in
                             ("pts", "pt", "points"))]
            if years and not nums:
                header_years = years     # 表头行
                # 表头行带标签（"Pension Benefits | 2023 | 2022"）时
                # 标签即后续数据行的章节
                if label and len(label) <= 120:
                    section = label
                continue
            if not nums:
                # 纯标签行 = 表内小节标题。本数据集大量 chunk 是单行文本
                # （OCR 丢失换行，整表挤在一行），章节线索只能来自表内的
                # 标签行，不能依赖表格外的叙述行
                if label and len(label) <= 120:
                    section = label
                continue
            # 数值按"连续同单位块"切分（数值块被 % 差异列隔开：
            # [季度值 季度值] (pct) [年度值 年度值] (pct)），
            # 每块独立与表头年份按序号对齐 —— 复合表也能正确归属
            blocks: List[tuple] = []
            for i, v in nums:  # nums 已按列号有序
                if blocks and blocks[-1][0] == v[1]:
                    blocks[-1][1].append((i, v))
                else:
                    blocks.append((v[1], [(i, v)]))
            for unit, group in blocks:
                for k, (i, (value, _u)) in enumerate(group):
                    if len(header_years) == 1:
                        year = header_years[0]
                    elif len(header_years) == len(group):
                        year = header_years[k]
                    else:
                        year = None
                    records.append(MetricRecord(
                        metric=metric,
                        value=value,
                        value_raw=cells[i],
                        unit=unit,
                        period_year=year,
                        segment=None,
                        sentence=line.strip(),
                        kind="table",
                        section=section,
                    ))
    return records


def extract_from_text(text: str, max_sentence_len: int = 500,
                      default_scale: Optional[float] = None) -> List[MetricRecord]:
    """从一段文本抽取全部数值事实（正文叙述 + 表格行）。

    default_scale：申报级默认量级（chunk 无自己的声明时表格路径使用）。"""
    records: List[MetricRecord] = []
    # 表格路径单独处理，正文路径跳过表格行避免重复/噪声
    narrative_lines = []
    for line in (text or "").split("\n"):
        if "|" in line:
            continue
        narrative_lines.append(line)
    records.extend(_extract_tables(text or "", default_scale=default_scale))
    text = "\n".join(narrative_lines)
    for raw_sentence in _SENTENCE_SPLIT.split(text or ""):
        sentence = _normalize(raw_sentence).strip()
        if not sentence or len(sentence) > max_sentence_len:
            continue
        for m in _MONEY_RE.finditer(sentence):
            left = sentence[: m.start()]
            value_raw = m.group("value").replace(",", "")
            mult = _MULTIPLIERS.get((m.group("mult") or "").lower(), 1)
            segment = _segment_of(sentence, m.start())
            metric = _metric_name(left) or segment or ""
            records.append(MetricRecord(
                metric=metric,
                value=_sign_of(left) * float(value_raw) * mult,
                value_raw=m.group(0).strip(),
                unit="USD",
                period_year=_nearest_year(sentence, m.start()),
                segment=segment,
                sentence=sentence,
            ))
        for m in _PERCENT_RE.finditer(sentence):
            left = sentence[: m.start()]
            segment = _segment_of(sentence, m.start())
            records.append(MetricRecord(
                metric=_metric_name(left) or segment or "",
                value=_sign_of(left) * float(m.group("value")),
                value_raw=m.group(0).strip(),
                unit="percent",
                period_year=_nearest_year(sentence, m.start()),
                segment=segment,
                sentence=sentence,
            ))
    return records


def extract_from_chunk(row: dict, default_scale: Optional[float] = None) -> List[dict]:
    """处理一行 chunk（parquet 记录），返回带溯源字段的字典列表。

    default_scale：该 chunk 所属申报的默认量级（无 chunk 级声明时用）。"""
    out = []
    filing_year = row.get("year")
    for rec in extract_from_text(row.get("chunk_text") or "",
                                 default_scale=default_scale):
        d = rec.to_dict()
        # 相对年份回填：MD&A 的 "year-ago period" 稳定指申报年份的上一年
        if d["period_year"] is None and filing_year:
            if "year-ago" in d["sentence"].lower():
                d["period_year"] = int(filing_year) - 1
        d.update({
            "ticker": row.get("ticker"),
            "filing_year": filing_year,
            "source_file": row.get("source_file"),
            "page_id": row.get("page_id"),
            "chunk_id": row.get("chunk_id"),
        })
        out.append(d)
    return out
