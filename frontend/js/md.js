/**
 * md.js — minimal offline Markdown-ish renderer for evidence text.
 *
 * Filing chunks arrive as flat text (no newlines): headers appear inline as
 * "## …", pipe tables as "| a | b | |---|---| | c | d | …". This renderer:
 *   - breaks inline "##"/"###" headers onto their own lines
 *   - renders pipe tables (dash separator row defines column count)
 *   - renders multi-line CSV-ish blocks (consistent comma count) as tables
 *   - **bold**, `code`, "* "/"- " bullet lists, paragraphs
 * Output is escaped first — no raw HTML injection from chunk text.
 */
const Md = (() => {
  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );
  }

  function inline(s) {
    return esc(s)
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/`([^`]+)`/g, "<code class='lit'>$1</code>");
  }

  const isDashCell = (c) => /^-+$/.test(c.trim());
  // 单元格长度超过阈值视为散文边界——表格区域到此为止
  const PROSE_CELL = 90;

  /** 平铺管道表格："| h1 | h2 | |---|---| | a | b | …"。
   *  分隔行（全 - 单元格）给出列数；前后散文保留为段落。
   *  返回 HTML 或 null。 */
  function tryPipeTable(text) {
    if ((text.match(/\|/g) || []).length < 6) return null;
    const cells = text.split("|").map((c) => c.trim());
    let sepStart = -1, ncols = 0;
    for (let i = 0; i < cells.length; i++) {
      if (isDashCell(cells[i])) {
        if (sepStart < 0) sepStart = i;
        ncols++;
      } else if (sepStart >= 0) break;
    }
    if (sepStart < 0 || ncols < 1) return null;

    const before = cells.slice(0, sepStart);
    const after = cells.slice(sepStart + ncols);
    // 表头：从分隔行往前数 ncols 个非空单元格（按位置回退，空单元格不计数）；
    // 之前的非空单元格是散文，与表头不重复
    let hStart = sepStart, need = ncols;
    while (hStart > 0 && need > 0) {
      hStart--;
      if (cells[hStart] !== "") need--;
    }
    const headCells = cells.slice(hStart, sepStart);
    while (headCells.length && headCells[headCells.length - 1] === "") headCells.pop();
    const proseBefore = before.slice(0, hStart).filter((c) => c !== "");
    // 表体：非空单元格按列数分行；超长单元格 → 表格结束，余下按散文
    const rows = [];
    let row = [], tail = [];
    let tableOpen = true;
    for (const c of after) {
      if (c === "") continue;
      if (tableOpen && c.length <= PROSE_CELL) {
        row.push(c);
        if (row.length === ncols) { rows.push(row); row = []; }
      } else {
        tableOpen = false;
        tail.push(c);
      }
    }
    if (row.length) tail.unshift(...row); // 不完整的尾行按散文处理
    if (!rows.length) return null;

    const html = [];
    if (proseBefore.length) html.push(`<p>${inline(proseBefore.join(" "))}</p>`);
    html.push(`<table class="md-table"><thead><tr>${
      headCells.map((c) => `<th>${inline(c)}</th>`).join("")
    }</tr></thead><tbody>${
      rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")
    }</tbody></table>`);
    if (tail.length) html.push(`<p>${inline(tail.join(" "))}</p>`);
    return html.join("");
  }

  /** 多行 CSV 块：≥3 行、逗数数一致且 ≥2、无管道。 */
  function tryCsvTable(lines) {
    if (lines.length < 3) return null;
    if (lines.some((l) => l.includes("|"))) return null;
    const counts = lines.map((l) => (l.match(/,/g) || []).length);
    if (counts[0] < 2 || !counts.every((n) => n === counts[0])) return null;
    const rows = lines.map((l) => l.split(",").map((c) => c.trim()));
    const [head, ...body] = rows;
    return `<table class="md-table"><thead><tr>${
      head.map((c) => `<th>${inline(c)}</th>`).join("")
    }</tr></thead><tbody>${
      body.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")
    }</tbody></table>`;
  }

  /** 主入口：chunk 文本 → 美化 HTML。 */
  function render(text) {
    const norm = String(text ?? "")
      .replace(/\s+(#{2,4}\s)/g, "\n$1")   // 内联标题断行
      .replace(/^(#{2,4}\s)/, "\n$1")
      .replace(/\s+\*\s+(?=\S)/g, "\n* "); // 内联列表项断行（2018* 这类脚注无尾随空格，不受影响）
    const lines = norm.split("\n").map((l) => l.trim());
    const out = [];
    let para = [], bullets = [];
    const flushPara = () => {
      if (!para.length) return;
      const joined = para.join(" ");
      out.push(tryPipeTable(joined) || tryCsvTable(para) || `<p>${inline(joined)}</p>`);
      para = [];
    };
    const flushBullets = () => {
      if (!bullets.length) return;
      out.push(`<ul class="md-ul">${bullets.map((b) => `<li>${inline(b)}</li>`).join("")}</ul>`);
      bullets = [];
    };
    for (const line of lines) {
      const h = line.match(/^(#{2,4})\s+(.*)$/);
      if (h) {
        flushBullets(); flushPara();
        out.push(`<div class="md-h${Math.min(h[1].length, 3)}">${inline(h[2])}</div>`);
      } else if (/^[*-]\s+/.test(line)) {
        flushPara();
        bullets.push(line.replace(/^[*-]\s+/, ""));
      } else if (line.includes("|") && (line.match(/\|/g) || []).length >= 6) {
        flushBullets(); flushPara();
        out.push(tryPipeTable(line) || `<p>${inline(line)}</p>`);
      } else if (line === "") {
        flushBullets(); flushPara();   // 空行 = 段落边界
      } else {
        flushBullets();
        para.push(line);
      }
    }
    flushBullets(); flushPara();
    return out.join("") || `<p>${inline(text)}</p>`;
  }

  return { render };
})();
