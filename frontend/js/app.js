/**
 * app.js — orchestration: chat, reasoning chain, evidence graph.
 *
 * Data model consumed per record (see outputs/agq_eval20.json / server.py):
 *   {id, question, gold_answer, answer_text, confidence, n_verified,
 *    statuses, elapsed, trace: {int, plan, ret_facts, rounds, answer}}
 */
(() => {
  const $ = (sel) => document.querySelector(sel);

  const state = {
    record: null,          // current full record
    candidates: [],        // flat RulePrimitive list from ReasoningChain.render
    selected: null,        // selected candidate (or null = all supported)
    scope: "selected",     // evidence scope: "selected" | "all"
    samples: null,         // Map id -> full question text (for untruncated chat bubbles)
  };

  /* ---------------- chat ---------------- */

  const chatLog = []; // {kind:'user'|'answer'|'error', text?|record?|htmlFn?} — rebuilt on language switch

  function addMessage(role, html) {
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.innerHTML = html;
    $("#messages").appendChild(div);
    $("#messages").scrollTop = $("#messages").scrollHeight;
    return div;
  }

  function logUser(text) {
    chatLog.push({ kind: "user", text });
    return addMessage("user", escapeHtml(text));
  }

  function logAnswer(record) {
    chatLog.push({ kind: "answer", record });
    return renderAnswerBubble(record);
  }

  function logError(htmlFn) {
    chatLog.push({ kind: "error", htmlFn });
    return addMessage("error", htmlFn());
  }

  function renderMessages() {
    const box = $("#messages");
    box.innerHTML = "";
    if (!chatLog.length) {
      const hint = document.createElement("div");
      hint.className = "empty-hint";
      hint.textContent = I18n.t("chat_empty");
      box.appendChild(hint);
      return;
    }
    chatLog.forEach((entry) => {
      if (entry.kind === "user") addMessage("user", escapeHtml(entry.text));
      else if (entry.kind === "answer") renderAnswerBubble(entry.record);
      else if (entry.kind === "error") addMessage("error", entry.htmlFn());
    });
  }

  function escapeHtml(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );
  }

  /** 封顶等级（confidence cap）：与 src/graphrag/agq/report.py _confidence_level 同一映射。 */
  function capLevelOf(cand) {
    // 单见证叙述来源（chunk 回退 / 机制判定 / 推断桥）封顶 associative——文本判定
    const comp = (cand && cand.evidence && cand.evidence.computed) || {};
    if (comp.discovery === "chunk_fallback" ||
        comp.kind === "narrative_mechanism" || comp.kind === "narrative_bridge" ||
        comp.kind === "narrative_lookup") {
      return "associative";
    }
    const op = cand?.operator;
    if (op === "contribute" || op === "prescribe" || op === "forecast") return "contributory";
    if (op === "aggregate" || op === "compare" || op === "fact_lookup") return "reproducible";
    return "associative";
  }

  /** 带语义提示的封顶等级徽标。 */
  function capBadge(conf) {
    return `<span class="pill conf-${conf} cap-badge" title="${escapeHtml(I18n.t("cap_tip_" + conf))}">${conf}</span>`;
  }

  function renderAnswerBubble(record) {
    const conf = record.confidence || "insufficient";
    const statuses = record.statuses || [];
    const counts = {};
    statuses.forEach((s) => (counts[s] = (counts[s] || 0) + 1));
    const chips = Object.entries(counts)
      .map(([s, n]) => `<span class="pill status-${s}">${s} ×${n}</span>`)
      .join("");
    const gold = record.gold_answer
      ? `<div class="msg-meta"><span class="elapsed">${I18n.t("gold")}: ${escapeHtml(record.gold_answer)}</span></div>`
      : "";
    // 后端结构契约：有 answer_summary 时总结高亮、逐子目标正文折叠；
    // 老记录（无契约字段）回退到整段 answer_text。统一走 Md.render（先转义再渲染，安全）
    const body = record.answer_body || record.answer_text || "(no answer)";
    const answerHtml = record.answer_summary
      ? `<div class="answer-summary">${Md.render(record.answer_summary)}</div>
         <details class="answer-details"><summary>${I18n.t("answer_details")}</summary><div class="answer-text">${Md.render(body)}</div></details>`
      : `<div class="answer-text">${Md.render(body)}</div>`;
    const div = addMessage(
      "assistant",
      `${answerHtml}
       <div class="msg-meta">
         <span class="cap-label">${I18n.t("cap_label")}</span>${capBadge(conf)}
         ${chips}
         <span class="elapsed">${(record.elapsed ?? 0).toFixed(1)}s</span>
       </div>
       ${gold}
       <button class="inspect-btn">${I18n.t("inspect")}</button>`
    );
    div.querySelector(".inspect-btn").addEventListener("click", () => showRecord(record));
  }

  /* ---------------- record rendering ---------------- */

  function renderIntent(int) {
    if (!int) return;
    $("#intent-card").classList.remove("hidden");
    $("#intent-type").textContent = int.analysis_type || int.primary_type || "?";
    // 复合意图提示（如 compound(diagnostic + factual)）
    const hint = $("#intent-hint");
    if (int.intent_hint) {
      hint.textContent = int.intent_hint;
      hint.classList.remove("hidden");
    } else {
      hint.classList.add("hidden");
    }
    $("#intent-target").textContent = int.target || "—";
    $("#intent-objects").textContent = (int.objects || []).join(", ") || "—";
    $("#intent-tickers").textContent = (int.tickers || []).join(", ") || "—";
    $("#intent-time").textContent = Array.isArray(int.time_window) ? int.time_window.join(" – ") : (int.time_window || "—");
    // 规范化形式 q̂（canonical）：折叠展示，展开看 LLM 改写后的完整形式
    const canon = $("#intent-canonical");
    if (int.canonical) {
      canon.classList.remove("hidden");
      $("#intent-canonical-text").textContent = int.canonical;
    } else {
      canon.classList.add("hidden");
    }
    // 新 Int 字段：Y（待解释现象）与 x_hints（题干给定的驱动因素）
    $("#intent-y-row").classList.toggle("hidden", !int.y);
    $("#intent-y").textContent = int.y || "";
    const hints = Array.isArray(int.x_hints) ? int.x_hints : [];
    $("#intent-xhints-row").classList.toggle("hidden", !hints.length);
    $("#intent-xhints").textContent = hints.join("; ");
    const rawCons = int.constraints;
    const cons = Array.isArray(rawCons) ? rawCons : (rawCons ? [rawCons] : []);
    $("#intent-constraints").innerHTML = cons.length
      ? `<label style="font-size:10px;text-transform:uppercase;color:var(--muted)">${I18n.t("constraints")}</label>
         <ul style="margin:2px 0 0;padding-left:16px">${cons.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>`
      : "";
  }

  /** 新 Plan 结构：{subquestions: [{id, text, role, x, y, depends_on}],
   *  goals: [{goal, kind, type, subq, ...}]}。旧格式是 goal 数组。 */
  function renderPlan(plan) {
    const ol = $("#plan-steps");
    const subs = $("#plan-subs");
    ol.innerHTML = "";
    subs.innerHTML = "";
    if (plan && Array.isArray(plan.subquestions) && plan.subquestions.length) {
      ol.classList.add("hidden");
      subs.classList.remove("hidden");
      const goals = Array.isArray(plan.goals) ? plan.goals : [];
      plan.subquestions.forEach((sq) => {
        const card = document.createElement("div");
        card.className = "subq-card";
        const dep = (sq.depends_on || []).length
          ? `<span class="subq-dep">${I18n.t("subq_dep", sq.depends_on.map((d) => "#" + d).join(", "))}</span>`
          : "";
        const goalRows = goals.filter((g) => g.subq === sq.id).map((g) =>
          `<li title="${escapeHtml(g.goal)}"><span class="plan-goal">${escapeHtml(g.goal)}</span><span class="pill type-pill plan-type">${escapeHtml(g.kind || g.type || "")}</span></li>`
        ).join("");
        card.innerHTML = `
          <div class="subq-head">
            <span class="subq-tag">${I18n.t("subq_tag", sq.id)}</span>
            <span class="pill type-pill">${escapeHtml(sq.role || "")}</span>${dep}
          </div>
          <p class="subq-text" title="${escapeHtml(sq.text || "")}">${escapeHtml(sq.text || "")}</p>
          ${(sq.x && sq.x.length) || sq.y ? `<div class="subq-xy">
            ${(sq.x || []).map((x) => `<div class="subq-x" title="${escapeHtml(x)}">X: ${escapeHtml(x)}</div>`).join("")}
            ${sq.y ? `<div class="subq-y" title="${escapeHtml(sq.y)}">Y: ${escapeHtml(sq.y)}</div>` : ""}
          </div>` : ""}
          ${goalRows ? `<ul class="subq-goals">${goalRows}</ul>` : ""}`;
        subs.appendChild(card);
      });
      return;
    }
    subs.classList.add("hidden");
    if (!plan || !plan.length) {
      ol.classList.add("hidden");
      return;
    }
    ol.classList.remove("hidden");
    plan.forEach((step) => {
      const li = document.createElement("li");
      li.className = step.type === "derivable" ? "derivable" : "retrievable";
      li.title = step.goal || "";
      li.innerHTML = `<span class="plan-goal">${escapeHtml(step.goal)}</span><span class="pill type-pill plan-type">${escapeHtml(step.type)}</span>`;
      ol.appendChild(li);
    });
  }

  /* ---------------- Ret / Syn stages ---------------- */

  function factText(f) {
    const t = f.triplet || (f.source === "graph" ? f : null);
    if (t && (t.entity || t.relationship)) {
      const meta = [t.ticker, t.year].filter(Boolean).join(" · ");
      return { kind: "graph", text: `${t.entity || "?"} —[${t.relationship || t.relation || "?"}]→ ${t.target || "?"}${meta ? ` (${meta})` : ""}` };
    }
    const chunk = f.chunk || f;
    const text = (chunk.chunk_text || "").replace(/\s+/g, " ").slice(0, 180);
    return { kind: "vector", text: text || JSON.stringify(f).slice(0, 180) };
  }

  function renderRet(trace) {
    const facts = Array.isArray(trace.ret_facts) && trace.ret_facts.length
      ? trace.ret_facts
      : (trace.goals || []).flatMap((g) => g.ret_facts || []);
    const box = $("#ret-section");
    if (!facts.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    const items = facts.map(factText);
    const nGraph = items.filter((i) => i.kind === "graph").length;
    const nVec = items.length - nGraph;
    box.classList.remove("hidden");
    box.innerHTML = `
      <details>
        <summary>${I18n.t("ret_summary", items.length, nGraph, nVec)}</summary>
        <div class="fact-list">
          ${items.map((i) => `<div class="fact-item"><span class="fact-src fact-src-${i.kind}">${i.kind === "graph" ? "◆" : "▤"}</span>${escapeHtml(i.text)}</div>`).join("")}
        </div>
      </details>`;
  }

  function renderSyn(trace) {
    const ans = trace.answer || {};
    const conclusions = ans.conclusion || [];
    const box = $("#syn-section");
    box.classList.remove("hidden");
    const conf = ans.confidence || "insufficient";
    const head = `<div class="syn-head"><span class="cap-label">${I18n.t("cap_label")}</span>${capBadge(conf)}<span class="panel-meta">${escapeHtml(ans.analysis_type || "")}</span></div>`;
    if (!conclusions.length) {
      box.innerHTML = head + `<div class="syn-none">${I18n.t("syn_none")}</div>`;
      return;
    }
    box.innerHTML = head + `
      <div class="syn-list">
        ${conclusions.map((c, i) => {
          const cand = state.candidates.find((x) => x.premise === c)
            || state.candidates.find((x) => x.premise && (x.premise.includes(c) || c.includes(x.premise)));
          const short = c.length > 96 ? c.slice(0, 95) + " …" : c;
          return `<div class="syn-item" data-idx="${i}"${cand ? ` data-cid="${cand.id}"` : ""} title="${escapeHtml(c)}">${cand ? `<span class="syn-rule-tag">#${cand.id}</span>` : ""}${escapeHtml(short)}</div>`;
        }).join("")}
      </div>`;
    box.querySelectorAll(".syn-item").forEach((el) => {
      el.addEventListener("click", () => {
        const text = conclusions[Number(el.dataset.idx)];
        const cand = state.candidates.find((c) => c.premise === text)
          || state.candidates.find((c) => c.premise && (c.premise.includes(text) || text.includes(c.premise)));
        if (cand) {
          ReasoningChain.focusCandidate(cand);
          state.scope = "selected";
          syncScopeButtons();
          showCandidate(cand);
        }
      });
    });
  }

  /** Highlight the Syn conclusion backed by this candidate (C: back-reference). */
  function markSynActive(cand) {
    document.querySelectorAll(".syn-item").forEach((el) => {
      el.classList.toggle("active", !!cand && el.dataset.cid != null && el.dataset.cid === String(cand.id));
    });
  }


  /**
   * 目标判定条（对应日志 === GOALS (execution verdicts) === 一节）。
   * 从 trace.goals 派生（report.goals 未必存在，预计算记录无 report）：
   *   anchor/binding → ○；有 supported 候选 → ✓；否则 → ✗ + 首个失败原因。
   */
  function renderGoalVerdicts(trace) {
    const box = $("#goal-verdicts");
    const goals = Array.isArray(trace.goals) ? trace.goals : [];
    if (!goals.length) {
      box.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    const rows = goals.map((g) => {
      const cands = [
        ...(g.candidates || []),
        ...(g.rounds || []).flatMap((r) => r.candidates || []),
      ];
      const isBinding = g.kind === "anchor" || (g.note || "").includes("binding only");
      const nSup = cands.filter((c) => c.status === "supported").length;
      const state = isBinding ? "binding" : (nSup > 0 ? "supported" : "unknown");
      const icon = state === "supported" ? "✓" : state === "binding" ? "○" : "✗";
      let reason = "";
      if (state === "unknown") {
        reason = (cands.find((c) => c.evidence?.unknown_reason)?.evidence?.unknown_reason) || "";
      } else if (state === "binding") {
        reason = I18n.t("gv_binding");
      }
      const stat = cands.length ? ` <span class="panel-meta">${nSup}/${cands.length}</span>` : "";
      return `<div class="gv-row" title="${escapeHtml(g.goal || "")}">
        <span class="gv-icon gv-${state}">${icon}</span>
        <span class="gv-gid">${escapeHtml(g.gid || "?")}</span>
        <span class="pill type-pill gv-kind">${escapeHtml(g.kind || "")}</span>
        <span class="gv-goal">${escapeHtml(g.goal || "")}${stat}</span>
        ${reason ? `<span class="gv-reason" style="color:${state === "binding" ? "#6d28d9" : ""}">${escapeHtml(reason)}</span>` : ""}
      </div>`;
    }).join("");
    box.innerHTML = `<div class="cap-label">${I18n.t("goal_verdicts")}</div>${rows}`;
    box.classList.remove("hidden");
  }

  /**
   * Normalize trace shape → rounds list for ReasoningChain.render.
   * Old traces: flat trace.rounds. New traces: trace.goals[], each with
   * goal-level candidates (metric primitives) and induction rounds.
   * `group` scopes parent-edge resolution (candidate ids repeat across goals).
   */
  function extractRounds(trace) {
    if (Array.isArray(trace.rounds) && trace.rounds.length) {
      return trace.rounds.map((r) => ({ round: r.round, group: 0, subq: null, candidates: r.candidates || [] }));
    }
    // goal 文本 → 子问题 id（plan.goals[].subq 是唯一的 subq 链接）
    const goalSubq = {};
    const planGoals = trace.plan && Array.isArray(trace.plan.goals) ? trace.plan.goals : [];
    planGoals.forEach((g) => { if (g.subq != null) goalSubq[g.goal] = g.subq; });
    const rounds = [];
    (trace.goals || []).forEach((g, gi) => {
      const subq = goalSubq[g.goal] ?? null;
      // 打上 gid/goal 标签：规则卡据此与 report.rules（goal_id + premise）匹配拓扑
      (g.candidates || []).forEach((c) => { c._gid = g.gid; c._goal = g.goal; });
      (g.rounds || []).forEach((r) => (r.candidates || []).forEach((c) => { c._gid = g.gid; c._goal = g.goal; }));
      if ((g.candidates || []).length) {
        rounds.push({ round: rounds.length + 1, group: gi, subq, goal: g.goal, candidates: g.candidates });
      }
      (g.rounds || []).forEach((r) => {
        if ((r.candidates || []).length) {
          rounds.push({ round: rounds.length + 1, group: gi, subq, goal: g.goal, candidates: r.candidates });
        }
      });
    });
    return rounds;
  }

  /** 派生规则依赖：comparison/aggregate 规则的 X₁/X₂ 就是同子问题里
   *  lookup 规则的结论（指标关键词相同 + 年份被覆盖 + 同 ticker）。
   *  返回 [{from: lookupCand, to: compareCand, title}]。 */
  function deriveLinks(roundsInSection) {
    const cands = roundsInSection.flatMap((r) => r.candidates || []);
    const norm = (s) => String(s || "").toLowerCase().trim();
    const lookups = cands.filter((c) => c.evidence?.computed?.kind === "lookup");
    const links = [];
    cands.forEach((d) => {
      const dc = d.evidence?.computed;
      if (!dc || (dc.kind !== "compare" && dc.kind !== "aggregate")) return;
      lookups.forEach((u) => {
        const uc = u.evidence.computed;
        if (norm(uc.ticker) !== norm(dc.ticker)) return;
        if (norm(uc.keywords) !== norm(dc.keywords)) return;
        const years = [dc.year_a, dc.year_b].filter((y) => y != null);
        if (!years.includes(uc.year)) return;
        links.push({
          from: u, to: d,
          title: `rule #${d.id} 的 X 分量引用 rule #${u.id} 的已验证结论 (${uc.keywords} @ ${uc.year})`,
        });
      });
    });
    return links;
  }

  /** ④ Ind⇄Ver：按子问题分节渲染 DAG（无 subquestions 的旧 trace 退化为单节）。
   *  候选为空的 goal（如 anchor binding only）以小字行显示。 */
  function renderChainGroups(trace, rounds) {
    const box = $("#chain-groups");
    box.innerHTML = "";
    const subqs = trace.plan && Array.isArray(trace.plan.subquestions) ? trace.plan.subquestions : [];
    const byId = Object.fromEntries(subqs.map((s) => [s.id, s]));
    // 分节：有 subq 的按 subq 聚合（保持出现顺序），无 subq 的归入单节
    const sections = [];
    const secBySubq = {};
    rounds.forEach((r) => {
      const key = r.subq != null ? r.subq : "_none";
      if (!secBySubq[key]) {
        secBySubq[key] = { subq: r.subq, rounds: [] };
        sections.push(secBySubq[key]);
      }
      secBySubq[key].rounds.push(r);
    });
    // 按子问题编号排序（波次执行顺序 ≠ 子问题编号顺序），无 subq 的节排最后
    sections.sort((a, b) => (a.subq ?? Infinity) - (b.subq ?? Infinity));
    // 候选为空的 goal 也归属到子问题节（显示为说明行）
    const emptyGoals = (trace.goals || []).filter((g) => !(g.candidates || []).length
      && !(g.rounds || []).some((r) => (r.candidates || []).length));
    const flat = [];
    sections.forEach((sec) => {
      const sq = sec.subq != null ? byId[sec.subq] : null;
      // 子问题间依赖连接箭头：本节依赖的上游节已渲染过，给出 verified 结论数
      if (sq && (sq.depends_on || []).length) {
        const upstreamN = (sq.depends_on || []).reduce((n, depId) => {
          const upSec = secBySubq[depId];
          return n + (upSec
            ? upSec.rounds.flatMap((r) => r.candidates || []).filter((c) => c.status === "supported").length
            : 0);
        }, 0);
        const conn = document.createElement("div");
        conn.className = "chain-sec-conn";
        conn.innerHTML = `<span class="conn-line"></span><span class="conn-label">${I18n.t("subq_feeds", sq.depends_on.map((d) => "#" + d).join(", "), upstreamN)}</span><span class="conn-line"></span>`;
        box.appendChild(conn);
      }
      if (sq || sections.length > 1) {
        const head = document.createElement("div");
        head.className = "chain-sec-head";
        const dep = sq && (sq.depends_on || []).length
          ? `<span class="subq-dep">${I18n.t("subq_dep", sq.depends_on.map((d) => "#" + d).join(", "))}</span>`
          : "";
        head.innerHTML = sq
          ? `<span class="subq-tag">${I18n.t("subq_tag", sq.id)}</span><span class="pill type-pill">${escapeHtml(sq.role || "")}</span>${dep}<span class="chain-sec-text" title="${escapeHtml(sq.text || "")}">${escapeHtml(sq.text || "")}</span>`
          : `<span class="chain-sec-text">${I18n.t("chain_other_goals")}</span>`;
        box.appendChild(head);
      }
      // 该节候选为空的 goals（anchor 等）说明行
      emptyGoals.forEach((g) => {
        const gSubq = (trace.plan.goals || []).find((pg) => pg.goal === g.goal)?.subq ?? null;
        if ((gSubq ?? null) === sec.subq) {
          const line = document.createElement("div");
          line.className = "chain-sec-note";
          line.textContent = `${g.goal} — ${g.note || g.kind || ""}`;
          line.title = g.goal;
          box.appendChild(line);
        }
      });
      const div = document.createElement("div");
      div.className = "chain-graph subq-graph";
      box.appendChild(div);
      flat.push(...ReasoningChain.render(div, sec.rounds, deriveLinks(sec.rounds)));
    });
    return flat;
  }

  function showRecord(record) {
    state.record = record;
    state.selected = null;
    const trace = record.trace || {};
    $("#chain-panel").classList.add("has-record");
    renderIntent(trace.int);
    renderPlan(trace.plan);
    renderRet(trace);
    renderGoalVerdicts(trace);
    renderSyn(trace);

    const rounds = extractRounds(trace);
    window.__chainNets = []; // 本记录的子图 network 集（debug/测试钩子）
    state.candidates = renderChainGroups(trace, rounds);
    const nSup = state.candidates.filter((c) => c.status === "supported").length;
    $("#chain-summary").textContent = I18n.t("chain_summary", rounds.length, state.candidates.length, nSup);

    $("#candidate-detail").classList.add("hidden");
    $("#rule-empty").classList.remove("hidden");
    hideEdgeDetail();
    renderEvidence(); // default scope renders all supported when nothing selected
  }

  /* ---------------- candidate detail ---------------- */

  /** Render the motif topology Q as an SVG pattern graph:
   *  (x: source constant) —[relationship]→ (y: variable/type). */
  function motifSvg(gp) {
    const srcText = `x: ${gp.source || "?"}`;
    const dstText = gp.target_type ? `y: ${gp.target_type}` : "y";
    const relText = gp.relationship || "?";
    const w1 = Math.max(70, srcText.length * 7.2 + 22);
    const w2 = Math.max(54, dstText.length * 7.2 + 22);
    const W = 380, cy = 58, h = 34;
    const x1 = 16 + w1 / 2;
    const x2 = W - 16 - w2 / 2;
    const e1 = x1 + w1 / 2, e2 = x2 - w2 / 2;
    const mx = (e1 + e2) / 2;
    return `
    <svg viewBox="0 0 ${W} 96" class="motif-svg" role="img">
      <defs>
        <marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#5b21b6"/>
        </marker>
      </defs>
      <line x1="${e1}" y1="${cy}" x2="${e2 - 2}" y2="${cy}"
            stroke="#5b21b6" stroke-width="1.6" marker-end="url(#motif-arrow)"/>
      <text x="${mx}" y="${cy - 12}" text-anchor="middle" class="motif-edge-label">${escapeHtml(relText)}</text>
      <rect x="${x1 - w1 / 2}" y="${cy - h / 2}" width="${w1}" height="${h}" rx="9"
            fill="#eef2ff" stroke="#6366f1" stroke-width="1.6"/>
      <text x="${x1}" y="${cy + 4}" text-anchor="middle" class="motif-node-label">${escapeHtml(srcText)}</text>
      <text x="${x1}" y="${cy + h / 2 + 16}" text-anchor="middle" class="motif-caption">constant</text>
      <rect x="${x2 - w2 / 2}" y="${cy - h / 2}" width="${w2}" height="${h}" rx="9"
            fill="#ffffff" stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="5 4"/>
      <text x="${x2}" y="${cy + 4}" text-anchor="middle" class="motif-node-label motif-var">${escapeHtml(dstText)}</text>
      <text x="${x2}" y="${cy + h / 2 + 16}" text-anchor="middle" class="motif-caption">variable</text>
    </svg>`;
  }

  /** 统一规则卡的类型分派：gar / compute / forecast / prescribe。
   *  对应统一形式 φ = ⟨Q, X→Y, op, V, cap⟩ 中 op 的四种语义。 */
  function ruleKind(cand) {
    const comp = cand?.evidence?.computed || {};
    const op = cand?.operator;
    if (comp.kind === "forecast" || op === "forecast") return "forecast";
    if (comp.kind === "prescribe" || op === "prescribe") return "prescribe";
    if (comp.kind === "lookup" || comp.kind === "compare" || op === "compare" || op === "aggregate"
        || typeof comp.value === "number" || typeof comp.value_a === "number") return "compute";
    return "gar";
  }

  function fmtNum(v) {
    if (typeof v !== "number") return "—";
    const abs = Math.abs(v);
    if (abs >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (abs >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (abs >= 1e3) return (v / 1e3).toFixed(1) + "K";
    return Number.isInteger(v) ? String(v) : v.toFixed(3);
  }

  /** 描述型求值路径：全绑定常量节点（无虚线变量）。
   *  compare → 两个值节点汇聚到单个结果节点 Y；lookup → 单条绑定边。 */
  function computeSvg(comp) {
    if (typeof comp.value_a === "number" && typeof comp.value_b === "number") {
      return computeCompareSvg(comp);
    }
    const rows = [];
    if (typeof comp.value === "number" && comp.year != null) {
      rows.push({ left: `${comp.ticker || "?"} @ ${comp.year}`, rel: comp.keywords || "?", right: fmtNum(comp.value) });
    }
    if (!rows.length) return `<div class="empty-hint">${I18n.t("no_computed")}</div>`;
    const W = 380, rh = 56, H = rows.length * rh + 14;
    const body = rows.map((r, i) => {
      const cy = 34 + i * rh, h = 30;
      const w1 = Math.max(86, r.left.length * 7.2 + 20);
      const w2 = Math.max(64, r.right.length * 7.2 + 20);
      const x1 = 12 + w1 / 2, x2 = W - 12 - w2 / 2;
      const e1 = x1 + w1 / 2, e2 = x2 - w2 / 2, mx = (e1 + e2) / 2;
      const rel = r.rel.length > 34 ? r.rel.slice(0, 33) + "…" : r.rel;
      return `
      <line x1="${e1}" y1="${cy}" x2="${e2 - 2}" y2="${cy}"
            stroke="#0f766e" stroke-width="1.6" marker-end="url(#motif-arrow)"/>
      <text x="${mx}" y="${cy - 10}" text-anchor="middle" class="motif-edge-label">${escapeHtml(rel)}</text>
      <rect x="${x1 - w1 / 2}" y="${cy - h / 2}" width="${w1}" height="${h}" rx="9"
            fill="#ccfbf1" stroke="#0f766e" stroke-width="1.6"/>
      <text x="${x1}" y="${cy + 4}" text-anchor="middle" class="motif-node-label">${escapeHtml(r.left)}</text>
      <rect x="${x2 - w2 / 2}" y="${cy - h / 2}" width="${w2}" height="${h}" rx="9"
            fill="#ccfbf1" stroke="#0f766e" stroke-width="1.6"/>
      <text x="${x2}" y="${cy + 4}" text-anchor="middle" class="motif-node-label">${escapeHtml(r.right)}</text>`;
    }).join("");
    return `<svg viewBox="0 0 ${W} ${H}" class="motif-svg" role="img">
      <defs><marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#0f766e"/></marker></defs>${body}</svg>`;
  }

  /** compare 拓扑：X₁(值@年份A) 与 X₂(值@年份B) 两个节点汇聚到结果 Y 节点。 */
  function computeCompareSvg(comp) {
    const W = 380, H = 128;
    const yA = 34, yB = 94, yR = 64; // 两个源节点纵坐标与结果节点纵坐标
    const wL = 118, wR = 150;
    const xL = 12 + wL / 2, xR = W - 12 - wR / 2;
    const rel = String(comp.keywords || "?");
    const relShort = rel.length > 16 ? rel.slice(0, 15) + "…" : rel;
    const diffTxt = `Δ = ${fmtNum(comp.diff ?? comp.value_b - comp.value_a)}`;
    const ratioTxt = typeof comp.ratio === "number" ? ` (${(comp.ratio * 100).toFixed(2)}%)` : "";
    const src = (year, value, cy) => `
      <rect x="${xL - wL / 2}" y="${cy - 16}" width="${wL}" height="32" rx="9"
            fill="#ccfbf1" stroke="#0f766e" stroke-width="1.6"/>
      <text x="${xL}" y="${cy - 2}" text-anchor="middle" class="motif-node-label">${escapeHtml(comp.ticker || "?")} @ ${year}</text>
      <text x="${xL}" y="${cy + 12}" text-anchor="middle" class="motif-node-label" font-weight="700">${fmtNum(value)}</text>`;
    return `<svg viewBox="0 0 ${W} ${H}" class="motif-svg" role="img">
      <defs><marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#b45309"/></marker></defs>
      ${src(comp.year_a, comp.value_a, yA)}
      ${src(comp.year_b, comp.value_b, yB)}
      <line x1="${xL + wL / 2}" y1="${yA}" x2="${xR - wR / 2 - 2}" y2="${yR - 6}"
            stroke="#b45309" stroke-width="1.6" marker-end="url(#motif-arrow)"/>
      <line x1="${xL + wL / 2}" y1="${yB}" x2="${xR - wR / 2 - 2}" y2="${yR + 6}"
            stroke="#b45309" stroke-width="1.6" marker-end="url(#motif-arrow)"/>
      <text x="${(xL + wL / 2 + xR - wR / 2) / 2}" y="${yA + 4}" text-anchor="middle" class="motif-edge-label"><title>${escapeHtml(rel)}</title>${escapeHtml(relShort)}</text>
      <rect x="${xR - wR / 2}" y="${yR - 20}" width="${wR}" height="40" rx="9"
            fill="#fef3c7" stroke="#b45309" stroke-width="1.8"/>
      <text x="${xR}" y="${yR - 2}" text-anchor="middle" class="motif-node-label" font-weight="700">${escapeHtml(diffTxt)}</text>
      <text x="${xR}" y="${yR + 13}" text-anchor="middle" class="motif-node-label">${escapeHtml(ratioTxt.trim() || "—")}</text>
    </svg>`;
  }

  /** 预测型：历史序列折线 + 虚线外推到预测点。 */
  function forecastSvg(comp) {
    const hist = (comp.history || []).filter((p) => Array.isArray(p) && typeof p[1] === "number");
    if (!hist.length || typeof comp.predicted_value !== "number") {
      return `<div class="empty-hint">${I18n.t("no_computed")}</div>`;
    }
    const pts = [...hist, [comp.predicted_year, comp.predicted_value]];
    const W = 380, H = 150, padL = 44, padR = 14, padT = 18, padB = 26;
    const years = pts.map((p) => p[0]), vals = pts.map((p) => p[1]);
    const y0 = Math.min(...years), y1 = Math.max(...years);
    const vMin = Math.min(...vals, 0), vMax = Math.max(...vals);
    const sx = (y) => padL + ((y - y0) / Math.max(y1 - y0, 1)) * (W - padL - padR);
    const sy = (v) => padT + (1 - (v - vMin) / Math.max(vMax - vMin, 1)) * (H - padT - padB);
    const histLine = hist.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" ");
    const last = hist[hist.length - 1];
    const dots = hist.map((p) =>
      `<circle cx="${sx(p[0])}" cy="${sy(p[1])}" r="2.6" fill="#0f766e"><title>${p[0]}: ${fmtNum(p[1])}</title></circle>`
    ).join("");
    return `
    <svg viewBox="0 0 ${W} ${H}" class="motif-svg" role="img">
      <line x1="${padL}" y1="${sy(0)}" x2="${W - padR}" y2="${sy(0)}" stroke="#cbd5e1" stroke-width="1"/>
      <polyline points="${histLine}" fill="none" stroke="#0f766e" stroke-width="1.8"/>
      ${dots}
      <line x1="${sx(last[0])}" y1="${sy(last[1])}" x2="${sx(comp.predicted_year)}" y2="${sy(comp.predicted_value)}"
            stroke="#d97706" stroke-width="1.8" stroke-dasharray="5 4"/>
      <circle cx="${sx(comp.predicted_year)}" cy="${sy(comp.predicted_value)}" r="4" fill="#fef3c7" stroke="#d97706" stroke-width="2">
        <title>${comp.predicted_year}: ${fmtNum(comp.predicted_value)}</title></circle>
      <text x="${sx(y0)}" y="${H - 8}" text-anchor="middle" class="motif-caption">${y0}</text>
      <text x="${sx(comp.predicted_year)}" y="${H - 8}" text-anchor="end" class="motif-caption" font-weight="700">${comp.predicted_year}</text>
      <text x="${sx(comp.predicted_year) - 6}" y="${sy(comp.predicted_value) - 10}" text-anchor="end" class="motif-node-label" fill="#b45309">${fmtNum(comp.predicted_value)}</text>
    </svg>`;
  }

  /** 处方型：do(A) 行动集——treated vs control 效果条。 */
  function prescribeHtml(comp) {
    const acts = (comp.actions || []).slice(0, 5);
    if (!acts.length) return `<div class="empty-hint">${I18n.t("no_computed")}</div>`;
    const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(1) + "%" : "—");
    return `<div class="action-list">${acts.map((a) => {
      const eff = typeof a.effect === "number" ? a.effect
        : (typeof a.treated_median === "number" && typeof a.control_median === "number"
          ? a.treated_median - a.control_median : null);
      const w = eff != null ? Math.min(Math.abs(eff) * 100, 100) : 0;
      const ok = a.direction_ok;
      return `<div class="action-row ${ok ? "ok" : "bad"}">
        <div class="action-name" title="${escapeHtml(a.action)}">${escapeHtml(a.action)}</div>
        <div class="action-bar-wrap"><div class="action-bar" style="width:${w}%"></div></div>
        <span class="action-eff">${eff != null ? (eff >= 0 ? "+" : "") + pct(eff) : "—"}</span>
        <span class="action-meta">n=${a.n_companies ?? "?"}</span>
      </div>`;
    }).join("")}</div>`;
  }

  /** 描述型的算术过程（Y 槽位）：能重算即真。
   *  后端 compare 的 ratio 已是相对变化（(b−a)/a），直接按百分比显示。 */
  function computeArithmetic(comp) {
    if (typeof comp.percentage === "number") {
      return `${fmtNum(comp.value_num ?? comp.numerator)} / ${fmtNum(comp.value_den ?? comp.denominator)} = ${(comp.percentage * 100).toFixed(2)}%`;
    }
    if (typeof comp.value_a === "number" && typeof comp.value_b === "number") {
      const parts = [`${fmtNum(comp.value_b)} − ${fmtNum(comp.value_a)} = ${fmtNum(comp.diff ?? comp.value_b - comp.value_a)}`];
      if (typeof comp.ratio === "number") parts.push(`(${(comp.ratio * 100).toFixed(2)}%)`);
      return parts.join(" ");
    }
    if (typeof comp.value === "number") return `${comp.keywords || "?"} @ ${comp.year} = ${fmtNum(comp.value)}`;
    return "—";
  }

  /** GAR 谓词渲染（Fan et al. PVLDB 2022 / Deng et al. ICDE 2022）：
   *  {kind, var, attr, const?, other_var?, other_attr?, sim?} →
   *  t.A = c / t.A = s.B / t.A ≈ c / t.A ≈ s.B / t.A
   *  兼容旧版 {pred, subj, obj} 字面量（旧 trace 重放时降级显示）。 */
  function literalHtml(lit) {
    if (typeof lit === "string") return `<code class="lit">${escapeHtml(lit)}</code>`;
    const quote = (x) => (typeof x === "string" ? `'${x}'` : String(x));
    if (lit.kind && lit.var && lit.attr) {
      const a = `${lit.var}.${lit.attr}`;
      let s;
      if (lit.kind === "eq_const") s = `${a} = ${quote(lit.const)}`;
      else if (lit.kind === "eq_var") s = `${a} = ${lit.other_var}.${lit.other_attr}`;
      else if (lit.kind === "sim_const") s = `${a} ≈ ${quote(lit.const)}`;
      else if (lit.kind === "sim_var") s = `${a} ≈ ${lit.other_var}.${lit.other_attr}`;
      else s = a;
      return `<code class="lit">${escapeHtml(s)}</code>`;
    }
    const p = lit.pred ?? lit.predicate ?? lit.relationship ?? lit.rel ?? "?";
    const args = [lit.subj ?? lit.subject ?? lit.src, lit.obj ?? lit.object ?? lit.dst ?? lit.value]
      .filter((a) => a !== undefined && a !== null && a !== "");
    return `<code class="lit">${escapeHtml(p)}(${args.map((a) => escapeHtml(String(a))).join(", ")})</code>`;
  }

  /** 多边 motif 拓扑：edges[] 渲染为节点链 src —[rel]→ v —[rel]→ dst。 */
  function motifEdgesSvg(edges) {
    const labels = [];
    edges.forEach((e, i) => {
      if (i === 0) labels.push(String(e.src || e.src_var || "?"));
      const dst = String(e.dst || e.dst_var || "?");
      labels.push(e.dst_type ? `${dst}: ${e.dst_type}` : dst);
    });
    const W = 380, cy = 52, h = 30;
    const step = (W - 24) / labels.length;
    const widths = labels.map((l) => Math.min(Math.max(52, l.length * 6.2 + 16), step - 14));
    const parts = [];
    labels.forEach((label, i) => {
      const x = 12 + step * (i + 0.5);
      const w = widths[i];
      // 截断长度必须随节点宽度走，否则文字溢出节点框与邻居相撞
      const maxChars = Math.max(6, Math.floor((w - 14) / 6.2));
      const text = label.length > maxChars ? label.slice(0, maxChars - 1) + "…" : label;
      if (i > 0) {
        const xPrev = 12 + step * (i - 0.5), wPrev = widths[i - 1];
        const e1 = xPrev + wPrev / 2, e2 = x - w / 2;
        // 边间距很窄：关系名截断显示，全称进 tooltip（精确定义在下方依赖槽位）
        const rel = String(edges[i - 1].relationship || "?");
        const relShort = rel.length > 10 ? rel.slice(0, 9) + "…" : rel;
        parts.push(`
      <line x1="${e1}" y1="${cy}" x2="${e2 - 2}" y2="${cy}" stroke="#5b21b6" stroke-width="1.5" marker-end="url(#motif-arrow)"/>
      <text x="${(e1 + e2) / 2}" y="${cy - 10}" text-anchor="middle" class="motif-edge-label"><title>${escapeHtml(rel)}</title>${escapeHtml(relShort)}</text>`);
      }
      const isVar = i > 0; // 首节点是常量实体，其余是变量/类型
      parts.push(`
      <g><title>${escapeHtml(label)}</title>
      <rect x="${x - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="8"
            fill="${isVar ? "#ffffff" : "#eef2ff"}" stroke="${isVar ? "#7c3aed" : "#6366f1"}"
            stroke-width="1.5" ${isVar ? 'stroke-dasharray="5 4"' : ""}/>
      <text x="${x}" y="${cy + 4}" text-anchor="middle" class="motif-node-label">${escapeHtml(text)}</text></g>`);
    });
    return `<svg viewBox="0 0 ${W} 96" class="motif-svg" role="img">
      <defs><marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="#5b21b6"/></marker></defs>${parts.join("")}</svg>`;
  }

  /** compute 规则的规则级拓扑：从 x_predicates 画变量约束模式
   *  （每变量一个节点，caption 为该变量的属性约束合取；eq_var 为跨变量连边）。
   *  具体数值是验证产物 h(x̄)，不属于规则，不进拓扑。 */
  function computeTopology(cand) {
    const preds = Array.isArray(cand.x_predicates) ? cand.x_predicates : [];
    if (!preds.length) return null;
    const vars = [];
    const consOf = {};
    const links = [];
    preds.forEach((p) => {
      const v = p.var || "?";
      if (p.kind === "eq_var" || p.other_var || p.var2) {
        links.push({ src: v, dst: p.other_var || p.var2,
                     relationship: `${p.attr} = ${p.other_attr || p.attr2 || p.attr}`, hypothesis: false });
        if (!vars.includes(p.other_var || p.var2)) vars.push(p.other_var || p.var2);
        return;
      }
      if (!vars.includes(v)) vars.push(v);
      const op = p.kind === "sim_const" ? "≈" : "=";
      const val = typeof p.const === "string" ? `'${p.const}'` : String(p.const);
      (consOf[v] = consOf[v] || []).push(`${p.attr} ${op} ${val}`);
    });
    return {
      nodes: vars.map((v) => ({ id: v, kind: "var", topic: (consOf[v] || ["free"]).join(" ∧ ") })),
      edges: links,
    };
  }

  /** 后端报告层规则（report.rules[i]）与候选匹配。
   *  匹配键：goal_id（候选在 extractRounds 里打的 _gid）+ premise；退化为仅 premise。
   *  返回整条规则（含 form: rule/evaluation、topology edgelist 等），未命中返回 null。 */
  function findReportRule(cand) {
    const rules = state.record?.report?.rules;
    if (!Array.isArray(rules)) return null;
    return rules.find((r) => r.goal_id && r.goal_id === cand._gid && r.premise === cand.premise)
      || rules.find((r) => r.premise === cand.premise && r.goal === cand._goal)
      || null;
  }

  /** 多变量 ψ（如 B2 叙述桥）的拓扑合成：report topology 为 null 时，
   *  用 variables + eq_var 连接谓词画"每变量一个节点 + 跨变量等值连边"。
   *  节点 caption 取该变量的 chunk_text ≈ 话题约束。 */
  function synthesizeTopology(cand) {
    const vars = Array.isArray(cand.variables) ? cand.variables : [];
    const preds = Array.isArray(cand.x_predicates) ? cand.x_predicates : [];
    const links = preds.filter((p) => p.kind === "eq_var" || p.other_var || p.var2);
    if (vars.length < 2 || !links.length) return null;
    const topicOf = (v) => {
      const p = preds.find((x) => x.var === v && x.kind === "sim_const" && x.attr === "chunk_text")
        || preds.find((x) => x.var === v && x.kind === "sim_const");
      return p ? String(p.const).slice(0, 42) : "chunk";
    };
    return {
      nodes: vars.map((v) => ({ id: v, kind: "var", topic: topicOf(v) })),
      edges: links.map((p) => ({
        src: p.var, dst: p.other_var || p.var2,
        relationship: `${p.attr} = ${p.other_attr || p.attr2 || p.attr}`,
        hypothesis: false,
      })),
    };
  }

  /** edgelist 拓扑渲染（廿四 report._topology 契约）：
   *  kind:const 实心绑定实体；kind:var 空心自由变量（topic/type 为语义约束标签）；
   *  hypothesis:true 的边画虚线——待检验的结论关系，不是已知边；
   *  边上的 chunk_topic 是 chunk 文本约束，并入 tooltip。 */
  function topologySvg(topo) {
    const nodeById = Object.fromEntries((topo.nodes || []).map((n) => [n.id, n]));
    // 节点顺序：按边出现顺序铺开（源点在前），无边的孤立节点（source 绑定载体）排在末尾
    const order = [];
    (topo.edges || []).forEach((e) => {
      if (!order.includes(e.src)) order.push(e.src);
      if (!order.includes(e.dst)) order.push(e.dst);
    });
    (topo.nodes || []).forEach((n) => { if (!order.includes(n.id)) order.push(n.id); });
    if (!order.length) return `<div class="motif-narrative">${I18n.t("motif_narrative")}</div>`;

    const W = 380, cy = 46, h = 30, H = 108;
    const step = (W - 24) / order.length;
    const posOf = {};
    const parts = [];
    order.forEach((id, i) => {
      const n = nodeById[id] || { id, kind: "var" };
      const isConst = n.kind === "const";
      const caption = isConst ? "constant" : [n.topic, n.type].filter(Boolean).join(" · ");
      const w = Math.min(Math.max(56, Math.max(String(id).length, caption.length * 0.9) * 6.2 + 16), step - 10);
      const x = 12 + step * (i + 0.5);
      posOf[id] = { x, w };
      const maxChars = Math.max(6, Math.floor((w - 14) / 6.2));
      const text = String(id).length > maxChars ? String(id).slice(0, maxChars - 1) + "…" : String(id);
      const capText = caption.length > maxChars + 6 ? caption.slice(0, maxChars + 5) + "…" : caption;
      parts.push(`
      <g><title>${escapeHtml(isConst ? id : [id, caption].filter(Boolean).join(" — "))}</title>
      <rect x="${x - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="8"
            fill="${isConst ? "#eef2ff" : "#ffffff"}" stroke="${isConst ? "#6366f1" : "#7c3aed"}"
            stroke-width="1.6" ${isConst ? "" : 'stroke-dasharray="5 4"'}/>
      <text x="${x}" y="${cy + 4}" text-anchor="middle" class="motif-node-label">${escapeHtml(text)}</text>
      <text x="${x}" y="${cy + h / 2 + 13}" text-anchor="middle" class="motif-caption">${escapeHtml(capText)}</text></g>`);
    });
    (topo.edges || []).forEach((e) => {
      const a = posOf[e.src], b = posOf[e.dst];
      if (!a || !b) return;
      const hyp = !!e.hypothesis;
      const color = hyp ? "#d97706" : "#5b21b6";
      const e1 = a.x + a.w / 2, e2 = b.x - b.w / 2;
      const rel = String(e.relationship || "?");
      const tip = rel + (e.chunk_topic ? ` · chunk ≈ '${e.chunk_topic}'` : "") + (hyp ? " (hypothesis)" : "");
      const relShort = rel.length > 12 ? rel.slice(0, 11) + "…" : rel;
      parts.push(`
      <line x1="${e1}" y1="${cy}" x2="${e2 - 2}" y2="${cy}" stroke="${color}" stroke-width="1.6"
            ${hyp ? 'stroke-dasharray="6 4"' : ""} marker-end="url(#${hyp ? "motif-arrow-hyp" : "motif-arrow"}")"/>
      <text x="${(e1 + e2) / 2}" y="${cy - 10}" text-anchor="middle" class="motif-edge-label"${hyp ? ' fill="#b45309"' : ""}><title>${escapeHtml(tip)}</title>${escapeHtml(relShort)}</text>`);
    });
    const legend = (topo.edges || []).length
      ? `<text x="12" y="${H - 6}" class="motif-caption">— ${escapeHtml(I18n.t("topo_known"))}   ┅ ${escapeHtml(I18n.t("topo_hyp"))}</text>`
      : "";
    return `<svg viewBox="0 0 ${W} ${H}" class="motif-svg" role="img">
      <defs>
        <marker id="motif-arrow" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#5b21b6"/></marker>
        <marker id="motif-arrow-hyp" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#d97706"/></marker>
      </defs>${parts.join("")}${legend}</svg>`;
  }

  /** x_predicates 结构化谓词渲染：eq_const → var.attr = 'const'，sim_const → ≈，
   *  eq_var（跨变量链接）→ var.attr = other_var.other_attr（旧形状 var2/attr2 兼容）。 */
  function predChip(p) {
    if (typeof p === "string") return `<code class="lit">${escapeHtml(p)}</code>`;
    const other = p.other_var || p.var2;
    if (p.kind === "eq_var" || other) {
      const oattr = p.other_attr || p.attr2 || p.attr || "?";
      return `<code class="lit lit-link">${escapeHtml(p.var ?? "?")}.${escapeHtml(p.attr ?? "?")} = ${escapeHtml(other ?? "?")}.${escapeHtml(oattr)}</code>`;
    }
    const op = p.kind === "sim_const" ? "≈" : "=";
    const val = typeof p.const === "string" ? `'${p.const}'` : String(p.const);
    return `<code class="lit">${escapeHtml(p.var ?? "?")}.${escapeHtml(p.attr ?? "?")} ${op} ${escapeHtml(val)}</code>`;
  }

  /** 多变量谓词按变量分组渲染：X₁: m1… ∧ X₂: m2…（跨变量链接谓词附在最后）。
   *  比较类规则的 X 是两个分量绑定的合取，分组才读得出 X₁/X₂ 结构。 */
  function groupedPredHtml(preds) {
    const and = `<span class="lit-and">∧</span>`;
    const links = preds.filter((p) => p.kind === "eq_var" || p.other_var || p.var2);
    const locals = preds.filter((p) => !(p.kind === "eq_var" || p.other_var || p.var2));
    const vars = [...new Set(locals.map((p) => p.var ?? "?"))];
    const sub = (i) => ["₁", "₂", "₃", "₄"][i] || `_${i + 1}`;
    if (vars.length <= 1) {
      return locals.map(predChip).join(and) + (links.length ? and + links.map(predChip).join(and) : "");
    }
    const groups = vars.map((v, i) => {
      const chips = locals.filter((p) => (p.var ?? "?") === v).map(predChip).join(and);
      return `<div class="pred-group"><span class="pred-group-tag">X${sub(i)}</span>${chips}</div>`;
    }).join("");
    return groups + (links.length ? `<div class="pred-group">${links.map(predChip).join(and)}</div>` : "");
  }

  function setGloss(sel, text) {
    const g = $(sel);
    if (text) {
      g.textContent = text;
      g.classList.remove("hidden");
    } else {
      g.classList.add("hidden");
    }
  }

  /** X/Y 槽位统一填充：结构化谓词（x_predicates/y_predicate）→
   *  premise_literals → premise_fol/target_fol 字符串 → NL 句子（释义降级）。
   *  grouped=true 时多变量谓词按 X₁/X₂ 分组（比较类规则）。 */
  function fillFolSlot(slotSel, glossSel, { predicates, literals, fol, nl, grouped }) {
    const slot = $(slotSel);
    if (Array.isArray(predicates) && predicates.length) {
      slot.innerHTML = grouped
        ? groupedPredHtml(predicates)
        : predicates.map(predChip).join(`<span class="lit-and">∧</span>`);
      setGloss(glossSel, nl);
    } else if (Array.isArray(literals) && literals.length) {
      slot.innerHTML = literals.map(literalHtml).join(`<span class="lit-and">∧</span>`);
      setGloss(glossSel, nl);
    } else if (fol) {
      slot.innerHTML = `<code class="lit">${escapeHtml(fol)}</code>`;
      setGloss(glossSel, nl && nl !== fol ? nl : null); // fol 退化为 NL 原文时不再重复显示
    } else {
      slot.textContent = nl || "—";
      setGloss(glossSel, null);
    }
  }

  function showCandidate(cand) {
    state.selected = cand;
    const ev = cand.evidence || {};
    const card = $("#candidate-detail");
    card.classList.remove("hidden");
    $("#rule-empty").classList.add("hidden");
    $("#cd-title").textContent = I18n.t("rule_title", cand.id, cand.analysis_type);
    const status = $("#cd-status");
    status.textContent = cand.status || "unknown";
    status.className = `pill status-${cand.status || "unknown"}`;
    // 封顶等级（仅 supported 时有意义，与后端 report 一致）
    const cap = $("#cd-cap");
    if (cand.status === "supported") {
      const lvl = capLevelOf(cand);
      cap.textContent = lvl;
      cap.className = `pill conf-${lvl} cap-badge`;
      cap.title = I18n.t("cap_tip_" + lvl);
    } else {
      cap.className = "pill hidden";
    }

    // --- 统一规则卡：Q（拓扑槽位）+ X→Y（依赖槽位），按 op 语义分派渲染器
    const kind = ruleKind(cand);
    const comp = ev.computed || {};
    const validity = cand.validity || {};
    const rep = findReportRule(cand);
    $("#gar-x-gloss").classList.add("hidden");
    $("#gar-y-gloss").classList.add("hidden");
    if (kind === "gar") {
      const gp = cand.graph_pattern || {};
      // 拓扑槽位：report edgelist 拓扑（含 hypothesis 虚线边）→ 多变量 ψ 合成拓扑
      // （B2 桥：两节点+连接边）→ 无 report 时回落 graph_pattern → 叙述级兜底
      const syn = synthesizeTopology(cand);
      $("#motif-view").innerHTML =
        rep?.topology ? topologySvg(rep.topology)
        : syn ? topologySvg(syn)
        : !rep && Array.isArray(gp.edges) && gp.edges.length ? motifEdgesSvg(gp.edges)
        : !rep && gp.source ? motifSvg(gp)
        : `<div class="motif-narrative">${I18n.t("motif_narrative")}</div>`;
      // notation 优先用后端生成的 ψ 形式（含 Q 变量与语义注释）
      $("#gar-notation").textContent = cand.gar || `φ: Q[x, y](X → Y)`;
      // 依赖槽位：x_predicates/y_predicate（结构化谓词）→ premise_fol/target_fol → NL 释义
      const yp = cand.y_predicate && !Array.isArray(cand.y_predicate) ? [cand.y_predicate] : cand.y_predicate;
      // ψ 求值形态：后端 form='evaluation' 为权威标记；无 report 时退化为"无 p₀"推断
      const isPsi = rep?.form ? rep.form === "evaluation" : (!yp && !cand.target_fol);
      fillFolSlot("#gar-x", "#gar-x-gloss", {
        predicates: cand.x_predicates, literals: cand.premise_literals,
        fol: cand.premise_fol, nl: cand.premise,
      });
      if (isPsi) {
        const v = typeof comp.value === "number" ? fmtNum(comp.value) : null;
        $("#gar-y").textContent = v ? `answer = h(x̄) = ${v}` : I18n.t("psi_y");
        setGloss("#gar-y-gloss", null);
      } else {
        fillFolSlot("#gar-y", "#gar-y-gloss", {
          predicates: yp, literals: cand.target_literals,
          fol: cand.target_fol, nl: cand.target,
        });
      }
      $("#gar-threshold").textContent =
        typeof validity.min_confidence === "number" ? I18n.t("gar_holds", validity.min_confidence) : "";
    } else if (kind === "compute") {
      // 拓扑槽位必须是规则级对象：优先画 x_predicates 的变量约束模式；
      // 具体数值（满足 X 的赋值 h(x̄)）是验证产物，留在 Y 槽位与证据区
      const ruleTopo = computeTopology(cand);
      $("#motif-view").innerHTML = ruleTopo ? topologySvg(ruleTopo) : computeSvg(comp);
      $("#gar-notation").textContent = cand.gar || `φ: eval(X) = Y`;
      // X = 分量绑定的合取（X₁: 2023 查表 ∧ X₂: 2024 查表），不复述问题
      fillFolSlot("#gar-x", "#gar-x-gloss", {
        predicates: cand.x_predicates, literals: cand.premise_literals,
        fol: cand.premise_fol, nl: cand.premise, grouped: true,
      });
      $("#gar-y").textContent = computeArithmetic(comp);
      // narrative_lookup 是单见证叙述来源（封顶 associative），不能写成"精确重算"
      $("#gar-threshold").textContent = comp.kind === "narrative_lookup"
        ? I18n.t("compute_holds_narrative")
        : I18n.t("compute_holds");
    } else if (kind === "forecast") {
      $("#motif-view").innerHTML = forecastSvg(comp);
      $("#gar-notation").textContent = `φ: f(history) → Y`;
      const hist = comp.history || [];
      $("#gar-x").textContent = hist.length
        ? `${comp.keywords || "?"} · ${comp.ticker || "?"} · ${hist[0][0]}–${hist[hist.length - 1][0]} (n=${hist.length})`
        : cand.premise || "—";
      $("#gar-y").textContent = typeof comp.predicted_value === "number"
        ? `${comp.predicted_year} → ${fmtNum(comp.predicted_value)} (${comp.method || "?"}, median APE ${((comp.median_ape ?? 0) * 100).toFixed(1)}%)`
        : "—";
      $("#gar-threshold").textContent = I18n.t("forecast_holds", validity.min_windows ?? 3, (validity.max_median_ape ?? 0.25) * 100);
    } else { // prescribe
      $("#motif-view").innerHTML = prescribeHtml(comp);
      $("#gar-notation").textContent = `φ: do(A) ∧ X → ΔY`;
      $("#gar-x").textContent = cand.premise || "—";
      $("#gar-y").textContent = `${comp.direction || "?"} ${comp.keywords || cand.target || ""}`.trim();
      $("#gar-threshold").textContent = I18n.t("prescribe_holds", validity.min_support ?? 3);
    }

    // op 标签：后端 form（rule/evaluation）为权威形态标记，无 report 时显示前端推断的 kind
    $("#cd-operator").textContent = `op: ${cand.operator || "?"} · ${rep?.form || kind}`;
    const unk = $("#cd-unknown");
    if (ev.unknown_reason) {
      unk.textContent = `${I18n.t("unverifiable")}: ${ev.unknown_reason}`;
      unk.classList.remove("hidden");
    } else {
      unk.classList.add("hidden");
    }
    if (state.scope === "selected") renderEvidence();
    markSynActive(cand);
  }

  /* ---------------- evidence graph ---------------- */

  function currentInstances() {
    if (state.scope === "selected" && state.selected) {
      return {
        instances: state.selected.evidence?.support_instances || [],
        status: state.selected.status,
        label: I18n.t("rule_label", state.selected.id),
      };
    }
    const supported = state.candidates.filter((c) => c.status === "supported");
    return {
      instances: supported.flatMap((c) => c.evidence?.support_instances || []),
      status: "supported",
      label: I18n.t("all_supported_label", supported.length),
    };
  }

  /** 证据高亮词：computed 数值按各种量级写法（表里的数字通常是 millions）+
   *  年份 + 指标关键词。长词优先，避免短词嵌套进已标注区域。 */
  function evidenceNeedles(cands) {
    const needles = new Set();
    const addNum = (v) => {
      if (typeof v !== "number") return;
      [v, v / 1e3, v / 1e6, v / 1e9].forEach((x) => {
        if (Number.isInteger(x) && Math.abs(x) >= 100) {
          needles.add(Math.abs(x).toLocaleString("en-US"));
        }
      });
    };
    (cands || []).forEach((c) => {
      const comp = c?.evidence?.computed || {};
      addNum(comp.value); addNum(comp.value_a); addNum(comp.value_b);
      [comp.year, comp.year_a, comp.year_b]
        .filter((y) => y != null)
        .forEach((y) => needles.add(String(y)));
      if (comp.keywords) needles.add(String(comp.keywords));
    });
    return [...needles].sort((a, b) => b.length - a.length);
  }

  /** 用哨兵包裹命中词（Md.render 转义后哨兵仍存活，之后再换成 <mark>）。 */
  function markNeedles(text, needles) {
    let out = String(text ?? "");
    for (const n of needles || []) {
      if (!n) continue;
      const re = new RegExp(n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
      out = out.replace(re, (m) => `\u0001${m}\u0002`);
    }
    return out;
  }

  /** 哨兵 → <mark>；嵌套/落单的哨兵丢弃（状态机）。 */
  function unmark(html) {
    let open = false, out = "";
    for (const ch of String(html)) {
      if (ch === "\u0001") { if (!open) { out += '<mark class="ev-hl">'; open = true; } }
      else if (ch === "\u0002") { if (open) { out += "</mark>"; open = false; } }
      else out += ch;
    }
    if (open) out += "</mark>";
    return out;
  }

  /** V 槽位（验证神谕的证据）：按规则类型分派——
   *  gar → KG 实例子图；forecast → 回测窗口表；prescribe → 行动样本；
   *  其余（compute 等）→ 出处引文列表。 */
  function renderEvidence() {
    const sel = state.scope === "selected" && state.selected ? state.selected : null;
    const kind = sel ? ruleKind(sel) : null;
    const comp = sel?.evidence?.computed || {};

    if (sel && kind === "forecast" && Array.isArray(comp.windows) && comp.windows.length) {
      const rows = comp.windows.map((w) => `<tr>
        <td>${w.origin}</td><td>${fmtNum(w.pred)}</td><td>${fmtNum(w.actual)}</td>
        <td class="${w.ape <= (comp.median_ape ?? Infinity) ? "ape-good" : ""}">${(w.ape * 100).toFixed(0)}%</td>
      </tr>`).join("");
      showEvidenceList(`
        <table class="bt-table">
          <thead><tr><th>${I18n.t("bt_origin")}</th><th>${I18n.t("bt_pred")}</th><th>${I18n.t("bt_actual")}</th><th>APE</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        <p class="ev-note">${I18n.t("bt_note", comp.n_windows ?? comp.windows.length, ((comp.median_ape ?? 0) * 100).toFixed(1), comp.method || "?")}</p>`);
      $("#graph-stats").textContent = I18n.t("bt_stats", sel.id, comp.windows.length);
      return;
    }

    if (sel && kind === "prescribe" && Array.isArray(comp.actions) && comp.actions.length) {
      const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(1) + "%" : "—");
      showEvidenceList(comp.actions.map((a) => {
        const ex = (a.examples || []).slice(0, 4).map((e) =>
          `<li>${escapeHtml(typeof e === "string" ? e : [e.ticker, e.year, e.action].filter(Boolean).join(" · ") || JSON.stringify(e))}</li>`).join("");
        return `<div class="action-card ${a.direction_ok ? "ok" : "bad"}">
          <div class="action-card-head"><b>${escapeHtml(a.action)}</b>
            <span class="action-eff">${pct(a.treated_median)} vs ${pct(a.control_median)}</span></div>
          <div class="action-meta">${I18n.t("act_meta", a.n_companies ?? "?", a.n_control ?? "?", typeof a.consistency === "number" ? (a.consistency * 100).toFixed(0) + "%" : "—")}</div>
          ${ex ? `<ul class="action-examples">${ex}</ul>` : ""}
        </div>`;
      }).join(""));
      $("#graph-stats").textContent = I18n.t("act_stats", sel.id, comp.actions.length, comp.n_pairs ?? "?");
      return;
    }

    const { instances, status, label } = currentInstances();
    // 非图证据（compute 的出处句、forecast 无 windows 时的兜底等）→ 引文列表
    if (instances.length && instances.every((i) => !i._src && !i._dst)) {
      // 高亮词：从当前候选的 computed 派生（数值的各种量级写法 + 年份 + 指标关键词），
      // 让 year=2023 / year=2024 两条规则在同一张来源表上各自定位到自己的行/列
      const needles = evidenceNeedles(
        sel ? [sel] : state.candidates.filter((c) => c.status === "supported"));
      // 同一来源 chunk 可能被重复引用（两年读自同一张表）——按文本去重
      const seen = new Set();
      const uniq = instances.filter((i) => {
        const key = (i.sentence || i.chunk_text || "").replace(/\s+/g, " ").trim();
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      showEvidenceList(`<div class="quote-list">${uniq.map((i) => {
        const cite = [i.source_file || i.source, i.page_id].filter(Boolean).join("#");
        const text = i.sentence || i.chunk_text || JSON.stringify(i);
        return `<blockquote class="ev-quote">${unmark(Md.render(markNeedles(text, needles)))}</blockquote>`
          + (cite ? `<div class="ev-cite">${escapeHtml(cite)}</div>` : "");
      }).join("")}</div>`);
      $("#graph-stats").textContent = I18n.t("prov_stats", label, uniq.length);
      return;
    }

    showEvidenceGraph();
    const stats = EvidenceGraph.render($("#evidence-graph"), instances, { status });
    $("#graph-stats").textContent = stats
      ? I18n.t("graph_stats", label, stats.edges, stats.nodes)
      : "";
    hideEdgeDetail();
  }

  function showEvidenceList(html) {
    $("#evidence-graph").classList.add("hidden");
    const list = $("#evidence-list");
    list.innerHTML = html;
    list.classList.remove("hidden");
    hideEdgeDetail();
  }

  function showEvidenceGraph() {
    $("#evidence-list").classList.add("hidden");
    $("#evidence-graph").classList.remove("hidden");
  }

  function showEdgeDetail(inst) {
    if (!inst) return hideEdgeDetail();
    const box = $("#edge-detail");
    box.classList.remove("hidden");
    $("#ed-title").textContent = `${inst._src || "?"} → ${inst._dst || "?"}`;
    $("#ed-relation").textContent = `—[ ${inst.relationship || "?"} ]—`;
    $("#ed-flags").innerHTML = [
      `<span class="tag ${inst._premise_match ? "flag-match" : "flag-nomatch"}">${I18n.t("premise")} ${inst._premise_match ? "✓" : "✗"}</span>`,
      `<span class="tag ${inst._target_match ? "flag-match" : "flag-nomatch"}">${I18n.t("target_flag")} ${inst._target_match ? "✓" : "✗"}</span>`,
      ...(inst._premise_hits || []).map((h) => `<span class="tag">${I18n.t("hit")}: ${escapeHtml(h)}</span>`),
    ].join("");
    $("#ed-chunk").innerHTML = Md.render(inst.chunk_text || "(no chunk text)");
    const cite = [
      ["source", inst.source_file],
      ["page", inst.page_id],
      ["chunk", inst.chunk_id],
      ["ticker", inst.ticker],
      ["year", inst.year],
    ]
      .filter(([, v]) => v !== undefined && v !== null && v !== "")
      .map(([k, v]) => `<span><b>${k}:</b> ${escapeHtml(v)}</span>`)
      .join("");
    $("#ed-citation").innerHTML = cite;
  }

  function hideEdgeDetail() {
    $("#edge-detail").classList.add("hidden");
  }

  /* ---------------- events ---------------- */

  async function loadSamples() {
    try {
      const records = await api.listRecords();
      state.samples = new Map(records.map((r) => [String(r.id), r.question]));
      const picker = $("#sample-picker");
      records.forEach((r) => {
        const opt = document.createElement("option");
        opt.value = r.id;
        opt.textContent = `#${r.id} ${r.question.slice(0, 60)}${r.question.length > 60 ? "…" : ""}`;
        opt.title = r.question; // full text on hover
        picker.appendChild(opt);
      });
    } catch {
      /* backend offline — picker stays empty */
    }
  }

  /** 示例问题不再加载预计算 trace——选中后走 /api/query 现场跑管线。 */
  async function openSample(id, questionLabel) {
    ask(questionLabel);
  }

  async function ask(question) {
    logUser(question);
    const typing = addMessage("assistant", `<span class="typing">${I18n.t("typing_live")}</span>`);
    try {
      const record = await api.ask(question);
      typing.remove();
      logAnswer(record);
      showRecord(record);
    } catch (e) {
      typing.remove();
      logError(() =>
        e.status === 501 ? I18n.t("err_501", e.message) : I18n.t("err_query", e.message)
      );
    }
  }

  function init() {
    I18n.applyStatic();
    $("#lang-toggle").textContent = I18n.t("lang_btn");
    $("#lang-toggle").addEventListener("click", () => I18n.toggle());
    I18n.onChange(() => {
      $("#lang-toggle").textContent = I18n.t("lang_btn");
      renderMessages();
      if (state.record) {
        const selected = state.selected;
        showRecord(state.record);
        if (selected) showCandidate(selected);
      }
    });

    api.health()
      .then(() => $("#backend-status").classList.add("online"))
      .catch(() => $("#backend-status").classList.add("offline"));

    loadSamples();

    $("#sample-picker").addEventListener("change", (e) => {
      if (e.target.value) {
        // use the full question text, not the truncated dropdown label
        const label = state.samples?.get(e.target.value)
          || e.target.selectedOptions[0].textContent.replace(/^#\d+ /, "");
        openSample(e.target.value, label);
        e.target.value = "";
      }
    });

    $("#ask-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = $("#ask-input").value.trim();
      if (!q) return;
      $("#ask-input").value = "";
      ask(q);
    });

    ReasoningChain.onSelect((cand) => {
      showCandidate(cand);
      if (state.scope !== "selected") {
        state.scope = "selected";
        syncScopeButtons();
      }
      renderEvidence();
    });

    EvidenceGraph.onEdgeSelect(showEdgeDetail);

    document.querySelectorAll("#evidence-scope .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scope = btn.dataset.scope;
        syncScopeButtons();
        renderEvidence();
      });
    });

    $("#ed-close").addEventListener("click", hideEdgeDetail);
  }

  function syncScopeButtons() {
    document.querySelectorAll("#evidence-scope .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.scope === state.scope)
    );
  }

  document.addEventListener("DOMContentLoaded", init);
})();
