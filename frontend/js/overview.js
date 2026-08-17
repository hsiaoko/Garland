/**
 * overview.js — graph-meta drawer & dataset-wide rule-library drawer.
 *
 * Graph Overview (Neo4j apoc.meta.stats-style): vertex/edge counts, label &
 * relationship-type distributions, property keys, dataset descriptors.
 * Rule Library: dataset-wide verified GARs (GET /api/rules), first few shown
 * with a "view all" toggle.
 */
const Overview = (() => {
  const $ = (sel) => document.querySelector(sel);
  const cache = { meta: undefined, rules: undefined };
  let rulesExpanded = false;
  const RULES_PREVIEW = 5;

  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );
  const num = (n) => (typeof n === "number" ? n.toLocaleString() : "—");

  /* ---------------- drawers ---------------- */

  function openDrawer(id) {
    $("#drawer-overlay").classList.remove("hidden");
    $(`#${id}`).classList.remove("hidden");
    if (id === "graph-drawer") loadMeta();
    if (id === "rules-drawer") loadRules();
  }

  function closeDrawers() {
    $("#drawer-overlay").classList.add("hidden");
    document.querySelectorAll(".drawer").forEach((d) => d.classList.add("hidden"));
  }

  /* ---------------- graph meta ---------------- */

  async function loadMeta() {
    const body = $("#graph-drawer-body");
    if (cache.meta === undefined) {
      body.innerHTML = `<div class="empty-hint">…</div>`;
      try {
        const r = await fetch("/api/graph/meta");
        if (!r.ok) throw new Error((await r.json()).detail || r.status);
        cache.meta = await r.json();
      } catch (e) {
        cache.meta = null;
        cache.metaError = e.message;
      }
    }
    renderMeta();
  }

  function barRows(dist, limit = 10) {
    // JS objects iterate integer-like keys ("882") first regardless of
    // insertion order, so re-sort by count desc — don't trust dict order.
    const entries = Object.entries(dist || {})
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit);
    const max = entries.length ? entries[0][1] : 1;
    return entries
      .map(
        ([k, v]) => `
        <div class="dist-row" title="${esc(k)}: ${num(v)}">
          <span class="dist-label">${esc(k)}</span>
          <div class="bar"><div class="bar-fill" style="width:${(v / max) * 100}%"></div></div>
          <span class="dist-val">${num(v)}</span>
        </div>`
      )
      .join("");
  }

  function renderMeta() {
    const body = $("#graph-drawer-body");
    const m = cache.meta;
    if (!m) {
      body.innerHTML = `<div class="empty-hint">${I18n.t("meta_missing")}<br><small>${esc(cache.metaError || "")}</small></div>`;
      return;
    }
    const years = m.years || [];
    const stats = [
      ["stat_vertices", num(m.num_vertices)],
      ["stat_edges", num(m.num_edges)],
      ["stat_triplets", num(m.num_triplets)],
      ["stat_rel_types", num(Object.keys(m.relationships || {}).length)],
      ["stat_ent_types", num(Object.keys(m.entity_types || {}).length)],
      ["stat_chunks", m.num_chunks == null ? "—" : num(m.num_chunks)],
      ["stat_tickers", num((m.tickers || []).length)],
      ["stat_files", num(m.num_source_files)],
      ["stat_years", years.length ? `${years[0]}–${years[years.length - 1]}` : "—"],
    ];
    body.innerHTML = `
      <div class="stat-grid">
        ${stats.map(([k, v]) => `<div class="stat-card"><div class="stat-val">${v}</div><div class="stat-key">${I18n.t(k)}</div></div>`).join("")}
      </div>
      <h3 class="drawer-h3">${I18n.t("top_relationships")}</h3>
      <div class="dist-list">${barRows(m.relationships)}</div>
      <h3 class="drawer-h3">${I18n.t("top_entities")}</h3>
      <div class="dist-list">${barRows(m.entity_types)}</div>
      <h3 class="drawer-h3">${I18n.t("property_keys")}</h3>
      <div class="chip-cloud">${(m.property_keys || []).map((k) => `<span class="tag">${esc(k)}</span>`).join("")}</div>`;
  }

  /* ---------------- rule library ---------------- */

  async function loadRules() {
    const body = $("#rules-drawer-body");
    if (cache.rules === undefined) {
      body.innerHTML = `<div class="empty-hint">…</div>`;
      try {
        const r = await fetch("/api/rules");
        if (!r.ok) throw new Error((await r.json()).detail || r.status);
        cache.rules = (await r.json()).rules || [];
      } catch (e) {
        cache.rules = null;
        cache.rulesError = e.message;
      }
    }
    renderRules();
  }

  function ruleCard(rule) {
    const gp = rule.graph_pattern || {};
    const f = (v) => (typeof v === "number" ? v.toFixed(2) : "—");
    return `
      <div class="rule-card">
        <div class="rule-head">
          <span class="rule-id">#${rule.id}</span>
          <span class="pill status-${esc(rule.status || "unknown")}">${esc(rule.status || "unknown")}</span>
          <span class="rule-seen">${I18n.t("seen_in", rule.seen_in || 1)}</span>
        </div>
        <div class="gar-pattern">
          <span class="gar-node">x: ${esc(gp.source || "?")}</span>
          <span class="gar-edge">${esc(gp.relationship || "?")}</span>
          <span class="gar-node gar-var">y${gp.target_type ? ": " + esc(gp.target_type) : ""}</span>
        </div>
        <div class="rule-dep"><span class="gar-label">X</span><p>${esc(rule.premise || "")}</p></div>
        <div class="rule-dep"><span class="gar-label">Y</span><p>${esc(rule.target || "")}</p></div>
        <div class="rule-metrics">s ${f(rule.support)} · c ${f(rule.confidence)} · cov ${f(rule.coverage)}</div>
      </div>`;
  }

  function renderRules() {
    const body = $("#rules-drawer-body");
    const rules = cache.rules;
    if (!rules || !rules.length) {
      body.innerHTML = `<div class="empty-hint">${I18n.t("rules_empty")}<br><small>${esc(cache.rulesError || "")}</small></div>`;
      return;
    }
    const shown = rulesExpanded ? rules : rules.slice(0, RULES_PREVIEW);
    const toggle =
      rules.length > RULES_PREVIEW
        ? `<button id="rules-toggle" class="link-btn rules-toggle">${
            rulesExpanded ? I18n.t("show_less") : I18n.t("view_all", rules.length)
          }</button>`
        : "";
    body.innerHTML = shown.map(ruleCard).join("") + toggle;
    $("#rules-toggle")?.addEventListener("click", () => {
      rulesExpanded = !rulesExpanded;
      renderRules();
    });
  }

  /* ---------------- init ---------------- */

  function init() {
    $("#graph-btn").addEventListener("click", () => openDrawer("graph-drawer"));
    $("#rules-btn").addEventListener("click", () => openDrawer("rules-drawer"));
    $("#drawer-overlay").addEventListener("click", closeDrawers);
    document.querySelectorAll(".drawer-close").forEach((b) =>
      b.addEventListener("click", closeDrawers)
    );
    document.addEventListener("keydown", (e) => e.key === "Escape" && closeDrawers());
    I18n.onChange(() => {
      if (cache.meta) renderMeta();
      if (cache.rules) renderRules();
    });
  }

  document.addEventListener("DOMContentLoaded", init);
  return { openDrawer, closeDrawers };
})();
