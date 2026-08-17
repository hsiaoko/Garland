/**
 * i18n.js — English / Chinese UI strings with a runtime toggle.
 *
 * Static markup opts in via data-i18n="key" (textContent) or
 * data-i18n-ph="key" (placeholder); dynamic strings call I18n.t("key").
 * Language persists in localStorage; data content (questions, answers,
 * evidence) is never translated — only UI chrome.
 */
const I18n = (() => {
  const dicts = {
    en: {
      subtitle: "Verifiable GraphRAG — every answer ships with its evidence & reasoning chain",
      legend_confidence: "Confidence",
      backend_tip: "backend status",
      panel_chat: "Chat",
      sample_default: "Sample queries…",
      chat_empty:
        "Ask a question, or pick a precomputed sample to inspect how the answer is backed by graph evidence and a replayable reasoning chain.",
      ask_placeholder: "Ask about the filings…",
      send: "Send",
      panel_chain: "Reasoning Chain",
      chain_empty: "The candidate-rule DAG (Int → Plan → Ret ∪ (Ind → Ver)* → Syn) appears here.",
      intent: "Intent",
      target: "Target",
      objects: "Objects",
      tickers: "Tickers",
      time_window: "Time window",
      constraints: "Constraints",
      panel_graph: "Verification",
      panel_rule: "Motif",
      motif_topology: "Topology",
      motif_dependency: "Dependency",
      rule_empty: "Select a rule node in the reasoning chain to inspect its motif (topology + dependency).",
      graph_empty: "The verification oracle's evidence renders here — matched KG instances, provenance quotes, backtest windows, or action samples, depending on the rule's operator.",
      scope_selected: "Selected rule",
      scope_all: "All supported",
      inspect: "Inspect evidence & reasoning",
      typing_live: "reasoning over the graph…",
      typing_load: "loading trace…",
      gold: "gold",
      unverifiable: "Unverifiable",
      premise: "premise",
      target_flag: "target",
      hit: "hit",
      gar_x: "X (premise)",
      gar_y: "Y (consequent)",
      gar_holds: (v) => `rule accepted when confidence ≥ ${v} (association-rule verification)`,
      chain_summary: (r, c, s) => `${r} round(s) · ${c} candidate rules · ${s} supported`,
      graph_stats: (label, e, n) =>
        `${label} — top ${e} matched instance triple(s) · ${n} entities · click an edge for its source chunk`,
      all_supported_label: (n) => `all supported rules (${n})`,
      rule_label: (id) => `rule #${id}`,
      rule_title: (id, t) => `Rule #${id} — ${t || ""}`,
      err_load: (id, msg) => `Failed to load record ${id}: ${msg}`,
      err_query: (msg) => `Query failed: ${msg}`,
      err_501: (msg) =>
        `Live pipeline not wired up yet — the backend stub only serves precomputed samples. Pick one from "Sample queries" above. (${msg})`,
      vis_offline: "vis-network failed to load (offline?). The graph view needs the CDN script.",
      graph_overview: "Graph Overview",
      rule_library: "Rule Library",
      rules_desc: "Dataset-wide graph association rules (GARs) verified on the KG — reused to guide and justify answers.",
      view_all: (n) => `View all (${n})`,
      show_less: "Show less",
      seen_in: (n) => `seen in ${n} ${n === 1 ? "query" : "queries"}`,
      stat_vertices: "Vertices",
      stat_edges: "Edges",
      stat_triplets: "Triplets",
      stat_rel_types: "Relationship types",
      stat_ent_types: "Entity types",
      stat_chunks: "Chunks",
      stat_tickers: "Tickers",
      stat_files: "Source files",
      stat_years: "Year span",
      top_relationships: "Top relationships",
      top_entities: "Top entity types",
      property_keys: "Property keys",
      meta_missing: "Graph meta not built yet — run scripts/build_graph_meta.py.",
      rules_empty: "No rules available yet.",
      ret_summary: (n, g, v) => `${n} retrieved facts — ${g} graph triples · ${v} vector chunks`,
      syn_none: "No verified conclusions — the answer is a cautious fallback.",
      cap_label: "cap",
      cap_tip_reproducible:
        "REPRODUCIBLE — deterministic computation over KG attributes (lookup / aggregate / compare); exactly replayable.",
      cap_tip_contributory:
        "CONTRIBUTORY — contributory evidence (forecast with backtest error / contribution / prescription); supports the conclusion, no causal guarantee.",
      cap_tip_associative:
        "ASSOCIATIVE — statistical association only (lexical co-occurrence GAR); not causal.",
      cap_tip_insufficient: "INSUFFICIENT — not enough verified evidence to cap the answer higher.",
      no_computed: "No computed payload on this rule.",
      compute_holds: "verified by exact recomputation over the metric table (reproducible)",
      forecast_holds: (w, ape) => `accepted when backtest windows ≥ ${w} and median APE ≤ ${ape}%`,
      prescribe_holds: (s) => `accepted when an action has ≥ ${s} treated companies with consistent direction`,
      bt_origin: "origin", bt_pred: "predicted", bt_actual: "actual",
      bt_note: (n, ape, m) => `${n} backtest windows · median APE ${ape}% · method: ${m} — every window is replayable.`,
      bt_stats: (id, n) => `rule #${id} — ${n} backtest windows (verification = replayable forecast error)`,
      act_meta: (t, c, cons) => `${t} treated companies · ${c} control · consistency ${cons}`,
      act_stats: (id, n, pairs) => `rule #${id} — ${n} candidate actions from ${pairs} historical action/outcome pairs`,
      prov_stats: (label, n) => `${label} — ${n} provenance record(s): where the numbers were read from`,
      intent_y: "Y (phenomenon)",
      intent_xhints: "X hints (drivers)",
      subq_tag: (id) => `Sub-question ${id}`,
      subq_dep: (ids) => `⇐ depends on ${ids}`,
      chain_other_goals: "other goals",
      subq_feeds: (ids, n) => `verified conclusions from ${ids} feed this sub-question (${n})`,
      lang_btn: "中文",
    },
    zh: {
      subtitle: "可验证的 GraphRAG —— 每个回答都附带图谱证据与推理链",
      legend_confidence: "置信度",
      backend_tip: "后端状态",
      panel_chat: "问答",
      sample_default: "示例查询…",
      chat_empty: "输入问题，或从预计算示例中选择一个，查看回答背后的图谱证据与可复现的推理链。",
      ask_placeholder: "就年报内容提问…",
      send: "发送",
      panel_chain: "推理链",
      chain_empty: "候选规则 DAG（Int → Plan → Ret ∪ (Ind → Ver)* → Syn）将显示在这里。",
      intent: "意图",
      target: "目标",
      objects: "对象",
      tickers: "股票代码",
      time_window: "时间窗口",
      constraints: "约束",
      panel_graph: "验证证据",
      panel_rule: "Motif 模式",
      motif_topology: "拓扑结构",
      motif_dependency: "依赖关系",
      rule_empty: "在推理链中选择一个规则节点，查看其 Motif（拓扑结构 + 依赖关系）。",
      graph_empty: "验证神谕的证据将显示在这里——按规则的算子不同，可能是 KG 匹配实例、出处引文、回测窗口或行动样本。",
      scope_selected: "当前规则",
      scope_all: "全部支持规则",
      inspect: "查看证据与推理",
      typing_live: "正在图谱上推理…",
      typing_load: "正在加载推理轨迹…",
      gold: "标准答案",
      unverifiable: "不可验证",
      premise: "前提",
      target_flag: "目标",
      hit: "命中",
      gar_x: "X（前提）",
      gar_y: "Y（结论）",
      gar_holds: (v) => `当置信度 ≥ ${v} 时规则成立（关联规则验证）`,
      chain_summary: (r, c, s) => `${r} 轮推理 · ${c} 条候选规则 · ${s} 条已支持`,
      graph_stats: (label, e, n) => `${label}——Top-${e} 条匹配实例三元组 · ${n} 个实体 · 点击边查看原文出处`,
      all_supported_label: (n) => `全部已支持规则（${n} 条）`,
      rule_label: (id) => `规则 #${id}`,
      rule_title: (id, t) => `规则 #${id} —— ${t || ""}`,
      err_load: (id, msg) => `加载记录 ${id} 失败：${msg}`,
      err_query: (msg) => `查询失败：${msg}`,
      err_501: (msg) => `实时推理尚未接入——桩服务目前只提供预计算示例，请从上方"示例查询"中选择。（${msg}）`,
      vis_offline: "vis-network 加载失败（离线？）。图视图需要 CDN 脚本。",
      graph_overview: "图谱概览",
      rule_library: "规则库",
      rules_desc: "在整个知识图谱上验证过的数据集级图关联规则（GAR），可复用于指导和佐证问答。",
      view_all: (n) => `查看全部（${n}）`,
      show_less: "收起",
      seen_in: (n) => `出现于 ${n} 次查询`,
      stat_vertices: "顶点数",
      stat_edges: "边数",
      stat_triplets: "三元组",
      stat_rel_types: "关系类型",
      stat_ent_types: "实体类型",
      stat_chunks: "文本块",
      stat_tickers: "股票",
      stat_files: "源文件",
      stat_years: "年份跨度",
      top_relationships: "高频关系",
      top_entities: "高频实体类型",
      property_keys: "属性键",
      meta_missing: "图谱元信息尚未生成——请运行 scripts/build_graph_meta.py。",
      rules_empty: "暂无规则。",
      ret_summary: (n, g, v) => `检索到 ${n} 条事实——图三元组 ${g} 条 · 向量文本块 ${v} 条`,
      syn_none: "无已验证结论——回答为保守兜底表述。",
      cap_label: "封顶",
      cap_tip_reproducible: "REPRODUCIBLE（可复现）——对图谱属性的确定性计算（查表/聚合/比较），可精确重放。",
      cap_tip_contributory: "CONTRIBUTORY（贡献性）——预测回测/贡献分析/处方建议类证据，支持结论但不保证因果。",
      cap_tip_associative: "ASSOCIATIVE（关联性）——仅统计关联（词共现关联规则），非因果。",
      cap_tip_insufficient: "INSUFFICIENT（证据不足）——已验证证据不足以支撑更高封顶等级。",
      no_computed: "该规则没有计算负载。",
      compute_holds: "通过对指标表精确重算验证（可复现）",
      forecast_holds: (w, ape) => `当回测窗口 ≥ ${w} 且 median APE ≤ ${ape}% 时接受`,
      prescribe_holds: (s) => `当某行动有 ≥ ${s} 家采取行动的公司且方向一致时接受`,
      bt_origin: "回测原点", bt_pred: "预测值", bt_actual: "实际值",
      bt_note: (n, ape, m) => `${n} 个回测窗口 · median APE ${ape}% · 方法：${m}——每个窗口都可重放对账。`,
      bt_stats: (id, n) => `规则 #${id} —— ${n} 个回测窗口（验证 = 可重放的预测误差）`,
      act_meta: (t, c, cons) => `${t} 家采取行动 · 对照 ${c} 家 · 方向一致性 ${cons}`,
      act_stats: (id, n, pairs) => `规则 #${id} —— 从 ${pairs} 对历史行动/结果中筛出 ${n} 个候选行动`,
      prov_stats: (label, n) => `${label} —— ${n} 条出处记录：数值的读取来源`,
      intent_y: "Y（现象）",
      intent_xhints: "X 提示（题干给定驱动因素）",
      subq_tag: (id) => `子问题 ${id}`,
      subq_dep: (ids) => `⇐ 依赖于 ${ids}`,
      chain_other_goals: "其他目标",
      subq_feeds: (ids, n) => `上游 ${ids} 的 ${n} 条已验证结论注入本子问题`,
      lang_btn: "EN",
    },
  };

  let lang = localStorage.getItem("garland-lang") || "en";
  const listeners = [];

  function t(key, ...args) {
    const v = dicts[lang][key] ?? dicts.en[key] ?? key;
    return typeof v === "function" ? v(...args) : v;
  }

  function applyStatic() {
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
      el.placeholder = t(el.dataset.i18nPh);
    });
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {
      el.title = t(el.dataset.i18nTitle);
    });
  }

  function setLang(next) {
    lang = next;
    localStorage.setItem("garland-lang", next);
    document.documentElement.lang = next === "zh" ? "zh-CN" : "en";
    applyStatic();
    listeners.forEach((fn) => fn(next));
  }

  function toggle() {
    setLang(lang === "en" ? "zh" : "en");
  }

  return {
    t,
    toggle,
    applyStatic,
    get lang() { return lang; },
    onChange(fn) { listeners.push(fn); },
  };
})();
