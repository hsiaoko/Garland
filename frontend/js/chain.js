/**
 * chain.js — reasoning-chain viewer (vis-network, per-container DAG instances).
 *
 * Renders candidate RulePrimitives as a compact DAG:
 *   - one node per RulePrimitive (candidate association rule)
 *   - node color = verification status (supported/refuted/unknown/suspended)
 *   - edges follow candidate.parents (which primitive a rule extends)
 *   - manual grid layout: round = column (x), nodes in a round stack vertically
 * Each container gets its own vis.Network instance, so the chain panel can
 * split the DAG into per-subquestion sections. Clicking a node reports the
 * candidate back to app.js for the detail card and the evidence graph.
 */
const ReasoningChain = (() => {
  const STATUS_COLORS = {
    supported: { background: "#dcfce7", border: "#16a34a" },
    refuted: { background: "#fee2e2", border: "#dc2626" },
    unknown: { background: "#f1f3f6", border: "#6b7280" },
    suspended: { background: "#fef3c7", border: "#d97706" },
    // 提出但未验证（如 Ind⇄Ver 里去重跳过的重复候选）
    proposed: { background: "#e0e7ff", border: "#4f46e5" },
  };

  /** container element -> {network, candidatesByNodeId} */
  const instances = new Map();
  let onSelect = null;

  /** 封顶等级（与 src/graphrag/agq/report.py _confidence_level 同一映射）。 */
  function capLevelOf(cand) {
    // 单见证叙述来源（C 通道金额回退 / B 通道机制判定 / B2 推断桥）
    // 封顶 associative——文本判定，不得标 reproducible
    const comp = (cand && cand.evidence && cand.evidence.computed) || {};
    if (comp.discovery === "chunk_fallback" ||
        comp.kind === "narrative_mechanism" || comp.kind === "narrative_bridge") {
      return "associative";
    }
    const op = cand?.operator;
    if (op === "contribute" || op === "prescribe" || op === "forecast") return "contributory";
    if (op === "aggregate" || op === "compare" || op === "fact_lookup") return "reproducible";
    return "associative";
  }

  function ensure(container) {
    if (instances.has(container)) return instances.get(container);
    if (typeof vis === "undefined") {
      container.innerHTML = `<div class="empty-hint">${I18n.t("vis_offline")}</div>`;
      return null;
    }
    const network = new vis.Network(
      container,
      { nodes: new vis.DataSet([]), edges: new vis.DataSet([]) },
      {
        physics: false,
        nodes: {
          shape: "box",
          margin: 6,
          widthConstraint: { maximum: 200 },
          font: { size: 11, face: "Inter, sans-serif", align: "left" },
          borderWidth: 2,
          shadow: true,
        },
        edges: {
          arrows: { to: { enabled: true, scaleFactor: 0.6 } },
          color: { color: "#cbd5e1", highlight: "#2563eb" },
          smooth: { type: "cubicBezier", forceDirection: "horizontal" },
        },
        interaction: { hover: true, tooltipDelay: 120 },
      }
    );
    const inst = { network, candidatesByNodeId: new Map() };
    instances.set(container, inst);
    network.on("selectNode", (params) => {
      // 跨子图保持单选：其余容器的选中态清掉
      instances.forEach((other, c) => {
        if (c !== container) other.network.unselectAll();
      });
      if (onSelect && params.nodes.length) {
        const cand = inst.candidatesByNodeId.get(params.nodes[0]);
        if (cand) onSelect(cand);
      }
    });
    return inst;
  }

  /**
   * rounds: [{round, group?, candidates: [RulePrimitive, ...]}, ...]
   * `group` scopes parent-edge resolution — candidate ids are only unique
   * within a group (old traces: one flat rounds list = group 0; new
   * goals-based traces: one group per goal, flattened by app.js).
   * extraLinks: [{from, to}] 按候选对象解析的派生依赖边（app.js 推导的
   * "下游规则的 X 引用了上游规则的结论"，如 lookup → comparison），
   * 渲染为虚线以区别于 parents 的归纳修订边。
   * Returns flat candidate list for the detail panel.
   */
  function render(container, rounds, extraLinks = []) {
    const inst = ensure(container);
    if (!inst) return [];
    const { network } = inst;
    inst.candidatesByNodeId = new Map();
    const nodeIdByCand = new Map();
    const colOf = new Map(); // nodeId -> 列（round）号，用于判断派生边跨距
    const groupMaps = {}; // group -> {candId -> nodeId}
    const pendingParents = []; // {nodeId, group, parents}
    const nodes = [];
    const edges = [];
    const flat = [];
    let seq = 0;
    // 手工网格布局：轮次为列（x），同轮节点垂直均布（y）。
    // vis 的 hierarchical 自由轴分布依赖容器尺寸，间距不可控，故自行定位。
    const COL_X = 170, ROW_Y = 72;
    const levelCounts = (rounds || []).map((r) => (r.candidates || []).length);
    const levelSeen = [];

    (rounds || []).forEach((round, ri) => {
      const gk = round.group ?? 0;
      const gmap = (groupMaps[gk] = groupMaps[gk] || {});
      (round.candidates || []).forEach((cand) => {
        const nodeId = `g${gk}n${seq++}`;
        const row = levelSeen[ri] = (levelSeen[ri] || 0) + 1;
        const n = levelCounts[ri] || 1;
        const x = ri * COL_X;
        const y = (row - 1 - (n - 1) / 2) * ROW_Y;
        gmap[cand.id] = nodeId;
        inst.candidatesByNodeId.set(nodeId, cand);
        nodeIdByCand.set(cand, nodeId);
        colOf.set(nodeId, ri);
        flat.push(cand);
        const colors = STATUS_COLORS[cand.status] || STATUS_COLORS.unknown;
        // 封顶等级标注（仅 supported，与后端 report 一致）
        const cap = cand.status === "supported" ? capLevelOf(cand) : null;
        // 紧凑 chip：节点只放编号+算子+等级，全文进 tooltip，细节进规则卡
        const why = cand.evidence?.unknown_reason ? `\n⚠ ${cand.evidence.unknown_reason}` : "";
        nodes.push({
          id: nodeId,
          x, y,
          label: `#${cand.id} [${cand.operator || "?"}]${cap ? `\n${cap}` : ""}`,
          title: `[${cand.status}${cap ? " · " + cap : ""}] ${cand.premise || ""}${why}`,
          color: {
            background: colors.background,
            border: colors.border,
            highlight: { background: "#dbeafe", border: "#2563eb" },
          },
        });
        if (cand.parents && cand.parents.length) {
          pendingParents.push({ nodeId, gmap, parents: cand.parents });
        }
      });
    });

    pendingParents.forEach(({ nodeId, gmap, parents }) => {
      parents.forEach((pid) => {
        if (gmap[pid]) edges.push({ from: gmap[pid], to: nodeId });
      });
    });

    // 派生依赖边（虚线）：下游规则的 X 引用上游规则的结论。
    // 跨列的边用弧形绕开中间节点，避免与相邻边视觉混成一条链
    (extraLinks || []).forEach(({ from, to, title }) => {
      const f = nodeIdByCand.get(from), t = nodeIdByCand.get(to);
      if (f && t && f !== t) {
        const span = Math.abs((colOf.get(t) ?? 0) - (colOf.get(f) ?? 0));
        edges.push({
          from: f, to: t,
          dashes: [5, 4],
          color: { color: "#0f766e", highlight: "#0f766e" },
          width: 1.6,
          smooth: span > 1 ? { type: "curvedCW", roundness: 0.45 } : { type: "curvedCW", roundness: 0.12 },
          title: title || "derived from upstream verified conclusion",
        });
      }
    });

    container.querySelector(".empty-hint")?.remove();
    network.setData({ nodes: new vis.DataSet(nodes), edges: new vis.DataSet(edges) });
    window.__chainNet = network; // debug/测试钩子（最后一个渲染的容器）
    (window.__chainNets = window.__chainNets || []).push(network); // 全部子图
    // 手工定位：首帧绘制后按真实节点包围盒 fit 一次；
    // 字体就绪后再补一次，修正文本测量的边缘裁切
    network.once("afterDrawing", () => network.fit({ animation: false }));
    setTimeout(() => network.fit({ animation: false }), 350);
    return flat;
  }

  /** Programmatically highlight the node for a candidate (across all sub-DAGs). */
  function focusCandidate(cand) {
    if (!cand) return;
    instances.forEach((inst) => {
      for (const [nodeId, c] of inst.candidatesByNodeId) {
        if (c === cand) {
          // 只高亮不平移：DAG 全景始终完整可见，细节在规则卡展示
          inst.network.selectNodes([nodeId]);
          return;
        }
      }
    });
  }

  function clear() {
    instances.forEach((inst) =>
      inst.network.setData({ nodes: new vis.DataSet([]), edges: new vis.DataSet([]) }));
  }

  return {
    render,
    clear,
    focusCandidate,
    onSelect(fn) { onSelect = fn; },
  };
})();
