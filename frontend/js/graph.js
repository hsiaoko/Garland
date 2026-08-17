/**
 * graph.js — evidence subgraph viewer (vis-network).
 *
 * Renders the KG triples that back an answer: each evidence support_instance is
 * an edge  _src --[relationship]--> _dst  with audit flags (_premise_match /
 * _target_match) and provenance (chunk_text, source_file, page_id, ...).
 * Clicking an edge surfaces the underlying chunk as a verifiable citation.
 */
const EvidenceGraph = (() => {
  const STATUS_COLORS = {
    supported: "#16a34a",
    refuted: "#dc2626",
    unknown: "#6b7280",
    suspended: "#d97706",
  };

  let network = null;
  let edgeStore = []; // edge id -> raw support_instance
  let onEdgeSelect = null;

  function ensure(container) {
    if (network) return;
    if (typeof vis === "undefined") {
      container.innerHTML = `<div class="empty-hint">${I18n.t("vis_offline")}</div>`;
      return;
    }
    network = new vis.Network(
      container,
      { nodes: new vis.DataSet([]), edges: new vis.DataSet([]) },
      {
        physics: {
          solver: "forceAtlas2Based",
          forceAtlas2Based: { gravitationalConstant: -40, springLength: 140 },
          stabilization: { iterations: 120 },
        },
        nodes: {
          shape: "box",
          margin: 8,
          font: { size: 12, face: "Inter, sans-serif" },
          color: { background: "#eef2ff", border: "#6366f1", highlight: { background: "#dbeafe", border: "#2563eb" } },
          borderWidth: 1.5,
        },
        edges: {
          arrows: { to: { enabled: true, scaleFactor: 0.6 } },
          font: { size: 10, align: "middle", color: "#5b21b6", background: "rgba(255,255,255,.85)" },
          color: { color: "#94a3b8", highlight: "#2563eb" },
          smooth: { type: "dynamic" },
        },
        interaction: { hover: true, tooltipDelay: 120 },
      }
    );
    // Freeze the physics simulation once the layout has stabilized —
    // otherwise every node drag re-runs the force simulation over the whole
    // graph, which makes dragging painfully laggy on larger evidence sets.
    network.on("stabilizationIterationsDone", () => {
      network.setOptions({ physics: false });
    });
    network.on("selectEdge", (params) => {
      if (onEdgeSelect && params.edges.length) {
        const inst = edgeStore[params.edges[0]];
        if (inst) onEdgeSelect(inst);
      }
    });
    network.on("deselectEdge", () => onEdgeSelect && onEdgeSelect(null));
  }

  /** Wrap long entity names onto multiple short lines instead of ellipsizing. */
  function wrapName(name, lineLen = 16, maxLines = 4) {
    if (!name) return "?";
    const words = String(name).split(/\s+/);
    const lines = [];
    let line = "";
    for (const w of words) {
      const cand = line ? line + " " + w : w;
      if (cand.length > lineLen && line) {
        lines.push(line);
        line = w;
      } else {
        line = cand;
      }
    }
    if (line) lines.push(line);
    return lines.length > maxLines ? lines.slice(0, maxLines).join("\n") + " …" : lines.join("\n");
  }

  /**
   * instances: array of support_instance dicts (see trace schema).
   * opts.status: candidate status used to tint edges (default "unknown").
   */
  function render(container, instances, opts = {}) {
    ensure(container);
    if (!network) return;
    const statusColor = STATUS_COLORS[opts.status] || STATUS_COLORS.unknown;
    const nodes = new Map();
    const edges = [];
    edgeStore = [];

    instances.forEach((inst, i) => {
      const srcName = inst._src || inst.src_global_id || `src_${i}`;
      const dstName = inst._dst || inst.dst_global_id || `dst_${i}`;
      // key by name so shared entities merge into one node
      for (const name of [srcName, dstName]) {
        if (!nodes.has(name)) nodes.set(name, { id: name, label: wrapName(name), title: name });
      }
      edges.push({
        id: i,
        from: srcName,
        to: dstName,
        label: inst.relationship || "",
        color: { color: statusColor, highlight: "#2563eb", opacity: 0.9 },
        width: inst._premise_match && inst._target_match ? 2.5 : 1.5,
        title: `${srcName} —[${inst.relationship}]→ ${dstName}`,
      });
      edgeStore[i] = inst;
    });

    container.querySelector(".empty-hint")?.remove();
    // re-enable physics for the fresh layout (frozen again after stabilization)
    network.setOptions({
      physics: {
        enabled: true,
        solver: "forceAtlas2Based",
        forceAtlas2Based: { gravitationalConstant: -40, springLength: 140 },
        stabilization: { iterations: 120 },
      },
    });
    network.setData({ nodes: new vis.DataSet([...nodes.values()]), edges: new vis.DataSet(edges) });
    network.fit({ animation: true });
    return { nodes: nodes.size, edges: edges.length };
  }

  function clear(container) {
    if (network) network.setData({ nodes: new vis.DataSet([]), edges: new vis.DataSet([]) });
  }

  return {
    render,
    clear,
    onEdgeSelect(fn) { onEdgeSelect = fn; },
  };
})();
