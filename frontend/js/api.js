/**
 * api.js — backend adapter.
 *
 * The stub server (server.py) exposes:
 *   GET  /api/health          -> {status: "ok", records: N}
 *   GET  /api/records         -> [{id, question, confidence, n_verified, elapsed}]
 *   GET  /api/records/{id}    -> full record incl. trace (see outputs/agq_eval20.json)
 *   POST /api/query {question}-> full record (live pipeline; 501 until wired up)
 *
 * To point the UI at your real backend instead, either:
 *   - implement the same routes in your FastAPI app and serve this folder, or
 *   - set API_BASE below to your backend origin (CORS permitting).
 */
const API_BASE = "";

const api = {
  async health() {
    const r = await fetch(`${API_BASE}/api/health`);
    if (!r.ok) throw new Error(`health ${r.status}`);
    return r.json();
  },

  async listRecords() {
    const r = await fetch(`${API_BASE}/api/records`);
    if (!r.ok) throw new Error(`records ${r.status}`);
    return r.json();
  },

  async getRecord(id) {
    const r = await fetch(`${API_BASE}/api/records/${encodeURIComponent(id)}`);
    if (!r.ok) throw new Error(`record ${id} ${r.status}`);
    return r.json();
  },

  /** Live query — works once the real pipeline is wired into POST /api/query. */
  async ask(question) {
    const r = await fetch(`${API_BASE}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) {
      const err = new Error(body.detail || `query failed: ${r.status}`);
      err.status = r.status;
      throw err;
    }
    return body;
  },
};
