/**
 * api.js — backend adapter.
 *
 * The server (server.py) exposes:
 *   GET  /api/health          -> {status: "ok", records: N, pipeline: ...}
 *   GET  /api/records         -> [{id, question}] sample question bank (texts only)
 *   GET  /api/records/{id}    -> full record incl. trace (unused by the SPA)
 *   POST /api/query {question}-> full record, computed live by the AGQ pipeline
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

  /** Skill pack (Ind prompt injection). name: "analyst" | "form". */
  async getSkill(name = "analyst") {
    const r = await fetch(`${API_BASE}/api/skill?name=${encodeURIComponent(name)}`);
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `skill ${r.status}`);
    return body;
  },

  async saveSkill(name, content) {
    const r = await fetch(`${API_BASE}/api/skill`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, content }),
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `skill save ${r.status}`);
    return body;
  },
};
