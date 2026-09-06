/**
 * skill.js — skill-pack editor drawer.
 *
 * The Ind stage (hypothesis construction) injects skill files into its prompt:
 *   - analyst: domain persona pack (skills/financial_analyst.md) — swap this
 *     to retarget the framework to another domain/scenario;
 *   - form: GAR form authority spec (skills/gar_form.md), always injected.
 * The drawer reads/writes them via GET/PUT /api/skill; saving hot-reloads
 * the already-loaded pipeline, so the next query uses the new text.
 */
const Skill = (() => {
  const $ = (sel) => document.querySelector(sel);
  let current = "analyst";
  let savedContent = "";

  function setStatus(key, ...args) {
    $("#skill-status").textContent = key ? I18n.t(key, ...args) : "";
  }

  async function load(name) {
    current = name || current;
    const ed = $("#skill-editor");
    ed.value = "";
    $("#skill-path").textContent = "";
    setStatus("skill_loading");
    try {
      const data = await api.getSkill(current);
      ed.value = data.content;
      savedContent = data.content;
      $("#skill-path").textContent = data.path;
      setStatus(null);
    } catch (e) {
      setStatus("skill_load_err", e.message);
    }
  }

  async function save() {
    const content = $("#skill-editor").value;
    const btn = $("#skill-save");
    btn.disabled = true;
    try {
      const r = await api.saveSkill(current, content);
      savedContent = content;
      setStatus(r.hot_reloaded ? "skill_saved_hot" : "skill_saved");
    } catch (e) {
      setStatus("skill_save_err", e.message);
    } finally {
      btn.disabled = false;
    }
  }

  function init() {
    $("#skill-btn").addEventListener("click", () => {
      Overview.openDrawer("skill-drawer");
      load($("#skill-select").value);
    });
    $("#skill-select").addEventListener("change", (e) => {
      if ($("#skill-editor").value !== savedContent &&
          !window.confirm(I18n.t("skill_discard_confirm"))) {
        e.target.value = current;
        return;
      }
      load(e.target.value);
    });
    $("#skill-save").addEventListener("click", save);
    $("#skill-reload").addEventListener("click", () => {
      if ($("#skill-editor").value !== savedContent &&
          !window.confirm(I18n.t("skill_discard_confirm"))) return;
      load();
    });
    I18n.onChange(() => setStatus(null));
  }

  document.addEventListener("DOMContentLoaded", init);
})();
