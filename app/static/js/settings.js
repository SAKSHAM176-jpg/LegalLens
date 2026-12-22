"use strict";
const form = document.getElementById("settingsForm");
const fill = (id, rows) => document.getElementById(id).replaceChildren(...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
const badge = (ok, text) => el("span", { class: `badge ${ok === true ? "ready" : ok === false ? "failed" : "processing"}` }, text);

async function loadStatus(checkGroq = false) {
  try {
    const s = await api(`/api/status?check_groq=${checkGroq}`);
    const groqText = !s.groq.configured ? "API key missing" : s.groq.ok === true ? "Connected" : s.groq.ok === false ? s.groq.error : "Key set, not tested";
    fill("connections", [
      ["Qdrant", badge(s.qdrant.ok, s.qdrant.ok ? `Connected (${s.qdrant.mode})` : s.qdrant.error)],
      ["Groq", badge(s.groq.configured ? s.groq.ok : false, groqText)],
      ["Model", s.groq.model],
    ]);
    fill("storage", [
      ["Documents", String(s.storage.documents)],
      ["PDF storage", `${(s.storage.bytes / 1048576).toFixed(1)} MB`],
      ["Conversations", String(s.storage.conversations)],
      ["Vector chunks", String(s.qdrant.points ?? "unavailable")],
      ["Upload limit", `${s.storage.max_upload_mb} MB, ${s.storage.max_pages} pages`],
    ]);
    fill("about", [["Version", s.version], ["Embeddings", s.models.embedding], ["Reranker", s.models.reranker]]);
  } catch (error) {
    toast(error.message, true);
  }
}

async function loadSettings() {
  const s = await api("/api/settings");
  form.elements.top_k.value = s.top_k;
  form.elements.rerank_enabled.checked = s.rerank_enabled;
  form.elements.query_rewrite_enabled.checked = s.query_rewrite_enabled;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/api/settings", jsonBody("PUT", {
      top_k: Number(form.elements.top_k.value),
      rerank_enabled: form.elements.rerank_enabled.checked,
      query_rewrite_enabled: form.elements.query_rewrite_enabled.checked,
    }));
    toast("Settings saved.");
  } catch (error) {
    toast(error.message, true);
  }
});
document.getElementById("testGroq").addEventListener("click", () => loadStatus(true));
document.getElementById("clearHistory").addEventListener("click", async () => {
  if (!confirm("Delete every conversation? Documents are kept.")) return;
  try {
    const { deleted } = await api("/api/conversations", { method: "DELETE" });
    toast(`Deleted ${deleted} conversation(s).`);
    loadStatus();
  } catch (error) {
    toast(error.message, true);
  }
});
loadStatus();
loadSettings().catch((e) => toast(e.message, true));
