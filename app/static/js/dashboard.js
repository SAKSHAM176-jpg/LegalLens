"use strict";
const grid = document.getElementById("docGrid");
const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");
const STAGES = { extracting: "Extracting text", chunking: "Splitting into chunks", embedding: "Creating embeddings", indexing: "Indexing in Qdrant" };
let pollTimer;

function card(doc) {
  const ready = doc.status === "ready";
  const status = doc.status === "processing" ? STAGES[doc.stage] || "Processing"
    : { ready: "Ready", failed: "Failed", delete_failed: "Delete incomplete" }[doc.status];
  return el("article", { class: "card doc" },
    el("div", { class: "pdf-icon" }, "PDF"),
    el("h3", { title: doc.name }, doc.name),
    el("p", { class: "muted" }, `${formatDate(doc.uploaded_at)} · ${doc.page_count} page${doc.page_count === 1 ? "" : "s"}`),
    el("p", {}, el("span", { class: `badge ${doc.status}` }, status)),
    doc.error && el("p", { class: "errortext" }, doc.error),
    doc.warning && el("p", { class: "warntext" }, doc.warning),
    el("div", { class: "actions" },
      ready ? el("a", { class: "btn", href: `/workspace/${doc.id}` }, "Open document") : el("button", { class: "btn", disabled: true }, "Open document"),
      el("button", { class: "btn ghost danger", disabled: doc.status === "processing", onclick: () => remove(doc) }, "Delete")));
}

async function refresh() {
  clearTimeout(pollTimer);
  try {
    const [docs, conversations] = await Promise.all([api("/api/documents"), api("/api/conversations")]);
    grid.replaceChildren(...(docs.length ? docs.map(card) : [el("p", { class: "muted" }, "No documents yet. Upload a PDF to begin.")]));
    const list = document.getElementById("convList");
    list.replaceChildren(...(conversations.length ? conversations.map((c) =>
      el("a", { class: "row card", href: `/workspace/${c.document_id}?conversation=${c.id}` },
        el("strong", {}, c.title), el("span", { class: "muted" }, `${c.document_name} · ${formatDate(c.updated_at)}`)))
      : [el("p", { class: "muted" }, "No conversations yet.")]));
    if (docs.some((d) => d.status === "processing")) pollTimer = setTimeout(refresh, 1500);
  } catch (error) {
    toast(error.message, true);
  }
}

async function upload(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) return toast("Please choose a PDF file.", true);
  const form = new FormData();
  form.append("file", file);
  dropzone.classList.add("busy");
  try {
    await api("/api/documents/upload", { method: "POST", body: form });
    toast(`Uploaded ${file.name}. Processing…`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    dropzone.classList.remove("busy");
    fileInput.value = "";
    refresh();
  }
}

async function remove(doc) {
  if (!confirm(`Delete "${doc.name}" and its conversations?`)) return;
  try {
    await api(`/api/documents/${doc.id}`, { method: "DELETE" });
    toast("Document deleted.");
  } catch (error) {
    toast(error.message, true);
  }
  refresh();
}

document.getElementById("uploadBtn").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => upload(fileInput.files[0]));
for (const type of ["dragenter", "dragover"]) dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("over"); });
for (const type of ["dragleave", "drop"]) dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("over"); });
dropzone.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
refresh();
