"use strict";
const messages = document.getElementById("messages");
const select = document.getElementById("convSelect");
const input = document.getElementById("question");
const sendButton = document.getElementById("send");
let conversationId = null;
let busy = false;

function setBusy(value) {
  busy = value;
  const locked = value || ws.dataset.status !== "ready";
  sendButton.disabled = locked;
  for (const id of ["convSelect", "newConv", "delConv"]) document.getElementById(id).disabled = value;
  for (const b of document.querySelectorAll("#suggestions button")) b.disabled = locked;
}

// Turn [S2] markers into clickable citation buttons.
function richText(text, citations) {
  return text.split(/(\[S\d+\])/).map((part) => {
    const source = citations.find((c) => `[${c.label}]` === part);
    return source ? el("button", { class: "cite", title: sourceLabel(source), onclick: () => showSource(source) }, `p.${source.page_number}`) : part;
  });
}

function sourceCard(c) {
  return el("div", { class: "source" },
    el("button", { class: "chip", onclick: () => showSource(c) }, `${c.document_name} · ${sourceLabel(c)}`),
    c.quote && el("blockquote", {}, c.quote),
    el("details", {}, el("summary", {}, "Retrieved passage"), el("p", { class: "passage" }, c.text)),
    c.suspicious && el("p", { class: "warntext" }, "This passage contains wording that looks like instructions to an AI. Read it yourself."));
}

function answerBubble(content, meta = {}) {
  const sources = meta.citations || [];
  const related = meta.related_passages || [];
  const badge = meta.status === "answered" ? "Supported by the document" : "No supporting evidence";
  return el("div", { class: `bubble ${meta.status === "answered" ? "" : "unsupported"}` },
    el("span", { class: `badge ${meta.status === "answered" ? "ready" : "failed"}` }, badge),
    el("div", { class: "answer" }, richText(content, sources)),
    meta.interpretation && el("div", { class: "interpretation" }, el("strong", {}, "Interpretation (not stated directly): "), richText(meta.interpretation, sources)),
    meta.unverified_figures?.length ? el("p", { class: "warntext" }, `Check these figures, which are not in the cited passages: ${meta.unverified_figures.join(", ")}`) : null,
    meta.partial_coverage && el("p", { class: "warntext" }, "This overview uses a sample of passages from across the document, not every page."),
    sources.length ? el("div", { class: "sources" }, el("strong", {}, "Sources"), sources.map(sourceCard)) : null,
    related.length ? el("div", { class: "sources" }, el("strong", {}, "Related passages"), related.map(sourceCard)) : null,
    meta.rewritten_query && el("p", { class: "muted small" }, `Searched for: ${meta.rewritten_query}`),
    el("p", { class: "muted small" }, meta.disclaimer || ""));
}

function add(node) {
  messages.querySelector(".empty")?.remove();
  messages.append(node);
  node.scrollIntoView({ block: "nearest" });
}

function emptyState() {
  const text = ws.dataset.status === "ready" ? "Ask a question, or pick a suggestion below." : "This document is not ready yet.";
  messages.replaceChildren(el("p", { class: "muted empty" }, text));
}

async function loadList() {
  const list = await api(`/api/conversations/${DOC_ID}`);
  select.replaceChildren(el("option", { value: "" }, "New conversation"), ...list.map((c) => el("option", { value: c.id }, c.title)));
  select.value = conversationId || "";
}

async function openConversation(id) {
  conversationId = id || null;
  select.value = conversationId || "";
  emptyState();
  if (!id) return;
  try {
    const data = await api(`/api/conversations/${DOC_ID}/${id}`);
    for (const m of data.messages) add(m.role === "user" ? el("div", { class: "bubble user" }, m.content) : answerBubble(m.content, m.meta || {}));
  } catch (error) {
    conversationId = null;
    toast(error.message, true);
  }
}

async function ask(question) {
  if (busy || !question) return;
  setBusy(true);
  const mine = el("div", { class: "bubble user" }, question);
  const waiting = el("div", { class: "bubble typing" }, "Searching the document…");
  add(mine);
  add(waiting);
  try {
    const result = await api(`/api/chat/${DOC_ID}`, jsonBody("POST", { question, conversation_id: conversationId }));
    conversationId = result.conversation_id;
    waiting.replaceWith(answerBubble(result.answer, result));
    input.value = "";
    await loadList();
  } catch (error) {
    mine.remove();
    waiting.remove();
    input.value = question; // keep it so the user can retry
    toast(error.message, true);
  } finally {
    setBusy(false);
  }
}

document.getElementById("chatForm").addEventListener("submit", (e) => { e.preventDefault(); ask(input.value.trim()); });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(input.value.trim()); } });
for (const b of document.querySelectorAll("#suggestions button")) b.addEventListener("click", () => ask(b.textContent));
select.addEventListener("change", () => openConversation(select.value));
document.getElementById("newConv").addEventListener("click", () => openConversation(null));
document.getElementById("delConv").addEventListener("click", async () => {
  if (!conversationId || !confirm("Delete this conversation?")) return;
  try {
    await api(`/api/conversations/${conversationId}`, { method: "DELETE" });
    await openConversation(null);
    await loadList();
  } catch (error) {
    toast(error.message, true);
  }
});

setBusy(false);
emptyState();
(async () => {
  try {
    await loadList();
    const wanted = new URLSearchParams(location.search).get("conversation");
    if (wanted) await openConversation(wanted);
  } catch (error) {
    toast(error.message, true);
  }
})();
