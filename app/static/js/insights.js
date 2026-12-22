"use strict";
const root = document.getElementById("insights");
const url = `/api/documents/${root.dataset.id}/insights`;
const button = document.getElementById("generate");
const notice = document.getElementById("insightStatus");
let status = "not_generated";

function render(data) {
  status = data.status;
  button.disabled = status === "generating";
  button.textContent = { ready: "Regenerate", failed: "Retry", generating: "Generating…" }[status] || "Generate insights";
  notice.hidden = status === "ready";
  notice.textContent = {
    not_generated: "No insights yet. Generating them uses five Groq requests.",
    generating: "Working through the document. On a free Groq plan this can take a few minutes while rate limits reset.",
    failed: data.error,
  }[status] || "";
  document.getElementById("sections").replaceChildren(...Object.values(data.sections).map((section) =>
    el("section", { class: "card" },
      el("h3", {}, section.title),
      section.items.length
        ? el("ul", {}, section.items.map((item) => el("li", {}, item.text, " ",
            el("a", { class: "chip", title: item.source.quote || item.source.text,
              href: `/workspace/${root.dataset.id}?page=${item.source.page_number}&chunk=${item.source.chunk_index}` }, sourceLabel(item.source)),
            !item.verified && el("span", { class: "warntext small" }, " quote not matched, please check"))))
        : el("p", { class: "muted" }, "Not found in the retrieved passages."))));
}

async function load() {
  try {
    render(await api(url));
    if (status === "generating") setTimeout(load, 2500);
  } catch (error) {
    toast(error.message, true);
  }
}

button.addEventListener("click", async () => {
  button.disabled = true;
  try {
    await api(`${url}?refresh=${status === "ready"}`, { method: "POST" });
  } catch (error) {
    toast(error.message, true);
  }
  load();
});
load();
