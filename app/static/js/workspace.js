"use strict";
// PDF viewer: page images from the server with highlight boxes drawn on top.
const ws = document.getElementById("ws");
const DOC_ID = ws.dataset.id;
const PAGE_COUNT = Number(ws.dataset.pages);
const image = document.getElementById("pageImage");
const overlay = document.getElementById("highlights");
const pageInput = document.getElementById("pageInput");
let page = 1;
let zoom = 1;
let request = 0;

function showPage(target) {
  page = Math.min(PAGE_COUNT, Math.max(1, Math.round(target) || 1));
  request += 1;
  pageInput.value = page;
  overlay.replaceChildren();
  image.src = `/api/documents/${DOC_ID}/pages/${page}.png?zoom=2`;
  document.getElementById("stage").scrollTop = 0;
}

function setZoom(value) {
  zoom = Math.min(2.5, Math.max(0.5, value));
  document.getElementById("sheet").style.width = `${zoom * 100}%`;
  document.getElementById("zoomLabel").textContent = `${Math.round(zoom * 100)}%`;
}

async function showSource(citation) {
  showPage(citation.page_number);
  const current = request;
  try {
    const { rects } = await api(`/api/documents/${DOC_ID}/highlights?page=${citation.page_number}&chunk=${citation.chunk_index}`);
    if (current !== request) return; // the user moved on
    for (const r of rects) {
      const box = el("div", { class: "hl" });
      Object.assign(box.style, { left: `${r.x * 100}%`, top: `${r.y * 100}%`, width: `${r.w * 100}%`, height: `${r.h * 100}%` });
      overlay.append(box);
    }
    overlay.firstChild?.scrollIntoView({ block: "center", behavior: "smooth" });
  } catch (error) {
    toast(error.message, true);
  }
}

document.getElementById("prev").addEventListener("click", () => showPage(page - 1));
document.getElementById("next").addEventListener("click", () => showPage(page + 1));
document.getElementById("zoomIn").addEventListener("click", () => setZoom(zoom + 0.25));
document.getElementById("zoomOut").addEventListener("click", () => setZoom(zoom - 0.25));
pageInput.addEventListener("change", () => showPage(Number(pageInput.value)));
image.addEventListener("error", () => toast("This page could not be displayed.", true));

const params = new URLSearchParams(location.search);
if (params.has("chunk")) showSource({ page_number: Number(params.get("page")), chunk_index: Number(params.get("chunk")) });
else showPage(Number(params.get("page")) || 1);
