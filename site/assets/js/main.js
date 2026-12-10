// Explorer page: loads the data, wires the controls, re-renders the views.
import { $ } from "./lib/util.js";
import { loadIndex, loadText } from "./lib/data.js";
import { state, readHash, writeHash } from "./lib/state.js";
import { neighbourText, normalise, renderControls } from "./views/controls.js";
import { renderPassage } from "./views/passage.js";
import { renderTrace } from "./views/trace.js";
import { renderInspector } from "./views/inspector.js";
import { renderCompare } from "./views/compare.js";

let index = null;
let text = null;

function corpusOf(key) { return index.texts.find((t) => t.key === key).corpus; }

function renderWordViews() {
  renderPassage(text);
  renderTrace(text, index.measures[state.measure]);
  renderInspector(index, text);
  writeHash();
}

function renderAll() {
  normalise(index, text);
  renderControls(index, text);
  renderWordViews();
  renderCompare(index, corpusOf(state.text));
}

async function openText(key) {
  if (!index.texts.some((t) => t.key === key)) key = index.texts[0].key;
  state.text = key;
  text = await loadText(index.texts.find((t) => t.key === key));
  renderAll();
}

function pick(i) {
  state.word = Math.max(0, Math.min(text.words.length - 1, i));
  renderWordViews();
}

function bind() {
  $("corpus").addEventListener("change", (e) => {
    state.word = null;
    openText(index.texts.find((t) => t.corpus === e.target.value).key);
  });
  $("text").addEventListener("change", (e) => { state.word = null; openText(e.target.value); });
  for (const [id, step] of [["prev-text", -1], ["next-text", 1]]) {
    $(id).addEventListener("click", () => { state.word = null; openText(neighbourText(index, step)); });
  }
  $("measure").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) { state.measure = b.dataset.m; renderAll(); }
  });
  $("colour").addEventListener("change", (e) => { state.colour = e.target.value; renderWordViews(); });
  $("family").addEventListener("change", (e) => { state.family = e.target.value; renderWordViews(); });
  $("site").addEventListener("input", (e) => { state.site = index.sites[Number(e.target.value)]; renderAll(); });
  $("passage").addEventListener("click", (e) => { const w = e.target.closest(".w"); if (w) pick(Number(w.dataset.i)); });
  $("trace").addEventListener("click", (e) => { const r = e.target.closest("[data-i]"); if (r) pick(Number(r.dataset.i)); });
  document.addEventListener("keydown", (e) => {
    if (!text || !["ArrowLeft", "ArrowRight"].includes(e.key) || ["SELECT", "INPUT"].includes(e.target.tagName)) return;
    pick(state.word + (e.key === "ArrowRight" ? 1 : -1));
  });
  const traceObserver = new ResizeObserver(() => { if (text) renderTrace(text, index.measures[state.measure]); });
  traceObserver.observe($("trace-figure"));
}

async function start() {
  try {
    index = await loadIndex();
    readHash();
    bind();
    await openText(state.text);
  } catch (err) {
    $("passage").textContent = `The data could not be loaded: ${err.message}. Serve the site over HTTP (see README), not from a file.`;
  }
}

start();
