// Corpus / text / measure / colour / feature family / SAE layer controls.
import { $, esc, MEASURE_ORDER, MEASURE_SHORT } from "../lib/util.js";
import { state } from "../lib/state.js";

export function renderControls(index, text) {
  const entry = index.texts.find((t) => t.key === state.text);
  const corpus = entry.corpus;

  $("corpus").innerHTML = Object.entries(index.corpora)
    .map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
  $("corpus").value = corpus;

  // Texts grouped by article (OneStop) or story (Natural Stories); Provo passages form one group.
  const groups = new Map();
  for (const t of index.texts.filter((x) => x.corpus === corpus)) {
    if (!groups.has(t.group)) groups.set(t.group, []);
    groups.get(t.group).push(t);
  }
  $("text").innerHTML = [...groups].map(([group, texts]) => `<optgroup label="${esc(group)}">` +
    texts.map((t) => `<option value="${esc(t.key)}">${esc(t.label)}: ${esc(t.preview)}… (${t.n_words} words)</option>`).join("") +
    "</optgroup>").join("");
  $("text").value = state.text;
  const inCorpus = index.texts.filter((x) => x.corpus === corpus);
  const at = inCorpus.findIndex((x) => x.key === state.text);
  $("prev-text").disabled = at <= 0;
  $("next-text").disabled = at >= inCorpus.length - 1;
  $("text-count").textContent = `${at + 1} of ${inCorpus.length}`;

  const measures = MEASURE_ORDER.filter((m) => text.measures[m]);
  $("measure").innerHTML = measures
    .map((m) => `<button type="button" data-m="${m}" aria-pressed="${m === state.measure}">${MEASURE_SHORT[m]}</button>`).join("");

  const families = Object.keys(index.families).filter((n) => index.families[n].some((id) => id.startsWith(`${state.site}:`)));
  $("family").innerHTML = `<option value="none">None</option><option value="any">Any family</option>` +
    families.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
  $("family").value = state.family;

  $("colour").value = state.colour;
  $("site").max = index.sites.length - 1;
  $("site").value = index.sites.indexOf(state.site);
  $("site-label").textContent = state.site;
}

// Keep the state valid after the text or site changes.
export function neighbourText(index, step) {
  const corpus = index.texts.find((t) => t.key === state.text).corpus;
  const inCorpus = index.texts.filter((x) => x.corpus === corpus);
  const at = inCorpus.findIndex((x) => x.key === state.text);
  return inCorpus[Math.max(0, Math.min(inCorpus.length - 1, at + step))].key;
}

export function normalise(index, text) {
  const measures = MEASURE_ORDER.filter((m) => text.measures[m]);
  if (!measures.includes(state.measure)) state.measure = measures.includes("gzd") ? "gzd" : measures[0];
  if (!index.sites.includes(state.site)) state.site = "L08";
  const families = Object.keys(index.families).filter((n) => index.families[n].some((id) => id.startsWith(`${state.site}:`)));
  if (!["none", "any", ...families].includes(state.family)) state.family = "any";
  if (state.word == null || state.word >= text.words.length) state.word = largestMismatch(text);
}

function largestMismatch(text) {
  const m = text.measures[state.measure];
  let best = 0;
  m.human.forEach((h, i) => {
    if (Math.abs(Math.log(h / m.pred_lm[i])) > Math.abs(Math.log(m.human[best] / m.pred_lm[best]))) best = i;
  });
  return best;
}
