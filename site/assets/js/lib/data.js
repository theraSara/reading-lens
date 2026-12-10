// Loads site/data/index.json once and each text file on demand.

const BASE = new URL("../../../data/", import.meta.url);
const cache = new Map();

async function getJson(path) {
  const response = await fetch(new URL(path, BASE));
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return response.json();
}

export const loadIndex = () => getJson("index.json");

export async function loadText(entry) {
  if (!cache.has(entry.key)) cache.set(entry.key, getJson(entry.file));
  return cache.get(entry.key);
}

// Derived quantities used by several views.
export function sentences(text) {
  const out = [];
  let start = 0;
  text.sent_end.forEach((end, i) => {
    if (end || i === text.words.length - 1) { out.push([start, i]); start = i + 1; }
  });
  return out;
}

export function sentenceOf(text, i) {
  return sentences(text).find(([a, b]) => i >= a && i <= b);
}

// Human vs prediction, log-% (100 · ln(human / predicted)); + = people slower than predicted.
export function mismatch(measure, i) {
  return 100 * Math.log(measure.human[i] / measure.pred_lm[i]);
}

export function familyActivation(text, site, family, i) {
  const active = text.features.families[i][site] || {};
  if (family === "any") return Math.max(0, ...Object.values(active));
  return active[family] || 0;
}
