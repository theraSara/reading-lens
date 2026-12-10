// Sentence trace: stepped human and predicted reading times under each word, surprisal as bars.
import { $, corr, esc } from "../lib/util.js";
import { state } from "../lib/state.js";
import { familyActivation, sentenceOf, sentences } from "../lib/data.js";

const MARGIN = { left: 52, right: 54, top: 30, bottom: 70 };
const MIN_COLUMN = 46;

export function renderTrace(text, measureName) {
  const m = text.measures[state.measure];
  const [a, b] = sentenceOf(text, state.word);
  const n = b - a + 1;
  const wrap = $("trace-figure");
  const svg = $("trace");
  wrap.style.minWidth = `${n * MIN_COLUMN + MARGIN.left + MARGIN.right}px`;

  const W = svg.clientWidth, H = svg.clientHeight;
  const { left: L, right: R, top: T, bottom: B } = MARGIN;
  const cw = (W - L - R) / n;
  const range = (arr) => arr.slice(a, b + 1);
  const values = [...range(m.human), ...range(m.pred_lm), ...range(m.pred_controls)];
  const lo = Math.max(0, Math.floor(Math.min(...values) / 50) * 50);
  const hi = Math.ceil(Math.max(...values) / 50) * 50;
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo || 1));
  const smax = Math.max(10, Math.ceil(Math.max(...range(text.surprisal)) / 5) * 5);
  const ys = (v) => H - B - (H - T - B) * 0.45 * v / smax;
  const step = (arr) => {
    let d = "";
    for (let k = 0; k < n; k++) {
      const x0 = L + k * cw, v = y(arr[a + k]);
      d += `${k ? "L" : "M"}${x0},${v}L${x0 + cw},${v}`;
    }
    return d;
  };

  const tickStep = hi - lo > 300 ? 100 : 50;
  let g = "";
  for (let v = lo; v <= hi; v += tickStep) {
    g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--rule)"/>` +
         `<text class="ax" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  }
  g += `<text class="ax" x="${L - 6}" y="${T - 16}" text-anchor="end">ms</text>` +
       `<text class="ax" x="${W - R + 6}" y="${ys(smax) + 4}">${smax} bits</text>` +
       `<text class="ax" x="${W - R + 6}" y="${H - B + 4}">0</text>`;

  for (let k = 0; k < n; k++) {
    const i = a + k, x = L + k * cw, word = text.words[i];
    g += `<rect x="${x + cw * 0.2}" y="${ys(text.surprisal[i])}" width="${cw * 0.6}" height="${H - B - ys(text.surprisal[i])}" fill="color-mix(in srgb, var(--lm) 22%, transparent)"/>`;
    if (state.family !== "none" && familyActivation(text, state.site, state.family, i) > 0) {
      g += `<rect x="${x + 2}" y="${H - B + 4}" width="${cw - 4}" height="5" fill="var(--feat)"/>`;
    }
    g += `<rect x="${x}" y="${T}" width="${cw}" height="${H - T - B + 60}" data-i="${i}" style="cursor:pointer" fill="${i === state.word ? "color-mix(in srgb, var(--ink) 7%, transparent)" : "transparent"}"/>`;
    const label = word.length > 14 ? `${word.slice(0, 13)}…` : word;
    g += `<text class="wordlab" x="${x + cw / 2}" y="${H - B + 22}" text-anchor="end" transform="rotate(-40 ${x + cw / 2} ${H - B + 22})"${i === state.word ? ' font-weight="600"' : ""}>${esc(label)}</text>`;
  }
  g += `<path d="${step(m.pred_controls)}" fill="none" stroke="var(--ctl)" stroke-width="2" stroke-dasharray="2 4"/>`;
  g += `<path d="${step(m.pred_lm)}" fill="none" stroke="var(--lm)" stroke-width="2.5" stroke-dasharray="7 5"/>`;
  g += `<path d="${step(m.human)}" fill="none" stroke="var(--hum)" stroke-width="2.5"/>`;
  svg.innerHTML = g;

  const all = sentences(text);
  const r = n > 2 ? corr(range(m.human), range(m.pred_lm)) : NaN;
  $("trace-title").textContent = `Sentence ${all.findIndex((s) => s[0] === a) + 1} of ${all.length}: ${measureName.toLowerCase()}` +
    (Number.isFinite(r) ? `, human vs predicted r = ${r.toFixed(2)}` : "");
}
