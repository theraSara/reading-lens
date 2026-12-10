// Word inspector: human vs predicted, how the prediction is built, which SAE features are active.
import { $, esc, neuronpediaUrl, signed } from "../lib/util.js";
import { state } from "../lib/state.js";
import { mismatch } from "../lib/data.js";

const PARTS = [
  ["length", "Word length"],
  ["frequency", "Word frequency"],
  ["position", "Position, sentence end"],
  ["surprisal", "Surprisal, this word"],
  ["spillover", "Surprisal, 2 words before"],
];

function buildRows(parts, i) {
  const maxAbs = Math.max(20, ...PARTS.map(([k]) => Math.abs(100 * parts[k][i])));
  let total = Math.exp(parts.base[i]);
  const rows = PARTS.map(([key, name]) => {
    const pct = 100 * (Math.exp(parts[key][i]) - 1);
    total *= Math.exp(parts[key][i]);
    const w = Math.min(Math.abs(100 * parts[key][i]) / maxAbs * 50, 50);
    const colour = key === "surprisal" || key === "spillover" ? "var(--lm)" : "var(--ctl)";
    return `<div class="part"><span>${name}</span><span class="track"><i style="left:${pct < 0 ? 50 - w : 50}%;width:${w}%;background:${colour}"></i><i style="left:50%;width:1px;background:var(--mute)"></i></span><span class="num">${signed(pct)}%</span></div>`;
  }).join("");
  return { rows, total };
}

export function renderInspector(index, text) {
  const i = state.word;
  const m = text.measures[state.measure];
  const f = text.features;
  const featureSite = index.feature_sites.includes(state.site) ? state.site : "L08";
  const familyOf = Object.fromEntries(Object.entries(index.families).flatMap(([n, ids]) => ids.map((id) => [id, n])));
  const { rows, total } = buildRows(m.parts, i);
  const gap = mismatch(m, i);
  const top = f.top[featureSite][i] || [];
  const amax = Math.max(1, ...top.map(([, a]) => a));
  const families = Object.entries(f.families[i][state.site] || {}).sort((x, y) => y[1] - x[1]);

  $("inspector").innerHTML = `
    <p class="word">${esc(text.words[i])}</p>
    <div class="note">${esc(text.cls[i])} · ${text.n_tokens[i]} GPT-2 token${text.n_tokens[i] > 1 ? "s" : ""} · surprisal ${text.surprisal[i].toFixed(1)} bits</div>
    <div class="figures">
      <div><b style="color:var(--hum)">${m.human[i].toFixed(0)} ms</b><span>human</span></div>
      <div><b style="color:var(--lm)">${m.pred_lm[i].toFixed(0)} ms</b><span>with surprisal</span></div>
      <div><b style="color:var(--mute)">${m.pred_controls[i].toFixed(0)} ms</b><span>controls only</span></div>
    </div>
    <h3>How the prediction is built</h3>
    <div class="note">Average word in the training texts: ${Math.exp(m.parts.base[i]).toFixed(0)} ms. Each row multiplies it:</div>
    ${rows}
    <div class="part total"><span>Prediction</span><span></span><span class="num">${total.toFixed(0)} ms</span></div>
    <div class="note">${Math.abs(gap) < 5 ? "Close to the human value." : `People were ${gap > 0 ? "slower" : "faster"} than predicted by ${Math.abs(100 * (m.human[i] / m.pred_lm[i] - 1)).toFixed(0)}%.`}</div>
    <h3>Features at ${featureSite}</h3>
    <div class="note">${f.n_active[featureSite][i]} of 24,576 SAE features active on this word. Strongest:</div>
    ${top.map(([id, a]) => {
      const family = familyOf[`${featureSite}:${id}`];
      return `<div class="feat"><a href="${neuronpediaUrl(featureSite, id)}" target="_blank" rel="noopener">#${id}</a><span><span class="track"><i style="left:0;width:${(100 * a / amax).toFixed(0)}%;background:var(--hum)"></i></span>${family ? `<span class="tag">${esc(family)}</span>` : ""}</span><span class="num">${a.toFixed(1)}</span></div>`;
    }).join("") || '<div class="note">None.</div>'}
    <h3>Feature families active at ${state.site}</h3>
    ${families.length
      ? families.map(([n, a]) => `<div class="note"><span class="tag">${esc(n)}</span> ${a.toFixed(1)}</div>`).join("")
      : '<div class="note">None of the 15 families.</div>'}
    <p class="note">Click a word in the text or the trace; arrow keys move along the text.</p>`;
}
