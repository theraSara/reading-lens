// Across corpora and measures: held-out R² without and with surprisal, mismatch by word type.
import { $, esc, MEASURE_SHORT, signed, tint } from "../lib/util.js";
import { state } from "../lib/state.js";

const CLASSES = ["punctuation", "function word", "content, one token", "content, several tokens"];

export function renderCompare(index, corpus) {
  const max = Math.max(...index.runs.map((r) => r.r2_lm));
  const pos = (v) => `${(100 * v / max).toFixed(1)}%`;
  const head = `<thead><tr><th>Corpus</th><th>Measure</th><th class="n">Words</th><th>Controls → + surprisal (R², %)</th><th class="n">Gain</th>` +
    CLASSES.map((c) => `<th class="n">${c}</th>`).join("") + "</tr></thead>";
  const body = index.runs.map((r) => {
    const byClass = Object.fromEntries(r.by_class.map((x) => [x.cls, x]));
    const current = r.corpus === corpus && r.measure === state.measure;
    return `<tr class="${current ? "current" : ""}">
      <td>${esc(index.corpora[r.corpus].split(" (")[0])}</td><td>${MEASURE_SHORT[r.measure]}</td>
      <td class="n">${r.n_words.toLocaleString("en")}</td>
      <td><div class="dumbbell"><i style="left:${pos(r.r2_controls)};width:${pos(r.r2_lm - r.r2_controls)}"></i><b style="left:${pos(r.r2_controls)};background:var(--ctl)"></b><b style="left:${pos(r.r2_lm)};background:var(--lm)"></b></div><span class="note">${r.r2_controls.toFixed(1)} → ${r.r2_lm.toFixed(1)}</span></td>
      <td class="n">${signed(r.r2_lm - r.r2_controls, 2)}</td>
      ${CLASSES.map((c) => {
        const x = byClass[c];
        return x ? `<td class="n"><span class="cell" style="background:${tint(x.resid_lm, 20, 0.75)}">${signed(x.resid_lm)}</span></td>` : "<td></td>";
      }).join("")}</tr>`;
  }).join("");
  $("compare").innerHTML = head + `<tbody>${body}</tbody>`;
}
