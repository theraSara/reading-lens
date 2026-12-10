// The text as readers saw it, each word shaded by the chosen quantity, feature families underlined.
import { $, esc, median, tint } from "../lib/util.js";
import { state } from "../lib/state.js";
import { familyActivation, mismatch, sentenceOf } from "../lib/data.js";

const LEGEND = {
  mismatch: "people slower (red) or faster (blue) than predicted",
  human: "slower (red) or faster (blue) than this text's median word",
  surprisal: "more (red) or less (blue) surprising than 6 bits",
};

function shade(text, measure, i, med) {
  if (state.colour === "mismatch") return tint(mismatch(measure, i), 40);
  if (state.colour === "human") return tint(100 * Math.log(measure.human[i] / med), 50);
  return tint(text.surprisal[i] - 6, 8);
}

export function renderPassage(text) {
  const m = text.measures[state.measure];
  const med = median(m.human);
  const [a, b] = sentenceOf(text, state.word);
  $("passage").innerHTML = text.words.map((w, i) => {
    const fa = state.family === "none" ? 0 : familyActivation(text, state.site, state.family, i);
    const underline = fa > 0 ? `border-bottom-color:var(--feat);border-bottom-width:${Math.min(2 + fa / 4, 7).toFixed(0)}px;` : "";
    const cls = `w${i === state.word ? " sel" : ""}${i >= a && i <= b ? " insent" : ""}`;
    const tip = `${w}: human ${m.human[i].toFixed(0)} ms, predicted ${m.pred_lm[i].toFixed(0)} ms, surprisal ${text.surprisal[i].toFixed(1)} bits`;
    return `<span class="${cls}" data-i="${i}" style="background:${shade(text, m, i, med)};${underline}" title="${esc(tip)}">${esc(w)}</span>`;
  }).join(" ");

  const family = state.family === "any" ? "any feature family" : esc(state.family);
  $("passage-legend").innerHTML = `<span class="key"><span class="ramp"></span>${LEGEND[state.colour]}</span>` +
    (state.family !== "none"
      ? `<span class="key"><span class="sw" style="border-color:var(--feat);border-top-width:5px"></span>${family} active at ${state.site} (thicker = stronger)</span>`
      : "");
}
