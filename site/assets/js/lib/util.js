// Small helpers shared by every view.

export const $ = (id) => document.getElementById(id);

const ENTITIES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ENTITIES[c]);

export const MEASURE_ORDER = ["ffd", "gzd", "trt", "spr"];
export const MEASURE_SHORT = { ffd: "First fixation", gzd: "Gaze", trt: "Total time", spr: "Self-paced" };

export function median(values) {
  const s = [...values].sort((a, b) => a - b);
  return s[s.length >> 1];
}

export function corr(x, y) {
  const n = x.length;
  const mx = x.reduce((s, v) => s + v, 0) / n;
  const my = y.reduce((s, v) => s + v, 0) / n;
  let sxy = 0, sx = 0, sy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sx += (x[i] - mx) ** 2;
    sy += (y[i] - my) ** 2;
  }
  return sxy / Math.sqrt(sx * sy);
}

// Neuronpedia counts layers from 0 and calls the last site layer 12 (resid_post).
export function neuronpediaUrl(site, feature) {
  const layer = site === "Final" ? 12 : Number(site.slice(1)) - 1;
  return `https://www.neuronpedia.org/gpt2-small/${layer}-res-jb/${feature}`;
}

// Diverging tint: positive = slower / more (red), negative = faster / less (blue).
export function tint(value, vmax, maxAlpha = 0.8) {
  const a = Math.min(Math.abs(value) / vmax, 1) * maxAlpha;
  const rgb = value > 0 ? "var(--slow)" : "var(--fast)";
  return `rgba(${rgb}, ${a.toFixed(2)})`;
}

export const signed = (v, digits = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;
