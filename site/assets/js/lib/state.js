// The explorer's state, mirrored in the URL hash so any view can be shared as a link.
// Example: #text=onestop-299&measure=gzd&word=42&site=L08&family=any&colour=mismatch

export const state = {
  text: "onestop:299",
  measure: "gzd",
  word: null,
  site: "L08",
  family: "any",
  colour: "mismatch",
};

export function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (params.has("text")) state.text = params.get("text").replace("-", ":");
  for (const key of ["measure", "site", "family", "colour"]) if (params.has(key)) state[key] = params.get(key);
  if (params.has("word")) state.word = Number(params.get("word"));
}

export function writeHash() {
  const params = new URLSearchParams({
    text: state.text.replace(":", "-"), measure: state.measure, site: state.site, family: state.family, colour: state.colour,
  });
  if (state.word != null) params.set("word", state.word);
  history.replaceState(null, "", `#${params}`);
}
