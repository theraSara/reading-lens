"""Fail if the site's data files are missing or inconsistent (run in CI before deploying)."""
import json
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
errors = []
index = json.loads((SITE / "data" / "index.json").read_text())
for key in ("corpora", "measures", "runs", "families", "sites", "texts", "feature_sites"):
    if key not in index:
        errors.append(f"index.json: missing '{key}'")
for entry in index.get("texts", []):
    path = SITE / "data" / entry["file"]
    if not path.exists():
        errors.append(f"missing {path.relative_to(SITE)}")
        continue
    text = json.loads(path.read_text())
    for name in ("group", "label"):
        if name not in entry:
            errors.append(f"{entry['key']}: listing has no '{name}'")
    if "features" not in text:
        errors.append(f"{entry['key']}: no features")
        continue
    n = len(text["words"])
    for name in ("sent_end", "surprisal", "n_tokens", "cls"):
        if len(text[name]) != n:
            errors.append(f"{entry['key']}: '{name}' has {len(text[name])} values for {n} words")
    for measure, m in text["measures"].items():
        for name in ("human", "pred_controls", "pred_lm"):
            if len(m[name]) != n:
                errors.append(f"{entry['key']} {measure}: '{name}' has {len(m[name])} values for {n} words")
    if len(text["features"]["families"]) != n:
        errors.append(f"{entry['key']}: feature families do not cover every word")
for page in ("index.html", "about.html"):
    if not (SITE / page).exists():
        errors.append(f"missing {page}")
if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"OK: {len(index['texts'])} texts, {len(index['runs'])} corpus-measure runs")
