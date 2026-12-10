"""Build the data files of the Reading lens website (site/data/).

Inputs are the held-out baseline predictions of the SAERT pipeline, one CSV per corpus and measure:
<inputs>/baseline_<corpus>_<measure>/<corpus>_predictions.csv (grouped 10-fold by text).
For every word the site gets human reading time, the held-out prediction without and with GPT-2
surprisal, the prediction split into parts (length, frequency, position, surprisal of this word,
surprisal of the two words before) and SAE feature activations from GPT-2 small.

    pip install -r tools/requirements.txt
    HF_HUB_OFFLINE=1 python tools/build_data.py --inputs <folder>

Writes site/data/index.json and one site/data/texts/<key>.json per text: a Provo passage, a OneStop
paragraph, or a part of about 200 words of a Natural Stories story. Use --limit 2 for a quick test.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# GPT-2 small and SAEs, pinned to the exact revisions used in the SAERT pipeline.
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_PROCESSING = {"center_writing_weights": True, "center_unembed": True, "fold_ln": True,
                   "fold_value_biases": True, "refactor_factored_attn_matrices": False}
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
SITES = [f"L{i:02d}" for i in range(1, 13)] + ["Final"]   # L01 = input of block 1 (Neuronpedia layer 0)

# Cross-layer families of SAE features that predict OneStop reading times and fire on the same words
# (SAERT analysis of 26 November 2026). Names describe the words they fire on.
FAMILIES = {
    "dash –": "L01:7883 L02:762 L02:7058 L03:23615 L03:24083 L04:7683 L04:12838 L04:12887 L05:14071 "
              "L05:17731 L05:20314 L06:1922 L06:2348 L06:11139 L06:22340 L07:5844 L07:21290 L07:24400 "
              "L08:1404 L08:11459 L08:18338 L08:22361 L09:3516 L09:3561 L10:4926 L10:6628 L10:23012 "
              "L11:7223 L11:20366 L12:10308 L12:17074 Final:2826",
    "closes a quotation ,” .”": "L01:21430 L02:13403 L03:11965 L04:11712 L04:23039 L05:10726 L06:19092 "
              "L07:19258 L08:153 L08:23244 L09:12034 L09:13805 L10:9747 L10:17970 L11:8428 L11:15095 "
              "L12:13119 L12:18648 Final:16450 Final:24339",
    "dash – (second family)": "L03:21547 L04:16877 L05:12652 L06:196 L07:23929 L08:2890 L09:8636 "
              "L10:8478 L11:4586 L12:24106",
    "opens a quotation “The “We": "L04:19722 L06:7164 L06:22786 L07:19366 L08:1085 L08:7613 L09:12203 "
              "L10:7087 L11:13005 L12:16431 Final:11620",
    "previous word is 'The'": "L01:22875 L02:18288 L03:19994 L04:15356 L05:23465 L06:14529 L06:22603 "
              "L07:20964 L08:1446 L08:17741 L09:152",
    "closes a quotation ?” !”": "L03:3694 L04:1251 L04:12103 L05:16892 L06:2444 L07:12431 L08:1321 "
              "L09:9561 L10:2842 Final:1695",
    "the word 'The'": "L01:131 L01:5271 L02:8100 L03:15639 L04:14953 L04:22311 L05:4062 L11:19184",
    "opens a quotation (smaller)": "L04:13771 L05:20297 L06:4252 L07:543 L08:12332",
    "dash / colon": "L02:19226 L03:17028 L04:19546 L05:260",
    "years, after 'In'": "L06:18394 L07:12440 L08:14751 L12:3760",
    "closes a quotation (late)": "L10:8339 L11:8132 L11:13533 L12:4113",
    "dash (L07–L09)": "L07:7772 L08:15456 L09:22673",
    "dash (L09–L11)": "L09:14772 L10:21827 L11:15431",
    "previous word is 'In'": "L03:14362 L04:18131 L05:817",
    "previous word is 'The' (L08–L10)": "L08:1232 L09:24300 L10:1102",
}
FAMILIES = {name: [(s.split(":")[0], int(s.split(":")[1])) for s in ids.split()] for name, ids in FAMILIES.items()}


def families_at(site: str) -> dict[str, list[int]]:
    return {name: [f for s, f in feats if s == site] for name, feats in FAMILIES.items()
            if any(s == site for s, _ in feats)}


@lru_cache(maxsize=1)
def load_gpt2(device: str = "cpu"):
    import torch
    from transformers import AutoTokenizer
    from transformer_lens import HookedTransformer
    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    tok = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION, use_fast=True, local_files_only=offline)
    model = HookedTransformer.from_pretrained("gpt2", revision=GPT2_REVISION, tokenizer=tok, device=device,
                                              dtype=torch.float32, default_prepend_bos=False,
                                              local_files_only=offline, **GPT2_PROCESSING)
    model.eval()
    return model, tok


@lru_cache(maxsize=16)
def load_sae(site: str, device: str = "cpu"):
    from huggingface_hub import hf_hub_download
    from sae_lens import SAE
    from sae_lens.loading.pretrained_sae_loaders import sae_lens_disk_loader
    hook = "blocks.11.hook_resid_post" if site == "Final" else f"blocks.{int(site[1:]) - 1}.hook_resid_pre"
    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
    cfg = Path(hf_hub_download(SAE_REPO, f"{hook}/cfg.json", revision=SAE_REVISION, local_files_only=offline))
    hf_hub_download(SAE_REPO, f"{hook}/sae_weights.safetensors", revision=SAE_REVISION, local_files_only=offline)

    def converter(path, device, cfg_overrides=None):
        return sae_lens_disk_loader(path, device, cfg_overrides={
            "model_from_pretrained_kwargs": {"center_writing_weights": True}, **(cfg_overrides or {})})

    sae = SAE.load_from_disk(cfg.parent, device=device, dtype="float32", converter=converter)
    sae.eval()
    sae.hook = hook
    return sae


WINDOW, STRIDE = 1024, 512   # as the SAERT pipeline's long-context surprisal


def document_features(words: list[str], device: str = "cpu") -> list[dict]:
    """SAE features at each word's last token, reading the whole document (one Provo text, one OneStop
    article, one Natural Stories story). Documents longer than GPT-2's window are read in 1024-token
    windows moved by 512 tokens; each word is taken from the first window that
    reaches it, so after the first window every word has at least 511 tokens of context.
    Returns per word: active families at every site, top features and number active at TOP_SITES."""
    import torch
    model, tok = load_gpt2(device)
    ids, last = [tok.bos_token_id], []
    for i, w in enumerate(words):
        ids += tok.encode(w if i == 0 else " " + w)
        last.append(len(ids) - 1)
    owner = {pos: i for i, pos in enumerate(last)}          # token position -> word index
    saes = {s: load_sae(s, device) for s in SITES}
    fam_by_site = {s: families_at(s) for s in SITES}
    out = [None] * len(words)
    n, start = len(ids), 0
    while True:
        end = min(start + WINDOW - (1 if start else 0), n)
        window = ids[start:end] if start == 0 else [tok.bos_token_id] + ids[start:end]
        offset = start - (0 if start == 0 else 1)            # window index k <-> document position k + offset
        # words not covered by an earlier window: in later windows these have at least 511 tokens of context
        positions = [p for p in range(start, end) if p in owner and out[owner[p]] is None]
        if positions:
            idx = torch.tensor([p - offset for p in positions], device=device)
            with torch.inference_mode():
                _, cache = model.run_with_cache(torch.tensor([window], device=device),
                                                names_filter=list({sae.hook for sae in saes.values()}))
                acts = {s: sae.encode(cache[sae.hook][0, idx]).cpu().numpy() for s, sae in saes.items()}
            for r, p in enumerate(positions):
                fams = {s: {name: round(float(acts[s][r, fs].max()), 1) for name, fs in fam_by_site[s].items()
                            if acts[s][r, fs].max() > 0} for s in SITES}
                top, n_active = {}, {}
                for s in TOP_SITES:
                    a = acts[s][r]
                    order = np.argsort(-a)[:6]
                    top[s] = [[int(j), round(float(a[j]), 1)] for j in order if a[j] > 0]
                    n_active[s] = int((a > 0).sum())
                out[owner[p]] = {"families": fams, "top": top, "n_active": n_active}
        if end >= n:
            break
        start += STRIDE
    assert all(o is not None for o in out), "some words got no features"
    return out


RUNS = [("provo", "ffd"), ("provo", "gzd"), ("provo", "trt"),
        ("onestop", "ffd"), ("onestop", "gzd"), ("onestop", "trt"),
        ("natural_stories", "spr")]
CORPUS = {"provo": "Provo (eye tracking)", "onestop": "OneStop (eye tracking)",
          "natural_stories": "Natural Stories (self-paced reading)"}
MEASURE = {"ffd": "First fixation", "gzd": "Gaze duration", "trt": "Total reading time", "spr": "Self-paced reading time"}
PART_WORDS = 200                     # Natural Stories stories (~1,000 words) are shown in parts of about this length
TOP_SITES = ["L04", "L08", "L12", "Final"]
GROUPS = {
    "length": ["word_length", "word_length_lag1", "word_length_lag2"],
    "frequency": ["zipf_freq", "zipf_freq_lag1", "zipf_freq_lag2"],
    "position": ["log_word_position", "is_text_position_1", "is_text_position_2", "is_sentence_final",
                 "is_sentence_final_lag1", "is_sentence_final_lag2"],
    "surprisal": ["surprisal"],
    "spillover": ["surprisal_lag1", "surprisal_lag2"],
}
FUNCTION = set("a an the of to in on at by for with from and or but as that this these those it its is are was were be been "
               "he she they we you i his her their our your not no so if than then there which who what when".split())


def word_class(w: str, n_tokens: int) -> str:
    core = re.sub(r"^\W+|\W+$", "", w)
    if not core or core != w:
        return "punctuation"
    if core.lower() in FUNCTION:
        return "function word"
    return "content, several tokens" if n_tokens > 1 else "content, one token"


def heldout_parts(d: pd.DataFrame) -> pd.DataFrame:
    """Refit the pipeline's controls+surprisal readout per fold (OLS on the other folds) and split each
    held-out prediction into group contributions (log scale) around the training mean."""
    cols = [c for g in GROUPS.values() for c in g]
    out = pd.DataFrame(index=d.index, columns=["base", *GROUPS, "pred"], dtype=float)
    for f in sorted(d.fold.unique()):
        tr, te = d.fold != f, d.fold == f
        X, y = d.loc[tr, cols].to_numpy(float), d.loc[tr, "log_primary_RT"].to_numpy(float)
        mu = X.mean(0)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X - mu]), y, rcond=None)
        Xt = d.loc[te, cols].to_numpy(float) - mu
        out.loc[te, "base"] = beta[0]
        k = 1
        for g, gc in GROUPS.items():
            out.loc[te, g] = Xt[:, k - 1:k - 1 + len(gc)] @ beta[k:k + len(gc)]
            k += len(gc)
    out["pred"] = out[["base", *GROUPS]].sum(1)
    return out


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def split_parts(sent_end: np.ndarray, target: int) -> list[tuple[int, int]]:
    """Cut a long story at sentence ends into parts of about `target` words: [(first, last), ...]."""
    ends = list(np.flatnonzero(sent_end == 1)) + [len(sent_end) - 1]
    parts, first = [], 0
    for e in ends:
        if e - first + 1 >= target or e == len(sent_end) - 1:
            if e >= first:
                parts.append((first, int(e)))
            first = e + 1
    if len(parts) > 1 and parts[-1][1] - parts[-1][0] + 1 < target // 3:   # fold a short tail into the part before
        parts[-2:] = [(parts[-2][0], parts[-1][1])]
    return parts


def text_units(corpus: str, d: pd.DataFrame) -> list[dict]:
    """What the site shows as one text: a Provo passage, a OneStop paragraph, a part of a Natural Stories story.
    Each unit knows its document (what GPT-2 reads as context) and its rows in the prediction table."""
    units = []
    if corpus == "onestop":
        for article, a in d.groupby("article_id", sort=False):
            paragraphs = sorted(a.text_id.unique())
            for k, t in enumerate(paragraphs, 1):
                units.append({"key": f"onestop:{t}", "group": str(article), "label": f"Paragraph {k} of {len(paragraphs)}",
                              "doc": ("onestop", str(article)), "rows": a.index[a.text_id == t]})
    elif corpus == "provo":
        for t, g in d.groupby("text_id"):
            units.append({"key": f"provo:{t}", "group": "Provo passages", "label": f"Passage {t}",
                          "doc": ("provo", int(t)), "rows": g.index})
    else:
        for t, g in d.groupby("text_id"):
            parts = split_parts(g.is_sentence_final.to_numpy(), PART_WORDS)
            for j, (a, b) in enumerate(parts, 1):
                units.append({"key": f"natural_stories:{t}.{j}", "group": f"Story {t}", "label": f"Part {j} of {len(parts)}",
                              "doc": ("natural_stories", int(t)), "rows": g.index[a:b + 1]})
    return units


def main(inputs: Path, out: Path, limit: int | None = None, device: str = "cpu"):
    data = {"corpora": CORPUS, "measures": MEASURE, "runs": [], "texts": {},
            "families": {n: [f"{s}:{f}" for s, f in v] for n, v in FAMILIES.items()}, "sites": SITES}
    documents = {}                      # (corpus, doc id) -> words, in reading order
    for corpus, measure in RUNS:
        d = pd.read_csv(inputs / f"baseline_{corpus}_{measure}" / f"{corpus}_predictions.csv")
        d = d[d.analysis_status.eq("included")].sort_values(["text_id", "word_position"]).reset_index(drop=True)
        parts = heldout_parts(d)
        gap = np.abs(parts.pred - d.pred_long_spillover).max()
        assert gap < 1e-6, f"{corpus} {measure}: refit differs from the pipeline's held-out prediction by {gap}"
        y = d.log_primary_RT.to_numpy()
        d["cls"] = [word_class(w, n) for w, n in zip(d.word, d.n_tokens)]
        by_class = []
        for c, g in d.groupby("cls"):
            idx = g.index
            by_class.append({"cls": c, "n": int(len(g)),
                             "resid_controls": float(100 * (y[idx] - d.pred_controls[idx]).mean()),
                             "resid_lm": float(100 * (y[idx] - d.pred_long_spillover[idx]).mean()),
                             "abs_controls": float(100 * np.abs(y[idx] - d.pred_controls[idx]).mean()),
                             "abs_lm": float(100 * np.abs(y[idx] - d.pred_long_spillover[idx]).mean())})
        data["runs"].append({
            "corpus": corpus, "measure": measure, "n_words": int(len(d)), "n_texts": int(d.text_id.nunique()),
            "r2_controls": float(100 * r2(y, d.pred_controls.to_numpy())),
            "r2_lm": float(100 * r2(y, d.pred_long_spillover.to_numpy())),
            "median_ms": float(d.primary_RT.median()), "by_class": by_class})

        units = text_units(corpus, d)
        if limit:
            docs = list(dict.fromkeys(u["doc"] for u in units))[:limit]
            units = [u for u in units if u["doc"] in docs]
        for u in units:
            g, p = d.loc[u["rows"]], parts.loc[u["rows"]]
            documents.setdefault(u["doc"], {})
            documents[u["doc"]].setdefault(u["key"], g.word.tolist())
            t = data["texts"].setdefault(u["key"], {
                "key": u["key"], "corpus": corpus, "group": u["group"], "label": u["label"], "doc": list(u["doc"]),
                "words": g.word.tolist(), "sent_end": g.is_sentence_final.astype(int).tolist(),
                "surprisal": g.surprisal.round(2).tolist(), "n_tokens": g.n_tokens.astype(int).tolist(),
                "cls": g.cls.tolist(), "measures": {}})
            assert t["words"] == g.word.tolist(), f"{u['key']}: words differ between measures"
            t["measures"][measure] = {
                "human": g.primary_RT.round(1).tolist(),
                "pred_controls": np.exp(g.pred_controls).round(1).tolist(),
                "pred_lm": np.exp(g.pred_long_spillover).round(1).tolist(),
                "parts": {k: p[k].round(3).tolist() for k in ["base", *GROUPS]},
            }
        print(f"{corpus} {measure}: {len(d)} words, {len(units)} texts, R2 controls "
              f"{data['runs'][-1]['r2_controls']:.2f}, +surprisal {data['runs'][-1]['r2_lm']:.2f}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)
    for old in (out / "texts").glob("*.json"):
        old.unlink()

    # SAE features: GPT-2 reads each whole document; every text gets the slice for its own words
    listing = []
    for n_doc, (doc, unit_words) in enumerate(documents.items(), 1):
        words = [w for ws in unit_words.values() for w in ws]
        feats = document_features(words, device)
        at = 0
        for key, ws in unit_words.items():
            f = feats[at:at + len(ws)]
            at += len(ws)
            t = data["texts"][key]
            t["features"] = {"families": [x["families"] for x in f],
                             "top": {s: [x["top"][s] for x in f] for s in TOP_SITES},
                             "n_active": {s: [x["n_active"][s] for x in f] for s in TOP_SITES}}
            slug = key.replace(":", "-")
            (out / "texts" / f"{slug}.json").write_text(json.dumps(t, separators=(",", ":")))
            listing.append({"key": key, "file": f"texts/{slug}.json", "corpus": t["corpus"], "group": t["group"],
                            "label": t["label"], "n_words": len(t["words"]), "preview": " ".join(t["words"][:8]),
                            "measures": sorted(t["measures"])})
            del t["features"]
        print(f"features {n_doc}/{len(documents)}: {doc[0]} {doc[1]} ({len(words)} words)", flush=True)

    index = {k: data[k] for k in ("corpora", "measures", "runs", "families", "sites")}
    index.update({"texts": listing, "feature_sites": TOP_SITES, "model": "GPT-2 small",
                  "sae": "Joseph Bloom residual SAEs (jbloom/GPT2-Small-SAEs-Reformatted), 24,576 features per site"})
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    size = sum(f.stat().st_size for f in out.rglob("*.json")) / 1e6
    print(f"{out}: index.json + {len(listing)} text files, {size:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True,
                    help="folder with baseline_<corpus>_<measure>/<corpus>_predictions.csv from the SAERT pipeline")
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "data")
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents per corpus (quick test)")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    main(**vars(ap.parse_args()))
