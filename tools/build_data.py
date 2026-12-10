"""Build the data files of the Reading lens website (site/data/).

Inputs are the held-out baseline predictions of the SAERT pipeline, one CSV per corpus and measure:
<inputs>/baseline_<corpus>_<measure>/<corpus>_predictions.csv (grouped 10-fold by text).
For every word the site gets human reading time, the held-out prediction without and with GPT-2
surprisal, the prediction split into parts (length, frequency, position, surprisal of this word,
surprisal of the two words before) and SAE feature activations from GPT-2 small.

    pip install -r tools/requirements.txt
    HF_HUB_OFFLINE=1 python tools/build_data.py --inputs <folder>

Writes site/data/index.json and one site/data/texts/<corpus>-<text_id>.json per text.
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


def run_words(words: list[str], sites: list[str], device: str = "cpu"):
    """Per word: surprisal in bits (summed over sub-tokens) and SAE activations at the word's last token.
    Context = the given words only, after a BOS token."""
    import torch
    model, tok = load_gpt2(device)
    ids, last = [tok.bos_token_id], []
    for i, w in enumerate(words):
        ids += tok.encode(w if i == 0 else " " + w)
        last.append(len(ids) - 1)
    hooks = {s: load_sae(s, device).hook for s in sites}
    with torch.inference_mode():
        logits, cache = model.run_with_cache(torch.tensor([ids], device=device), names_filter=list(set(hooks.values())))
        lp = torch.log_softmax(logits[0].float(), -1)
        tb = -lp[:-1].gather(1, torch.tensor(ids[1:], device=device)[:, None])[:, 0] / np.log(2)
        tb = torch.cat([torch.zeros(1, device=device), tb]).cpu().numpy()
        first = [1] + [l + 1 for l in last[:-1]]
        bits = np.array([tb[a:b + 1].sum() for a, b in zip(first, last)])
        acts = {s: load_sae(s, device).encode(cache[h][0])[last].cpu().numpy() for s, h in hooks.items()}
    return bits, acts


RUNS = [("provo", "ffd"), ("provo", "gzd"), ("provo", "trt"),
        ("onestop", "ffd"), ("onestop", "gzd"), ("onestop", "trt"),
        ("natural_stories", "spr")]
CORPUS = {"provo": "Provo (eye tracking)", "onestop": "OneStop (eye tracking)",
          "natural_stories": "Natural Stories (self-paced reading)"}
MEASURE = {"ffd": "First fixation", "gzd": "Gaze duration", "trt": "Total reading time", "spr": "Self-paced reading time"}
TEXTS = {"provo": [1, 3, 13, 40], "onestop": [299, 128, 9], "natural_stories": [1, 2]}
MAX_WORDS = 190                      # Natural Stories stories are long: keep whole sentences up to this length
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


def main(inputs: Path, out: Path):
    data = {"corpora": CORPUS, "measures": MEASURE, "runs": [], "texts": {}, "features": {},
            "families": {n: [f"{s}:{f}" for s, f in v] for n, v in FAMILIES.items()}, "sites": SITES}
    words_of = {}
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
        for t in TEXTS[corpus]:
            g = d[d.text_id == t]
            if corpus == "natural_stories":
                ends = np.flatnonzero(g.is_sentence_final.to_numpy() == 1)
                g = g.iloc[: ends[ends < MAX_WORDS].max() + 1]
            key = f"{corpus}:{t}"
            words_of[key] = g.word.tolist()
            p = parts.loc[g.index]
            data["texts"].setdefault(key, {"corpus": corpus, "text_id": int(t), "words": g.word.tolist(),
                                           "sent_end": g.is_sentence_final.astype(int).tolist(),
                                           "surprisal": g.surprisal.round(2).tolist(),
                                           "n_tokens": g.n_tokens.astype(int).tolist(),
                                           "cls": g.cls.tolist(), "measures": {}})
            data["texts"][key]["measures"][measure] = {
                "human": g.primary_RT.round(1).tolist(),
                "pred_controls": np.exp(g.pred_controls).round(1).tolist(),
                "pred_lm": np.exp(g.pred_long_spillover).round(1).tolist(),
                "parts": {k: p[k].round(4).tolist() for k in ["base", *GROUPS]},
            }
        print(f"{corpus} {measure}: {len(d)} words, R2 controls {data['runs'][-1]['r2_controls']:.2f}, "
              f"+surprisal {data['runs'][-1]['r2_lm']:.2f}")

    # SAE features: families at every site, the strongest features at a few sites
    fam_by_site = {s: families_at(s) for s in SITES}
    for key, words in words_of.items():
        _, acts = run_words(words, SITES)
        fams, top = [], {s: [] for s in TOP_SITES}
        for i in range(len(words)):
            fams.append({s: {n: round(float(acts[s][i, fs].max()), 2) for n, fs in fam_by_site[s].items()
                             if acts[s][i, fs].max() > 0} for s in SITES})
            for s in TOP_SITES:
                a = acts[s][i]
                idx = np.argsort(-a)[:6]
                top[s].append([[int(j), round(float(a[j]), 2)] for j in idx if a[j] > 0])
        data["features"][key] = {"families": fams, "top": top,
                                 "n_active": {s: (acts[s] > 0).sum(1).astype(int).tolist() for s in TOP_SITES}}
        print("features:", key)

    out.mkdir(parents=True, exist_ok=True)
    (out / "texts").mkdir(exist_ok=True)
    for old in (out / "texts").glob("*.json"):
        old.unlink()
    listing = []
    for key, t in data["texts"].items():
        slug = key.replace(":", "-")
        t = {**t, "key": key, "features": data["features"][key]}
        (out / "texts" / f"{slug}.json").write_text(json.dumps(t, separators=(",", ":")))
        listing.append({"key": key, "file": f"texts/{slug}.json", "corpus": t["corpus"], "text_id": t["text_id"],
                        "n_words": len(t["words"]), "preview": " ".join(t["words"][:6]), "measures": sorted(t["measures"])})
    index = {k: data[k] for k in ("corpora", "measures", "runs", "families", "sites")}
    index.update({"texts": listing, "feature_sites": TOP_SITES, "model": "GPT-2 small",
                  "sae": "Joseph Bloom residual SAEs (jbloom/GPT2-Small-SAEs-Reformatted), 24,576 features per site"})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    size = sum(f.stat().st_size for f in out.rglob("*.json")) / 1e6
    print(f"{out}: index.json + {len(listing)} text files, {size:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True,
                    help="folder with baseline_<corpus>_<measure>/<corpus>_predictions.csv from the SAERT pipeline")
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "data")
    main(**vars(ap.parse_args()))
