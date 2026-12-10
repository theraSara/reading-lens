# Reading lens: design of the human–LM reading demo

A tool for **showing**, not explaining: how people read a text, how a language model's surprisal is turned
into a predicted reading time, how close that prediction gets, and which model features are active on each
word. No causal claims.

Site: `site/` (open with `scripts/serve.sh`). Data: built by `tools/build_data.py` from the SAERT pipeline outputs.

## 1. Does something like this exist already? (checked December 2026)

Pieces exist; nothing found puts human reading measures, the surprisal-to-reading-time model and the model's internals in one view.

| Tool | What it does | What it lacks for us |
| --- | --- | --- |
| [SyntaxGym](https://syntaxgym.org) (ACL 2020 demo) + [LM-Zoo](https://github.com/cpllab/lm-zoo) | web platform for targeted syntactic evaluation with surprisal; command-line surprisal from many LMs | no human reading times, no corpora, no features |
| [minicons](https://pypi.org/project/minicons/), [psycholing-metrics](https://pypi.org/project/psycholing-metrics/), [pangoling](https://cran.r-project.org/web/packages/pangoling/) (R) | libraries for word-level surprisal (sub-token summing, BOS handling) | code only, no visual comparison to humans |
| GLTR (ACL 2019 demo) | colours each token by how predictable it is to an LM | for spotting generated text; no human data |
| [Ecco](https://ecco.readthedocs.io/) (ACL 2021 demo) | notebook views of token probabilities and neuron activations | no human data; Jupyter only |
| Neuronpedia | pages for SAE features with top activations and automatic labels | single features, no reading data |
| [eyekit](https://github.com/jwcarr/eyekit), [pymovements](https://github.com/aeye-lab/pymovements) | eye-tracking processing and plots on text; pymovements also loads public reading corpora | no LM side |
| Papers (Wilcox et al. 2020/2023; Oh & Schuler 2023; Kuribayashi et al. 2021, 2025) | static figures like the gaze vs. surprisal step plot | not interactive, one corpus each |

**Gap the demo fills:** one place where a psycholinguist picks a corpus and a measure and sees, word by
word, human vs. predicted time, *why* the prediction is what it is, and what the model has active there.
Worth a final check before submission: the Gaze4NLP 2025/2026 workshop proceedings, and any 2026 demo-track papers.

## 2. What the user sees

1. **Controls:** corpus, text, reading measure (only the measures that corpus has), colour mode, feature family, SAE layer slider.
2. **Text panel:** the passage as shown to readers, each word coloured by one of: human vs. model mismatch, human reading time, or surprisal. Words where the chosen feature family is active get a yellow underline (thicker = stronger).
3. **Sentence trace** (the Kuribayashi et al. 2021 style figure): stepped lines under the words for human time, prediction with surprisal, and prediction without it, plus surprisal bars. Correlation for the sentence in the title.
4. **Word inspector:** human vs. predicted ms; **how the prediction is built** (average word → length → frequency → position → surprisal → surprisal of the 2 words before, each as a % change); the strongest SAE features with activation bars and Neuronpedia links; active families at the chosen layer.
5. **Across corpora and measures:** held-out R² without → with surprisal for every corpus × measure, and the mean mismatch by word type (punctuation, function words, one-token and multi-token content words).

All predictions are **held out** (grouped 10-fold by text). The page's readout is refit per fold and checked
against the pipeline's saved predictions to 1e-6.

## 3. What the site already shows

| Corpus, measure | R², controls | + surprisal | Gain |
| --- | --- | --- | --- |
| Provo, first fixation | 17.9 | 19.4 | +1.5 |
| Provo, gaze | 52.4 | 54.8 | +2.4 |
| Provo, total time | 53.1 | 58.0 | +5.0 |
| OneStop, first fixation | 4.6 | 5.1 | +0.4 |
| OneStop, gaze | 22.2 | 23.3 | +1.1 |
| OneStop, total time | 35.8 | 37.1 | +1.3 |
| Natural Stories, self-paced | 47.0 | 52.4 | +5.4 |

- In both eye-tracking corpora, words with punctuation are read **faster** than predicted (−2 to −5%). Multi-token content words in OneStop are read **slower** (+3.7% gaze, +5.7% total time). In self-paced reading the punctuation effect flips (+1.3%).
- Curly quotes inflate GPT-2 surprisal a lot (e.g. 36 bits on `“I`), while readers are fast on those words. A demo makes this visible at a glance.

## 4. Version 1 for the demo paper

| Area | V1 | Later |
| --- | --- | --- |
| Corpora | Provo, OneStop, Natural Stories (have them) + one more eye-tracking corpus with a clear licence (e.g. GECO or MECO English) | MECO in other languages; Japanese BCCWJ-EyeTrack (the step-plot figure's corpus) |
| Measures | first fixation, gaze, total time, self-paced; add skipping rate and regressions where the corpus has them | per-reader view (one reader's trace vs. the mean) |
| Models | GPT-2 small; add GPT-2 medium/large and one modern open model to compare | the RER fine-tuned model next to the original |
| Surprisal choices | show the setting used (sub-token sum, BOS, context window); toggle leading-whitespace correction (Oh & Schuler 2024; Pimentel & Meister 2024) | entropy, logit-lens surprisal by layer |
| Readout | the baseline readout, every coefficient visible | user toggles predictors (with/without spillover, frequency) and sees R² change |
| Features | 15 cross-layer families, top features per word at 4 sites, Neuronpedia links | search a feature, see where it fires across corpora |
| Free text | paste a sentence → surprisal, features, prediction from the fitted readout (no human data) | |
| Build | static site from precomputed JSON (as now), Python backend only for free text | |

## 5. Open questions

1. **Licences.** Check that each corpus allows redistributing word-level mean reading times on a public site, and credit each corpus as its licence asks.
2. **Which second model** gives the most interesting contrast (the inverse scaling effect: larger models fit reading worse)?
3. **Feature labels:** show Neuronpedia's automatic labels inline (cached), or only links?
4. **Venue:** system-demonstration track (ACL / EMNLP / EACL / NAACL) or CMCL. Check this cycle's call.
