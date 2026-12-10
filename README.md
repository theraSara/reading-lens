# Reading lens

An interactive website that shows how people read a text, how a language model's surprisal predicts
their reading times, and which model features are active on each word.

- Pick a corpus (Provo, OneStop, Natural Stories) and a reading measure (first fixation, gaze duration,
  total reading time, self-paced reading time).
- Each word is coloured by how far people were from the prediction; a sentence trace plots human and
  predicted reading time under the words.
- Click a word to see how its prediction is built (length, frequency, position, surprisal) and which
  sparse autoencoder (SAE) features of GPT-2 small are active on it.

Live site: `https://therasara.github.io/reading-lens/` (after the first deploy).

## Layout

```
site/                     the website (published as is)
  index.html              explorer
  about.html              how it works: data, measures, model, features
  assets/css/             base.css (shared), explorer.css, article.css
  assets/js/main.js       explorer entry point
  assets/js/lib/          data loading, URL state, helpers
  assets/js/views/        controls, passage, trace, inspector, compare
  assets/img/             favicon
  data/index.json         corpora, measures, fit per corpus × measure, feature families, list of texts
  data/texts/*.json       one file per text (Provo passage, OneStop paragraph, Natural Stories part)
tools/build_data.py       builds site/data/ from the SAERT pipeline outputs
tools/requirements.txt    Python packages for the builder
scripts/serve.sh          local preview
scripts/check_site.py     data consistency check (also run in CI)
docs/design.md            design notes, related tools, roadmap
.github/workflows/        GitHub Pages deployment
```

## Run locally

```bash
./scripts/serve.sh
```

Then open http://localhost:8000. The site fetches its data, so opening `index.html` as a file does not work.

## Rebuild the data

The builder needs the held-out baseline predictions from the SAERT pipeline
(`baseline_<corpus>_<measure>/<corpus>_predictions.csv`), GPT-2 small and the GPT-2 small residual SAEs
(downloaded from Hugging Face on first use, then cached).

```bash
pip install -r tools/requirements.txt
python tools/build_data.py --inputs /path/to/saert/results
python scripts/check_site.py
```

The site includes every text: 55 Provo passages, 339 OneStop paragraphs (30 articles) and the 10 Natural
Stories, each shown in parts of about 200 words. For a quick test, `--limit 2` keeps the first two
documents of each corpus; `--device mps` (Apple) or `--device cuda` speeds up the SAE pass.

## Deploy

Every push to `main` runs `.github/workflows/deploy.yml`: it checks the data, then publishes `site/` to
GitHub Pages. One-time setup: repository **Settings → Pages → Source: GitHub Actions**.

## Data and credit

Reading times are means over readers from the Provo Corpus (Luke & Christianson, 2018), OneStop
Eye Movements (Berzak et al.) and the Natural Stories Corpus (Futrell et al., 2018). Each corpus has its
own licence; cite the original corpora when using these values. SAEs: Joseph Bloom's GPT-2 small residual
stream SAEs; feature pages on Neuronpedia.
