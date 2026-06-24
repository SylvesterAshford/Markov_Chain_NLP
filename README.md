# Markov Chain NLP — Sherlock Holmes Story Generator

A simple natural-language text generator that builds an **n-gram Markov chain** from
the complete Sherlock Holmes stories and uses it to generate new, Holmes-flavored text.

## How it works

1. **Read** every Sherlock Holmes story from the corpus.
2. **Clean** the text — lowercase, strip punctuation, tokenize into words.
3. **Build a Markov model** — for each n-gram state (default `n=2`), count the
   transitions to the next n-gram and store them as weighted possibilities.
4. **Generate** new text by starting from a seed state and repeatedly sampling the
   next state according to the learned transition weights.

```python
generate_story(markov_model, start="dear holmes", limit=8)
# -> "dear holmes it is a very pretty little problem ..."
```

## Project structure

```
markov-chain-nlp.ipynb   # the notebook (read → clean → model → generate)
input/                   # Sherlock Holmes corpus (not committed — see below)
requirements.txt         # Python dependencies
```

## Dataset

The corpus is **not** committed to this repo. Download it from Kaggle:

- [Sherlock Holmes Stories](https://www.kaggle.com/datasets/idevji1/sherlock-holmes-stories)
  (`idevji1/sherlock-holmes-stories`)

Place the extracted files under `input/sherlock-holmes-stories/` so the notebook's
`story_path` resolves correctly.

## Setup

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
jupyter notebook markov-chain-nlp.ipynb
```

## Requirements

- Python 3
- numpy, pandas, nltk
