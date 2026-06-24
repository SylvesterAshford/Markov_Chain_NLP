# Notebook Explained (Beginner-Friendly)

A walkthrough of `markov-chain-nlp.ipynb`. The whole notebook does one fun thing:
**it learns the patterns in Sherlock Holmes stories, then writes new Holmes-style
text by guessing one phrase at a time.**

## The big idea: what is a Markov chain?

Imagine you're reading and you cover up the next word. A Markov chain guesses it based
**only on the last word or two you just read** — not the whole story, just the recent words.

The key insight: it learns from real text. If in the stories the words **"dear holmes"**
are followed by **"it is"** 5 times and **"i think"** 2 times, then when generating, it
will pick "it is" more often (because it happened more). That's it — counting what
follows what, then rolling weighted dice.

---

## Step-by-step through the code

### 1. Import tools (cell 3)

```python
import numpy as np, pandas as pd, os, re, string, random
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
```

Just loading libraries. The important ones: `re` (find/replace text patterns), `nltk`
(splits text into words), `random` (rolls the weighted dice later), `os` (reads files
from folders).

### 2. Read every story (cell 5)

```python
def read_all_stories(story_path):
    txt = []
    for _, _, files in os.walk(story_path):      # loop over every file in the folder
        for file in files:
            with open(story_path+file) as f:
                for line in f:
                    line = line.strip()           # remove spaces at the ends
                    if line=='----------': break  # stop at this marker (e.g. license text)
                    if line!='': txt.append(line)  # keep non-empty lines
    return txt
```

This opens all 134 story files and collects their lines into one big list called
`stories`. The `break` on `'----------'` skips footer/license junk at the bottom of files.

### 3. Clean the text (cell 7)

```python
def clean_txt(txt):
    cleaned_txt = []
    for line in txt:
        line = line.lower()                       # "Holmes" -> "holmes"
        line = re.sub(r"[,.\"\'!@#...]", "", line) # delete punctuation
        tokens = word_tokenize(line)              # split line into individual words
        words = [word for word in tokens if word.isalpha()]  # keep only real words
        cleaned_txt += words
    return cleaned_txt
```

Computers see "Holmes", "holmes", and "holmes!" as three different things. This step
makes everything lowercase and removes punctuation so they all become the same word
`holmes`. The result is `cleaned_stories` — one giant list of plain words in order.

### 4. Build the Markov model (cell 9) — the heart of it

```python
def make_markov_model(cleaned_stories, n_gram=2):
    markov_model = {}
    for i in range(len(cleaned_stories)-n_gram-1):
        curr_state, next_state = "", ""
        for j in range(n_gram):
            curr_state += cleaned_stories[i+j] + " "        # current 2 words
            next_state += cleaned_stories[i+j+n_gram] + " " # the next 2 words
        curr_state = curr_state[:-1]   # trim trailing space
        next_state = next_state[:-1]
        if curr_state not in markov_model:
            markov_model[curr_state] = {}
            markov_model[curr_state][next_state] = 1
        else:
            if next_state in markov_model[curr_state]:
                markov_model[curr_state][next_state] += 1   # seen before -> count up
            else:
                markov_model[curr_state][next_state] = 1    # first time -> start at 1
    return markov_model
```

**`n_gram=2`** means each "state" is a chunk of **2 words**. The code slides a window
across all the words and records "this 2-word chunk → was followed by → that 2-word
chunk", tallying how many times.

The result is a dictionary that looks like this:

```python
markov_model["the game"] = {
    "is afoot": 3,     # "the game" was followed by "is afoot" 3 times
    "was up":   1,
    "you have": 1
}
```

That's literally what cell 12 prints out. Each entry is a count of how often one phrase
followed another in the real books.

> **Helpful mental model:** the "model" isn't a neural network — it's just a giant
> lookup table of "after phrase X, here are the phrases that came next, and how often."

### 5. Generate new stories (cell 14)

```python
def generate_story(markov_model, limit=100, start='my god'):
    n = 0
    curr_state = start
    story = curr_state + " "
    while n < limit:
        next_state = random.choices(
            list(markov_model[curr_state].keys()),    # the possible next phrases
            list(markov_model[curr_state].values())   # their counts = weights
        )
        curr_state = next_state[0]   # move to the chosen phrase
        story += curr_state + " "
        n += 1
    return story
```

Starting from a seed phrase (like `"dear holmes"`), it:

1. Looks up all phrases that could come next, with their counts.
2. `random.choices` rolls a **weighted die** — phrases that appeared more often are more
   likely to be picked (but rarer ones can still win, which is why each run is different).
3. Moves to the picked phrase and repeats `limit` times.

Cells 15–18 just call this with different seeds (`"dear holmes"`, `"my dear"`,
`"i would"`, `"the case"`) to print sample generated sentences.

---

## The whole pipeline in one line

**Read files → clean into a list of words → count which 2-word phrases follow which →
roll weighted dice to chain phrases into new text.**

## Honest limitations (good to know as a beginner)

- It only remembers the **last 2 words**, so sentences read fine locally but drift into
  nonsense over long stretches — it has no real understanding or grammar.
- It can only produce phrases that **existed in the source text**; it never invents new words.
- This is exactly why modern tools (like LLMs) use neural networks instead — they
  consider far more context. But this Markov approach is the perfect, transparent first
  step to understanding "predict the next thing from patterns."
