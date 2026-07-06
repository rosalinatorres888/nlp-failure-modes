# NLP Failure Modes — the experiment behind "When Washington Stopped Being a Person"

Four small, reproducible experiments showing where classical NLP pipelines quietly fail.
Every number cited in the blog post comes from running this one script — nothing is invented.

📖 **Blog post:** [When Washington Stopped Being a Person](https://rosalina.sites.northeastern.edu/2026/07/06/when-washignton-stopped-being-a-person/)

## What it demonstrates

| # | Experiment | Result |
|---|-----------|--------|
| 1 | **Tokenization** — spaCy vs naive whitespace split | "state-of-the-art" sentence: 15 tokens vs 6 (+9 silent decisions) |
| 2 | **Named entity ambiguity** — same string, different context | spaCy labels "Washington" `GPE` even in *"Washington crossed the Delaware River"* |
| 3 | **Bag-of-words loses negation** — cosine similarity of a sentence vs its negation | 0.87 and 0.80 — negation barely moves the vector |
| 4 | **Domain shift** — movie-review vocabulary meets sci.space newsgroup text | 40.2% out-of-vocabulary vs 17.8% in-domain control (+22.4 points) |

## Run it yourself

```bash
git clone https://github.com/rosalinatorres888/nlp-failure-modes.git
cd nlp-failure-modes
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
python3 nlp_failure_modes_experiment.py
```

The NLTK `movie_reviews` corpus and the 20 Newsgroups dataset download automatically on first run
(the 20 Newsgroups fetch is ~14 MB, so the first run of Part 4 takes a minute).

Compare your output against [`expected_output.txt`](expected_output.txt) — the verbatim output of the run behind the post.

## Reproducibility notes

- **Parts 1, 3, and 4 are deterministic.** No randomness anywhere (the 20 Newsgroups
  loader shuffles with a fixed default seed), so you should reproduce those numbers exactly.
- **Part 2 depends on the model.** NER labels come from `en_core_web_sm` weights;
  a different model version may label entities differently. Verified with
  spaCy 3.8.14 + en_core_web_sm 3.8.0.

## Requirements

Python 3.10+ with `spacy`, `scikit-learn`, `nltk`, `numpy` (see `requirements.txt` for the versions used).
