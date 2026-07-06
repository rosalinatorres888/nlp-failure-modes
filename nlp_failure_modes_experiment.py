"""
Week 1 (NLP: Challenges and Limitations) — real experiment backing the blog/LinkedIn/Instagram content.

Four parts, each producing real, reproducible numbers:
  1. Tokenization edge cases: spaCy vs naive whitespace split on contractions, hyphenation, and emoji.
  2. Named entity ambiguity: the same surface form ("Washington", "Apple") getting different labels by context.
  3. Bag-of-words losing negation: cosine similarity between a sentence and its negation.
  4. Domain shift: out-of-vocabulary rate when a movie-review vocabulary meets newsgroup text.

Setup:
  pip install spacy scikit-learn nltk numpy
  python3 -m spacy download en_core_web_sm
(The NLTK movie_reviews corpus and the 20 Newsgroups data download automatically on first run.)

Verified with spaCy 3.8.14 + en_core_web_sm 3.8.0, scikit-learn 1.6.1, nltk 3.9.1, numpy 2.2.4.
Parts 1, 3, and 4 are deterministic and reproduce exactly on any setup.
Part 2 (NER labels) depends on the en_core_web_sm model version — a different
model version may assign different entity labels.

Run: python3 nlp_failure_modes_experiment.py
"""
import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.datasets import fetch_20newsgroups
import nltk
from nltk.corpus import movie_reviews

try:
    movie_reviews.fileids()
except LookupError:
    print("Downloading NLTK movie_reviews corpus (first run only)...")
    nltk.download("movie_reviews", quiet=True)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise SystemExit(
        "Missing spaCy model. Run: python3 -m spacy download en_core_web_sm"
    )

print("=" * 70)
print("PART 1 — Tokenization: spaCy vs naive whitespace split")
print("=" * 70)

sentences = [
    "I can't believe it's already state-of-the-art.",
    "The co-worker's well-being wasn't the CEO's top priority.",
    "She said, \"that's not gonna work,\" and left. 🙃",
]
for s in sentences:
    naive = s.split(" ")
    doc = nlp(s)
    spacy_tokens = [t.text for t in doc]
    print(f"\nSentence: {s!r}")
    print(f"  Naive split   ({len(naive)} tokens): {naive}")
    print(f"  spaCy tokens  ({len(spacy_tokens)} tokens): {spacy_tokens}")
    print(f"  Delta: {len(spacy_tokens) - len(naive):+d} tokens")

print()
print("=" * 70)
print("PART 2 — Named entity ambiguity: same string, different label by context")
print("=" * 70)

ambiguous_sentences = [
    "Washington announced new tariffs on steel imports today.",
    "Washington crossed the Delaware River on Christmas night.",
    "I flew into Washington to visit my sister.",
    "Apple reported record earnings this quarter.",
    "She sliced the apple and put it in the salad.",
]
for s in ambiguous_sentences:
    doc = nlp(s)
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    print(f"{s!r}\n  -> entities: {ents}")

print()
print("=" * 70)
print("PART 3 — Bag-of-words loses negation")
print("=" * 70)

pairs = [
    ("I love this movie, it is fantastic.", "I don't love this movie, it is not fantastic."),
    ("The service here is great and fast.", "The service here is not great and not fast."),
]
vectorizer = CountVectorizer()
for pos, neg in pairs:
    X = vectorizer.fit_transform([pos, neg])
    sim = cosine_similarity(X[0], X[1])[0][0]
    print(f"\nA: {pos!r}")
    print(f"B: {neg!r}")
    print(f"  Vocabulary: {vectorizer.get_feature_names_out().tolist()}")
    print(f"  Cosine similarity (bag-of-words): {sim:.4f}")

print()
print("=" * 70)
print("PART 4 — Domain shift: OOV rate, movie reviews -> newsgroup text")
print("=" * 70)

# Build a vocabulary from a sample of movie review sentences (the "training domain")
review_sents = [" ".join(w for w in movie_reviews.words(fileid)) for fileid in movie_reviews.fileids()[:300]]
vec = CountVectorizer(max_features=8000, stop_words="english")
vec.fit(review_sents)
review_vocab = set(vec.get_feature_names_out())
print(f"Movie-review vocabulary size (top {len(review_vocab)} tokens from 300 reviews)")

# Test domain: sci.space newsgroup posts (a genuinely different register/topic)
news = fetch_20newsgroups(subset="train", categories=["sci.space"], remove=("headers", "footers", "quotes"))
test_analyzer = vec.build_analyzer()
total_tokens = 0
oov_tokens = 0
for doc in news.data[:200]:
    toks = test_analyzer(doc)
    total_tokens += len(toks)
    oov_tokens += sum(1 for t in toks if t not in review_vocab)

oov_rate = oov_tokens / total_tokens if total_tokens else 0
print(f"sci.space test tokens analyzed: {total_tokens}")
print(f"Out-of-vocabulary tokens: {oov_tokens} ({oov_rate:.1%})")

# Compare against in-domain OOV rate: held-out movie reviews
review_sents_test = [" ".join(w for w in movie_reviews.words(fileid)) for fileid in movie_reviews.fileids()[300:500]]
total_tokens_id = 0
oov_tokens_id = 0
for doc in review_sents_test:
    toks = test_analyzer(doc)
    total_tokens_id += len(toks)
    oov_tokens_id += sum(1 for t in toks if t not in review_vocab)
oov_rate_id = oov_tokens_id / total_tokens_id if total_tokens_id else 0
print(f"\nIn-domain control (held-out movie reviews):")
print(f"  Tokens analyzed: {total_tokens_id}")
print(f"  Out-of-vocabulary tokens: {oov_tokens_id} ({oov_rate_id:.1%})")
print(f"\nOOV rate gap (out-of-domain minus in-domain): {(oov_rate - oov_rate_id)*100:+.1f} points")

print()
print("Done. All numbers above are real outputs from this run — not invented.")
