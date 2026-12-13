import re
from urllib.parse import urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_CHARS = 10000

WORD = re.compile(r"[^\W\d_]+")
LIST = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)


def windows(text):
    if len(text) <= MAX_CHARS:
        return text
    size = MAX_CHARS // 3
    middle = len(text) // 2
    return "\n".join((text[:size], text[middle:middle + size], text[-size:]))


def style(text):
    sample = windows(text)
    words = WORD.findall(sample)
    lines = sample.splitlines()
    sentences = [s for s in re.split(r"[.!?…]+", sample) if s.strip()]
    letters = sum(c.isalpha() for c in sample)
    n = max(len(sample), 1)
    word_lengths = [len(word) for word in words] or [0]
    sentence_lengths = [len(s.split()) for s in sentences] or [0]
    return [
        len({word.casefold() for word in words}) / max(len(words), 1),
        np.mean(word_lengths),
        np.std(word_lengths),
        np.mean(sentence_lengths),
        np.std(sentence_lengths),
        sum(c.isupper() for c in sample) / max(letters, 1),
        sum(c.isdigit() for c in sample) / n,
        sum(c.isspace() for c in sample) / n,
        len(lines) / n,
        len(LIST.findall(sample)) / max(len(lines), 1),
        sum(line.lstrip().startswith("#") for line in lines) / max(len(lines), 1),
        sample.count("http") / n,
        *(sample.count(c) / n for c in ",:;!?—–-()[]\"«»"),
    ]


def tfidf():
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), max_features=300_000,
        sublinear_tf=True, min_df=3,
    )


def domain_group(url):
    domain = urlsplit(url).hostname or url
    return domain.lower().removeprefix("www.")
