"""Fit the lightweight character-and-word detector for offline inference."""
import argparse
from pathlib import Path
import pickle

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from experiment import char_word_model, domain_group, threshold
from official.baseline_tfidf import MAX_CHARS


def train(public, output):
    frame = pd.read_parquet(public)
    texts = frame.text.str[:MAX_CHARS]
    groups = frame.url.map(domain_group)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    train_rows, validation_rows = next(split.split(frame, frame.label, groups))
    model = char_word_model()
    model.fit(texts.iloc[train_rows], frame.label.iloc[train_rows])
    cutoff = threshold(frame.label.iloc[validation_rows], model.decision_function(texts.iloc[validation_rows]))
    model.fit(texts, frame.label)
    output.parent.mkdir(exist_ok=True, parents=True)
    interim = output.with_suffix(output.suffix + ".tmp")
    with interim.open("wb") as target:
        pickle.dump({"pipe": model, "threshold": cutoff}, target)
    interim.replace(output)
    print(f"threshold={cutoff:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=Path("official/public.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/char-word.pkl"))
    args = parser.parse_args()
    train(args.public, args.output)
