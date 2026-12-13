"""Audit bilingual pairs and evaluate the frozen detector on the pilot corpus."""
import argparse
import json
from pathlib import Path
import pickle
import re

import pandas as pd

from official.baseline_tfidf import MAX_CHARS
from official.evaluate import evaluate

FORMAT = re.compile(r"^\s*(?:#{1,6}\s|[-*•]\s|\d+[.)]\s)", re.MULTILINE)


def run(corpus, public, model_path, output):
    frame = pd.read_json(corpus, lines=True)
    by_source = frame.groupby("url")
    if frame.id.duplicated().any() or frame.text.duplicated().any():
        raise ValueError("Duplicate ids or exact duplicate texts")
    if not (by_source.size() == 2).all() or not (by_source.label.sum() == 1).all():
        raise ValueError("Each source needs one original and one generated document")
    if not (frame.groupby("group_id").split.nunique() == 1).all():
        raise ValueError("A topic spans more than one split")
    known = pd.read_parquet(public, columns=["url", "text"])
    if frame.url.isin(known.url).any() or frame.text.isin(known.text).any():
        raise ValueError("Exact source overlap with the public data")
    with model_path.open("rb") as source:
        detector = pickle.load(source)
    scores = detector["pipe"].decision_function(frame.text.str[:MAX_CHARS])
    predictions = frame[["id"]].assign(score=scores, pred=scores >= detector["threshold"])
    frame["format_markers"] = frame.text.map(lambda text: len(FORMAT.findall(text)))
    stats = frame.groupby(["lang", "label"]).agg(
        n_docs=("id", "size"), length_median=("length", "median"), formatting_median=("format_markers", "median"),
    )
    pivot = frame.pivot(index="url", columns="label", values="length")
    metrics = evaluate(frame, predictions, n_boot=0)
    metrics["n_topics"] = int(frame.group_id.nunique())
    metrics["within_25pct_length"] = int(((pivot[1] / pivot[0] - 1).abs() <= 0.25).sum())
    output.mkdir(exist_ok=True, parents=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    stats.to_csv(output / "confounders.csv")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(stats.to_string())
    print({k: metrics[k] for k in ("n", "n_topics", "within_25pct_length", "pr_auc", "f1")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/paired.jsonl"))
    parser.add_argument("--public", type=Path, default=Path("official/public.parquet"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/official-tfidf.pkl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/paired-eval"))
    args = parser.parse_args()
    run(args.corpus, args.public, args.model, args.output)
