import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from features import domain_group, style, tfidf
from official.baseline_tfidf import MAX_CHARS
from official.evaluate import evaluate


def linear():
    return LogisticRegression(C=4, max_iter=1000, class_weight="balanced", random_state=0)


def char_word_model():
    features = FeatureUnion([
        ("char", tfidf()),
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True,
        )),
    ], transformer_weights={"char": 1.0, "word": 0.55})
    return make_pipeline(features, linear())


def threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(thresholds[np.argmax(f1)])


def evaluate_splits(frame, features, make_model, splits, holdout=None):
    scores = np.full(len(frame), np.nan)
    pred = np.zeros(len(frame), dtype=int)
    y = frame.label.to_numpy()
    generator = frame.generator.to_numpy()
    for fold, (development, test) in enumerate(splits):
        if holdout is not None:
            development = development[generator[development] != holdout]
            test = test[(y[test] == 0) | (generator[test] == holdout)]
        if not len(test):
            continue
        cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=fold)
        fit, validation = next(cv.split(development, y[development], frame.group_id.iloc[development]))
        fit, validation = development[fit], development[validation]
        model = make_model().fit(features[fit], y[fit])
        cutoff = threshold(y[validation], model.decision_function(features[validation]))
        scores[test] = model.decision_function(features[test])
        pred[test] = scores[test] >= cutoff
    included = np.ones(len(frame), dtype=bool) if holdout is None else (y == 0) | (generator == holdout)
    if not np.isfinite(scores[included]).all():
        raise ValueError("each row needs one finite out-of-fold score")
    return pd.DataFrame({"id": frame.id[included], "score": scores[included], "pred": pred[included]})


def load_embeddings(path, ids):
    with np.load(path) as cache:
        embeddings = pd.DataFrame(cache["vectors"], index=cache["ids"])
    if not embeddings.index.is_unique or set(ids) != set(embeddings.index):
        raise ValueError("embedding cache does not match the dataset")
    return embeddings.loc[ids].to_numpy()


def run(data, output, embeddings, n_boot, only, leave_generator_out):
    frame = pd.read_parquet(data)
    frame["group_id"] = frame.url.map(domain_group)
    output.mkdir(parents=True, exist_ok=True)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(frame, frame.label, frame.group_id))
    folds = np.empty(len(frame), dtype=int)
    for i, (_, test) in enumerate(splits):
        folds[test] = i
    frame[["id", "group_id"]].assign(fold=folds).to_csv(output / "folds.csv", index=False)
    texts = frame.text.str[:MAX_CHARS].to_numpy()
    methods = {
        "tfidf": (texts, lambda: make_pipeline(tfidf(), linear())),
        "char_word": (texts, char_word_model),
        "style": (np.array([style(text) for text in frame.text]), lambda: make_pipeline(StandardScaler(), linear())),
    }
    if embeddings is not None:
        methods["e5"] = (load_embeddings(embeddings, frame.id), linear)
    for name, (features, make_model) in methods.items():
        if only and name != only:
            continue
        if leave_generator_out:
            metrics = {}
            for generator in sorted(frame.loc[frame.label == 1, "generator"].unique()):
                held = frame[(frame.label == 0) | (frame.generator == generator)]
                predictions = evaluate_splits(frame, features, make_model, splits, holdout=generator)
                metrics[generator] = evaluate(held, predictions, n_boot=n_boot)
                print(name, generator, round(metrics[generator]["tpr_at_fpr_1pct"], 4), flush=True)
            (output / f"{name}-unseen.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
            continue
        predictions = evaluate_splits(frame, features, make_model, splits)
        predictions.to_csv(output / f"{name}.csv", index=False)
        metrics = evaluate(frame, predictions, n_boot=n_boot)
        (output / f"{name}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
        print(name, {k: round(metrics[k], 4) for k in ("pr_auc", "tpr_at_fpr_1pct", "f1")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("official/public.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/oof"))
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--only", choices=("tfidf", "char_word", "style", "e5"))
    parser.add_argument("--leave-generator-out", action="store_true")
    args = parser.parse_args()
    if args.only == "e5" and args.embeddings is None:
        parser.error("--only e5 requires --embeddings")
    run(args.data, args.output, args.embeddings, args.n_boot, args.only, args.leave_generator_out)
