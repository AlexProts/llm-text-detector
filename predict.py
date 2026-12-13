import argparse
import csv
import itertools
import json
import math
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from features import MAX_CHARS


def predict(model_path, input_path, output_path):
    with model_path.open("rb") as source:
        model = pickle.load(source)
    seen = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output_path.parent, delete=False,
    ) as target:
        temporary = Path(target.name)
        try:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(("id", "score", "pred"))
            with input_path.open(encoding="utf-8") as source:
                while batch := list(itertools.islice(source, 128)):
                    records = [json.loads(line) for line in batch]
                    texts = []
                    for record in records:
                        doc_id, text = record["id"], record["text"]
                        if not isinstance(doc_id, str) or not isinstance(text, str):
                            raise ValueError("id and text must be strings")
                        if doc_id in seen:
                            raise ValueError(f"duplicate input id: {doc_id}")
                        seen.add(doc_id)
                        texts.append(text[:MAX_CHARS])
                    scores = model["pipe"].decision_function(texts)
                    for record, score in zip(records, scores, strict=True):
                        if not math.isfinite(score):
                            raise ValueError(f"non-finite score for id: {record['id']}")
                        writer.writerow((record["id"], f"{score:.12g}", int(score >= model["threshold"])))
            target.close()
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=Path("artifacts/official-tfidf.pkl"), type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    predict(args.model, args.input, args.output)
