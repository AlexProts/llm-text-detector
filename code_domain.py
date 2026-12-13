"""Measure historical false positives on Python documentation with code."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import pickle
import re
from urllib.request import urlopen

import pandas as pd

ROOT = "https://raw.githubusercontent.com/python/cpython/v3.8.0/Doc/tutorial/"
CHAPTERS = (
    "introduction", "controlflow", "datastructures", "modules", "inputoutput",
    "errors", "classes", "stdlib", "stdlib2", "venv",
)


def sample(chapter):
    url = ROOT + chapter + ".rst"
    with urlopen(url, timeout=30) as reply:
        text = reply.read().decode("utf-8")
    rows = []
    for pos in range(0, len(text), 1400):
        part = text[pos:pos + 1400].strip()
        if len(part) < 1000:
            continue
        code = bool(re.search(r"^\s*(?:>>>|\.\. (?:code-block|literalinclude)::)", part, flags=re.MULTILINE))
        rows.append({"chapter": chapter, "id": f"{chapter}-{pos}", "url": url,
                     "text": part, "code_marker": code, "label": 0})
    return rows


def run(output, model_path):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        frame = pd.DataFrame(row for rows in pool.map(sample, CHAPTERS) for row in rows)
    with model_path.open("rb") as source:
        detector = pickle.load(source)
    scores = detector["pipe"].decision_function(frame.text)
    frame["score"] = scores
    frame["pred"] = scores >= detector["threshold"]
    output.mkdir(exist_ok=True, parents=True)
    stats = frame.groupby("code_marker").pred.agg(n_docs="size", false_positive_rate="mean")
    stats.to_csv(output / "summary.csv")
    frame.drop(columns="text").to_csv(output / "predictions.csv", index=False)
    print(stats.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("artifacts/official-tfidf.pkl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/code-domain"))
    args = parser.parse_args()
    run(args.output, args.model)
