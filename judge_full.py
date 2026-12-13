"""Batched zero-shot judge with a one-digit constrained answer."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd

from judge import PROMPT


def classify(text, endpoint):
    prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        + PROMPT + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        + text[:620] + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    payload = {"prompt": prompt, "n_predict": 1, "temperature": 0,
               "grammar": "root ::= [0-4]", "cache_prompt": True}
    req = Request(endpoint + "/completion", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=45) as response:
                result = json.load(response)["content"]
            break
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    score = int(result.strip())
    if not 0 <= score <= 4:
        raise ValueError(f"Unexpected score: {score}")
    return score


def run(data, output, endpoint, workers, limit):
    frame = pd.read_parquet(data, columns=["id", "text"])
    if limit:
        frame = frame.head(limit)
    output.parent.mkdir(exist_ok=True, parents=True)
    completed = set()
    if output.exists():
        with output.open() as handle:
            completed = {row["id"] for row in csv.DictReader(handle)}
    pending = frame[~frame.id.isin(completed)]
    started = time.monotonic()
    with output.open("a", encoding="utf-8", newline="") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.writer(handle)
        if not completed:
            writer.writerow(("id", "score", "pred"))
        done = len(completed)
        for start in range(0, len(pending), 4 * workers):
            batch = pending.iloc[start:start + 4 * workers]
            futures = {pool.submit(classify, row.text, endpoint): row.id for row in batch.itertuples(index=False)}
            for future in as_completed(futures):
                score = future.result()
                writer.writerow((futures[future], score, int(score >= 3)))
                done += 1
                if done % 100 == 0:
                    print(f"{done}/{len(frame)} in {time.monotonic() - started:.1f}s", flush=True)
            handle.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("official/public.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/judge-llama.csv"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:11486")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args.data, args.output, args.endpoint, args.workers, args.limit)
