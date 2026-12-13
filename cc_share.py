"""Estimate prevalence for a reproducible sample of Common Crawl WET records."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import random
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from experiment import linear
from features import domain_group, tfidf
from official.baseline_tfidf import MAX_CHARS

INDEX = "https://index.commoncrawl.org/collinfo.json"
DATA = "https://data.commoncrawl.org/"
LANGUAGES = ("en", "ru", "other")


def sample_shard(task):
    year, path, limit, root = task
    out = root / Path(path).name.replace(".warc.wet.gz", ".jsonl")
    if out.exists():
        return out
    rows = []
    with urlopen(DATA + path, timeout=40) as response, gzip.GzipFile(fileobj=response) as wet:
        while len(rows) < limit and (line := wet.readline()):
            if not line.startswith(b"WARC/"):
                continue
            headers = {}
            while (line := wet.readline()).strip():
                name, _, value = line.partition(b":")
                headers[name.lower()] = value.strip()
            length = int(headers.get(b"content-length", b"0"))
            if headers.get(b"warc-type") != b"conversion" or not 300 <= length <= 2_000_000:
                while length:
                    block = wet.read(min(length, 65536))
                    if not block:
                        break
                    length -= len(block)
                continue
            text = wet.read(length).decode("utf-8", errors="replace")
            url = headers[b"warc-target-uri"].decode("utf-8", errors="replace")
            try:
                domain = domain_group(url)
            except ValueError:
                continue
            if domain and len(text.strip()) >= 300:
                rows.append(dict(year=year, url=url, domain=domain, text=text[:MAX_CHARS], shard=Path(path).name))
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(f"{year} {len(rows)} {out.name}", flush=True)
    return out


def sample_with_retry(task):
    for delay in (0, 3, 10):
        time.sleep(delay)
        try:
            return sample_shard(task)
        except (URLError, TimeoutError, EOFError) as error:
            status = getattr(error, "code", None)
            print(f"{task[0]} {Path(task[1]).name}: {type(error).__name__} {status or ''}", flush=True)
            if status and status not in (500, 502, 503, 504):
                break
    return None


def collect(start, end, shards, limit, output):
    with urlopen(INDEX, timeout=30) as reply:
        indexes = json.load(reply)
    root = output.parent / "wet-samples"
    root.mkdir(exist_ok=True, parents=True)
    tasks = []
    for year in range(start, end + 1):
        ids = sorted(row["id"] for row in indexes
                     if row["id"].startswith(f"CC-MAIN-{year}-"))
        if not ids:
            raise ValueError(f"No Common Crawl snapshot available for {year}")
        snapshot = ids[len(ids) // 2]
        with urlopen(DATA + f"crawl-data/{snapshot}/wet.paths.gz", timeout=30) as reply:
            paths = gzip.decompress(reply.read()).decode().splitlines()
        for path in random.Random(year).sample(sorted(paths), shards):
            tasks.append((year, path, limit, root))
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(sample_with_retry, task) for task in tasks]
        files = [path for future in as_completed(futures) if (path := future.result()) is not None]
    if not files:
        raise ValueError("No Common Crawl shard completed")
    data = pd.concat([pd.read_json(path, lines=True) for path in files], ignore_index=True)
    data = data.drop_duplicates(["year", "url"]).drop_duplicates(["year", "text"]).copy()
    data.to_parquet(output, index=False)
    print(data.groupby("year").size().to_string())


def detect_language(text):
    from py3langid import classify

    lang, _ = classify(text[:1200])
    return lang if lang in LANGUAGES else "other"


def calibration(public):
    frame = pd.read_parquet(public)
    groups = frame.url.map(domain_group)
    split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=7)
    train, test = next(split.split(frame, frame.label, groups))
    classifier = make_pipeline(tfidf(), linear())
    classifier.fit(frame.text.iloc[train].str[:MAX_CHARS], frame.label.iloc[train])
    valid = frame.iloc[test].copy()
    valid["lang"] = valid.text.map(detect_language)
    valid["positive"] = classifier.decision_function(valid.text.str[:MAX_CHARS]) >= 0
    return classifier, valid


def interval(positive, n, false_positive, negatives, true_positive, positives, rng):
    if min(n, negatives, positives) < 10:
        return np.nan, np.nan, np.nan
    fpr, tpr = false_positive / negatives, true_positive / positives
    if tpr <= fpr:
        return np.nan, np.nan, np.nan
    q = positive / n
    estimate = np.clip((q - fpr) / (tpr - fpr), 0, 1)
    draws = [rng.beta(k + 0.5, total - k + 0.5, size=6000)
             for k, total in ((positive, n), (false_positive, negatives), (true_positive, positives))]
    gap = draws[2] - draws[1]
    if (gap > 0).mean() < 0.95:
        return estimate, np.nan, np.nan
    corrected = np.clip((draws[0][gap > 0] - draws[1][gap > 0]) / gap[gap > 0], 0, 1)
    return estimate, *np.quantile(corrected, [0.025, 0.975])


def estimate(source, public, output):
    classifier, valid = calibration(public)
    sample = pd.read_parquet(source)
    sample["lang"] = sample.text.map(detect_language)
    sample["positive"] = classifier.decision_function(sample.text) >= 0
    write_estimates(sample, valid, output)
    historical = sample[sample.year.between(2018, 2020)].assign(label=0)
    if not historical.empty:
        combined_calibration = pd.concat([historical, valid[valid.label == 1]])
        write_estimates(
            sample, combined_calibration, output.with_name("cc_share_historical.csv"),
            calibration_years=(2018, 2019, 2020),
        )


def write_estimates(sample, valid, output, calibration_years=()):
    top = sample.domain.value_counts().head(15).index
    combined = pd.concat([sample.assign(domain="ALL"), sample[sample.domain.isin(top)]])
    rng = np.random.default_rng(42)
    rows = []
    for (year, lang, domain), part in combined.groupby(["year", "lang", "domain"]):
        negative = valid[(valid.lang == lang) & (valid.label == 0)]
        positive = valid[(valid.lang == lang) & (valid.label == 1)]
        corrected, low, high = (np.nan, np.nan, np.nan)
        if year not in calibration_years:
            corrected, low, high = interval(
                part.positive.sum(), len(part), negative.positive.sum(), len(negative),
                positive.positive.sum(), len(positive), rng,
            )
        rows.append((year, lang, domain, len(part), part.positive.mean(), corrected, low, high))
    pd.DataFrame(rows, columns=["year", "lang", "domain", "n_docs", "raw_share",
                                "corrected_share", "ci_low", "ci_high"]).to_csv(output, index=False)
    suffix = "_historical" if calibration_years else ""
    valid.groupby(["lang", "label"]).positive.agg(["sum", "count", "mean"]).to_csv(
        output.with_name(f"cc_calibration{suffix}.csv"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("collect", "estimate"))
    parser.add_argument("--start", type=int, default=2018)
    parser.add_argument("--end", type=int, default=2026)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--records", type=int, default=750)
    parser.add_argument("--sample", type=Path, default=Path("artifacts/cc-sample.parquet"))
    parser.add_argument("--public", type=Path, default=Path("official/public.parquet"))
    parser.add_argument("--output", type=Path, default=Path("cc_share.csv"))
    args = parser.parse_args()
    if args.step == "collect":
        collect(args.start, args.end, args.shards, args.records, args.sample)
    else:
        estimate(args.sample, args.public, args.output)
