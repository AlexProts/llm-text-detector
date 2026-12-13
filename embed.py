import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from features import windows


def embed(frame, model_dir, device):
    torch.manual_seed(0)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(frame), 24):
            texts = ["passage: " + windows(text) for text in frame.text.iloc[start:start + 24]]
            inputs = tokenizer(
                texts, max_length=256, truncation=True, padding=True, return_tensors="pt",
            ).to(device)
            tokens = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1)
            batches.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    return np.concatenate(batches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=Path("official/public.parquet"), type=Path)
    parser.add_argument("--model", default=Path("artifacts/e5-small"), type=Path)
    parser.add_argument("--output", default=Path("artifacts/e5.npz"), type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    frame = pd.read_parquet(args.data, columns=["id", "text"])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, ids=frame.id.to_numpy(dtype=str), vectors=embed(frame, args.model, args.device))
