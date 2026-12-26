#!/usr/bin/env python3
"""Download the RAVDESS speech set as one wav per clip plus a manifest.

Source: the public Hugging Face dataset `xbgoose/ravdess`, which keeps the
RAVDESS metadata (emotion, intensity, actor, gender) next to each clip. The
dataset is stored as two parquet shards, so this script downloads them once
into `data/_cache/` and unpacks the clips - no account, no token, and no
per-file requests.

    python download_data.py --out data
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import Counter

REPO = "xbgoose/ravdess"
SHARDS = [
    f"https://huggingface.co/api/datasets/{REPO}/parquet/default/train/0.parquet",
    f"https://huggingface.co/api/datasets/{REPO}/parquet/default/train/1.parquet",
]
CACHE = os.path.join("data", "_cache")


def fetch_shard(url: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(url))
    if not (os.path.exists(path) and os.path.getsize(path) > 1024):
        print(f"downloading {url.split('/')[-1]}")
        urllib.request.urlretrieve(url, path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    import pyarrow.parquet as pq

    os.makedirs(args.out, exist_ok=True)
    manifest = []
    for url in SHARDS:
        # Read in small batches: the audio bytes of the whole shard do not fit
        # in memory at once on a small machine.
        parquet_file = pq.ParquetFile(fetch_shard(url))
        for batch in parquet_file.iter_batches(batch_size=40):
            for row in batch.to_pylist():
                audio = row["audio"]
                raw = audio.get("bytes") if isinstance(audio, dict) else audio
                if raw is None:
                    continue
                emotion = str(row["emotion"]).lower()
                actor = int(row["actor"])
                name = f"{emotion}_a{actor:02d}_{len(manifest):05d}.wav"
                path = os.path.join(args.out, name)
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(raw)
                manifest.append({
                    "file": name,
                    "emotion": emotion,
                    "intensity": row.get("emotional_intensity"),
                    "actor": actor,
                    "gender": row.get("gender"),
                    "statement": row.get("statement"),
                    "repetition": row.get("repetition"),
                })

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("clips:", len(manifest))
    print("emotions:", dict(Counter(row["emotion"] for row in manifest)))
    print("actors:", len({row["actor"] for row in manifest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
