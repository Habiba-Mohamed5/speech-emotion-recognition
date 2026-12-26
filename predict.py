#!/usr/bin/env python3
"""Predict the emotion of a speech clip.

    python predict.py --audio clip.wav
    python predict.py --audio a.wav b.wav --top-k 4
"""
from __future__ import annotations

import argparse
import json
from typing import List

import joblib
import numpy as np

from train import extract_features


def predict(paths: List[str], top_k: int = 3) -> List[dict]:
    bundle = joblib.load("models/emotion_model.joblib")
    model, classes = bundle["model"], bundle["classes"]
    results = []
    for path in paths:
        features = extract_features(path).reshape(1, -1)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
        else:
            probabilities = np.zeros(len(classes))
            probabilities[list(model.classes_).index(model.predict(features)[0])] = 1.0
        order = np.argsort(probabilities)[::-1][:top_k]
        results.append({
            "audio": path,
            "top": [{"emotion": classes[int(i)], "probability": round(float(probabilities[int(i)]), 4)} for i in order],
        })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="+", required=True)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()
    print(json.dumps(predict(args.audio, args.top_k), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
