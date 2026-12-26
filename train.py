#!/usr/bin/env python3
"""Train an emotion classifier on RAVDESS speech.

Design choices that matter for honesty:
- **Speaker-independent split.** Actors 1-18 train the model, actors 19-24 are
  the test set. A random split over clips would put the same voice on both
  sides and inflate the score, which is the most common mistake in SER demos.
- **Features, not deep learning.** MFCC and spectral statistics with an SVM and
  a random forest give a strong, fast baseline on a dataset this small (1440
  clips), and both are compared on the same held-out speakers.
- **Every number in the README comes from this script.**

    python train.py
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

DATA = "data"
REPORT_DIR = "reports"
MODEL_DIR = "models"
FEATURE_CACHE = os.path.join("data", "features.npz")
TEST_ACTORS = (19, 20, 21, 22, 23, 24)


def extract_features(path: str, sample_rate: int = 16000, max_seconds: float = 4.0) -> np.ndarray:
    import librosa

    signal, _ = librosa.load(path, sr=sample_rate, mono=True, duration=max_seconds)
    signal, _ = librosa.effects.trim(signal, top_db=30)
    if signal.size < sample_rate // 4:
        signal = np.pad(signal, (0, sample_rate // 4 - signal.size))
    mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    contrast = librosa.feature.spectral_contrast(y=signal, sr=sample_rate)
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sample_rate)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sample_rate)
    zcr = librosa.feature.zero_crossing_rate(signal)
    rms = librosa.feature.rms(y=signal)
    parts = [
        mfcc.mean(axis=1), mfcc.std(axis=1),
        delta.mean(axis=1), delta.std(axis=1),
        delta2.mean(axis=1),
        contrast.mean(axis=1), contrast.std(axis=1),
        [float(centroid.mean()), float(centroid.std())],
        [float(rolloff.mean()), float(rolloff.std())],
        [float(zcr.mean()), float(zcr.std())],
        [float(rms.mean()), float(rms.std())],
    ]
    return np.concatenate(parts).astype(np.float32)


def build_features(manifest: List[dict], cache: str, limit: int = 0) -> Dict[str, np.ndarray]:
    """Extract features once and cache them; safe to interrupt and rerun."""
    done: Dict[str, np.ndarray] = {}
    labels: Dict[str, str] = {}
    actors: Dict[str, int] = {}
    if os.path.exists(cache):
        saved = np.load(cache, allow_pickle=True)
        for name, vector in zip(saved["files"], saved["X"]):
            done[str(name)] = vector
        print(f"cache: {len(done)} clips already featurised")

    entries = manifest[:limit] if limit else manifest
    started = time.time()
    for index, row in enumerate(entries):
        name = row["file"]
        if name in done:
            continue
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            continue
        done[name] = extract_features(path)
        labels[name] = row["emotion"]
        actors[name] = row["actor"]
        if len(done) % 100 == 0:
            print(f"  {len(done)} clips, {time.time() - started:.0f}s")
            np.savez_compressed(cache, files=np.array(list(done.keys())), X=np.stack(list(done.values())))

    for row in entries:
        labels[row["file"]] = row["emotion"]
        actors[row["file"]] = row["actor"]

    files = [name for name in done if name in labels]
    np.savez_compressed(cache, files=np.array(files), X=np.stack([done[name] for name in files]))
    return {
        "X": np.stack([done[name] for name in files]),
        "y": np.array([labels[name] for name in files]),
        "actor": np.array([actors[name] for name in files]),
        "files": np.array(files),
    }


def plot_confusion(matrix: np.ndarray, classes: List[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.5, 6))
    image = axis.imshow(matrix, cmap="Purples")
    axis.set_xticks(range(len(classes)))
    axis.set_yticks(range(len(classes)))
    axis.set_xticklabels(classes, rotation=45, ha="right")
    axis.set_yticklabels(classes)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("Speech emotion recognition - unseen speakers (actors 19-24)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j]:
                axis.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8,
                          color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_spectrograms(manifest: List[dict], path: str) -> None:
    """One real clip per emotion, so the reader can see what the model hears."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    emotions = sorted({row["emotion"] for row in manifest})
    figure, axes = plt.subplots(2, 4, figsize=(15, 6))
    for axis, emotion in zip(axes.ravel(), emotions):
        row = next(item for item in manifest if item["emotion"] == emotion)
        signal, sr = librosa.load(os.path.join(DATA, row["file"]), sr=16000, mono=True, duration=3.0)
        mel = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=64)
        librosa.display.specshow(librosa.power_to_db(mel, ref=np.max), sr=sr, ax=axis, cmap="magma")
        axis.set_title(f"{emotion} (actor {row['actor']})", fontsize=9)
        axis.set_xlabel("")
        axis.set_ylabel("")
    figure.suptitle("RAVDESS mel spectrograms, one clip per emotion")
    figure.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only the first N clips (debugging)")
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    manifest = json.load(open(os.path.join(DATA, "manifest.json")))
    data = build_features(manifest, FEATURE_CACHE, args.limit)
    print(f"features: {data['X'].shape}")

    train_mask = ~np.isin(data["actor"], TEST_ACTORS)
    test_mask = np.isin(data["actor"], TEST_ACTORS)
    X_train, y_train = data["X"][train_mask], data["y"][train_mask]
    X_test, y_test = data["X"][test_mask], data["y"][test_mask]
    print(f"train clips: {len(X_train)} ({len(set(data['actor'][train_mask]))} speakers)  "
          f"test clips: {len(X_test)} ({len(set(data['actor'][test_mask]))} speakers)")

    models = {
        "svm_rbf": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=0)),
        "random_forest": RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1),
    }
    results = {}
    best_name, best_model, best_f1 = "", None, -1.0
    for name, model in models.items():
        started = time.time()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, predictions))
        macro_f1 = float(f1_score(y_test, predictions, average="macro"))
        results[name] = {"accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
                         "fit_seconds": round(time.time() - started, 1)}
        print(f"{name}: accuracy {accuracy:.4f}  macro F1 {macro_f1:.4f}")
        if macro_f1 > best_f1:
            best_name, best_model, best_f1 = name, model, macro_f1

    predictions = best_model.predict(X_test)
    classes = sorted(set(data["y"]))
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    import joblib
    joblib.dump({"model": best_model, "classes": classes, "name": best_name},
                os.path.join(MODEL_DIR, "emotion_model.joblib"))

    plot_confusion(matrix, classes, os.path.join(REPORT_DIR, "confusion_matrix.png"))
    plot_spectrograms(manifest, os.path.join(REPORT_DIR, "spectrograms.png"))

    summary = {
        "dataset": "RAVDESS speech (1440 clips, 24 actors, 8 emotions) via Hugging Face xbgoose/ravdess",
        "split": f"speaker-independent: train actors 1-18, test actors {list(TEST_ACTORS)}",
        "train_clips": int(len(X_train)),
        "test_clips": int(len(X_test)),
        "models": results,
        "best_model": best_name,
        "accuracy": results[best_name]["accuracy"],
        "macro_f1": results[best_name]["macro_f1"],
        "majority_class_baseline": round(float(np.max(np.bincount(np.unique(y_train, return_inverse=True)[1])) / len(y_train)), 4),
        "per_class": {cls: {k: round(v, 4) for k, v in report[cls].items() if k != "support"} for cls in classes},
        "support": {cls: int(report[cls]["support"]) for cls in classes},
        "confusion": matrix.tolist(),
        "classes": classes,
        "feature_dim": int(data["X"].shape[1]),
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: summary[k] for k in ("best_model", "accuracy", "macro_f1", "majority_class_baseline")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
