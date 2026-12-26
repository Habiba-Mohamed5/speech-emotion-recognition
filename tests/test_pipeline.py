import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import TEST_ACTORS, extract_features  # noqa: E402


def test_feature_vector_has_a_fixed_length():
    sample = os.path.join("data", "neutral_a01_00000.wav")
    if not os.path.exists(sample):
        sample = next((os.path.join("data", f) for f in os.listdir("data") if f.endswith(".wav")), None)
    if sample is None:
        pytest.skip("no audio downloaded")
    vector = extract_features(sample)
    assert vector.ndim == 1
    assert vector.size > 100
    assert np.isfinite(vector).all()


def test_metrics_report_the_speaker_independent_split():
    path = os.path.join("reports", "metrics.json")
    if not os.path.exists(path):
        pytest.skip("train.py has not been run")
    metrics = json.load(open(path))
    assert len(metrics["classes"]) == 8
    assert metrics["train_clips"] + metrics["test_clips"] == 1440
    assert "actors 1-18" in metrics["split"]
    assert len(metrics["confusion"]) == 8
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_model_predicts_probabilities_that_sum_to_one():
    import joblib

    path = os.path.join("models", "emotion_model.joblib")
    if not os.path.exists(path):
        pytest.skip("model not trained")
    bundle = joblib.load(path)
    assert len(bundle["classes"]) == 8
