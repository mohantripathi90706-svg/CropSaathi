"""Tests for the reject rules. No model or photo needed."""
import numpy as np

from src.cropsaathi.reject import decide

LABELS = ["rice_brown_spot", "rice_leaf_blast", "rice_healthy", "tomato_healthy"]


def status_for(probs, crop=None):
    return decide(np.array(probs), LABELS, crop)["status"]


def test_confident_prediction_is_accepted():
    assert status_for([0.90, 0.05, 0.03, 0.02], "rice") == "ok"


def test_two_similar_scores_is_close_call():
    assert status_for([0.39, 0.37, 0.05, 0.19], "rice") == "close_call"


def test_weak_top_score_is_low_confidence():
    assert status_for([0.50, 0.20, 0.20, 0.10], "rice") == "low_confidence"


def test_wrong_crop_is_mismatch():
    assert status_for([0.90, 0.05, 0.03, 0.02], "tomato") == "crop_mismatch"

def test_close_call_without_crop():
    assert status_for([0.45, 0.40, 0.10, 0.05]) == "close_call"


def test_mismatch_precedes_close_call():
    assert status_for([0.45, 0.40, 0.10, 0.05], "tomato") == "crop_mismatch"
