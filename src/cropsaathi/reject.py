"""Decide whether to show a prediction or ask the farmer for a new photo."""
import numpy as np

from configs.config import MIN_CONFIDENCE, MIN_CROP_MASS, MIN_MARGIN

MESSAGES = {
    "ok": "Prediction available. This is not a final diagnosis.",
    "low_confidence": "Could not recognise this photo. Please take a clear photo of a single leaf.",
    "close_call": "The model is unsure between two diseases. Please take another photo.",
    "crop_mismatch": "This photo does not seem to match the selected crop.",
}


def crop_of(label: str) -> str:
    """'rice_leaf_blast' -> 'rice'"""
    return label.split("_")[0]


def decide(probs: np.ndarray, labels: list, selected_crop: str = None) -> dict:
    """Return {'status', 'message', 'label', 'confidence'} for one photo."""
    order = np.argsort(probs)[::-1]
    top1, top2 = float(probs[order[0]]), float(probs[order[1]])
    label = labels[int(order[0])]

    status = "ok"
    if selected_crop:
        crop_mass = sum(float(p) for p, name in zip(probs, labels) if crop_of(name) == selected_crop)
        if crop_mass < MIN_CROP_MASS:
            status = "crop_mismatch"
    if status == "ok" and (top1 - top2) < MIN_MARGIN:
        status = "close_call"
    if status == "ok" and top1 < MIN_CONFIDENCE:
        status = "low_confidence"
    return {"status": status, "message": MESSAGES[status], "label": label, "confidence": top1}


if __name__ == "__main__":
    import sys
    from src.cropsaathi.inference import Predictor

    photo = sys.argv[1]
    crop = sys.argv[2] if len(sys.argv) > 2 else None   # maize / potato / rice / tomato
    predictor = Predictor()
    result = decide(predictor.probabilities(photo), predictor.labels, crop)
    print(f"model top-1 : {result['label']} ({result['confidence'] * 100:.1f}%)")
    print(f"status      : {result['status']}")
    print(f"message     : {result['message']}")