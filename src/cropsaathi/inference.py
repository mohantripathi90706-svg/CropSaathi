"""ONNX inference: photo -> preprocess -> model -> softmax -> top predictions."""
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from configs.config import IMG_SIZE, MEAN, STD, ONNX_PATH, RESIZE
from src.cropsaathi.utils import load_labels

_MEAN = np.array(MEAN, np.float32)
_STD = np.array(STD, np.float32)


def preprocess(path) -> np.ndarray:
    """Photo -> float32 tensor [1, 3, 224, 224] (same as training)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # phone photo rotation fix
    w, h = img.size
    # Match torchvision Resize(int), which truncates the long side.
    nw, nh = w * RESIZE // min(w, h), h * RESIZE // min(w, h)
    img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left, top = round((nw - IMG_SIZE) / 2), round((nh - IMG_SIZE) / 2)
    img = img.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))   # center crop 224
    x = (np.asarray(img, np.float32) / 255.0 - _MEAN) / _STD       # normalize
    return np.transpose(x, (2, 0, 1))[None].astype(np.float32)     # HWC -> NCHW


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


class Predictor:
    """Loads the ONNX model once; call predict() for each photo."""

    def __init__(self, onnx_path=ONNX_PATH):
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels = load_labels()

    def probabilities(self, path) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: preprocess(path)})[0][0]
        return softmax(logits)

    def predict(self, path, top_k: int = 3):
        """Return [(label, probability), ...] sorted from most to least likely."""
        probs = self.probabilities(path)
        order = np.argsort(probs)[::-1][:top_k]
        return [(self.labels[i], float(probs[i])) for i in order]


if __name__ == "__main__":
    import sys
    for label, p in Predictor().predict(sys.argv[1]):
        print(f"{label:30s} {p * 100:5.1f}%")