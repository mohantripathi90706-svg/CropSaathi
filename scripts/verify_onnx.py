"""Check that the PyTorch model and the ONNX model give the same output."""
import sys

import numpy as np
import torch

from src.cropsaathi.inference import Predictor, preprocess
from src.cropsaathi.model import load_trained
from src.cropsaathi.utils import load_labels


def main(photo: str) -> None:
    labels = load_labels()
    x = preprocess(photo)                      # same tensor goes to both models

    model = load_trained(len(labels))
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(x)).numpy()[0]

    predictor = Predictor()
    onnx_logits = predictor.session.run(None, {predictor.input_name: x})[0][0]

    diff = float(np.abs(torch_logits - onnx_logits).max())
    t_top, o_top = labels[int(torch_logits.argmax())], labels[int(onnx_logits.argmax())]
    print(f"max logit difference : {diff:.2e}")
    print(f"PyTorch top-1        : {t_top}")
    print(f"ONNX top-1           : {o_top}")
    if not (diff < 1e-4 and t_top == o_top):
        raise SystemExit("FAIL")
    print("PASS")


if __name__ == "__main__":
    main(sys.argv[1])