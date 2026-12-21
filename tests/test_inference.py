import numpy as np
import pytest
from PIL import Image

from src.cropsaathi.inference import preprocess, softmax
from src.cropsaathi.transforms import eval_tf
from src.cropsaathi.utils import load_labels


@pytest.mark.parametrize("shape", [(317, 451), (451, 317), (224, 224)])
def test_resize_matches_evaluation(tmp_path, shape):
    image = Image.fromarray(np.random.default_rng(42).integers(
        0, 256, size=(*shape, 3), dtype=np.uint8))
    path = tmp_path / "leaf.png"
    image.save(path)
    np.testing.assert_allclose(preprocess(path)[0], eval_tf(image).numpy(), atol=1e-6)


def test_output_contract():
    labels = load_labels()
    assert len(set(labels)) == len(labels) == 15
    probs = softmax(np.array([1000., 1001.]))
    assert probs.argmax() == 1
    assert np.isclose(probs.sum(), 1)
