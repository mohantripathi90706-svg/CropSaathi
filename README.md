# CropSaathi | Crop disease detection on edge devices

CropSaathi classifies a single leaf photograph into one of [15 crop and health categories](data/labels.json) across maize, potato, rice and tomato. It runs locally with ONNX Runtime's CPU provider. The model assigns one label to the whole image and cannot locate lesions or diagnose multiple diseases.

## [Open CropSaathi](https://cropsaathi.smoothghat4.chatgpt.site/)

[![Edge model checks](https://github.com/mohantripathi90706-svg/CropSaathi/actions/workflows/edge-release.yml/badge.svg)](https://github.com/mohantripathi90706-svg/CropSaathi/actions/workflows/edge-release.yml)

Choose a crop and photograph one leaf, or tap a sample to run a real prediction. Switch between English and Hindi from the header. The first check downloads about 28 MB. The photos stay on the device. Confirm a suspected disease with a local agricultural expert before acting.

**Engineering tour** — [Release runbook](docs/operations.md) · [Model registry](mlops/model.json) · [Web inference](web/worker.mjs) · [Photo sources](web/credits.txt)

The browser runs the matching ONNX export in a Web Worker. A reproducible build verifies the model and label hashes and packages the runtime. The release checks compare actual WASM output with Python ONNX Runtime. The production probe checks the deployed model and its dependencies without collecting user data.

### GPU training candidate · v2

The [Kaggle notebook](training/CropSaathi-v2-Kaggle-GPU.ipynb) trains MobileNetV3-Large on 59 crop and condition labels plus an unrelated-photo class. It uses a single CUDA GPU and stops early if no GPU is available. The current production app remains on v1. No accuracy figures from v1 apply to this candidate.

Of the 19 crops, blueberry, orange, raspberry, soybean and squash have only a single label each. They are excluded from diagnostic answers. Known source IDs and derived images are grouped before splitting. Some datasets lack complete subject metadata. The notebook records validation macro F1, acceptance coverage, class-level support, and an independent non-crop stress test. These checks cannot establish field performance.

In Kaggle enable Internet and a GPU, then use **Save Version → Save & Run All**. When a run finishes, download its review ZIP and inspect it with the pinned dependencies from `mlops/requirements.txt`.

```bash
python -m scripts.audit_candidate CropSaathi-v2-review.zip
```

The audit verifies the exported graph, dataset report, labels, care text and integrity of the package before review. It never promotes a model. Confirm data and model licences, collect independent farm photos, review unreliable classes and verify the advice with local agricultural experts before deployment.

### Deployment checks

| Gate | Evidence |
| --- | --- |
| Artifact identity | SHA-256 for the original 16.87 MB export and ordered class list |
| Input parity | 7 cases checked against Python/Pillow, including wide and portrait inputs |
| CPU and WebAssembly | 3/3 matching sample labels, largest absolute logit difference 2.87 × 10⁻⁶ or less in the initial release check |
| Rejection | Wrong-crop, ambiguous, low-confidence and near-blank inputs |
| Continuous integration | Every PR and push to main builds a tested, downloadable static bundle and parity report |
| Production health | Weekly scheduled asset checks and an on-demand probe |

These are regression checks. The demo images may have appeared in training. Review the [workflow](.github/workflows/edge-release.yml) and the [deployment guide](docs/operations.md) for promotion and rollback.

## Results and evidence

| Historical test metric | Value |
| --- | ---: |
| Images | 2,401 |
| Top-1 accuracy | 96.8% |
| Macro precision | 95.7% |
| Macro recall | 95.6% |
| Macro F1 | 95.6% |
| Weighted F1 | 96.7% |

The [saved classification report](docs/eval_report.txt) supplies these figures. Reconstructing integer counts from class support, recall and precision gives 2,323 correct predictions and macro F1 of 0.9563, consistent with the rounded report. The original test images and split assignments were unavailable for independent evaluation. The report does not identify a checkpoint hash.

Rice brown spot (F1 0.795) and rice leaf blast (0.822) had the lowest scores. The test set comes from the same sources as training. **Field accuracy and mobile latency remain unmeasured.**

### Local verification

The ONNX graph passed validation. On five local photos, PyTorch and ONNX agreed on all five top predictions. Maximum absolute logit difference was 5.55e-6 or less. This checks export fidelity only. See the [model card](docs/model_card.md) for artifact hashes and limitations.

## Run on CPU

Use Python 3.13 from the repository root. The commands below use PowerShell.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-edge.txt
```

The trained files are stored separately. Run `python -c "from scripts.build_web import prepare_model; print(prepare_model())"` to retrieve and verify the pinned ONNX export, or place the original `crop_disease_model.onnx` in `models/`. Keep the bundled label order unchanged. Replace `leaf.jpg` with your image path.

```powershell
python -m src.cropsaathi.inference leaf.jpg
python -m src.cropsaathi.reject leaf.jpg rice
```

The first command prints the top three probabilities. The second applies optional crop selection and uncertainty checks. Omit the crop or choose maize, potato, rice or tomato. Only display a prediction when the status is `ok`. The raw top label remains available for debugging even after rejection.

## Architecture

Torchvision MobileNetV3-Large starts from ImageNet-1K V2 weights. Global average pooling feeds a 960 to 1,280 linear layer, Hardswish, dropout (0.2) and a 15-output linear layer. The loaded network has **4,221,247 parameters**. The ONNX export uses opset 17 and occupies 16.87 MB.

1. Apply EXIF orientation and convert to RGB.
2. Resize the shorter side to 256 with bilinear interpolation and center crop to 224 by 224.
3. Scale to [0, 1] and normalize with ImageNet means and standard deviations in [config.py](configs/config.py).
4. Pass a float32 tensor of shape `[1, 3, 224, 224]` to the model and apply softmax to the logits.

## Data and training

The [original Kaggle training cells](scripts/kaggle_training.py) use color images from [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) for maize, potato and tomato and [Rice Diseases Image Dataset](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset) for rice. Attach both sources in Kaggle and check the input mount paths before running the script in a fresh working directory. It writes manifests, labels and the best checkpoint to `/kaggle/working`. Verify dataset licenses before reuse.

The script checks images, removes exact duplicates by file hash and stratifies by label with seed 42 (70/15/15). Project notes record 11,202 training, 2,400 validation and 2,401 test images. The available local CSV contains 16,017 rows without split IDs. It cannot establish the original partition. Exact deduplication does not rule out near duplicates.

Training uses batch size 64, inverse square-root class weights, label smoothing of 0.1, AdamW and cosine annealing. The classifier trains for two epochs at 0.001 with the feature extractor frozen, followed by five epochs of full fine-tuning at 0.0001. Validation macro F1 selects the checkpoint. The modular [training utilities](src/cropsaathi/train.py) differ in freezing and augmentation details. Use the Kaggle script for the original recipe.

## Development checks

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m scripts.verify_onnx leaf.jpg
```

Unit tests require no weights. The parity command also requires `models/best_model.pth` and fails if the top labels differ or the maximum logit error reaches 0.0001. [Evaluation helpers](src/cropsaathi/evaluate.py) accept a labeled PyTorch loader and save a classification report and confusion matrix.
