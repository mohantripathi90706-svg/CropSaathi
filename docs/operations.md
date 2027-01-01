# CropSaathi release runbook

[Public app](https://cropsaathi.smoothghat4.chatgpt.site/) · [Model registry](../mlops/model.json) · [Production target](../mlops/production.json) · [Photo credits](../web/credits.txt)

## Trace a prediction

The web release uses the MobileNetV3-Large export at a commit-pinned URL in the model registry. Its SHA-256 matches the original [model card](model_card.md). The builder checks both the model bytes and the exact label file. It reads resize, normalization and rejection thresholds from the existing Python configuration. It emits release.json, a versioned ONNX filename, a same-origin WASM runtime, local fonts and a checksum inventory. The release version describes this packaging of the export.

```mermaid
flowchart LR
    A[Kaggle training] --> B[Reviewed ONNX export]
    B --> C[Digest and label checks]
    C --> D[CPU vs WASM parity]
    D --> E[Static release bundle]
    E --> F[Manual production promotion]
    F --> G[Public asset probe]
    F --> H[Browser worker]
    I[Local photo] --> H
    H --> J[Crop, margin and confidence gates]
    J --> K[Result or retake]
```

The full leaf photo stays inside the user's browser. The worker receives local pixels, computes a normalized tensor and checks all 15 logits. A result is withheld for crop mass below 0.50, then top-two margin below 0.15, then confidence below 0.60. The browser also screens nearly blank photos. These rules cannot reject every unsupported object. The browser may downsize the longest side to 2048 before preprocessing to limit memory. Camera and JPEG decoding can differ across devices.

No analytics endpoint receives predictions or photos. The app stores up to 20 non-sample result summaries in browser local storage, including timestamp, crop, version, status and available score and latency. Clear them in **My checks**. The cache stores only app assets. To purge all files, clear site data. The initial model plus WASM download is about 28 MB. On supported browsers a service worker caches verified assets for reuse. Storage eviction, private browsing or insufficient storage may require reconnecting. New releases take effect after old tabs close.

## Rebuild and test

Use Python 3.12 and Node 22 or 24 in a clean checkout.

```sh
python -m pip install -r mlops/requirements.txt
npm ci --ignore-scripts
npm run build
python -m pytest -q tests/test_reject.py
npm test
python -m scripts.check_release
```

The builder downloads the 16.87 MB pinned export when missing. Set CROPSAATHI_MODEL to an existing file for offline builds with dependencies already installed. A hash mismatch aborts the build. Keep pre-existing files until you have identified them.

- The JavaScript suite checks the decision policy, invalid input, corruption, markup and localization.
- The release check loads the actual packaged model in Python CPU and Node with ONNX Runtime Web's WASM provider. It checks the input and output contracts, 7 preprocessing cases (max error below 1e-6), 3 expected top labels, wrong-crop rejection and logit differences below 1e-4. See results/parity.json for the local report. Latency is a single forward pass per sample on the runner, excluding download and image processing.
- The three demonstration photos come from PlantVillage. They may overlap with training. They are regression fixtures, not an independent evaluation set. There is no labeled rice fixture in this release. Field tests and calibration still require independently labeled images from different locations and devices.

## CI and artifacts

[Edge model checks](https://github.com/mohantripathi90706-svg/CropSaathi/actions/workflows/edge-release.yml) runs on pull requests and pushes to main. It has read-only contents permission. Each successful verification uploads the static bundle and parity report as a commit-specific artifact for 14 days. The weekly job probes the live app each Monday at 04:23 UTC. Run both jobs from **Actions → Edge model checks → Run workflow**. Failed jobs are visible under Actions. The deployment itself requires a deliberate promotion.

## Promote, monitor and roll back

Review the test report before promoting a release. The deployable files are in dist/. Hosting is independent of GitHub. Updating main does not replace the public app automatically. Deploy the tested static bundle over HTTPS with JavaScript MIME types for .mjs and application/wasm for .wasm. A portable alternative is `docker build -t cropsaathi:1.0.0 .` followed by `docker run --rm -p 8080:8080 cropsaathi:1.0.0`.

Run `python -m scripts.monitor` against the production URL in mlops/production.json. The probe checks the public shell, model identity, static content digests and MIME types. It reports asset download time, never individual users' predictions. Failure means the artifact, network or host needs investigation. Check release.json first, then the failed asset, then the model digest. No accuracy or drift claim can be derived from availability checks.

For a model change, pin a new reviewed export and label digest in mlops/model.json, bump its version and record training data, metrics and limitations in the model card. Repeat the gates, compare a representative held-out set, and test real devices before promotion. Update the production pin at promotion. To roll back, redeploy the previous passing bundle, restore its production pin, close stale tabs, and run the probe again. Keep the previous immutable source revision and model available.
