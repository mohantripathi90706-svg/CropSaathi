"""Read a CropSaathi GPU candidate without unpacking or changing production."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

REQUIRED = {"release.json", "labels.json", "evaluation.json", "history.json",
            "confusion.csv", "guidance.json", "crop-v2.onnx"}
LIMITED = {"blueberry", "orange", "raspberry", "soybean", "squash"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def crop_metrics(matrix, labels):
    # Exact condition matches across all held-out photos, before rejection.
    rows = list(csv.reader(io.StringIO(matrix.decode())))
    check(rows[0] == ["true_label", *labels], "Column order")
    check([r[0] for r in rows[1:]] == labels, "Row order")
    totals = {}
    for i, row in enumerate(rows[1:]):
        numbers = [int(v) for v in row[1:]]
        check(len(numbers) == len(labels) and min(numbers) >= 0 and sum(numbers) > 0,
              "Invalid confusion counts")
        crop = labels[i].split("_")[0]
        correct, total = totals.get(crop, (0, 0))
        totals[crop] = (correct + numbers[i], total + sum(numbers))
    return totals


def audit(path):
    with ZipFile(path) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and set(names) == REQUIRED | {"checksums.json"},
              "Unexpected, missing or duplicate archive member")
        check(sum(i.file_size for i in z.infolist()) < 48_000_000, "Oversized package")
        checksums = json.loads(z.read("checksums.json"))
        files = {p: z.read(p) for p in REQUIRED}
    check(checksums == {p: digest(data) for p, data in files.items()}, "Checksum mismatch")
    spec = json.loads(files["release.json"])
    labels = json.loads(files["labels.json"])
    report = json.loads(files["evaluation.json"])
    care = json.loads(files["guidance.json"])
    graph = files["crop-v2.onnx"]
    check(len(labels) == 60 and sorted(set(labels)) == labels and "unknown" in labels, "Labels")
    check(spec["labels"] == labels and spec["labels_sha256"] == digest(files["labels.json"]),
          "Label drift")
    check(spec["sha256"] == digest(graph) and spec["bytes"] == len(graph), "Graph digest")
    check(spec["field_validated"] is False and spec["auto_publish"] is False, "Release status")
    check(set(spec["limited_crops"]) == LIMITED, "Single-category crop restrictions")
    check(.80 <= spec["policy"]["confidence"] == report["threshold"] <= .99, "Threshold")
    check(set(report["per_label"]).issuperset(labels), "Missing class metrics")
    for label in labels:
        if label == "unknown":
            continue
        crop, key = label.split("_", 1)
        check(len(care["cropNames"][crop]) == 2 and len(care["outcomes"][key]) == 4
              and len(care["care"][key]) == 2, "Missing guidance for " + label)
    import onnxruntime as ort
    session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
    check([(t.name,t.shape,t.type) for t in session.get_inputs()] ==
          [("input",[1,3,224,224],"tensor(float)")], "Graph input")
    check([(t.name,t.shape,t.type) for t in session.get_outputs()] ==
          [("logits",[1,60],"tensor(float)")], "Graph output")
    totals = crop_metrics(files["confusion.csv"], labels)
    n = sum(x[1] for x in totals.values())
    check(n == report["split_counts"]["test"], "Incorrect sample count")
    check(math.isclose(sum(x[0] for x in totals.values()) / n, report["test"]["accuracy"]),
          "Incorrect test accuracy")
    print("Raw top-1 accuracy before abstention | correct / total")
    for crop, (hits, count) in sorted(totals.items()):
        warning = " (single label, disabled)" if crop in LIMITED else ""
        print(f"{crop:12} {hits/count:7.2%}  {hits:5} / {count:5}{warning}")
    for key in ["validation", "test", "cifar10_stress_test", "needs_review"]:
        print(key, report[key])
    if not report["validation_screen_passed"]:
        raise SystemExit("Validation screen failed. Hold this candidate.")
    print("Review only. No model was deployed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    audit(parser.parse_args().archive)
