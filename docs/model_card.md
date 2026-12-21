# CropSaathi model card

## Intended use

Research prototype for single-leaf classification across four crops, with 11 disease categories and four healthy categories. Use expert review before making treatment decisions.

## Local artifacts

Verify SHA-256 with `Get-FileHash models/*` in PowerShell.

| File | SHA-256 |
| --- | --- |
| best_model.pth | `5BB4B805D5E7DFC17BBD9C5716A86E189D42045D7A2B8700F08705880FFBA74C` |
| crop_disease_model.onnx | `7AB650593758642E3E9D852EEEC8A8F2FAD9C44E245EF4B8B1712215F5EB42F2` |

## Decision rules and limitations

The [rejection logic](../src/cropsaathi/reject.py) checks selected crop probability mass below 0.50, then a top-two margin below 0.15, then top probability below 0.60. These thresholds are uncalibrated. Unsupported plants, lighting changes and complex backgrounds can yield confident errors. There is no unknown class.

The [historical report](eval_report.txt) contains only 23 healthy potato examples. Its perfect score for that category has limited support. Rice leaf blast recall was 0.769. See [evaluation context](../README.md#results-and-evidence) before interpreting these metrics.
