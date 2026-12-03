# Model Comparison Report

Dataset: PPE (CHV) | Evaluation split: test | Image size: 960

## Overall results
| Model   |   Precision |   Recall |     F1 |   mAP@50 |   mAP@50-95 |   ms/image |   FPS |   Params (M) |   Weights size (MB) |
|:--------|------------:|---------:|-------:|---------:|------------:|-----------:|------:|-------------:|--------------------:|
| YOLOv8m |      0.9035 |   0.8536 | 0.8778 |   0.8892 |      0.5052 |    2843.07 | 0.352 |       25.86  |              52.072 |
| YOLO11m |      0.922  |   0.8532 | 0.8863 |   0.9061 |      0.5106 |    2768.01 | 0.361 |       20.058 |              40.559 |

## Selected model
**YOLO11m** (mAP@50-95 within 0.01 -> chose faster model).

## Recommended confidence threshold
- Recommended: 0.5
- Uncertain band lower bound: 0.3

## Weakest classes of the selected model
| class         |   recall |   mAP@50-95 |
|:--------------|---------:|------------:|
| Person        |   0.8193 |      0.4956 |
| Vest          |   0.8107 |      0.4986 |
| Yellow Helmet |   0.8408 |      0.5047 |
| White Helmet  |   0.8333 |      0.5148 |
| Red Helmet    |   0.88   |      0.5154 |

These classes may lead to missed detections. The compliance module should mark such cases as *Uncertain* rather than as violations.
