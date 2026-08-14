# Evaluation Metrics

## 1. Evaluation Objective

The project focuses on multi-class object detection for foreign objects on transmission lines. Model evaluation therefore considers both classification accuracy and bounding-box localization quality.

The main evaluation metrics are Precision, Recall, mAP@0.5, mAP@0.5:0.95, per-class AP, and inference speed.

## 2. Precision

Precision measures the proportion of predicted positive detections that are correct.

Precision = TP / (TP + FP)

A low Precision indicates that the model produces many false-positive detections.

For this project, false positives may include normal transmission-line components, insulators, poles, vegetation, or background objects incorrectly identified as foreign objects.

## 3. Recall

Recall measures the proportion of actual foreign objects that are successfully detected.

Recall = TP / (TP + FN)

A low Recall indicates that the model misses real foreign objects.

Recall is particularly important in transmission-line inspection because missed foreign objects may result in potential safety risks remaining undetected.

## 4. Intersection over Union

Intersection over Union (IoU) measures the overlap between a predicted bounding box and its corresponding ground-truth bounding box.

IoU = Intersection Area / Union Area

A larger IoU indicates better localization accuracy.

## 5. mAP@0.5

mAP@0.5 represents the mean Average Precision of all classes when the IoU threshold is set to 0.5.

It is used as the primary performance indicator in this project.

Target:

mAP@0.5 >= 0.75

## 6. mAP@0.5:0.95

mAP@0.5:0.95 evaluates Average Precision across multiple IoU thresholds ranging from 0.50 to 0.95.

Compared with mAP@0.5, this metric places stricter requirements on bounding-box localization accuracy and provides a more comprehensive measure of model performance.

## 7. Per-Class AP

In addition to overall mAP, AP will be evaluated separately for:

- Bird nest
- Balloon
- Plastic bag
- Other foreign object

The EDA results indicate that the "other foreign object" category contains greater intra-class visual variation and may therefore present higher detection difficulty.

Per-class evaluation will help identify weak categories and guide subsequent model optimization.

## 8. Inference Speed

Inference speed will be evaluated after model accuracy reaches an acceptable level.

The first inference after model loading will not be used for speed evaluation because hardware initialization and compilation may introduce additional overhead.

Inference speed will be measured after warm-up and reported using average inference latency and, where appropriate, FPS.

## 9. Error Analysis

Model evaluation will also include qualitative analysis of:

- False positives
- False negatives
- Small-object detection
- Occluded-object detection
- Difficult background conditions
- Class confusion

These results will be used to guide model and training-parameter optimization.