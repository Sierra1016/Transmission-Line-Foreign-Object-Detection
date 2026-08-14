# Model Selection and Baseline Design

## 1. Task Definition

The project focuses on foreign-object detection in transmission-line inspection images. The model is required to identify and localize four categories:

- Bird nest
- Balloon
- Plastic bag
- Other foreign object

The task is formulated as a multi-class object detection problem using bounding-box annotations.

## 2. Model Selection

YOLOv8 is selected as the primary object detection framework due to its balance between detection accuracy, inference efficiency, and engineering usability.

The YOLOv8 family provides multiple model scales, including YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l, and YOLOv8x.

For the baseline experiment, YOLOv8n is selected because the current dataset is relatively small and lightweight training is preferable during the initial experimental stage.

YOLOv8s will be evaluated later as an optimization candidate.

## 3. Baseline Configuration

- Model: YOLOv8n
- Pretrained weights: yolov8n.pt
- Task: Object Detection
- Image size: 640
- Epochs: 100
- Batch size: 8
- Device: Intel XPU (xpu:0)
- Pretrained initialization: Yes
- Early stopping patience: 20
- Random seed: 42

The baseline configuration is intentionally kept simple so that subsequent optimization experiments can be compared under controlled conditions.

## 4. Planned Optimization Experiments

The following experiments will be considered after baseline training:

1. Model scale comparison: YOLOv8n vs. YOLOv8s.
2. Input resolution comparison: 640 vs. higher-resolution settings.
3. Data augmentation adjustment.
4. Hyperparameter tuning.
5. Error analysis focusing on false positives and false negatives.

Special attention will be given to small and partially occluded foreign objects.

## 5. Evaluation Metrics

The main evaluation metrics include:

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95
- Per-class AP
- Inference speed

The primary project target is:

mAP@0.5 >= 0.75

In addition to overall performance, per-class results will be analyzed to identify difficult categories and common failure cases.