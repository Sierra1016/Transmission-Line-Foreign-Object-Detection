# Transmission Line Foreign Object Detection Based on YOLOv8

基于 YOLOv8 的输电线路异物智能识别项目。

本项目面向输电线路巡检场景，对鸟巢、气球、塑料袋及其他异物进行目标检测，并围绕小样本条件下的模型选择、输入分辨率、类别不平衡、困难类别定向数据增强和模型泛化能力开展实验。

项目完成了从数据质量检查、人工标注、数据集划分、基线训练、模型对比、困难类别优化，到独立测试集评估和错误案例分析的完整目标检测流程。

---

# 1. Project Overview

输电线路长期暴露于复杂户外环境中。

鸟巢、气球、塑料袋、风筝以及其他缠绕异物可能附着或悬挂在线路、绝缘子及杆塔附近，对输电线路安全运行造成潜在威胁。

传统人工巡检存在工作量大、效率受限以及对巡检人员经验依赖较强等问题。

因此，本项目尝试使用基于深度学习的目标检测技术，对输电线路图像中的典型异物进行自动识别，为后续无人机巡检、智能运维和辅助风险排查提供实验基础。

本项目主要完成以下任务：

- 原始输电线路异物数据质量检查；
- 数据类别与图像分布分析；
- YOLO 格式人工目标标注；
- 训练集、验证集和测试集划分；
- YOLOv8n 基线模型训练；
- YOLOv8n 与 YOLOv8s 模型对比；
- 640 与 960 输入分辨率实验；
- `other_object` 困难类别定向数据增强；
- 不同增强强度消融实验；
- AdamW 与 Cosine Learning Rate 附加实验；
- Test-Time Augmentation（TTA）实验；
- 独立测试集最终评价；
- 检测结果可视化；
- False Positive、False Negative 和类别混淆分析。

---

# 2. Detection Classes

本项目最终采用四分类方案。

| Class ID | Class Name | 中文类别 |
|---:|---|---|
| 0 | `bird_nest` | 鸟巢 |
| 1 | `balloon` | 气球 |
| 2 | `plastic_bag` | 塑料袋 |
| 3 | `other_object` | 其他异物 |

其中，`other_object` 主要用于表示无法归入前三类的输电线路异物，例如：

- 少量风筝；
- 线状缠绕物；
- 枝状异物；
- 其他杂项异物。

由于该类别包含多种不同外观目标，其类内视觉差异明显高于另外三个类别，因此也是整个项目中最困难的检测类别。

---

# 3. Dataset

## 3.1 Original Dataset

原始数据集共包含 133 张输电线路异物图像。

所有图像分辨率均为：

    1408 × 768

原始类别分布如下：

| Class | Images |
|---|---:|
| `bird_nest` | 32 |
| `balloon` | 38 |
| `plastic_bag` | 33 |
| `other_object` | 30 |
| **Total** | **133** |

数据质量检查结果：

- 图像总数：133；
- 图像格式统一；
- 图像分辨率统一；
- 损坏图像：0；
- 完全重复图像：0；
- 类别数量：4；
- 类别分布整体较为均衡。

---

## 3.2 Dataset Annotation

原始数据 initially 未提供完整的 YOLO 目标检测标签，因此项目中完成了四类目标的人工标注。

标注规则包括：

- 每个可明确识别的异物单独建立 Bounding Box；
- Bounding Box 尽可能紧密包围目标；
- 多目标图像分别标注多个目标；
- 对可识别的遮挡目标进行合理标注；
- 不标注绝缘子、导线、杆塔、金具等正常输电设备；
- 所有类别 ID 使用固定映射。

类别映射：

    0 -> bird_nest
    1 -> balloon
    2 -> plastic_bag
    3 -> other_object

---

## 3.3 Dataset Split

数据集采用分层划分方式，将 133 张图像划分为训练集、验证集和测试集。

随机种子：

    seed = 42

最终划分如下：

| Split | Images |
|---|---:|
| Train | 93 |
| Validation | 27 |
| Test | 13 |
| **Total** | **133** |

各类别划分如下：

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| `bird_nest` | 22 | 6 | 4 |
| `balloon` | 27 | 8 | 3 |
| `plastic_bag` | 23 | 7 | 3 |
| `other_object` | 21 | 6 | 3 |
| **Total** | **93** | **27** | **13** |

训练、验证和测试过程中：

- Train 用于模型参数学习；
- Validation 用于模型选择和实验比较；
- Test 用于最终独立性能评价。

最终测试集在模型训练过程中不参与参数更新。

---

# 4. Development Environment

项目主要运行环境如下：

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Python | 3.10.20 |
| Conda Environment | `power-yolo` |
| PyTorch | 2.10.0+xpu |
| torchvision | 0.25.0+xpu |
| torchaudio | 2.10.0+xpu |
| Ultralytics | 8.4.120 |
| GPU | Intel Arc B370 |
| Acceleration Backend | Intel XPU |
| IDE | PyCharm |

项目成功在 Intel Arc GPU 上使用 PyTorch XPU 完成：

- 模型训练；
- 模型验证；
- 模型推理；
- 最终测试。

由于 Intel XPU 环境下 AMP 自动检查存在兼容性和运行效率问题，因此正式训练统一采用：

    amp=False

训练时同时设置：

    workers=0

以提高 Windows 环境下的数据加载稳定性。

---

# 5. Baseline Model

项目首先采用 YOLOv8n 作为基线模型。

主要参数：

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Image Size | 640 |
| Epochs | 100 |
| Batch Size | 8 |
| Device | XPU |
| Seed | 42 |
| AMP | False |
| Patience | 20 |

基线模型验证结果：

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.865 | 1.000 | 0.995 | 0.685 |
| `balloon` | 0.500 | 0.750 | 0.732 | 0.486 |
| `plastic_bag` | 0.596 | 0.636 | 0.706 | 0.403 |
| `other_object` | 0.230 | 0.167 | 0.068 | 0.021 |
| **All** | **0.548** | **0.638** | **0.625** | **0.398** |

基线模型表明：

- `bird_nest` 已具有较好的检测能力；
- `balloon` 和 `plastic_bag` 具有进一步优化空间；
- `other_object` 性能明显偏低。

因此后续优化重点之一确定为：

**提高困难类别 `other_object` 的检测能力。**

---

# 6. Model Size Comparison

在保持 640×640 输入尺寸基本不变的情况下，将模型由 YOLOv8n 升级为 YOLOv8s。

YOLOv8s 模型规模约为：

- Parameters：11.1 M；
- GFLOPs：约 28.4。

YOLOv8s-640 验证结果：

| Metric | YOLOv8n-640 | YOLOv8s-640 |
|---|---:|---:|
| Precision | 0.548 | 0.844 |
| Recall | 0.638 | 0.650 |
| mAP50 | 0.625 | 0.698 |
| mAP50-95 | 0.398 | 0.437 |

mAP@0.5：

    0.625 -> 0.698

mAP@0.5:0.95：

    0.398 -> 0.437

说明在当前任务中，适当提高模型容量能够增强特征提取能力。

因此后续主要优化实验以 YOLOv8s 为基础。

---

# 7. Input Resolution Experiment

为了验证更高分辨率是否能够改善小目标检测能力，进一步进行了 YOLOv8n-960 实验。

输入尺寸由：

    640 × 640

提高至：

    960 × 960

最终验证结果：

| Metric | YOLOv8n-960 |
|---|---:|
| Precision | 0.664 |
| Recall | 0.360 |
| mAP50 | 0.348 |
| mAP50-95 | 0.219 |

虽然 `other_object` 的单类别 mAP50 出现一定提高，但模型整体检测能力明显下降，同时推理开销大幅增加。

因此本项目得到：

> 单纯提高输入分辨率并不能保证目标检测性能提高。

后续重新采用：

    imgsz = 640

---

# 8. Targeted Data Augmentation

## 8.1 Motivation

原始训练集中：

    other_object = 21 images

同时 `other_object` 类别内部包含多种不同类型目标。

这意味着该类别同时存在：

- 样本数量偏少；
- 类内差异较大；
- 视觉特征不统一。

因此对 `other_object` 进行专门的离线数据增强。

---

## 8.2 Augmentation Methods

定向数据增强主要包括：

- Horizontal Flip；
- Small-Angle Rotation；
- Translation；
- Scaling；
- Brightness Adjustment；
- Contrast Adjustment；
- HSV Adjustment；
- Gamma Adjustment；
- Gaussian Blur；
- Motion Blur。

增强过程仅作用于训练集。

Validation 和 Test 数据保持完全不变。

---

## 8.3 Other-Object ×2 Experiment

首先对每一张 `other_object` 训练图像生成两张增强样本。

训练集中该类别由：

    21 images

增加至约：

    63 images

验证结果：

| Class | mAP50 | mAP50-95 |
|---|---:|---:|
| `bird_nest` | 0.995 | 0.494 |
| `balloon` | 0.629 | 0.302 |
| `plastic_bag` | 0.735 | 0.559 |
| `other_object` | 0.495 | 0.359 |
| **All** | **0.713** | **0.428** |

其中：

    other_object mAP50
    0.179 -> 0.495

说明针对困难类别的数据增强具有明显效果。

但是，增强后的 `other_object` 样本数量明显高于其他类别，导致训练数据重新出现类别失衡。

因此进一步降低增强强度。

---

## 8.4 Other-Object ×1 Experiment

每张 `other_object` 原始训练图像仅生成 1 张增强图。

此时：

    original other_object train = 21
    augmented images = 21
    final other_object train ≈ 42

增强后的训练集总数约为：

    114 images

验证结果：

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.809 | 1.000 | 0.995 | 0.562 |
| `balloon` | 0.510 | 0.653 | 0.765 | 0.428 |
| `plastic_bag` | 0.637 | 0.857 | 0.754 | 0.594 |
| `other_object` | 1.000 | 0.328 | 0.356 | 0.214 |
| **All** | **0.739** | **0.710** | **0.717** | **0.450** |

相比 ×2 增强方案：

- Overall mAP50 更高；
- mAP50-95 更高；
- 类别之间更加均衡。

因此该模型最终被选为主要候选模型。

---

# 9. Optimizer and Learning Rate Experiment

在 YOLOv8s + Other ×1 基础上进一步尝试：

- AdamW Optimizer；
- Initial Learning Rate = 0.001；
- Cosine Learning Rate；
- Epochs = 150；
- Patience = 35。

验证集结果：

| Metric | Result |
|---|---:|
| Precision | 0.733 |
| Recall | 0.746 |
| mAP50 | 0.762 |
| mAP50-95 | 0.484 |

验证集 mAP50 达到：

    76.2%

为所有实验中最高。

但是，该模型在独立 Test 集上仅达到：

| Metric | Result |
|---|---:|
| Precision | 0.874 |
| Recall | 0.529 |
| mAP50 | 0.581 |
| mAP50-95 | 0.389 |

验证集提升没有转化为测试集泛化能力。

因此该模型不作为最终模型。

这个实验说明：

> 在小规模数据集条件下，更复杂的训练策略可能提高验证集性能，但不一定能够提高真正未见样本上的泛化能力。

---

# 10. Test-Time Augmentation Experiment

项目还尝试了 Test-Time Augmentation（TTA）。

TTA 验证结果：

| Metric | Result |
|---|---:|
| Precision | 0.683 |
| Recall | 0.725 |
| mAP50 | 0.671 |
| mAP50-95 | 0.413 |

相比最终候选模型普通验证：

    mAP50:     0.717 -> 0.671
    mAP50-95:  0.450 -> 0.413

TTA 没有改善当前模型性能，同时增加了推理计算量。

因此最终系统不采用 TTA。

---

# 11. Experiment Summary

完整实验对比如下。

| Experiment | Model | Image Size | Val mAP50 | Val mAP50-95 | Decision |
|---|---|---:|---:|---:|---|
| Baseline | YOLOv8n | 640 | 0.625 | 0.398 | Baseline |
| Larger Model | YOLOv8s | 640 | 0.698 | 0.437 | Improved |
| High Resolution | YOLOv8n | 960 | 0.348 | 0.219 | Rejected |
| Other ×2 | YOLOv8s | 640 | 0.713 | 0.428 | Class imbalance |
| **Other ×1** | **YOLOv8s** | **640** | **0.717** | **0.450** | **Final Model** |
| AdamW + CosLR | YOLOv8s | 640 | 0.762 | 0.484 | Poor test generalization |
| TTA | YOLOv8s | 640 | 0.671 | 0.413 | Rejected |

最终模型确定为：

**YOLOv8s + 640×640 + Targeted 1× Other-Object Augmentation**

---

# 12. Final Independent Test

最终模型在独立测试集上进行正式评价。

Test 集：

    13 images
    13 instances

类别分布：

| Class | Test Instances |
|---|---:|
| `bird_nest` | 4 |
| `balloon` | 3 |
| `plastic_bag` | 3 |
| `other_object` | 3 |
| **Total** | **13** |

最终结果：

| Metric | Result |
|---|---:|
| Precision | **0.925** |
| Recall | **0.664** |
| mAP@0.5 | **0.748** |
| mAP@0.5:0.95 | **0.525** |

即：

    Precision = 92.5%
    Recall = 66.4%
    mAP@0.5 = 74.8%
    mAP@0.5:0.95 = 52.5%

因此最终模型在独立测试集上的：

**mAP@0.5 = 74.8%，约为 75%。**

---

## 12.1 Per-Class Test Results

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.964 | 1.000 | 0.995 | 0.372 |
| `balloon` | 0.736 | 1.000 | 0.995 | 0.895 |
| `plastic_bag` | 1.000 | 0.654 | 0.665 | 0.532 |
| `other_object` | 1.000 | 0.000 | 0.335 | 0.301 |
| **All** | **0.925** | **0.664** | **0.748** | **0.525** |

结果表明：

- 鸟巢具有较稳定的检测表现；
- 气球在当前测试样本中表现良好；
- 塑料袋仍存在一定漏检；
- `other_object` 仍然是最主要的性能瓶颈。

由于测试集中每个类别仅包含 3～4 个目标实例，因此单类别指标容易受到单个样本影响。

因此分类别 AP 主要用于当前项目内部分析，而不应解释为大规模真实巡检场景中的稳定性能水平。

---

# 13. Error Analysis

为了进一步确定模型的具体错误来源，对最终模型预测结果进行了固定阈值错误分析。

分析条件：

    Confidence Threshold = 0.25
    IoU Threshold = 0.50

错误统计结果：

| Metric | Result |
|---|---:|
| Test Images | 13 |
| True Positives | 9 |
| False Positives | 7 |
| False Negatives | 4 |
| Class Errors | 2 |
| Precision | 0.562 |
| Recall | 0.692 |

这里的 Precision 和 Recall 是在固定：

    confidence = 0.25
    IoU = 0.50

工作点下自行统计得到的错误分析指标。

它们主要用于定位：

- False Positive；
- False Negative；
- Class Error。

因此不能直接与 Ultralytics 基于完整 Precision-Recall Curve 计算得到的正式模型 Precision、Recall 和 mAP 等价比较。

---

## 13.1 Per-Class Error Statistics

| Class | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `bird_nest` | 4 | 2 | 0 | 0.667 | 1.000 |
| `balloon` | 3 | 1 | 0 | 0.750 | 1.000 |
| `plastic_bag` | 2 | 2 | 1 | 0.500 | 0.667 |
| `other_object` | 0 | 2 | 3 | 0.000 | 0.000 |

---

## 13.2 Typical Error Cases

13 张测试图中，共发现 5 张明显错误案例：

    bird_nest_001
    other_object_001
    other_object_004
    other_object_021
    plastic_bag_008

主要错误包括：

### bird_nest_001

模型正确识别鸟巢，但同时产生额外的 `other_object` 预测。

属于 False Positive。

### other_object_001

部分目标被模型预测为 `bird_nest`。

说明部分其他异物与鸟巢在局部结构或纹理上存在视觉相似性。

### other_object_004

目标被预测为 `plastic_bag`。

说明部分其他异物具有与塑料袋相似的不规则柔性轮廓。

### other_object_021

目标被预测为 `balloon`。

说明目标局部形状或颜色可能与气球具有相似特征。

### plastic_bag_008

模型在 confidence=0.25 条件下没有产生有效目标框。

属于 False Negative。

---

# 14. Key Findings

本项目最终得到以下主要实验结论。

## 14.1 Larger Model Is Helpful

YOLOv8s 相比 YOLOv8n：

    mAP50
    0.625 -> 0.698

说明适当提高模型容量能够改善当前任务的特征提取能力。

---

## 14.2 Higher Resolution Does Not Guarantee Better Performance

将输入分辨率提高至 960 后：

    mAP50 = 0.348

不仅没有改善模型，反而明显退化。

因此：

**更高输入分辨率不等于更高检测性能。**

---

## 14.3 Other Object Is the Main Bottleneck

`other_object` 包含多个视觉差异较大的子类型。

相比：

- 鸟巢；
- 气球；
- 塑料袋；

该类别缺乏稳定、统一的视觉特征。

因此长期表现为项目中最困难的类别。

---

## 14.4 Targeted Augmentation Is Effective

针对 `other_object` 进行数据增强能够显著改善困难类别检测能力。

但 ×2 增强导致类别比例重新失衡。

因此最终采用 ×1 定向增强。

这表明：

> 数据增强不仅需要考虑增强效果，还需要考虑增强后整体类别分布。

---

## 14.5 Validation Performance Is Not Equal to Generalization

AdamW + CosLR 实验中：

    Val mAP50 = 0.762

但：

    Test mAP50 = 0.581

说明较高的验证集性能并不一定意味着较好的独立测试泛化能力。

---

## 14.6 Data Quality Is More Important Than Blindly Scaling the Model

在当前仅有 133 张原始图像的情况下，进一步提升性能的主要方向不应只是：

- 增大模型；
- 提高分辨率；
- 增加训练轮次。

更加重要的是：

- 增加真实样本；
- 增加困难类别样本；
- 提高场景多样性；
- 优化类别定义。

---

# 15. Project Structure

项目主要目录结构如下：

    Transmission-Line-Foreign-Object-Detection/
    │
    ├── configs/
    │   ├── dataset.yaml
    │   └── dataset_aug_other_x1.yaml
    │
    ├── data/
    │   ├── raw/
    │   ├── interim/
    │   └── processed/
    │
    ├── docs/
    │   ├── environment_setup.md
    │   ├── evaluation_metrics.md
    │   ├── model_selection.md
    │   ├── project_structure.md
    │   ├── week1_dataset_analysis.md
    │   ├── week3_model_optimization.md
    │   └── week4_final_evaluation.md
    │
    ├── models/
    │
    ├── notebooks/
    │
    ├── results/
    │   ├── week1/
    │   ├── week2/
    │   ├── week3/
    │   └── week4/
    │
    ├── src/
    │   ├── dataset_audit.py
    │   ├── eda_analysis.py
    │   ├── prepare_annotation.py
    │   ├── normalize_class_ids.py
    │   ├── validate_annotation_batch.py
    │   ├── split_dataset.py
    │   ├── augment_other_object.py
    │   └── analyze_final_errors.py
    │
    ├── .gitignore
    ├── README.md
    └── requirements.txt

---

# 16. Main Scripts

## dataset_audit.py

用于检查：

- 图像数量；
- 类别分布；
- 图像尺寸；
- 图像格式；
- 损坏文件；
- 完全重复文件；
- 标签情况；
- 数据生成日志。

---

## eda_analysis.py

用于生成：

- 类别数量分布；
- 类别比例；
- 图像分辨率统计；
- 样本可视化；
- EDA 汇总结果。

---

## prepare_annotation.py

用于建立人工标注工作区并统一文件命名。

---

## normalize_class_ids.py

用于保证 LabelImg 标注后的类别 ID 与项目固定类别映射保持一致。

---

## validate_annotation_batch.py

用于检查：

- 标注文件数量；
- YOLO 标签格式；
- Class ID；
- Bounding Box 范围；
- 缺失标签；
- 多目标标签。

---

## split_dataset.py

用于按照类别分层划分：

- Train；
- Validation；
- Test。

---

## augment_other_object.py

用于针对 `other_object` 类别进行离线定向增强。

---

## analyze_final_errors.py

用于分析最终测试结果中的：

- TP；
- FP；
- FN；
- Class Error；
- 具体错误图像；
- 各类别错误统计。

---

# 17. Quick Start

## 17.1 Activate Conda Environment

    conda activate power-yolo

---

## 17.2 Dataset Audit

    python src\dataset_audit.py

---

## 17.3 Exploratory Data Analysis

    python src\eda_analysis.py

---

## 17.4 Validate Annotation

    python src\validate_annotation_batch.py

---

## 17.5 Split Dataset

    python src\split_dataset.py

---

## 17.6 Generate Targeted Augmentation

    python src\augment_other_object.py

---

## 17.7 Final Model Validation

最终模型权重：

    results/week3/yolov8s_640_aug_other_x1/weights/best.pt

示例：

    yolo detect val model="results/week3/yolov8s_640_aug_other_x1/weights/best.pt" data=configs/dataset_aug_other_x1.yaml split=val imgsz=640 batch=8 device=xpu:0 workers=0

---

## 17.8 Final Test

    yolo detect val model="results/week3/yolov8s_640_aug_other_x1/weights/best.pt" data=configs/dataset_aug_other_x1.yaml split=test imgsz=640 batch=8 device=xpu:0 workers=0

---

## 17.9 Generate Final Predictions

    yolo detect predict model="results/week3/yolov8s_640_aug_other_x1/weights/best.pt" source="data/processed/yolo_dataset_aug_other_x1/images/test" imgsz=640 conf=0.25 iou=0.7 device=xpu:0 save=True save_txt=True save_conf=True

---

## 17.10 Error Analysis

    python src\analyze_final_errors.py

---

# 18. Current Limitations

当前项目仍然存在以下限制。

## Small Dataset

原始数据集仅包含：

    133 images

对于目标检测深度学习模型而言仍然属于小规模数据集。

---

## Small Test Set

最终测试集仅包含：

    13 images
    13 instances

每个类别只有 3～4 个测试目标。

因此单类别指标容易受到个别样本影响。

---

## Heterogeneous Other-Object Class

`other_object` 同时包含多种差异较大的异物类型。

统一使用一个类别标签增加了模型学习难度。

---

## Limited Real-World Scene Diversity

当前数据无法完全覆盖真实无人机输电线路巡检中可能遇到的：

- 强光；
- 逆光；
- 阴影；
- 雨雾；
- 云层；
- 植被背景；
- 建筑背景；
- 大角度拍摄；
- 运动模糊；
- 强遮挡；
- 极小目标。

---

## Deployment Has Not Been Fully Validated

当前项目主要完成算法实验验证。

尚未完成：

- 长期真实巡检测试；
- 工业设备部署；
- 边缘设备 Benchmark；
- 模型量化；
- 实时 FPS 稳定性验证。

因此当前系统定位为：

**Research / Engineering Prototype**

而不是：

**Production-Ready Industrial System**

---

# 19. Future Work

后续可以从以下方向继续扩展项目。

## Data

- 收集更多真实无人机输电线路图像；
- 增加不同天气条件数据；
- 增加复杂背景数据；
- 增加遮挡目标；
- 增加小目标；
- 重点扩充 `other_object`。

---

## Class Design

考虑将 `other_object` 进一步拆分，例如：

- kite；
- branch；
- wire-like entanglement；
- other foreign object。

这样可以降低单个类别内部的视觉差异。

---

## Evaluation

可进一步采用：

- K-Fold Cross Validation；
- Multiple Random Seeds；
- Larger Independent Test Set；
- Cross-Scene Evaluation。

以提高性能评价的可靠性。

---

## Model Optimization

后续可以尝试：

- Small Object Detection Improvement；
- Feature Fusion Improvement；
- Knowledge Distillation；
- Structured Pruning；
- FP16；
- INT8 Quantization。

---

## Deployment

未来可以尝试：

- ONNX；
- OpenVINO；
- TorchScript；
- Edge Device Deployment；
- UAV Inspection Integration。

对于 Intel 平台，可以重点研究 OpenVINO 部署方案。

---

# 20. Final Result

最终采用模型：

**YOLOv8s + 640×640 Input + Targeted 1× Other-Object Augmentation**

独立测试集最终性能：

| Metric | Final Result |
|---|---:|
| Precision | **92.5%** |
| Recall | **66.4%** |
| mAP@0.5 | **74.8%** |
| mAP@0.5:0.95 | **52.5%** |

最终 Test mAP@0.5：

**74.8%，约为 75%。**

项目已经完成：

**Data Audit → EDA → Annotation → Dataset Split → Baseline → Model Comparison → Targeted Augmentation → Ablation Experiments → Independent Test → Prediction Visualization → Error Analysis**

形成了一个较完整的输电线路异物智能识别实验流程。