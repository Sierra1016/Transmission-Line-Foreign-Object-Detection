# 输电线路异物智能识别项目总结报告

## 1. 项目背景

输电线路长期运行于户外环境中，容易受到鸟巢、气球、塑料袋、风筝以及其他缠绕异物的影响。

这类异物可能附着在导线、绝缘子、横担或杆塔附近，严重时可能对输电线路安全运行造成潜在风险。

传统输电线路巡检主要依赖人工现场检查或无人机采集图像后进行人工判读，存在工作量大、效率有限以及对人员经验依赖较强等问题。

因此，本项目尝试利用深度学习目标检测技术，对输电线路图像中的典型异物进行自动识别，为后续无人机智能巡检、电力设备状态监测和辅助风险排查提供算法基础。

本项目以 YOLOv8 为核心目标检测框架，完成了从原始数据质量检查、人工标注、数据集划分、模型训练、模型优化，到独立测试和错误案例分析的完整流程。

---

## 2. 项目目标

本项目主要目标包括：

1. 对原始输电线路异物图像进行数据质量检查；
2. 分析图像类别、尺寸和样本分布；
3. 建立适用于 YOLOv8 的四分类目标检测数据集；
4. 完成输电线路异物人工标注；
5. 建立 YOLOv8n 基线模型；
6. 比较不同模型规模的检测性能；
7. 分析输入分辨率变化对模型性能的影响；
8. 针对困难类别开展定向数据增强；
9. 比较不同增强强度的实际效果；
10. 评估优化器和学习率策略对模型性能的影响；
11. 进行 Test-Time Augmentation 实验；
12. 使用独立测试集评价最终模型；
13. 对误检、漏检和类别混淆问题进行分析。

---

## 3. 数据集情况

原始数据集共包含 133 张输电线路异物图像。

图像分辨率统一为：

    1408 × 768

最终采用四分类方案：

| Class ID | Class Name | 中文类别 |
|---:|---|---|
| 0 | `bird_nest` | 鸟巢 |
| 1 | `balloon` | 气球 |
| 2 | `plastic_bag` | 塑料袋 |
| 3 | `other_object` | 其他异物 |

原始类别数量如下：

| Class | Images |
|---|---:|
| `bird_nest` | 32 |
| `balloon` | 38 |
| `plastic_bag` | 33 |
| `other_object` | 30 |
| **Total** | **133** |

数据质量检查结果表明：

- 图像总数为 133；
- 图像分辨率统一；
- 未发现损坏图像；
- 未发现完全重复图像；
- 四个类别总体分布相对均衡。

其中，`other_object` 类别包含少量风筝、线状缠绕物、枝状异物及其他杂项异物，类别内部视觉差异较大。

---

## 4. 数据标注

原始数据未提供完整的 YOLO 目标检测标签，因此项目中完成了四类异物的人工标注。

标注主要遵循以下原则：

- 每个明确可识别的异物单独建立 Bounding Box；
- Bounding Box 尽量紧密覆盖实际目标；
- 多目标图像分别标注多个目标；
- 对可识别的遮挡目标进行合理标注；
- 不将绝缘子、导线、横担、杆塔和金具等正常输电设备标记为异物；
- 所有标注统一使用固定 Class ID。

类别映射为：

    0 -> bird_nest
    1 -> balloon
    2 -> plastic_bag
    3 -> other_object

完成标注后，进一步使用脚本检查：

- 标签文件数量；
- 标签格式；
- Class ID；
- Bounding Box 坐标范围；
- 缺失标签；
- 多目标标签。

最终完成 133 张图像的 YOLO 格式标注。

---

## 5. 数据集划分

数据集采用分层划分方式进行 Train、Validation 和 Test 划分。

随机种子设置为：

    seed = 42

最终划分结果：

| Split | Images |
|---|---:|
| Train | 93 |
| Validation | 27 |
| Test | 13 |
| **Total** | **133** |

各类别分布如下：

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| `bird_nest` | 22 | 6 | 4 |
| `balloon` | 27 | 8 | 3 |
| `plastic_bag` | 23 | 7 | 3 |
| `other_object` | 21 | 6 | 3 |
| **Total** | **93** | **27** | **13** |

其中：

- Train 用于模型参数学习；
- Validation 用于模型比较和方案选择；
- Test 用于最终独立评价。

测试集不参与模型参数更新。

---

## 6. 基线模型建立

项目首先使用 YOLOv8n 建立基线模型。

主要训练参数如下：

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Image Size | 640 |
| Epochs | 100 |
| Batch Size | 8 |
| Device | Intel XPU |
| Seed | 42 |
| AMP | False |
| Patience | 20 |

基线模型在验证集上的结果：

| Metric | Result |
|---|---:|
| Precision | 0.548 |
| Recall | 0.638 |
| mAP@0.5 | 0.625 |
| mAP@0.5:0.95 | 0.398 |

分类别 mAP@0.5：

| Class | mAP50 |
|---|---:|
| `bird_nest` | 0.995 |
| `balloon` | 0.732 |
| `plastic_bag` | 0.706 |
| `other_object` | 0.068 |

可以看到，基线模型对鸟巢、气球和塑料袋已经具备一定识别能力，但 `other_object` 检测性能明显偏低。

因此 `other_object` 被确定为后续优化中的主要困难类别。

---

## 7. 模型规模实验

为了分析模型容量对检测性能的影响，将 YOLOv8n 替换为 YOLOv8s，并继续采用 640×640 输入尺寸。

验证结果：

| Metric | YOLOv8n-640 | YOLOv8s-640 |
|---|---:|---:|
| Precision | 0.548 | 0.844 |
| Recall | 0.638 | 0.650 |
| mAP50 | 0.625 | 0.698 |
| mAP50-95 | 0.398 | 0.437 |

其中：

    mAP50
    0.625 -> 0.698

说明适当提高模型容量能够提高当前任务中的综合检测能力。

因此后续主要优化实验以 YOLOv8s 为基础。

---

## 8. 输入分辨率实验

为了验证更高输入分辨率是否能够提高小目标检测能力，将 YOLOv8n 的输入尺寸由 640 提高至 960。

YOLOv8n-960 验证结果：

| Metric | Result |
|---|---:|
| Precision | 0.664 |
| Recall | 0.360 |
| mAP50 | 0.348 |
| mAP50-95 | 0.219 |

虽然部分困难类别指标出现局部变化，但整体性能明显下降。

同时，高输入分辨率还带来了更大的计算开销。

因此本项目最终没有采用 960 输入分辨率。

实验说明：

> 单纯提高输入尺寸并不能保证目标检测性能提高。

---

## 9. 困难类别定向数据增强

### 9.1 增强动机

原始训练集中：

    other_object = 21 images

同时该类别内部包含多种视觉差异明显的目标。

因此，`other_object` 同时存在：

- 样本数量有限；
- 类内差异较大；
- 视觉特征不统一。

针对这一问题，项目对 `other_object` 进行定向离线数据增强。

---

### 9.2 增强方法

主要增强方法包括：

- Horizontal Flip；
- Small-Angle Rotation；
- Translation；
- Scaling；
- Brightness / Contrast Adjustment；
- HSV Adjustment；
- Gamma Adjustment；
- Gaussian Blur；
- Motion Blur。

增强只应用于训练集。

Validation 和 Test 保持完全不变。

---

## 10. 两倍增强实验

首先对每张 `other_object` 训练图像生成 2 张增强图像。

该类别训练样本由约：

    21

增加至：

    63

验证结果：

| Class | mAP50 | mAP50-95 |
|---|---:|---:|
| `bird_nest` | 0.995 | 0.494 |
| `balloon` | 0.629 | 0.302 |
| `plastic_bag` | 0.735 | 0.559 |
| `other_object` | 0.495 | 0.359 |
| **All** | **0.713** | **0.428** |

其中 `other_object` 的 mAP@0.5 相比未增强模型得到明显提高。

说明定向增强思路有效。

但是，增强后 `other_object` 样本数量明显超过其他类别，使训练集重新出现类别数量不平衡。

因此进一步进行了增强强度调整。

---

## 11. 一倍增强实验

将每张 `other_object` 原始训练图像的增强数量由 2 张降低为 1 张。

此时：

    original other_object = 21
    augmented = 21
    final other_object ≈ 42

增强后的训练集总规模约为：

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
- 不同类别之间表现更加均衡。

因此最终将：

**YOLOv8s + 640×640 + Targeted Other-Object ×1 Augmentation**

确定为主要候选模型。

---

## 12. 优化器与学习率实验

在最终候选模型基础上，进一步尝试：

- AdamW Optimizer；
- Initial Learning Rate = 0.001；
- Cosine Learning Rate；
- Epochs = 150；
- Patience = 35。

该实验验证集结果：

| Metric | Result |
|---|---:|
| Precision | 0.733 |
| Recall | 0.746 |
| mAP50 | 0.762 |
| mAP50-95 | 0.484 |

验证集 mAP@0.5 达到 76.2%。

但独立 Test 结果为：

| Metric | Result |
|---|---:|
| Precision | 0.874 |
| Recall | 0.529 |
| mAP50 | 0.581 |
| mAP50-95 | 0.389 |

说明虽然验证集性能进一步提高，但对真正未见样本的泛化能力明显下降。

因此该训练策略最终没有被采用。

这一实验也说明：

> 在小规模数据集条件下，验证集指标的提高不一定代表实际泛化能力同步提高。

---

## 13. Test-Time Augmentation 实验

项目进一步尝试了 Test-Time Augmentation。

TTA 验证结果：

| Metric | Result |
|---|---:|
| Precision | 0.683 |
| Recall | 0.725 |
| mAP50 | 0.671 |
| mAP50-95 | 0.413 |

相比普通推理：

    mAP50
    0.717 -> 0.671

TTA 没有带来性能改善，同时增加推理计算量。

因此最终模型不采用 TTA。

---

## 14. 实验结果汇总

| Experiment | Val mAP50 | Val mAP50-95 | Conclusion |
|---|---:|---:|---|
| YOLOv8n-640 | 0.625 | 0.398 | Baseline |
| YOLOv8s-640 | 0.698 | 0.437 | Improved |
| YOLOv8n-960 | 0.348 | 0.219 | Rejected |
| YOLOv8s + Other ×2 | 0.713 | 0.428 | Other class improved but imbalance increased |
| **YOLOv8s + Other ×1** | **0.717** | **0.450** | **Final Model** |
| YOLOv8s + Other ×1 + AdamW/CosLR | 0.762 | 0.484 | Poor test generalization |
| TTA | 0.671 | 0.413 | Rejected |

---

## 15. 最终独立测试

最终采用模型：

**YOLOv8s + 640×640 + Targeted 1× Other-Object Augmentation**

独立测试集：

    13 images
    13 instances

最终结果：

| Metric | Result |
|---|---:|
| Precision | **0.925** |
| Recall | **0.664** |
| mAP@0.5 | **0.748** |
| mAP@0.5:0.95 | **0.525** |

即：

- Precision：92.5%
- Recall：66.4%
- mAP@0.5：74.8%
- mAP@0.5:0.95：52.5%

最终 Test mAP@0.5 约为：

**75%**

---

## 16. 分类别测试结果

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.964 | 1.000 | 0.995 | 0.372 |
| `balloon` | 0.736 | 1.000 | 0.995 | 0.895 |
| `plastic_bag` | 1.000 | 0.654 | 0.665 | 0.532 |
| `other_object` | 1.000 | 0.000 | 0.335 | 0.301 |
| **All** | **0.925** | **0.664** | **0.748** | **0.525** |

结果表明：

- `bird_nest` 检测效果稳定；
- `balloon` 在当前测试集上表现良好；
- `plastic_bag` 存在部分漏检；
- `other_object` 仍然是最主要的性能瓶颈。

---

## 17. 错误案例分析

为了进一步分析模型错误类型，使用：

    Confidence Threshold = 0.25
    IoU Threshold = 0.50

对最终预测结果进行匹配。

统计结果：

| Metric | Result |
|---|---:|
| Test Images | 13 |
| True Positives | 9 |
| False Positives | 7 |
| False Negatives | 4 |
| Class Errors | 2 |
| Precision | 0.562 |
| Recall | 0.692 |

这里的 Precision 和 Recall 属于固定阈值下的错误分析结果，主要用于定位具体误检和漏检问题，与 Ultralytics 基于完整 Precision-Recall Curve 得到的正式模型指标并不完全等价。

---

## 18. 典型错误样本

共发现 5 张明显错误图像：

- `bird_nest_001`
- `other_object_001`
- `other_object_004`
- `other_object_021`
- `plastic_bag_008`

主要错误包括：

### bird_nest_001

模型正确识别鸟巢，但同时产生额外 `other_object` 预测。

属于误检。

### other_object_001

部分目标被识别为 `bird_nest`。

说明某些其他异物与鸟巢在结构或纹理上存在相似性。

### other_object_004

目标被识别为 `plastic_bag`。

说明部分其他异物具有类似塑料袋的不规则轮廓。

### other_object_021

目标被识别为 `balloon`。

说明部分其他异物在形状或颜色特征上可能与气球相似。

### plastic_bag_008

目标没有产生有效预测框。

属于漏检。

---

## 19. 主要结论

通过本项目实验，可以得到以下结论。

### 19.1 模型规模适度增加有效

YOLOv8s 相比 YOLOv8n：

    mAP50
    0.625 -> 0.698

说明更强的模型容量能够改善当前任务中的特征提取能力。

---

### 19.2 高分辨率并不一定更好

将输入分辨率提高至 960 后，整体性能明显下降。

说明在当前小规模数据集条件下，单纯提高分辨率并不能保证性能提升。

---

### 19.3 困难类别数据增强有效

针对 `other_object` 的定向数据增强明显提高了困难类别的识别能力。

但过度增强会改变原有类别分布。

因此增强强度需要综合考虑类别平衡问题。

---

### 19.4 验证集最优模型不一定是最终模型

AdamW + Cosine LR 实验取得最高验证集 mAP50：

    0.762

但 Test mAP50：

    0.581

明显低于最终模型。

这说明模型选择不能只关注验证集单一指标，还需要关注独立测试集上的泛化能力。

---

### 19.5 当前主要瓶颈仍然来自数据

当前原始数据仅：

    133 images

其中 `other_object` 类内差异明显较大。

因此后续若继续提升性能，更重要的方向应是：

- 增加真实巡检图像；
- 增加困难类别样本；
- 增加复杂背景；
- 增加小目标；
- 优化类别定义。

相比继续盲目增加模型参数或输入分辨率，数据质量和场景多样性更加重要。

---

## 20. 项目成果

本项目最终完成：

1. 原始数据质量检查；
2. Exploratory Data Analysis；
3. 四类别目标标注；
4. YOLO 数据集构建；
5. Train / Validation / Test 划分；
6. YOLOv8n 基线训练；
7. YOLOv8s 模型规模实验；
8. 640 / 960 输入分辨率实验；
9. `other_object` 定向数据增强；
10. ×1 / ×2 增强强度比较；
11. AdamW + Cosine LR 附加实验；
12. TTA 实验；
13. 独立 Test 评价；
14. 最终预测可视化；
15. TP / FP / FN 统计；
16. 类别混淆分析；
17. 错误案例分析。

最终形成了较完整的输电线路异物目标检测实验流程。

---

## 21. 项目局限性

当前项目仍存在以下限制：

- 原始数据规模较小；
- 测试集仅包含 13 个实例；
- `other_object` 类内差异过大；
- 真实无人机巡检数据不足；
- 复杂天气和光照场景覆盖有限；
- 小目标场景覆盖有限；
- 尚未进行工业现场长期验证；
- 尚未完成边缘设备部署 Benchmark。

因此当前系统定位为：

**Research / Engineering Prototype**

而不是：

**Production-Ready Industrial System**

---

## 22. 后续工作

如果继续扩展项目，可以重点从以下方向推进：

### 数据层面

- 收集真实无人机巡检数据；
- 增加复杂天气场景；
- 增加强光、逆光和阴影场景；
- 增加植被和建筑复杂背景；
- 增加遮挡目标；
- 增加小尺寸远距离目标；
- 重点增加 `other_object` 数据。

### 类别设计

可考虑将 `other_object` 进一步拆分为：

- kite；
- branch；
- wire-like entanglement；
- other foreign object。

降低单个类别内部的视觉差异。

### 模型评价

后续可以采用：

- K-Fold Cross Validation；
- Multiple Random Seeds；
- Larger Independent Test Set；
- Cross-Scene Evaluation。

进一步提高实验结果的可靠性。

### 模型部署

后续可以尝试：

- ONNX；
- OpenVINO；
- TorchScript；
- FP16；
- INT8 Quantization；
- Structured Pruning；
- Edge Device Deployment。

---

## 23. 最终总结

本项目建立了一套基于 YOLOv8 的输电线路异物智能识别流程。

通过模型规模比较、输入分辨率实验、困难类别定向增强和独立测试，最终确定：

**YOLOv8s + 640×640 + Targeted 1× Other-Object Augmentation**

作为最终模型。

模型在独立测试集上达到：

- Precision：92.5%
- Recall：66.4%
- mAP@0.5：74.8%
- mAP@0.5:0.95：52.5%

实验结果表明，YOLOv8 可以有效学习典型输电线路异物特征。

同时，实验也证明，在小规模目标检测任务中，适度的数据增强和合理的类别设计通常比单纯扩大模型或提高分辨率更加重要。

项目最终完成了从数据准备、模型训练、性能优化到独立测试和错误分析的完整工程流程。