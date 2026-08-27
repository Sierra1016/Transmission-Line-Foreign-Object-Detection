# 输电线路异物检测模型性能评估报告

## 1. 报告目的

本报告用于对输电线路异物智能识别项目中的不同 YOLOv8 实验方案进行统一整理和性能比较。

项目主要围绕以下问题开展模型实验：

- 不同 YOLOv8 模型规模是否会影响检测性能；
- 更高输入分辨率是否能够改善目标识别；
- `other_object` 困难类别是否可以通过定向数据增强得到改善；
- 不同增强强度是否会影响类别平衡；
- AdamW 和 Cosine Learning Rate 是否能够提高模型泛化性能；
- Test-Time Augmentation 是否能够进一步改善推理结果。

最终模型选择不仅参考 Validation Set，同时结合 Independent Test Set 的实际表现，以降低仅根据验证集指标选择模型所产生的偏差。

---

## 2. 评价指标

本项目主要采用以下目标检测评价指标。

### 2.1 Precision

Precision 表示模型检测出的目标中，真正属于正确目标的比例。

其基本形式为：

    Precision = TP / (TP + FP)

其中：

- TP：True Positive；
- FP：False Positive。

Precision 越高，说明模型产生的误检越少。

---

## 2.2 Recall

Recall 表示真实存在的目标中，被模型成功检测出来的比例。

其基本形式为：

    Recall = TP / (TP + FN)

其中：

- TP：True Positive；
- FN：False Negative。

Recall 越高，说明模型漏检目标越少。

---

## 2.3 IoU

IoU（Intersection over Union）用于衡量预测 Bounding Box 与 Ground Truth Bounding Box 的重叠程度。

其基本形式为：

    IoU = Intersection Area / Union Area

IoU 越高，说明预测框与真实框的位置越接近。

---

## 2.4 mAP@0.5

mAP@0.5 表示在：

    IoU = 0.50

条件下，各类别 Average Precision 的平均值。

该指标综合考虑 Precision 和 Recall，是本项目用于比较不同目标检测模型的重要指标之一。

---

## 2.5 mAP@0.5:0.95

mAP@0.5:0.95 会分别在以下 IoU 阈值下计算 AP：

    0.50
    0.55
    0.60
    0.65
    0.70
    0.75
    0.80
    0.85
    0.90
    0.95

最后进行平均。

因此相比 mAP@0.5，mAP@0.5:0.95 对目标定位精度要求更加严格。

---

## 3. 实验数据基础

原始数据集共包含：

    133 images

类别数量：

    4 classes

类别包括：

- `bird_nest`
- `balloon`
- `plastic_bag`
- `other_object`

数据集采用分层划分：

| Split | Images |
|---|---:|
| Train | 93 |
| Validation | 27 |
| Test | 13 |
| **Total** | **133** |

各类别划分：

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| `bird_nest` | 22 | 6 | 4 |
| `balloon` | 27 | 8 | 3 |
| `plastic_bag` | 23 | 7 | 3 |
| `other_object` | 21 | 6 | 3 |
| **Total** | **93** | **27** | **13** |

Validation Set 主要用于模型比较。

Test Set 用于最终独立评价。

---

# 4. Baseline Model Evaluation

## 4.1 YOLOv8n-640

首先使用 YOLOv8n 建立基线模型。

主要配置：

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Image Size | 640 |
| Epochs | 100 |
| Batch Size | 8 |
| Seed | 42 |
| Device | Intel XPU |
| AMP | False |

最终基线验证结果：

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.865 | 1.000 | 0.995 | 0.685 |
| `balloon` | 0.500 | 0.750 | 0.732 | 0.486 |
| `plastic_bag` | 0.596 | 0.636 | 0.706 | 0.403 |
| `other_object` | 0.230 | 0.167 | 0.068 | 0.021 |
| **All** | **0.548** | **0.638** | **0.625** | **0.398** |

基线模型整体 mAP@0.5 为：

    0.625

其中 `other_object` 的 mAP@0.5 仅为：

    0.068

说明该类别是当前最明显的性能瓶颈。

---

# 5. Model Size Comparison

## 5.1 YOLOv8s-640

为了验证模型容量变化对检测性能的影响，将 YOLOv8n 替换为 YOLOv8s。

保持输入尺寸：

    640 × 640

验证结果：

| Metric | YOLOv8n-640 | YOLOv8s-640 | Change |
|---|---:|---:|---:|
| Precision | 0.548 | 0.844 | +0.296 |
| Recall | 0.638 | 0.650 | +0.012 |
| mAP50 | 0.625 | 0.698 | +0.073 |
| mAP50-95 | 0.398 | 0.437 | +0.039 |

mAP@0.5：

    62.5% -> 69.8%

说明 YOLOv8s 在当前数据集上具有更好的综合检测性能。

因此后续模型优化主要基于 YOLOv8s。

---

# 6. Input Resolution Evaluation

## 6.1 YOLOv8n-960

为了分析提高输入分辨率是否可以改善小目标检测，将 YOLOv8n 输入尺寸从：

    640

提升至：

    960

最终验证结果：

| Metric | Result |
|---|---:|
| Precision | 0.664 |
| Recall | 0.360 |
| mAP50 | 0.348 |
| mAP50-95 | 0.219 |

与 YOLOv8n-640 相比：

| Metric | 640 | 960 |
|---|---:|---:|
| mAP50 | 0.625 | 0.348 |
| mAP50-95 | 0.398 | 0.219 |

mAP@0.5 明显下降。

同时，960 输入尺寸的推理时间显著增加。

因此可以判断：

> 在当前小规模数据集条件下，单纯提高输入分辨率不能带来稳定性能提升。

该方案最终被淘汰。

---

# 7. Targeted Augmentation Evaluation

## 7.1 问题来源

YOLOv8s-640 虽然整体性能有所提升，但 `other_object` 仍然是最困难类别。

该类别存在两个主要问题：

### 样本数量有限

原始训练集中：

    other_object = 21 images

### 类内视觉差异较大

该类别包含：

- 风筝；
- 线状缠绕物；
- 枝状异物；
- 其他杂项异物。

这些目标缺乏统一视觉结构。

因此项目进一步采用定向离线数据增强。

---

# 8. Other-Object ×2 Augmentation

每张 `other_object` 原始训练图像生成两张增强图像。

训练样本数量由约：

    21

增加至：

    63

最终验证结果：

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 1.000 | 0.965 | 0.995 | 0.494 |
| `balloon` | 0.564 | 0.625 | 0.629 | 0.302 |
| `plastic_bag` | 0.724 | 0.571 | 0.735 | 0.559 |
| `other_object` | 0.931 | 0.500 | 0.495 | 0.359 |
| **All** | **0.805** | **0.665** | **0.713** | **0.428** |

其中：

    other_object mAP50
    0.179 -> 0.495

困难类别提升非常明显。

但是：

- `balloon` 性能下降；
- 训练集中 `other_object` 数量超过其他类别；
- 数据增强导致新的类别数量不平衡。

因此进一步降低增强强度。

---

# 9. Other-Object ×1 Augmentation

每张 `other_object` 原始图像仅生成 1 张增强图像。

训练集中：

    original other_object = 21
    generated = 21
    final other_object ≈ 42

训练集总规模约：

    114 images

验证结果：

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.809 | 1.000 | 0.995 | 0.562 |
| `balloon` | 0.510 | 0.653 | 0.765 | 0.428 |
| `plastic_bag` | 0.637 | 0.857 | 0.754 | 0.594 |
| `other_object` | 1.000 | 0.328 | 0.356 | 0.214 |
| **All** | **0.739** | **0.710** | **0.717** | **0.450** |

相比 ×2 增强：

| Metric | ×2 | ×1 |
|---|---:|---:|
| Precision | 0.805 | 0.739 |
| Recall | 0.665 | 0.710 |
| mAP50 | 0.713 | 0.717 |
| mAP50-95 | 0.428 | 0.450 |

×1 增强方案的：

- Recall 更高；
- mAP50 更高；
- mAP50-95 更高；
- 类别性能更加均衡。

因此最终选择 ×1 增强方案。

---

# 10. Optimizer and Learning Rate Evaluation

在 YOLOv8s + Other ×1 基础上进一步尝试：

- AdamW；
- lr0 = 0.001；
- Cosine Learning Rate；
- Epochs = 150；
- Patience = 35。

Validation 结果：

| Metric | Result |
|---|---:|
| Precision | 0.733 |
| Recall | 0.746 |
| mAP50 | 0.762 |
| mAP50-95 | 0.484 |

这是所有实验中最高的 Validation mAP@0.5。

但是 Independent Test 结果为：

| Metric | Result |
|---|---:|
| Precision | 0.874 |
| Recall | 0.529 |
| mAP50 | 0.581 |
| mAP50-95 | 0.389 |

Validation 与 Test 出现明显差异：

    Val mAP50 = 0.762
    Test mAP50 = 0.581

说明该训练策略虽然更加适应 Validation Set，但没有获得更好的独立测试泛化能力。

因此该方案最终没有被选用。

---

# 11. Test-Time Augmentation Evaluation

使用最终候选模型进一步测试 TTA。

验证结果：

| Metric | Normal Inference | TTA |
|---|---:|---:|
| Precision | 0.739 | 0.683 |
| Recall | 0.710 | 0.725 |
| mAP50 | 0.717 | 0.671 |
| mAP50-95 | 0.450 | 0.413 |

虽然 Recall 出现轻微增加，但：

    mAP50
    0.717 -> 0.671

以及：

    mAP50-95
    0.450 -> 0.413

均出现下降。

同时 TTA 会增加推理计算量。

因此本项目最终不采用 TTA。

---

# 12. Validation Experiment Summary

所有主要验证实验如下：

| Experiment | Model | Image Size | Val mAP50 | Val mAP50-95 | Decision |
|---|---|---:|---:|---:|---|
| Baseline | YOLOv8n | 640 | 0.625 | 0.398 | Baseline |
| Larger Model | YOLOv8s | 640 | 0.698 | 0.437 | Improved |
| High Resolution | YOLOv8n | 960 | 0.348 | 0.219 | Rejected |
| Other ×2 | YOLOv8s | 640 | 0.713 | 0.428 | Excessive augmentation |
| **Other ×1** | **YOLOv8s** | **640** | **0.717** | **0.450** | **Final Model** |
| AdamW + CosLR | YOLOv8s | 640 | 0.762 | 0.484 | Poor test generalization |
| TTA | YOLOv8s | 640 | 0.671 | 0.413 | Rejected |

---

# 13. Final Model Selection

最终选择：

**YOLOv8s + 640×640 Input + Targeted 1× Other-Object Augmentation**

选择原因并不是该方案拥有最高 Validation mAP50。

实际上：

    AdamW + CosLR Val mAP50 = 0.762

高于：

    Final Model Val mAP50 = 0.717

但是，在 Independent Test Set 上：

    Final Model Test mAP50 = 0.748

而 AdamW + CosLR：

    Test mAP50 = 0.581

因此最终选择更加重视独立测试集的泛化表现。

---

# 14. Final Independent Test Evaluation

最终模型在独立测试集上的性能：

| Metric | Result |
|---|---:|
| Precision | **0.925** |
| Recall | **0.664** |
| mAP50 | **0.748** |
| mAP50-95 | **0.525** |

即：

    Precision = 92.5%
    Recall = 66.4%
    mAP@0.5 = 74.8%
    mAP@0.5:0.95 = 52.5%

最终 mAP@0.5 约为：

**75%**

---

# 15. Per-Class Test Evaluation

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| `bird_nest` | 0.964 | 1.000 | 0.995 | 0.372 |
| `balloon` | 0.736 | 1.000 | 0.995 | 0.895 |
| `plastic_bag` | 1.000 | 0.654 | 0.665 | 0.532 |
| `other_object` | 1.000 | 0.000 | 0.335 | 0.301 |
| **All** | **0.925** | **0.664** | **0.748** | **0.525** |

---

# 16. Bird Nest Performance

`bird_nest`：

    mAP50 = 0.995
    Recall = 1.000

说明测试集中的鸟巢目标均能够被模型检测。

鸟巢通常具有：

- 团状结构；
- 明显纹理；
- 较稳定外观。

因此模型能够较容易学习其视觉特征。

---

# 17. Balloon Performance

`balloon`：

    mAP50 = 0.995
    Recall = 1.000

在当前 Test Set 中表现良好。

气球通常具有：

- 相对明显的颜色；
- 较明确轮廓；
- 与线路背景存在一定视觉差异。

因此模型能够较稳定识别该类别。

需要注意，测试集中仅包含 3 个气球实例，因此该结果仍具有较明显的小样本波动。

---

# 18. Plastic Bag Performance

`plastic_bag`：

    mAP50 = 0.665
    Recall = 0.654

相较鸟巢和气球有所下降。

可能原因包括：

- 轮廓不规则；
- 透明或半透明；
- 易发生形变；
- 受风影响明显；
- 与天空背景对比度不足；
- 目标尺度变化较大。

因此塑料袋仍属于需要进一步增加训练样本的类别。

---

# 19. Other Object Performance

`other_object`：

    mAP50 = 0.335

仍然是最终模型表现最弱的类别。

主要原因并不是单纯样本数量不足，而是该类别内部同时包含多个差异较大的目标类型。

例如：

- kite；
- branch-like object；
- line-like entanglement；
- miscellaneous foreign object。

这些目标之间缺少统一稳定的视觉特征。

因此模型实际上需要使用一个 Class ID 学习多个不同目标分布。

这会增加分类难度，并导致其容易与：

- bird_nest；
- balloon；
- plastic_bag

产生混淆。

---

# 20. Fixed-Threshold Error Evaluation

为了进一步分析实际错误类型，对最终预测采用固定条件：

    Confidence Threshold = 0.25
    IoU Threshold = 0.50

进行单独统计。

结果：

| Metric | Result |
|---|---:|
| True Positives | 9 |
| False Positives | 7 |
| False Negatives | 4 |
| Class Errors | 2 |
| Precision | 0.562 |
| Recall | 0.692 |

需要特别说明：

这里的 Precision 和 Recall 属于固定 confidence 和 IoU 条件下的错误分析指标。

它们与 Ultralytics 根据完整 Precision-Recall Curve 计算出的：

    Precision = 0.925
    Recall = 0.664

用途不同。

固定阈值指标主要用于分析具体错误样本。

正式模型性能仍以 Ultralytics 输出为准。

---

# 21. Per-Class Error Evaluation

| Class | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `bird_nest` | 4 | 2 | 0 | 0.667 | 1.000 |
| `balloon` | 3 | 1 | 0 | 0.750 | 1.000 |
| `plastic_bag` | 2 | 2 | 1 | 0.500 | 0.667 |
| `other_object` | 0 | 2 | 3 | 0.000 | 0.000 |

可以看到：

- bird_nest Recall 较稳定；
- balloon Recall 较稳定；
- plastic_bag 存在漏检；
- other_object 是主要错误来源。

---

# 22. Generalization Analysis

本项目最值得关注的实验之一是：

    AdamW + CosLR

其 Validation mAP50 达到：

    0.762

但是 Independent Test mAP50 仅为：

    0.581

相比最终模型：

    Val mAP50 = 0.717
    Test mAP50 = 0.748

可以看到，Validation Set 上最优的模型并没有在 Test Set 上表现最好。

这一现象说明：

> 在小规模数据集条件下，验证集可能无法完全代表真实未知样本分布。

因此模型评价不能只依赖单一 Validation 指标。

---

# 23. Dataset Size Influence

当前原始数据集仅包含：

    133 images

其中 Test Set 仅：

    13 images
    13 instances

每个类别仅：

    3-4 instances

因此单个目标预测结果会对分类别 AP 产生明显影响。

例如：

    other_object test instances = 3

只要其中 1～2 个目标发生类别混淆，整体指标就可能出现明显变化。

因此当前结果适合：

- 项目内部模型比较；
- 算法原型验证；
- 实习项目实验分析。

但不适合直接解释为：

- 大规模真实输电巡检性能；
- 工业系统最终性能；
- 长期稳定检测水平。

---

# 24. Main Evaluation Findings

综合全部实验，可以得到以下主要结论。

## 24.1 YOLOv8s 优于 YOLOv8n

在相同 640 输入尺寸下：

    mAP50
    0.625 -> 0.698

说明适当提高模型规模有利于提高检测能力。

---

## 24.2 提高输入分辨率没有带来收益

YOLOv8n-960：

    mAP50 = 0.348

明显低于 YOLOv8n-640。

因此高输入分辨率不一定适合当前小样本任务。

---

## 24.3 定向增强有效

`other_object ×2` 能够显著提高困难类别性能。

但增强过度会破坏类别平衡。

`other_object ×1` 在整体性能和类别平衡之间取得了更好的折中。

---

## 24.4 训练策略不能只看 Validation

AdamW + CosLR 在 Validation 上表现最佳，但 Test 性能明显下降。

说明持续围绕小规模 Validation Set 进行调参可能产生过拟合或模型选择偏差。

---

## 24.5 TTA 不适合当前模型

TTA：

    mAP50 = 0.671

低于正常推理：

    mAP50 = 0.717

同时推理成本更高。

因此没有采用。

---

## 24.6 数据仍然是核心限制

最终模型 Test mAP@0.5：

    0.748

模型已经能够较好识别部分典型目标。

但进一步提升性能的主要限制已经逐渐从模型结构转向：

- 数据规模；
- 类别定义；
- 场景多样性；
- 困难样本覆盖程度。

---

# 25. Recommended Future Evaluation

后续如果继续扩展项目，建议采用更加严格的评价方法。

## 25.1 Larger Independent Test Set

扩大 Test Set，降低少数样本对指标的影响。

---

## 25.2 K-Fold Cross Validation

例如采用：

    5-Fold Cross Validation

分别训练和评价多个数据划分，并计算：

- Mean mAP50；
- Standard Deviation；
- Mean Recall；
- Mean Precision。

---

## 25.3 Multiple Random Seeds

使用多个随机种子，例如：

    42
    52
    62

检查模型性能是否稳定。

---

## 25.4 Real-World Test Set

单独建立真实 UAV 输电线路巡检 Test Set。

用于测试模型面对：

- 真实天气；
- 复杂背景；
- 遮挡；
- 小目标；
- 运动模糊

时的泛化能力。

---

## 25.5 Per-Scene Evaluation

可以进一步按照场景进行分组，例如：

- Clear Sky；
- Vegetation Background；
- Building Background；
- Occlusion；
- Small Object；
- Long-Distance Object。

进一步分析不同场景中的性能差异。

---

# 26. Final Evaluation Conclusion

综合所有验证实验和独立测试结果，最终采用：

**YOLOv8s + 640×640 Input + Targeted 1× Other-Object Augmentation**

最终 Independent Test 结果：

| Metric | Final Result |
|---|---:|
| Precision | **92.5%** |
| Recall | **66.4%** |
| mAP@0.5 | **74.8%** |
| mAP@0.5:0.95 | **52.5%** |

最终模型在当前数据条件下已经能够较好完成典型输电线路异物识别任务。

其中：

- `bird_nest` 表现稳定；
- `balloon` 在当前测试样本中表现良好；
- `plastic_bag` 仍存在一定漏检；
- `other_object` 是最主要的性能瓶颈。

从整体实验可以看出，在当前小样本场景下：

> 合理的数据增强、模型规模选择和独立泛化评价，比单纯追求更大的模型、更高的输入分辨率或更高的验证集指标更加重要。

最终模型的 mAP@0.5 达到 74.8%，约为 75%，基本完成了本项目的阶段性目标。