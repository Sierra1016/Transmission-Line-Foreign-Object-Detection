# Transmission-Line-Foreign-Object-Detection

基于 YOLOv8 的输电线路异物智能识别项目。

本项目面向输电线路巡检场景，通过计算机视觉与目标检测技术识别输电线路附近可能影响设备安全运行的异物，并完成数据分析、模型训练、性能评估、模型优化及检测 Demo 开发。

## 1. Detection Classes

当前项目采用四分类体系：

- 鸟巢（Bird Nest）
- 气球（Balloon）
- 塑料袋（Plastic Bag）
- 其他异物（Other Foreign Object）

其中，“其他异物”用于表示无法归入前三类的线路异物，包括少量风筝、线状缠绕物等目标。

## 2. Dataset Overview

当前原始数据集共包含 133 张图像，划分为 4 个类别。

| Class | Images |
|---|---:|
| Bird Nest | 32 |
| Balloon | 38 |
| Plastic Bag | 33 |
| Other Foreign Object | 30 |
| **Total** | **133** |

数据集基本信息如下：

| Item | Result |
|---|---:|
| Total Images | 133 |
| Number of Classes | 4 |
| Image Resolution | 1408 × 768 |
| Corrupted Images | 0 |
| Exact Duplicate Groups | 0 |
| YOLO Bounding Box Labels | 0 |

最大类别为气球，共 38 张；最小类别为其他异物，共 30 张。

最大类别与最小类别的样本数量比约为：

**38 / 30 = 1.267**

因此，当前四个类别在图像数量上整体较为均衡，不存在明显的类别数量失衡问题。

## 3. Data Quality Analysis

Week 1 已完成自动化数据质量检查和探索性数据分析（EDA）。

主要结果包括：

- 数据集图像文件完整；
- 未发现损坏图像；
- 未发现完全重复图像；
- 所有图像分辨率均为 1408 × 768；
- 四个类别数量整体较为均衡；
- 塑料袋类别存在部分小目标、遮挡和形态不规则问题；
- “其他异物”类别具有较大的类内视觉差异；
- 当前数据尚未包含 YOLO Bounding Box 标注。

因此，正式进行 YOLOv8 训练前仍需完成目标框标注以及 YOLO 数据集格式整理。

## 4. Baseline Model

项目初始 Baseline 模型采用 YOLOv8n。

主要配置计划如下：

| Parameter | Setting |
|---|---|
| Model | YOLOv8n |
| Pretrained Weight | yolov8n.pt |
| Task | Object Detection |
| Image Size | 640 |
| Epochs | 100 |
| Batch Size | 8 |
| Device | xpu:0 |
| Patience | 20 |
| Random Seed | 42 |

选择 YOLOv8n 作为 Baseline 的主要原因包括：

- 当前数据集规模较小；
- YOLOv8n 模型参数量较低；
- 本地训练资源有限；
- 便于建立稳定且可重复的基准结果；
- 后续可与 YOLOv8s 以及更高输入分辨率实验进行控制变量比较。

## 5. Evaluation Metrics

模型主要采用以下指标进行评价：

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95
- Per-Class AP
- Inference Speed

项目主要性能目标为：

**mAP@0.5 ≥ 0.75**

除整体检测性能外，后续还将重点分析：

- 各类别 AP；
- False Positive；
- False Negative；
- 小目标检测；
- 遮挡目标检测；
- 类别混淆情况。

## 6. Project Structure

项目采用模块化目录结构：

- `configs/`：模型及数据集配置文件；
- `data/raw/`：未经修改的原始数据；
- `data/interim/`：数据清洗、类别审查和格式转换产生的中间数据；
- `data/processed/`：最终用于 YOLO 训练的数据集；
- `docs/`：项目文档和分析报告；
- `models/`：训练得到的模型权重；
- `notebooks/`：探索性分析及实验 Notebook；
- `results/`：按实习阶段保存实验结果；
- `src/`：数据处理、训练、评估及推理代码。

详细目录说明见：

`docs/project_structure.md`

## 7. Development Environment

当前开发环境：

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Python | 3.10.20 |
| PyTorch | 2.10.0+xpu |
| Ultralytics | 8.4.120 |
| GPU | Intel Arc B370 GPU |
| GPU Backend | Intel XPU |
| IDE | PyCharm |
| Version Control | Git |

PyTorch 已成功识别 Intel Arc B370 GPU，并完成 XPU Tensor、Conv2d 以及 YOLOv8n 推理测试。

详细环境配置见：

`docs/environment_setup.md`

## 8. Week 1 Progress

Week 1 已完成：

- [x] Python 与 Conda 环境配置
- [x] Intel Arc GPU 驱动配置
- [x] PyTorch XPU 环境验证
- [x] YOLOv8 XPU 推理验证
- [x] 原始数据集质量审查
- [x] 图像数量与类别分布分析
- [x] 图像分辨率分析
- [x] 损坏图像检查
- [x] 重复图像检查
- [x] 随机样本可视化
- [x] 类别视觉特征审查
- [x] 四分类体系确认
- [x] YOLOv8 Baseline 模型选型
- [x] 模型评估指标设计
- [x] 项目目录结构设计

## 9. Week 2 Plan

Week 2 计划完成：

- [ ] Bounding Box 标注
- [ ] YOLO 标签格式检查
- [ ] 数据集格式整理
- [ ] Train / Validation / Test 数据划分
- [ ] `dataset.yaml` 配置
- [ ] YOLOv8n Baseline Smoke Training
- [ ] YOLOv8n Baseline 正式训练
- [ ] Baseline 性能记录

## 10. Week 3 Plan

Week 3 计划完成：

- [ ] YOLOv8n 与 YOLOv8s 对比
- [ ] 输入分辨率实验
- [ ] 数据增强实验
- [ ] 超参数优化
- [ ] False Positive 分析
- [ ] False Negative 分析
- [ ] 各类别性能对比
- [ ] 最优模型确定

## 11. Week 4 Plan

Week 4 计划完成：

- [ ] 最终模型测试
- [ ] Precision / Recall / mAP 评估
- [ ] Per-Class AP 分析
- [ ] 推理速度测试
- [ ] 检测结果可视化
- [ ] Inference Demo
- [ ] README 更新
- [ ] 最终项目总结