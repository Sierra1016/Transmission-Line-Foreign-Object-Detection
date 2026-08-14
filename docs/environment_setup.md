# Development Environment

## 1. Operating System

- Windows 11
- 64-bit operating system

## 2. Python Environment

- Python: 3.10.20
- Environment management: Conda
- Conda environment name: `power-yolo`

The Python interpreter used by the project is:

`D:\Anaconda\envs\power-yolo\python.exe`

## 3. Hardware

- CPU: Intel Core Ultra 5 338H
- GPU: Intel Arc B370 GPU
- RAM: approximately 32 GB

## 4. Intel GPU Driver

The Intel graphics driver was updated during environment configuration.

Current driver version:

`32.0.101.8864`

## 5. Deep Learning Environment

The main deep-learning packages are:

- PyTorch: 2.10.0+xpu
- Torchvision: 0.25.0+xpu
- Torchaudio: 2.10.0+xpu
- Ultralytics: 8.4.120
- GPU acceleration backend: Intel XPU

## 6. Intel XPU Verification

PyTorch successfully detected the Intel GPU.

Verification results:

- `torch.xpu.is_available() = True`
- `torch.xpu.device_count() = 1`
- XPU device: `Intel(R) Arc(TM) B370 GPU`

Basic matrix multiplication and Conv2d operations were successfully executed on `xpu:0`.

## 7. YOLOv8 XPU Verification

A pretrained YOLOv8n model was tested using Intel XPU acceleration.

Test configuration:

- Model: `yolov8n.pt`
- Device: `xpu:0`
- Image size: `320`

The pretrained model successfully completed object detection on the Ultralytics test image.

This confirmed that the following local inference pipeline was functional:

Intel Arc B370 → PyTorch XPU → Ultralytics YOLOv8 → Object Detection

## 8. Development Tools

- PyCharm
- Git 2.55.0
- Conda
- Python 3.10
- Ultralytics YOLOv8

PyCharm is used as the primary development environment for this project.