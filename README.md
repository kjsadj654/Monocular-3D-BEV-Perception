# Monocular 3D Object Detection & BEV Space Perception Pipeline

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CUDA-green.svg)](https://onnxruntime.ai/)

面向车载前视视觉感知的轻量级单目 3D 目标检测与鸟瞰图 (BEV) 空间定位系统。基于相机几何标定与多任务解耦头设计，直接从单目 RGB 图像恢复目标三维空间物理属性 $(x, y, z, h, w, l, yaw)$，并打通 ONNX Runtime (CUDA) 高吞吐部署链路。

## 📸 效果展示 (Demo Result)

![Demo Result](assets/demo_result.jpg)
> **左图**：前视 2D 像素平面 3D 边界立体框渲染  
> **右图**：自车俯视鸟瞰图 (BEV) 空间位置与测距（10m ~ 40m 距离标尺）

## ⚡ 性能基准 (Benchmark)

在标准车载输入分辨率 $(1 \times 3 \times 384 \times 1280)$ 下，使用 NVIDIA Tesla T4 GPU 进行 100 轮预热与推理测试：

| 推理后端 (Inference Engine) | 单帧端到端耗时 (Latency) | 吞吐量 (Throughput) |
| :--- | :---: | :---: |
| **PyTorch (Native FP32)** | 7.67 ms | 130.4 FPS |
| **ONNX Runtime (CUDA Provider)** | **9.24 ms** | **108.2 FPS** |

## 🛠️ 系统架构与核心特性

1. **多任务解耦感知网络**：基于 ResNet-18 主干，构建 2D 关键点热图、深度偏移、3D 物理长宽高及朝向角四个轻量回归分支。
2. **标定参数逆投影**：严格按照 KITTI 相机投影矩阵 $P_2$ 进行几何坐标变换，消除图像尺度不确定性。
3. **计算图优化与工程落地**：支持 PyTorch 计算图常量折叠与动态 Batch 导出，显式预加载 CUDA 底层共享库以确保 GPU 极致加速。

## 🚀 快速上手 (Quick Start)

```bash
# 1. 克隆仓库
git clone [https://github.com/](https://github.com/)<your_username>/Monocular-3D-BEV-Perception.git
cd Monocular-3D-BEV-Perception

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行 Demo
python demo.py
```
