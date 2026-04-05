# 无人机自主避障与视觉识别系统 (仿真版)

本项目是一个基于 AirSim 仿真环境和深度学习的无人机自主飞行控制系统。它集成了 YOLOv8 视觉识别、PID 飞行控制以及基于语义的避障逻辑，实现了无人机在仿真环境中的智能感知与安全飞行。

## ✨ 主要功能

* **视觉感知**: 集成 YOLOv8 目标检测模型，实时识别环境中的物体（如人、车等）。
* **自主避障**: 基于语义分割和深度信息的避障算法，能够自动规避障碍物。
* **飞行控制**: 使用 PID 控制器实现平滑的飞行姿态调整和路径跟踪。
* **状态机管理**: 包含起飞、巡航、避障、降落等完整的飞行状态管理。
* **全手动/自动切换**: 支持手动接管控制与自动巡航模式的无缝切换。

## 📁 项目结构

```
STRP/
├── src/
│   ├── control/            # 控制核心逻辑
│   │   ├── semantic_avoidance.py  # [核心入口] 主智能体逻辑，包含状态机与避障决策
│   │   ├── pid_controller.py      # PID 控制器实现
│   │   ├── input_handler.py       # 键盘输入处理
│   │   └── states.py              # 飞行状态定义
│   ├── vision/             # 视觉处理模块
│   │   ├── perception.py          # 感知模块封装 (调用 YOLO)
│   │   ├── object_detection.py    # YOLO 检测具体实现
│   │   └── vision_stream.py       # 视频流处理
│   ├── simulation/         # 仿真接口
│   │   ├── airsim_client.py       # AirSim 客户端常用操作封装
│   │   └── flight_controller.py   # 无人机飞行指令封装
│   ├── config.py           # 全局配置文件 (速度、PID参数、模型路径等)
│   └── main.py             # 简单的连接与起降测试脚本
├── models/                 # 存放 YOLO 模型权重 (如 yolov8n.pt)
├── datasets/               # 数据集存放目录
├── docs/                   # 项目文档
├── requirements.txt        # Python 依赖清单
└── README.md               # 项目说明文档
```

## 🛠️ 环境搭建与安装

### 1. 硬件要求

* **GPU**: NVIDIA 显卡 (建议显存 6GB+)，用于流畅运行 AirSim 和 YOLO 模型。
* **CPU**: 多核处理器 (推荐 i7 或更高)。
* **RAM**: 16GB 或更高。

### 2. 软件依赖

* **操作系统**: Windows 10/11 (推荐) 或 Linux。
* **Python**: Python 3.8 - 3.10。
* **AirSim**: Microsoft AirSim 仿真器 (需下载编译好的二进制环境)。

### 3. 安装步骤

1. **克隆项目**

    ```bash
    git clone <repository_url>
    cd STRP
    ```

2. **安装 Python 依赖**
    建议使用虚拟环境 (Conda 或 venv)。

    ```bash
    pip install -r requirements.txt
    ```

    *注意: 如果使用 CUDA 加速，请确保安装了对应 CUDA 版本的 PyTorch。*

3. **准备 AirSim 环境**
    * 下载 AirSim 的测试环境 (例如 `Blocks` 或 `LandscapeMountains`)。
    * 解压并运行环境的可执行文件 (如 `Blocks.exe`)。
    * 在弹窗中选择 "Yes" (若询问是否作为 Car 仿真，请选择 **No** 以使用 Multirotor 模式)。

## 🚀 运行指南

确保 AirSim 仿真环境正在运行，然后在项目根目录下执行：

### 启动主智能体 (推荐)

这是包含完整避障与视觉功能的程序。

```bash
python src/control/semantic_avoidance.py
```

### 运行基础测试

仅测试无人机连接与起降功能。

```bash
python src/main.py
```

## 🎮 操作说明

在 `semantic_avoidance.py` 运行时：

* 系统会自动尝试连接并起飞。
* 默认进入 **巡航模式**，无人机将向前飞行并自动避障。
* 在 OpenCV 显示的窗口中，你可以看到实时的视觉识别结果和当前飞行状态。
* 按 `Ctrl+C` 在终端中可强制停止程序并尝试安全降落。

## ⚙️ 配置调整

你可以在 `src/config.py` 中修改系统参数，例如：

* `CRUISE_SPEED`: 巡航速度
* `SAFE_DISTANCE`: 避障安全距离
* `PID_KP`, `PID_KI`, `PID_KD`: 飞行控制 PID 参数
* `MODEL_PATH`: YOLO 模型路径

## 📝 开发日志

* **2026-03-05**: 优化项目结构，移除冗余测试文件，更新文档。
