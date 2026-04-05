# Autonomous Drone Obstacle Avoidance and Visual Perception System (Simulation)

This project is an autonomous drone flight control system based on the AirSim simulation environment and deep learning. It integrates YOLOv8 visual perception, PID flight control, and semantic-based obstacle avoidance logic to achieve intelligent perception and safe flight of drones within a simulated environment.

## ✨ Key Features

* **Visual Perception**: Integrates the YOLOv8 object detection model to recognize objects in the environment in real-time (e.g., people, vehicles).
* **Autonomous Obstacle Avoidance**: Utilizes semantic segmentation and depth information-based avoidance algorithms to automatically navigate around obstacles.
* **Flight Control**: Implements smooth flight attitude adjustments and path tracking using a PID controller.
* **State Machine Management**: Includes comprehensive flight state management such as takeoff, cruising, obstacle avoidance, and landing.
* **Manual/Auto Switch**: Supports seamless switching between manual override control and automatic cruise modes.

## 📁 Project Structure

```
STRP/
├── src/
│   ├── control/            # Core control logic
│   │   ├── semantic_avoidance.py  # [Main Entry] Main agent logic, including state machine & avoidance
│   │   ├── pid_controller.py      # PID controller implementation
│   │   ├── input_handler.py       # Keyboard input handling
│   │   └── states.py              # Flight state definitions
│   ├── vision/             # Visual processing modules
│   │   ├── perception.py          # Perception module wrapper (calls YOLO)
│   │   ├── object_detection.py    # YOLO detection implementation
│   │   └── vision_stream.py       # Video stream processing
│   ├── simulation/         # Simulation interfaces
│   │   ├── airsim_client.py       # AirSim client common operations wrapper
│   │   └── flight_controller.py   # Drone flight command wrapper
│   ├── config.py           # Global configuration (speed, PID params, model paths, etc.)
│   └── main.py             # Simple connection and takeoff/landing test script
├── models/                 # YOLO model weights storage (e.g., yolov8n.pt)
├── datasets/               # Dataset storage directory
├── docs/                   # Project documentation
├── requirements.txt        # Python dependency lists
├── README.md               # Chinese Project documentation
└── README_EN.md            # English Project documentation
```

## 🛠️ Environment Setup & Installation

### 1. Hardware Requirements

* **GPU**: NVIDIA Graphics Card (6GB+ VRAM recommended), for running AirSim and YOLO models smoothly.
* **CPU**: Multi-core processor (i7 or higher recommended).
* **RAM**: 16GB or higher.

### 2. Software Dependencies

* **OS**: Windows 10/11 (Recommended) or Linux.
* **Python**: Python 3.8 - 3.10.
* **AirSim**: Microsoft AirSim simulator (requires downloading pre-compiled binary environments).

### 3. Installation Steps

1. **Clone the repository**

    ```bash
    git clone <repository_url>
    cd STRP
    ```

2. **Install Python dependencies**
    It is recommended to use a virtual environment (Conda or venv).

    ```bash
    pip install -r requirements.txt
    ```

    *Note: If using CUDA acceleration, please ensure you install the PyTorch version that matches your CUDA toolkit.*

3. **Prepare AirSim Environment**
    * Download an AirSim test environment (e.g., `Blocks` or `LandscapeMountains`).
    * Unzip and run the environment's executable file (e.g., `Blocks.exe`).
    * Select "No" when prompted if you want to use Car simulation, to use the Multirotor (drone) mode instead.

## 🚀 Running Guide

Ensure the AirSim simulation environment is running, then execute the following in the project root directory:

### Start the Main Agent (Recommended)

This program includes the complete obstacle avoidance and visual perception functionalities.

```bash
python src/control/semantic_avoidance.py
```

### Run Basic Tests

Test baseline drone connection and takeoff/landing functions only.

```bash
python src/main.py
```

## 🎮 Operation Instructions

While `semantic_avoidance.py` is running:

* The system will automatically attempt to connect and take off.
