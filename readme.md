# Vision Transformer-Based Human Detection for Autonomous Delivery on LIMO Pro

This repository contains the source code for an autonomous indoor delivery robot that uses a Vision Transformer (YOLOS-Tiny) for real-time human detection, deployed on an NVIDIA Jetson Orin Nano with TensorRT optimisation and integrated with ROS 2 Navigation2.

**Bachelor's Thesis** — Howest, Creative Technology & AI, 2025–2026  
**Author:** Wout Crombez  
**Supervisor:** Nathan Segers

---

## Overview

The system enables a LIMO Pro robot to:

- Map an indoor environment using Cartographer SLAM
- Navigate autonomously between predefined waypoints using ROS 2 Nav2
- Detect humans in real time using a TensorRT-optimised YOLOS-Tiny model (~16 FPS on Jetson Orin Nano)
- Confirm delivery when a person is detected at the destination
- Provide operator control through a web-based interface

### System Architecture

The system consists of two independent services communicating via local HTTP:

- **AI Vision Service** (`test_yolos_vit_web.py`) — Flask server running YOLOS-Tiny inference on the Jetson GPU
- **Web Navigator** (`web_navigator.py`) — FastAPI server managing waypoints, Nav2 communication, and mission execution

## Hardware Requirements

| Component | Specification |
|-----------|--------------|
| Robot | LIMO Pro (AgileX) |
| Compute | NVIDIA Jetson Orin Nano |
| Camera | Orbbec depth camera |
| LiDAR | Built-in 2D LiDAR |
| OS | Ubuntu 22.04 LTS |
| ROS | ROS 2 Humble |

## Repository Structure

```
├── test_yolos_vit_web.py      # AI vision service (Flask + TensorRT YOLOS-Tiny)
├── web_navigator.py           # Web navigator with graph-based waypoint routing (FastAPI)
├── go_to_waypoint.py          # Single waypoint navigation utility
├── smart_navigator.py         # Graph-based routing with NetworkX
├── record_waypoints.py        # Interactive waypoint recorder for RViz
├── mapper.py                  # Frontier exploration for SLAM mapping
├── export_yolos_onnx.py       # YOLOS-Tiny PyTorch to ONNX export script
├── rewrite_layernorm.py       # ONNX LayerNorm rewriting for TensorRT compatibility
├── nav2_optimized.yaml        # Tuned Nav2 parameters for LIMO Pro
└── waypoints.yaml             # Waypoint coordinates for the test environment
```

## Installation

### 1. ROS 2 and LIMO drivers

Install ROS 2 Humble, Nav2, Cartographer, and the LIMO base and Orbbec camera drivers. See the [Installation Manual](docs/installation_manual.md) for full details.

### 2. Python dependencies

```bash
pip install flask fastapi opencv-python numpy pycuda
```

PyTorch must be installed using the NVIDIA-provided wheel for Jetson. Do **not** use `pip install torch`.

### 3. TensorRT YOLOS-Tiny deployment

```bash
# Export to ONNX
python3 export_yolos_onnx.py

# Rewrite LayerNorm for TensorRT compatibility
python3 rewrite_layernorm.py

# Build TensorRT FP16 engine
/usr/src/tensorrt/bin/trtexec \
  --onnx=yolos_tiny_512_trt.onnx \
  --saveEngine=yolos_tiny_512_fp16.engine \
  --fp16 \
  --memPoolSize=workspace:2048
```

### 4. Build ROS 2 workspace

```bash
cd ~/ros2_limo_ws
colcon build
source install/setup.bash
```

## Usage

### Start the robot

```bash
ros2 launch limo_bringup limo_start.launch.py
ros2 launch orbbec_camera dabai.launch.py
ros2 launch nav2_bringup navigation_launch.py params_file:=nav2_optimized.yaml
```

### Start web services

```bash
python3 web_navigator.py
python3 test_yolos_vit_web.py
```

### Access the interface

- **Web Navigator:** `http://<robot-ip>:8000`
- **AI Camera View:** scan the QR code displayed in the web navigator

## Key Technical Details

| Metric | Value |
|--------|-------|
| Detection model | YOLOS-Tiny (hustvl/yolos-tiny) |
| Inference speed | ~16 FPS (FP16 on Jetson Orin Nano) |
| Input resolution | 512 x 512 pixels |
| Detection threshold | 0.5 confidence |
| Navigation controller | DWB (Dynamic Window Approach) |
| Global planner | NavFn (Dijkstra) |
| SLAM | Cartographer |
| Localisation | AMCL |
| Waypoint routing | NetworkX graph with Dijkstra shortest path |

## Nav2 Parameter Tuning

Key parameters modified from Nav2 defaults for the LIMO Pro:

| Parameter | Default | Tuned |
|-----------|---------|-------|
| `max_vel_x` | 0.22 m/s | 0.45 m/s |
| `max_vel_theta` | 0.8 rad/s | 1.5 rad/s |
| `acc_lim_theta` | 0.2 rad/s² | 2.5 rad/s² |
| `xy_goal_tolerance` | 0.10 m | 0.25 m |
| `yaw_goal_tolerance` | 0.25 rad | 2π rad (disabled) |

## License

This project was developed as part of a bachelor's thesis at Howest. Source code is provided for academic and educational purposes.

## Acknowledgements

- **Nathan Segers** — Research Project coach, Howest
- **Stijn Walcarius** — Internal thesis supervisor, Howest
- **Karel Moens** — AI expert feedback, Barco
- **Peru Dharani** — Facilitated expert connection, Barco
- **Lander Vandendriessche** — Parallel ViT research, peer feedback