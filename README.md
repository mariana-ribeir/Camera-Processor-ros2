# ROS 2 Camera Processor

A ROS 2 Jazzy workspace for processing camera video and wearable-sensor data. It can publish camera frames, detect people, estimate poses with YOLO and heuristic methods, detect colors, and combine Empatica and Polar H10 data.

## What is included

- **Camera pipeline:** reads the bundled `OBRA1.mp4` video by default, or a live camera, and publishes `/camera/image_raw`.
- **Perception:** color detection, person detection, AI pose estimation, heuristic pose estimation, and combined pose output.
- **Empatica GMM monitor:** reads configured biomarker data from S3 and publishes predictions.
- **Polar H10 monitor:** receives BLE bridge or Android data and publishes fatigue estimates.
- **ROS tools:** optional web video streaming, Unity ROS-TCP endpoint, and rosbag recording.

The repository includes the example videos and runtime model files. TensorRT engines for native Jetson inference are generated on the Jetson and are not committed.

## Relationship with PolarAPP

[`PolarAPP`](https://github.com/CarlosFreitasING/polarh10-app-ros2) is the
companion Android client for this repository's `polarh10_monitor` node. In
`POLAR_INPUT_MODE=android`, the node discovers PolarAPP over UDP port `8766`
and receives the Polar H10's HR, RR, and ECG events as UTF-8,
newline-delimited JSON over TCP port `8765`. It then records the session,
performs the configured fatigue inference, and publishes results on
`/polar/fatigue/<model>` topics.

The repositories are separate and communicate over this protocol; neither
needs to contain the other as a source dependency. PolarAPP connects directly
to the Polar H10 over Bluetooth. Alternatively, this repository can run its
Python BLE bridge with `POLAR_INPUT_MODE=bridge`, without the Android app.
See the [Polar H10 quickstart](./docs/POLAR_QUICKSTART.md) for setup details.

## Requirements

- Git
- Docker Desktop with Docker Compose (recommended for Windows and desktop development)
- For the VS Code workflow: Visual Studio Code and the **Dev Containers** extension

For native Jetson setup, see [Jetson native guide](./docs/JETSON_NATIVE.md).

## Quick start with Docker Compose

Clone the repository and enter its folder:

```bash
git clone https://github.com/mariana-ribeir/Camera-Processor-ros2.git
cd Camera-Processor-ros2
```

Create a local `.env` from the safe template, if you do not already have one:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On Linux or macOS, use `test -f .env || cp .env.example .env`. The camera can run with the default video without AWS credentials. To use the Empatica monitor, replace the AWS, S3, and participant placeholders in `.env`; keep real credentials in `.env`, which is ignored by Git. For Polar H10, configure the input mode and follow the [Polar quickstart](./docs/POLAR_QUICKSTART.md).

| Use | Settings to configure |
|---|---|
| Camera | `CAMERA_SOURCE=video` uses the bundled video; use `camera` for a live camera and set `CAMERA_DEVICE` if needed. |
| Empatica | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_BUCKET`, `S3_PREFIX`, and `PARTICIPANT_ID`. The GMM model bundle is included; override `GMM_MODEL_PATH` only if using another bundle. |
| Polar H10 | `POLAR_INPUT_MODE` selects `bridge` or `android`; set `POLAR_MODELS` and, for the bridge, the sensor address and pairing variables. See the [Polar quickstart](./docs/POLAR_QUICKSTART.md). |
| Recording | Set `POLAR_ROSBAG_ENABLED=true` to record configured ROS topics; `POLAR_ROSBAG_CAMERA_IMAGE_RAW_ENABLED=true` also records raw camera frames. |

Build and start the container:

```bash
docker-compose up -d --build
```

On a desktop, this Docker workflow runs YOLO inference with ONNX Runtime on the CPU. It does not need a Jetson, CUDA, or prebuilt TensorRT engines.

Build the ROS workspace in the mounted project:

```bash
docker exec camera_processor_ws bash -lc "source /opt/ros/jazzy/setup.bash && cd /workspaces/ros2_ws && colcon build"
```

Start the full pipeline without GUI:

```bash
docker exec -it camera_processor_ws bash -lc "source /opt/ros/jazzy/setup.bash && source /workspaces/ros2_ws/install/setup.bash && ros2 launch camera_processor launch_nogui.py"
```

This launch includes the camera, perception nodes, Empatica and Polar monitors, and the ROS-TCP endpoint. The sensor monitors need their corresponding AWS or Polar configuration; see the guides below. To stop the launch, press **Ctrl+C**. Then stop the container with `docker-compose down`.

### Launch options

| Launch file | What it starts |
|---|---|
| `launch_nogui.py` | Full camera and sensor pipeline without GUI windows or web video server |
| `launch.py` | Full pipeline with GUI windows and the web video server on port `8080` |
| `launch_gmm.py` | Empatica and Polar monitors only; no camera or perception nodes |

For example, to start the GUI launch instead, replace `launch_nogui.py` in the command above with `launch.py`. Then open `http://localhost:8080/stream?topic=/camera/image_raw` in a browser.

On Windows, the project also provides convenience scripts:

```powershell
.\run_system.ps1          # Full pipeline, no GUI
.\run_system.ps1 -Gui     # Full pipeline with GUI and web video
.\run_system.ps1 -GMM     # Empatica and Polar monitors only
.\stop_system.ps1
```

If rosbag recording is enabled, use `.\stop_system.ps1` on Windows to let ROS close the recording cleanly.

## Run in VS Code Dev Containers

1. Clone the repository and open its root folder in VS Code.
2. Select **Reopen in Container** when prompted, or run **Dev Containers: Reopen in Container** from the Command Palette.

The container uses the repository's Docker Compose service and builds the ROS workspace when it is first created. After opening the container, start a launch file from the integrated terminal using the commands above, omitting the `docker exec` prefix.

## Check topics

In another terminal attached to the container:

```bash
source /opt/ros/jazzy/setup.bash
source /workspaces/ros2_ws/install/setup.bash
ros2 topic list
ros2 topic echo /person/detected
ros2 topic echo /pose/detected
```

Other useful topics include `/camera/image_raw`, `/empatica/gmm/predictions`, `/empatica/gmm/status`, and `/polar/fatigue/xgboost`.

## Architecture Summary

```text
                                        +--------------------+        +---------------------------+   +---------------------------+
                                        |   Camera Node      |        | Empatica GMM Monitor      |   | Polar H10 Monitor         |
                                        | (camera_simulator) |        | (empatica_gmm_monitor)    |   | (polarh10_monitor)        |
                                        +--------------------+        +---------------------------+   +---------------------------+
                                                |                     | /empatica/gmm/predictions |   | /polar/fatigue/<model>    |
                                                |  /camera/image_raw  | /empatica/gmm/status      |   |                           |
                                                |                     +---------------------------+   +---------------------------+
          +---------------------------+---------------------+
          |                           |                     |
          v                           v                     |
+---------------------------+ +------------------+          |
| Color Processor           | | Person Processor |          |
| (color_processor)         | | (person_processor)|         |
+---------------------------+ +------------------+          |
| /color/processed_image    | | person/detected  |          |
| /color/red_detected       | | person/detections|          |
+---------------------------+ +------------------+          |
                                    |                       |
                                    |                       |
                                    v                       v
                          +---------------------------------+-------------------+
                          |                                                     |
                          v                                                     v
               +------------------+                               +-------------------------+
               | IA Pose          |                               | Heuristic Pose          |
               | (ai_pose)        |                               | (heuristic_pose)        |
               +------------------+                               +-------------------------+
               | pose/ia/detected |                               | pose/heuristic/detected |
               +------------------+                               +-------------------------+
                          ^                                                    ^
                          |                                                    |
                          +-------------------- person/detections -------------+
                                                     |
                                                     v
                                            +------------------+
                                            | Pose Processor   |
                                            | (pose_processor) |
                                            +------------------+
                                            | pose/detected    |
                                            +------------------+
```

### Data flow and topics

`ai_pose` and `heuristic_pose` use both the camera image and person detections. `pose_processor` combines their pose outputs. `color_processor` subscribes to `/camera/image_raw` but is not part of the three launch files; run it separately while the camera pipeline is active:

```bash
ros2 run camera_processor color_processor
```

| Topic | Message type | Publisher / purpose |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Camera frames |
| `/person/detected` | `std_msgs/msg/Bool` | Whether a person was detected |
| `/person/detections` | `camera_interfaces/msg/PersonDetectionArray` | Person bounding boxes and IDs |
| `/pose/ia/detected` | `camera_interfaces/msg/PoseDetectionArray` | YOLO pose results |
| `/pose/heuristic/detected` | `camera_interfaces/msg/PoseDetectionArray` | Heuristic pose results |
| `/pose/detected` | `camera_interfaces/msg/PoseDetectionArray` | Combined pose output |
| `/color/red_detected` | `std_msgs/msg/Bool` | Red-color detection; requires the standalone color node |
| `/empatica/gmm/predictions` | `camera_interfaces/msg/EmpaticaPredictionArray` | New Empatica GMM predictions |
| `/empatica/gmm/status` | `camera_interfaces/msg/EmpaticaQueryStatus` | S3 poll and processing status |
| `/polar/fatigue/logistic_regression` | `camera_interfaces/msg/FatiguePrediction` | Polar fatigue prediction |
| `/polar/fatigue/random_forest` | `camera_interfaces/msg/FatiguePrediction` | Polar fatigue prediction |
| `/polar/fatigue/svm` | `camera_interfaces/msg/FatiguePrediction` | Polar fatigue prediction |
| `/polar/fatigue/xgboost` | `camera_interfaces/msg/FatiguePrediction` | Polar fatigue prediction |

The Polar topics depend on the selected `POLAR_MODELS`. Image topics such as `/person/processed_image` and `/pose/ia/processed_image` are only published when the corresponding node runs with `show_gui:=true`.

## Wearable data

### Empatica

`empatica_gmm_monitor` does not connect directly to the watch: it polls the configured S3 bucket and participant prefix every 60 seconds for Empatica digital-biomarker data. On its first poll for a date, it records existing valid timestamps as a baseline and does not publish those old rows. Later polls publish only newly available rows; the state file tracks processed timestamps for the active date.

Each item in `/empatica/gmm/predictions` contains the source timestamp in Unix milliseconds and UTC ISO format, the GMM cluster, its label, and the maximum cluster probability. `/empatica/gmm/status` reports `baseline`, `new_data`, `no_new_data`, `no_data`, or `error`. The state file tracks timestamps for the active S3 date and resets when a new date is processed. Configure AWS/S3 access in `.env`; the GMM bundle is included in the repository.

### Polar H10

Polar input can come from the Android app or the Python BLE bridge. The monitor receives ECG (130 Hz), heart rate (HR), and beat-to-beat intervals (RR). It writes each connection to a CSV under `.cache/polar_logs` by default; ECG is stored in mV, HR in bpm, and RR in ms. The CSV also records the timestamp, participant name, and Polar device ID.

HR and RR values are associated with the nearest ECG sample; values without a nearby ECG sample are kept in their own timestamped row. `Marker` is currently empty because no marker source is connected. The Android app supports multiple identified sessions; the BLE bridge supports up to two configured H10 profiles.

Fatigue inference uses 60-second windows. A missing personal baseline is calibrated from the first 15 valid windows, so no predictions are published during that calibration period. Baselines are kept separately for each participant/H10 identity. After calibration, each selected model publishes on its own `/polar/fatigue/<model>` topic. The prediction includes the estimated class (`Low`, `Medium`, or `High`), class probabilities, model and participant/device identity.

For BLE pairing, Android setup, calibration, CSV details, and message fields, see the [Polar quickstart](./docs/POLAR_QUICKSTART.md) and [Unity message reference](./docs/UNITY_POLAR_EMPATICA_MESSAGES.md).

## Run natively on a Jetson (without Docker)

The documented target is the **Jetson AGX Orin Developer Kit with JetPack 7.2.2**. This JetPack release is based on Ubuntu 24.04 and includes TensorRT 11.4.1. ROS 2 Jazzy packages are available for Ubuntu 24.04 ARM64; install ROS 2 from the [official Jazzy instructions](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). See NVIDIA's [JetPack 7.2.2 release notes](https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2.2).

### One-time setup on a fresh Jetson

Install JetPack 7.2.2 first, then install ROS 2 Jazzy by following the [official Ubuntu instructions](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). With the ROS apt repository configured, install the packages used by the workspace and its launches:

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-ros-base \
  ros-jazzy-vision-opencv \
  ros-jazzy-rosbag2 \
  ros-jazzy-rqt-image-view \
  ros-jazzy-web-video-server \
  ros-dev-tools \
  build-essential \
  python3-venv \
  python3-pip
```

Initialize `rosdep` once per device, then resolve the ROS dependencies from the repository:

```bash
source /opt/ros/jazzy/setup.bash
sudo rosdep init
rosdep update
cd ~/camera-processor-ros2
rosdep install --from-paths src --ignore-src --rosdistro jazzy -r -y
```

If `rosdep` was already initialized on this device, skip `sudo rosdep init`.

Create the Python 3.12 virtual environment at the path expected by `run_native.sh`. `--system-site-packages` is required so it can also use the ROS and TensorRT Python modules installed by JetPack:

```bash
mkdir -p ~/.venvs
python3 -m venv --system-site-packages ~/.venvs/camera-processor-native
source ~/.venvs/camera-processor-native/bin/activate
python -m pip install --upgrade pip setuptools
```

Install `torch` and `torchvision` into this environment using Python 3.12 ARM64 wheels compatible with JetPack 7.2.2; check NVIDIA's [Jetson compatibility information](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html) for the available build. The native pipeline uses PyTorch on CPU and TensorRT for GPU inference, so a CUDA-enabled PyTorch build is not required. The exact PyTorch wheel is not pinned by this project.

Then install the remaining Python runtime dependencies:

```bash
python -m pip install \
  "numpy<2.0.0" \
  "opencv-python==4.10.0.84" \
  onnx onnxruntime ultralytics scipy \
  "scikit-learn==1.6.1" \
  boto3 "pandas<3.0.0" antropy
```

The native launcher expects this environment at `~/.venvs/camera-processor-native` and a workspace built into `install-native`.

From the repository root on the Jetson, configure `.env` as needed, then build both TensorRT FP16 engines locally. Do not copy engines from another Jetson; they are specific to the device and TensorRT version.

```bash
mkdir -p .cache/tensorrt
trtexec \
  --onnx=src/camera_processor/models/best.onnx \
  --saveEngine=.cache/tensorrt/best_fp16.engine \
  --fp16
trtexec \
  --onnx=src/camera_processor/models/yolo26n-pose.onnx \
  --saveEngine=.cache/tensorrt/yolo26n-pose_fp16.engine \
  --fp16
```

If `trtexec` is not in `PATH`, use the JetPack installation path, commonly `/usr/src/tensorrt/bin/trtexec`. Build and launch without Docker:

```bash
source /opt/ros/jazzy/setup.bash
source ~/.venvs/camera-processor-native/bin/activate
python -m colcon --log-base log-native build --symlink-install \
  --build-base build-native --install-base install-native
bash run_native.sh launch_nogui.py
```

Use `bash run_native.sh` for the GUI/web-video launch or `bash run_native.sh launch_gmm.py` for Empatica and Polar only. Stop with Ctrl+C. The engines stay in the ignored `.cache/tensorrt` folder and are not uploaded to GitHub.

## Configuration and further documentation

- [`.env.example`](./.env.example) — template for local settings. Copy it to `.env`; do not commit credentials.
- [Polar H10 quickstart](./docs/POLAR_QUICKSTART.md) — Windows BLE bridge, Android input, sensors, and Polar configuration.
- [Jetson native guide](./docs/JETSON_NATIVE.md) — native ROS 2 setup and TensorRT engine generation.
- [Jetson GMM runbook](./docs/JETSON_GMM_RUNBOOK.md) — starting and stopping the Empatica GMM workflow.
- [Monitoring ROS topics on Jetson](./docs/MONITOR_TOPICS_NATIVE.md) — topic inspection commands.
- [Rosbag storage estimate](./docs/ROSBAG_STORAGE_ESTIMATE.md) — recording size guidance.
- [Unity message reference](./docs/UNITY_POLAR_EMPATICA_MESSAGES.md) — Polar and Empatica message formats.
