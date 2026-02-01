# 🎯 Two-Stage Crowd Analysis Pipeline

A comprehensive, reproducible crowd-counting system with **two-stage detection** (prefilter + YOLOv8), **weak supervision**, **active learning**, and **novelty detection** for headwear.

## 🏗️ Architecture

```
┌─────────────────┐
│  Image/Video    │
│  Input          │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Stage 1:       │
│  MobileNetV2    │──▶ Skip frame if "no-crowd"
│  Prefilter      │    (saves GPU resources)
└────────┬────────┘
         │ "crowd" detected
         ▼
┌─────────────────┐
│  Stage 2:       │
│  YOLOv8         │
│  Detector       │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌───────┐  ┌───────────┐
│ Grid  │  │ Novelty   │
│Density│  │ Detection │
│4×4    │  │(headwear) │
└───────┘  └───────────┘
```

## 📁 Project Structure

```
Real-Time-Crowd-Analysis-for-Resource-Management-Using-YOLOv8/
├── main.ipynb                    # Main notebook (run this!)
├── crowd_analysis.py             # Original standalone script
├── requirements.txt              # Python dependencies
│
├── configs/
│   └── pipeline_config.yaml      # All hyperparameters and paths
│
├── scripts/
│   ├── train_prefilter.py        # Train MobileNetV2 classifier
│   ├── train_yolo.py             # Train/fine-tune YOLOv8
│   ├── generate_silver_labels.py # Weak supervision for videos
│   ├── active_learning_sampler.py# Uncertainty-based sampling
│   └── novelty_detector.py       # Headwear detection
│
├── datasets/
│   ├── train/                    # Training data
│   │   ├── images/
│   │   └── labels/
│   ├── valid/                    # Validation data
│   ├── test/                     # Test data
│   ├── Vid-dataset/              # Unlabeled videos for active learning
│   └── data.yaml                 # YOLO dataset config
│
├── models/                       # Saved model weights
│   ├── prefilter_mobilenetv2.pt
│   └── novelty_detector.pkl
│
├── runs/                         # YOLO training outputs
│   └── detect/train/weights/best.pt
│
└── outputs/                      # Inference outputs
    ├── logs/
    ├── silver_labels/
    └── active_learning/
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install requirements
pip install -r requirements.txt
```

### 2. Run the Notebook

Open `main.ipynb` in Jupyter/VS Code and run all cells. You can:

- **Upload images** via file dialog
- **Run camera capture** at 25+ FPS
- **Process video files** with annotated output
- **Launch full GUI** with Tkinter

### 3. Train Models (Optional)

```bash
# Train prefilter (MobileNetV2)
python scripts/train_prefilter.py --config configs/pipeline_config.yaml

# Train/fine-tune YOLOv8
python scripts/train_yolo.py --config configs/pipeline_config.yaml

# Generate silver labels from unlabeled videos
python scripts/generate_silver_labels.py --config configs/pipeline_config.yaml

# Run active learning sampler
python scripts/active_learning_sampler.py --config configs/pipeline_config.yaml
```

## ✨ Features

### Two-Stage Detection
1. **Stage 1 (Prefilter)**: MobileNetV2 classifies frames as "crowd" or "no-crowd"
   - If "no-crowd", skip expensive YOLO inference
   - Reduces GPU usage on empty frames
   
2. **Stage 2 (YOLO)**: Full person detection with YOLOv8
   - Bounding boxes with confidence scores
   - Optimized for 4GB VRAM (RTX 3050)

### Grid Density Analysis
- Divides frame into 4×4 grid
- Counts people per cell
- Color-coded heatmap overlay:
  - 🟢 Green: Low density (< 5 people)
  - 🟡 Yellow: Medium (5-15 people)
  - 🟠 Orange: High (15-30 people)
  - 🔴 Red: Critical (> 30 people)

### Novelty Detection (Headwear)
- Detects people wearing turban, caps, hats, pheta
- Uses feature extraction + outlier detection (Isolation Forest)
- Highlights unusual headwear with red bounding boxes

### Weak Supervision (Silver Labeling)
- Generates pseudo-labels from unlabeled videos
- Combines multiple labeling functions:
  - YOLOv8 detector
  - Motion detector (background subtraction)
  - HOG-based density estimator
- Majority voting for consensus labels

### Active Learning
- Selects most informative frames for manual labeling
- Strategies:
  - **Uncertainty sampling**: Frames where model is least confident
  - **Diversity sampling**: Cluster-based diverse selection
  - **Hybrid**: Combines both approaches

## ⚙️ Configuration

All settings are in `configs/pipeline_config.yaml`:

```yaml
# Key settings
prefilter:
  enabled: true
  confidence_threshold: 0.7

yolo:
  confidence_threshold: 0.25
  iou_threshold: 0.45

camera:
  device_id: 0
  target_fps: 25
  zoom_factor: 2.0

grid_analysis:
  rows: 4
  cols: 4
```

## 🎮 GUI Controls

When using the GUI application:

| Button | Action |
|--------|--------|
| 📁 Upload Image | Select and process a single image |
| 📷 Start/Stop Camera | Toggle real-time camera capture |
| 🎬 Load Video | Process video file with annotations |

Keyboard shortcuts (camera mode):
- `q` - Quit
- `s` - Save screenshot

## 📊 Output Logs

Detection results are logged to CSV every 30 seconds:

```
outputs/crowd_log_YYYYMMDD.csv
```

Fields: `timestamp, source, total_count, skipped, fps, novel_count`

## 🔧 Hardware Requirements

- **GPU**: NVIDIA with 4GB+ VRAM (tested on RTX 3050)
- **CUDA**: 12.x
- **Python**: 3.10+

For CPU-only inference, change in config:
```yaml
inference:
  device: "cpu"
```

## 📚 References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [MobileNetV2](https://arxiv.org/abs/1801.04381)
- [Isolation Forest](https://scikit-learn.org/stable/modules/outlier_detection.html)

## 📝 License

MIT License

## 👨‍💻 Author

Enhanced version of crowd analysis system with two-stage detection, weak supervision, and active learning.
