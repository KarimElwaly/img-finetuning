# Road Defect Detection Fine-Tuning

This repository provides automated YOLO26 training and inference pipelines for Road Defect Detection, Seat Belt Compliance, and Egyptian License Plate Recognition (LPR), starting from [`train_road_defects.py`](train_road_defects.py).

Inspired and adapted from the workflow in [`train_player_detector.ipynb`](train_player_detector.ipynb).

---

## 1. Automated Environment Setup (One-Click)

You can automatically create the virtual environment and install all dependencies (including CUDA-enabled PyTorch):

### Option A: Command Prompt / Windows Explorer
Double click or run:
```cmd
setup_env.bat
```

### Option B: PowerShell
```powershell
.\setup_env.ps1
```

---

## 2. Manual Environment Setup

If you prefer running commands manually in your terminal:

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
# In Command Prompt:
venv\Scripts\activate.bat
# In PowerShell:
.\venv\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install PyTorch with CUDA 12.8 support (for RTX 50-series Blackwell and modern GPUs)
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 5. Install Roboflow, Ultralytics, and other requirements
pip install -r requirements.txt
```

---

## 3. Run Training

Once the virtual environment is activated:

```bash
python train_road_defects.py
```

This single command will:
1. Detect CUDA/GPU hardware.
2. Download the road defect dataset from Roboflow (`karims-workspace-enmgc/road_defect_detection_uni-kykql`, version 1).
3. Automatically patch and configure `data.yaml` to resolve dataset paths on Windows and Linux without path errors.
4. Fine-tune a pretrained YOLO26 model (`yolo26s.pt` by default).
5. Run full validation on the best weights (`runs/detect/road_defects_v1/weights/best.pt`).
6. Predict sample images from test/val splits and save visualized bounding-box detections.

---

## 4. CLI Options & Examples

### Change Model Architecture or Size
You can select different YOLO26 model sizes (`yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt`, `yolo26x.pt`):
```bash
python train_road_defects.py --model yolo26x.pt --batch 6 --imgsz 1280
```

### Maximum-Accuracy Mode for Nano (YOLO26n)
Maximizes accuracy for Nano models by training at 1024px with 120 epochs, Cosine LR, mixup, and mosaic fine-tuning:
```bash
python train_road_defects.py --model yolo26n.pt --batch 16 --accurate
```

### Ultra-Accuracy Training (150 Epochs & 1280px Resolution)
For maximum possible precision on thin cracks and distant potholes:
```bash
python train_road_defects.py --model yolo26n.pt --epochs 150 --batch 16 --imgsz 1280 --accurate
```

### Skip Re-Downloading Dataset
If you already have the dataset downloaded locally:
```bash
python train_road_defects.py --skip-download --data-yaml ./datasets/road_defect_detection_uni-1/data.yaml
```

### Deploy Trained YOLO26 Model back to Roboflow
Matches the notebook's deployment workflow:
```bash
python train_road_defects.py --deploy
```

---

## 5. Seat Belt Detection Pipeline

We also provide an automated training pipeline ([`train_seat_belt.py`](train_seat_belt.py)) for the Roboflow Seat Belt dataset:
- **Workspace**: `karims-workspace-enmgc`
- **Project**: `seat-belt-2sjmi-fpp4i` (v1)

### Quick Run (Default Settings: YOLO26-Nano, 50 epochs, imgsz 640):
```bash
python train_seat_belt.py
```

### High-Accuracy Run (Nano model, 1024px, 100 epochs, Cosine LR):
```bash
python train_seat_belt.py --accurate --epochs 100 --batch 16
```

### Ultra-Accuracy Run (1280px resolution, 150 epochs):
```bash
python train_seat_belt.py --epochs 150 --batch 16 --imgsz 1280 --cos-lr
```

---

## 6. Unified Road Defect & Seat Belt Pipeline

An automated pipeline ([`train_unified.py`](train_unified.py)) that downloads, merges, and fine-tunes a single YOLO26 model capable of detecting both Road Defects and Seat Belts simultaneously:
- **Seat Belt Dataset**: `karims-workspace-enmgc/seat-belt-uuu9a-fafl8` (v5)
- **Road Defect Dataset**: `karims-workspace-enmgc/road_defect_detection_uni-kykql` (v2)

### Quick Run (YOLO26-Nano, 60 epochs, imgsz 640):
```bash
python train_unified.py
```

### High-Accuracy Run (YOLO26-Nano, 100 epochs, Cosine LR, Mixup):
```bash
python train_unified.py --accurate --batch 16
```

### Recommended Multi-Domain Run (YOLO26-Small):
```bash
python train_unified.py --model yolo26s.pt --epochs 100 --batch 16 --accurate --run-name unified_yolo26s
```

---

## 7. Video Testing & Inference Pipeline

An automated video inference pipeline ([`test_video.py`](test_video.py)) to test your trained models on any downloaded video, dashcam clip, or live webcam, complete with a real-time HUD and violation alerts.

### 1. Test on Any Local Video:
```bash
python test_video.py --source "path/to/my_dashcam.mp4"
```

### 2. Auto-Download Sample Driving Video & Test:
```bash
python test_video.py --download-sample
```

### 3. Test with Real-Time Screen Window:
```bash
python test_video.py --source "path/to/my_dashcam.mp4" --show
```

### 4. Test on Live Webcam:
```bash
python test_video.py --source 0 --show
```

---

## 8. License Plate Recognition (LPR) Video Testing

A dedicated high-performance pipeline ([`test_lpr.py`](test_lpr.py)) with Two-Stage Zoom and Arabic character badge mapping for license plate videos:

### Quick Run:
```bash
python test_lpr.py
```

### Live Screen Preview:
```bash
python test_lpr.py --show
```

### Save High-Resolution Cropped Plates (for OCR):
```bash
python test_lpr.py --save-crops --show
```

---

## 9. License Plate Recognition (LPR) Training Pipeline

An automated training pipeline ([`train_lpr.py`](train_lpr.py)) to fine-tune YOLO26 on the Egyptian License Plate dataset from Roboflow:
- **Workspace**: `karims-workspace-enmgc`
- **Project**: `nn-lx8xc-grkok` (v1)

### 1. Fine-Tune on Top of Existing `lpr.pt`:
```bash
python train_lpr.py --model lpr.pt --epochs 100 --batch 16 --accurate --run-name lpr_finetuned_v1
```

### 2. High-Accuracy Run (YOLO26-Small):
```bash
python train_lpr.py --model yolo26s.pt --epochs 120 --batch 16 --imgsz 640 --accurate --run-name lpr_yolo26s_v1
```

---

## 10. Project Files
- [`train_road_defects.py`](train_road_defects.py) - Road defect fine-tuning pipeline.
- [`train_seat_belt.py`](train_seat_belt.py) - Seat belt fine-tuning pipeline.
- [`train_unified.py`](train_unified.py) - Unified multi-domain training pipeline.
- [`train_lpr.py`](train_lpr.py) - Egyptian License Plate training pipeline.
- [`test_video.py`](test_video.py) - Real-time road & seatbelt video testing.
- [`test_images.py`](test_images.py) - Image testing pipeline (supports `.avif`, `.jpg`, `.png`, `.webp`).
- [`test_lpr.py`](test_lpr.py) - License Plate Recognition video testing with Two-Stage Zoom & Arabic overlays.
- `runs/detect/runs/detect/*/weights/best.pt` - Trained YOLO26 Nano/Small/Medium checkpoints (LPR, Road Defects, Seat Belt, Unified).





