"""
Unified Road Defect & Seat Belt Detection - YOLO26 Fine-Tuning Script
=====================================================================
Downloads, merges, and fine-tunes a single native YOLO26 model on both:
  1. Seat Belt Detection Dataset (karims-workspace-enmgc/seat-belt-uuu9a-fafl8 v5)
  2. Road Defect Detection Dataset (karims-workspace-enmgc/road_defect_detection_uni-kykql v2)

The unified model learns all classes simultaneously:
  - Road Defect classes (e.g. Cracks, pothole)
  - Seat Belt classes (e.g. seatbelt, no-seatbelt)
Running a single model saves 50% GPU memory & latency during vehicle dashcam inference.

Usage:
    # 1. Quick run with default settings (YOLO26-Nano, 50 epochs, imgsz 640):
    python train_unified.py

    # 2. Maximum-Accuracy preset (YOLO26-Nano, 100 epochs, 1024px, Cosine LR, Mixup):
    python train_unified.py --accurate --batch 16

    # 3. Step up to YOLO26-Small (recommended for multi-domain datasets):
    python train_unified.py --model yolo26s.pt --epochs 100 --batch 16 --imgsz 640 --accurate

    # 4. Force re-merge datasets if re-downloaded:
    python train_unified.py --force-merge
"""

import os
import sys
import shutil
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

# Prevent CUDA memory fragmentation on Windows
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("UnifiedTrainer")


def check_environment() -> str:
    """
    Checks Python, PyTorch, and CUDA accelerator availability.
    Returns the recommended device string ('0', 'cpu', etc.).
    """
    logger.info("=" * 60)
    logger.info("Checking environment and hardware acceleration...")
    logger.info(f"Python version : {sys.version.split()[0]}")

    try:
        import torch
        logger.info(f"PyTorch version: {torch.__version__}")
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            logger.info(f"CUDA Available : True (Device: {device_name}, VRAM: {total_vram_gb:.2f} GB)")
            device = "0"

            # Stability settings for Blackwell RTX 50-series (sm_120) and large models
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            try:
                cap = torch.cuda.get_device_capability(0)
                if cap[0] >= 12 and "cu128" not in torch.__version__:
                    logger.warning(
                        f"Detected {device_name} with compute capability sm_{cap[0]}{cap[1]} (Blackwell).\n"
                        "For optimal performance, install PyTorch with CUDA 12.8:\n"
                        "    pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128"
                    )
            except Exception:
                pass
        else:
            logger.warning("CUDA is NOT available. Training will run on CPU.")
            device = "cpu"
    except ImportError:
        logger.warning("PyTorch not imported yet. Defaulting device to '0' or 'cpu'.")
        device = "0"

    logger.info("=" * 60)
    return device


def safe_extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """
    Safely extracts a zip file. If corrupt, deletes it so a clean download can re-occur.
    """
    import zipfile
    if not zip_path.exists():
        return False

    if not zipfile.is_zipfile(zip_path):
        logger.warning(f"Archive '{zip_path.name}' is incomplete or invalid. Removing...")
        try:
            zip_path.unlink()
        except Exception as e:
            logger.warning(f"Could not delete {zip_path}: {e}")
        return False

    try:
        logger.info(f"Extracting archive '{zip_path.name}' into {extract_to}...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_to)
        logger.info(f"Successfully extracted '{zip_path.name}'.")
        return True
    except (zipfile.BadZipFile, Exception) as exc:
        logger.warning(f"Failed to extract '{zip_path.name}': {exc}. Removing...")
        try:
            zip_path.unlink()
        except Exception:
            pass
        return False


def download_single_dataset(
    api_key: str,
    workspace: str,
    project_name: str,
    version_num: int,
    download_format: str = "yolo26",
    download_dir: Optional[str] = None,
) -> Path:
    """
    Downloads a single dataset from Roboflow Universe using the Roboflow Python SDK.
    Uses 'yolov11' / 'yolov8' dataset structure for YOLO26 training compatibility.
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.error(
            "The 'roboflow' package is not installed.\n"
            "Please install it using: pip install roboflow ultralytics"
        )
        sys.exit(1)

    target_dir = Path(download_dir) if download_dir else Path.cwd() / "datasets"
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_dir = target_dir / f"{project_name}-{version_num}"

    # Check if already present on disk
    if dest_dir.exists():
        yaml_candidates = list(dest_dir.glob("data.yaml")) + list(dest_dir.rglob("data.yaml"))
        zip_candidates = list(dest_dir.glob("*.zip"))
        if zip_candidates and not yaml_candidates:
            for zf in zip_candidates:
                safe_extract_zip(zf, dest_dir)
            yaml_candidates = list(dest_dir.glob("data.yaml")) + list(dest_dir.rglob("data.yaml"))

        if yaml_candidates:
            ready_loc = yaml_candidates[0].parent.resolve()
            logger.info(f"Dataset '{project_name}' v{version_num} already cached at: {ready_loc}")
            return ready_loc
        elif not list(dest_dir.iterdir()):
            try:
                dest_dir.rmdir()
            except Exception:
                pass

    if not api_key:
        logger.error("Missing Roboflow API key. Set ROBOFLOW_API_KEY or pass --api-key YOUR_KEY.")
        sys.exit(1)

    logger.info(f"Fetching project '{project_name}' (v{version_num}) from Roboflow...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    version = project.version(version_num)

    dest_dir.mkdir(parents=True, exist_ok=True)

    requested_fmt = download_format.lower()
    if requested_fmt in ["yolo26", "yolo-26"]:
        formats_to_try = ["yolov11", "yolov8"]
    else:
        formats_to_try = [download_format, "yolov11", "yolov8"]

    seen = set()
    formats_to_try = [f for f in formats_to_try if f and not (f in seen or seen.add(f))]

    dataset_location = None
    for fmt in formats_to_try:
        try:
            logger.info(f"Downloading '{project_name}' in '{fmt}' format into {dest_dir}...")
            dataset = version.download(
                model_format=fmt,
                location=str(dest_dir.resolve()),
                overwrite=True,
            )
            raw_loc = Path(dataset.location) if hasattr(dataset, "location") and dataset.location else dest_dir
            dataset_location = raw_loc.resolve()

            for zf in list(dataset_location.glob("*.zip")) + list(dest_dir.glob("*.zip")):
                safe_extract_zip(zf, dataset_location)

            found_yamls = (
                list(dataset_location.glob("data.yaml"))
                + list(dataset_location.rglob("data.yaml"))
                + list(dest_dir.glob("data.yaml"))
            )
            if found_yamls:
                dataset_location = found_yamls[0].parent.resolve()
                logger.info(f"Dataset '{project_name}' ready at: {dataset_location}")
                break
        except Exception as exc:
            logger.warning(f"Download format '{fmt}' failed: {exc}")
            if fmt == formats_to_try[-1]:
                raise RuntimeError(f"Could not download '{project_name}' with formats {formats_to_try}: {exc}")

    if not dataset_location:
        raise FileNotFoundError(f"Failed to locate downloaded dataset for '{project_name}'.")

    return dataset_location


def read_dataset_classes(data_yaml_path: Path) -> List[str]:
    """
    Parses class names from a dataset's data.yaml.
    Handles both list format [class1, class2] and dictionary format {0: class1, 1: class2}.
    """
    try:
        import yaml
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        names = cfg.get("names", [])
        if isinstance(names, dict):
            # Sort by integer keys
            sorted_keys = sorted(int(k) for k in names.keys())
            return [str(names[k]) for k in sorted_keys]
        elif isinstance(names, list):
            return [str(n) for n in names]
    except Exception as e:
        logger.warning(f"PyYAML reading failed for {data_yaml_path}: {e}. Falling back to line parsing...")

    # Fallback parser
    names = []
    in_names = False
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        for line in f:
            clean = line.strip()
            if clean.startswith("names:"):
                in_names = True
                continue
            if in_names:
                if clean.startswith("-"):
                    names.append(clean.lstrip("-").strip().strip("'\""))
                elif ":" in clean and any(clean.startswith(f"{i}:") for i in range(100)):
                    val = clean.split(":", 1)[1].strip().strip("'\"")
                    names.append(val)
                elif clean and not clean.startswith("#"):
                    break
    return names if names else ["object"]


def resolve_split_paths(dataset_root: Path, split_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Locates images and labels directories for train, valid, or test splits.
    """
    aliases = {
        "train": ["train", "train/images", "images/train"],
        "valid": ["valid", "val", "valid/images", "val/images", "images/valid", "images/val"],
        "test": ["test", "test/images", "images/test"],
    }

    found_img_dir = None
    for cand in aliases.get(split_name, [split_name]):
        check_path = dataset_root / cand
        if check_path.exists() and check_path.is_dir():
            if (check_path / "images").exists():
                found_img_dir = check_path / "images"
                break
            elif check_path.name == "images":
                found_img_dir = check_path
                break
            else:
                img_files = list(check_path.glob("*.jpg")) + list(check_path.glob("*.png"))
                if img_files:
                    found_img_dir = check_path
                    break

    if not found_img_dir:
        return None, None

    # Derive corresponding labels dir
    if found_img_dir.name == "images":
        found_lbl_dir = found_img_dir.parent / "labels"
    else:
        found_lbl_dir = found_img_dir.parent / f"{found_img_dir.name}_labels"
        if not found_lbl_dir.exists():
            found_lbl_dir = dataset_root / split_name / "labels"

    return found_img_dir, found_lbl_dir


def merge_datasets(
    ds1_dir: Path,
    ds1_prefix: str,
    ds2_dir: Path,
    ds2_prefix: str,
    output_dir: Path,
    force_merge: bool = False,
) -> Path:
    """
    Merges two object detection datasets into a single unified dataset:
      - Reads and combines class names.
      - Re-maps label class IDs accurately.
      - Copies and prefixes image files to guarantee zero filename collisions.
      - Writes a standardized data.yaml with all classes.
    """
    output_yaml = output_dir / "data.yaml"

    if output_yaml.exists() and not force_merge:
        logger.info(f"Unified dataset already exists at: {output_dir}. Skipping re-merge.")
        return output_yaml

    logger.info("=" * 60)
    logger.info(f"Merging datasets into: {output_dir}")

    # Read class lists
    ds1_yaml = (list(ds1_dir.glob("data.yaml")) + list(ds1_dir.rglob("data.yaml")))[0]
    ds2_yaml = (list(ds2_dir.glob("data.yaml")) + list(ds2_dir.rglob("data.yaml")))[0]

    ds1_classes = read_dataset_classes(ds1_yaml)
    ds2_classes = read_dataset_classes(ds2_yaml)

    logger.info(f"Dataset 1 ({ds1_prefix}) classes: {ds1_classes}")
    logger.info(f"Dataset 2 ({ds2_prefix}) classes: {ds2_classes}")

    # Build unified class list and mapping dictionaries
    unified_classes: List[str] = []
    ds1_map: Dict[int, int] = {}
    ds2_map: Dict[int, int] = {}

    for orig_idx, cname in enumerate(ds1_classes):
        if cname not in unified_classes:
            unified_classes.append(cname)
        ds1_map[orig_idx] = unified_classes.index(cname)

    for orig_idx, cname in enumerate(ds2_classes):
        if cname not in unified_classes:
            unified_classes.append(cname)
        ds2_map[orig_idx] = unified_classes.index(cname)

    logger.info(f"Unified Class List ({len(unified_classes)} classes):")
    for idx, name in enumerate(unified_classes):
        logger.info(f"  Class {idx}: '{name}'")

    # Prepare output directories
    if output_dir.exists() and force_merge:
        logger.info(f"Cleaning previous unified dataset at {output_dir}...")
        shutil.rmtree(output_dir, ignore_errors=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "valid", "test"]
    stats: Dict[str, Dict[str, int]] = {s: {"images": 0, "labels": 0} for s in splits}

    datasets_to_merge = [
        (ds1_dir, ds1_prefix, ds1_map),
        (ds2_dir, ds2_prefix, ds2_map),
    ]

    for split in splits:
        out_split_name = "valid" if split == "valid" else split
        out_img_dir = output_dir / out_split_name / "images"
        out_lbl_dir = output_dir / out_split_name / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        for src_dir, prefix, class_map in datasets_to_merge:
            src_img_dir, src_lbl_dir = resolve_split_paths(src_dir, split)
            if not src_img_dir or not src_img_dir.exists():
                continue

            img_files = (
                list(src_img_dir.glob("*.jpg"))
                + list(src_img_dir.glob("*.jpeg"))
                + list(src_img_dir.glob("*.png"))
            )

            for img_path in img_files:
                new_img_name = f"{prefix}_{img_path.name}"
                dest_img_path = out_img_dir / new_img_name
                shutil.copy2(img_path, dest_img_path)
                stats[split]["images"] += 1

                # Look for matching label file
                lbl_name = f"{img_path.stem}.txt"
                new_lbl_name = f"{prefix}_{lbl_name}"
                dest_lbl_path = out_lbl_dir / new_lbl_name

                src_lbl_path = (src_lbl_dir / lbl_name) if (src_lbl_dir and src_lbl_dir.exists()) else None

                if src_lbl_path and src_lbl_path.exists():
                    # Rewrite label lines with remapped class IDs
                    remapped_lines = []
                    with open(src_lbl_path, "r", encoding="utf-8") as f_in:
                        for line in f_in:
                            clean_line = line.strip()
                            if not clean_line:
                                continue
                            parts = clean_line.split()
                            try:
                                orig_cls = int(parts[0])
                                if orig_cls in class_map:
                                    new_cls = class_map[orig_cls]
                                    remapped_lines.append(f"{new_cls} " + " ".join(parts[1:]))
                            except ValueError:
                                continue

                    with open(dest_lbl_path, "w", encoding="utf-8") as f_out:
                        if remapped_lines:
                            f_out.write("\n".join(remapped_lines) + "\n")
                    stats[split]["labels"] += len(remapped_lines)
                else:
                    # Write empty label file to preserve negative/background images
                    with open(dest_lbl_path, "w", encoding="utf-8") as f_out:
                        pass

        logger.info(
            f"Split '{out_split_name}' prepared: {stats[split]['images']} images, {stats[split]['labels']} bounding boxes."
        )

    # Write unified data.yaml
    dataset_root_str = str(output_dir.resolve()).replace("\\", "/")
    data_config = {
        "path": dataset_root_str,
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(unified_classes),
        "names": unified_classes,
    }

    try:
        import yaml
        with open(output_yaml, "w", encoding="utf-8") as f:
            yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
    except ImportError:
        lines = [
            f"path: {dataset_root_str}",
            "train: train/images",
            "val: valid/images",
            "test: test/images",
            f"nc: {len(unified_classes)}",
            "names:",
        ]
        for name in unified_classes:
            lines.append(f"  - {name}")
        with open(output_yaml, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    logger.info(f"Unified data configuration successfully generated at: {output_yaml}")
    logger.info("=" * 60)
    return output_yaml


def train_unified_model(
    data_yaml_path: Path,
    model_name: str = "yolo26n.pt",
    epochs: int = 80,
    batch: int = 16,
    imgsz: int = 640,
    device: str = "0",
    project: str = "runs/detect",
    name: str = "unified_road_seatbelt_v1",
    patience: int = 25,
    workers: int = 4,
    plots: bool = True,
    resume: bool = False,
    extra_train_args: Optional[Dict[str, Any]] = None,
):
    """
    Fine-tunes the YOLO26 model on the unified multi-domain dataset.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error(
            "The 'ultralytics' package is not installed.\n"
            "Please install it using: pip install ultralytics"
        )
        sys.exit(1)

    if resume:
        possible_lasts = [
            Path(project) / name / "weights" / "last.pt",
            Path(project) / project / name / "weights" / "last.pt",
            Path("runs/detect") / name / "weights" / "last.pt",
            Path("runs/detect/runs/detect") / name / "weights" / "last.pt",
        ]
        found_last = None
        for cand in possible_lasts:
            if cand.exists():
                found_last = cand
                break
        if found_last:
            logger.info(f"Auto-detected checkpoint to resume from: {found_last}")
            model_name = str(found_last)

    logger.info("=" * 60)
    logger.info(f"Loading base YOLO model: {model_name}")
    model = YOLO(model_name)

    train_kwargs = {
        "data": str(data_yaml_path.resolve()).replace("\\", "/"),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "project": project,
        "name": name,
        "patience": patience,
        "workers": workers,
        "plots": plots,
        "resume": resume,
        "save": True,
        "exist_ok": True,
    }

    if extra_train_args:
        train_kwargs.update(extra_train_args)

    logger.info("Starting Unified Training with configuration:")
    for k, v in train_kwargs.items():
        logger.info(f"  - {k}: {v}")
    logger.info("=" * 60)

    results = model.train(**train_kwargs)
    logger.info("Unified training complete!")
    return model, results


def evaluate_model(model, data_yaml_path: Path, imgsz: int = 640, device: str = "0"):
    """
    Runs validation on the unified validation split and prints detailed per-class metrics.
    """
    logger.info("=" * 60)
    logger.info("Evaluating unified model on validation dataset...")
    metrics = model.val(
        data=str(data_yaml_path.resolve()).replace("\\", "/"),
        imgsz=imgsz,
        device=device,
        plots=True,
    )

    try:
        logger.info("Validation Results Summary:")
        logger.info(f"  - mAP50        : {metrics.box.map50:.4f}")
        logger.info(f"  - mAP50-95     : {metrics.box.map:.4f}")
        logger.info(f"  - Mean Precision: {metrics.box.mp:.4f}")
        logger.info(f"  - Mean Recall   : {metrics.box.mr:.4f}")
    except Exception as e:
        logger.info(f"Metrics: {metrics}")

    logger.info("=" * 60)
    return metrics


def run_sample_predictions(
    model,
    dataset_location: Path,
    num_samples: int = 8,
    save_dir: str = "runs/detect/predict_samples",
):
    """
    Runs prediction on test images from both categories (Seat Belt and Road Defects).
    """
    logger.info("Running sample inferences on test images...")
    test_img_dir = dataset_location / "test" / "images"
    if not test_img_dir.exists() or len(list(test_img_dir.glob("*.*"))) == 0:
        test_img_dir = dataset_location / "valid" / "images"

    if not test_img_dir.exists():
        logger.warning(f"No test/valid images found at {test_img_dir}")
        return

    # Grab a balanced mix of road and seatbelt samples
    sb_samples = list(test_img_dir.glob("sb_*.jpg")) + list(test_img_dir.glob("sb_*.png"))
    rd_samples = list(test_img_dir.glob("rd_*.jpg")) + list(test_img_dir.glob("rd_*.png"))

    selected = sb_samples[: num_samples // 2] + rd_samples[: num_samples // 2]
    if not selected:
        all_imgs = list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png"))
        selected = all_imgs[:num_samples]

    if not selected:
        logger.warning("No sample images available for inference.")
        return

    logger.info(f"Generating visual predictions on {len(selected)} sample images...")
    results = model.predict(
        source=[str(p) for p in selected],
        save=True,
        project=str(Path(save_dir).parent),
        name=str(Path(save_dir).name),
        exist_ok=True,
    )
    logger.info(f"Inference samples saved to: {Path(save_dir).resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune a unified YOLO26 model on Seat Belt & Road Defect datasets."
    )

    # Dataset 1: Seat Belt settings
    sb_group = parser.add_argument_group("Dataset 1: Seat Belt Settings")
    sb_group.add_argument(
        "--sb-project",
        type=str,
        default="seat-belt-uuu9a-fafl8",
        help="Roboflow project name for Seat Belt dataset.",
    )
    sb_group.add_argument(
        "--sb-version",
        type=int,
        default=5,
        help="Seat Belt dataset version number (default: 5).",
    )

    # Dataset 2: Road Defect settings
    rd_group = parser.add_argument_group("Dataset 2: Road Defect Settings")
    rd_group.add_argument(
        "--rd-project",
        type=str,
        default="road_defect_detection_uni-kykql",
        help="Roboflow project name for Road Defect dataset.",
    )
    rd_group.add_argument(
        "--rd-version",
        type=int,
        default=2,
        help="Road Defect dataset version number (default: 2).",
    )

    # Shared Roboflow credentials
    rf_group = parser.add_argument_group("Roboflow Credentials & Merge")
    rf_group.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (defaults to ROBOFLOW_API_KEY environment variable).",
    )
    rf_group.add_argument(
        "--workspace",
        type=str,
        default="karims-workspace-enmgc",
        help="Roboflow workspace name.",
    )
    rf_group.add_argument(
        "--format",
        type=str,
        default="yolo26",
        help="Roboflow download format (maps to 'yolov11' for YOLO26).",
    )
    rf_group.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading if dataset folders exist locally.",
    )
    rf_group.add_argument(
        "--force-merge",
        action="store_true",
        help="Force re-merging datasets even if unified dataset already exists.",
    )

    # Training settings
    train_group = parser.add_argument_group("Unified YOLO26 Training Settings")
    train_group.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Base model weights (e.g. yolo26n.pt, yolo26s.pt, yolo26m.pt).",
    )
    train_group.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs (default: 60, or 100 with --accurate).",
    )
    train_group.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16; use -1 for autobatch).",
    )
    train_group.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Image size in pixels (default: 640, or 1024 with --accurate).",
    )
    train_group.add_argument(
        "--device",
        type=str,
        default=None,
        help="CUDA device id ('0') or 'cpu'. Auto-detected if not specified.",
    )
    train_group.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Early stopping patience in epochs (default: 25).",
    )
    train_group.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Dataloader workers (default: 4).",
    )
    train_group.add_argument(
        "--project-dir",
        type=str,
        default="runs/detect",
        help="Directory to save training runs (default: runs/detect).",
    )
    train_group.add_argument(
        "--run-name",
        type=str,
        default="unified_road_seatbelt_v1",
        help="Name of the training run folder (default: unified_road_seatbelt_v1).",
    )
    train_group.add_argument(
        "--accurate",
        action="store_true",
        help="Enable maximum accuracy preset (Cosine LR, mixup, close_mosaic, label smoothing).",
    )
    train_group.add_argument(
        "--cos-lr",
        action="store_true",
        help="Use cosine learning rate scheduler.",
    )
    train_group.add_argument(
        "--mixup",
        type=float,
        default=0.0,
        help="Mixup augmentation ratio (e.g. 0.15).",
    )
    train_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: Detect hardware acceleration
    detected_device = check_environment()
    training_device = args.device if args.device is not None else detected_device
    logger.info(f"Target execution device: {training_device}")

    # Prepare extra training hyperparameters
    extra_train_args = {}
    if args.accurate:
        logger.info("=" * 60)
        logger.info("MAXIMUM-ACCURACY PRESET ACTIVATED:")
        if args.epochs is None:
            args.epochs = 100
            logger.info(f"  - Epochs default expanded: {args.epochs} (with patience={args.patience})")
        else:
            logger.info(f"  - Training Epochs: {args.epochs}")

        if args.imgsz is None:
            args.imgsz = 640
            logger.info(f"  - Image resolution: {args.imgsz}px")
        else:
            logger.info(f"  - Image resolution: {args.imgsz}px")

        extra_train_args.update({
            "cos_lr": True,
            "close_mosaic": 15,
            "mixup": 0.15,
            "copy_paste": 0.10,
            "label_smoothing": 0.05,
            "degrees": 10.0,
            "scale": 0.5,
            "warmup_epochs": 3.0,
        })
        logger.info("  - Cosine LR Schedule (cos_lr=True)")
        logger.info("  - Close Mosaic for last 15 epochs (close_mosaic=15)")
        logger.info("  - Regularization: mixup=0.15, copy_paste=0.10, label_smoothing=0.05")
        logger.info("=" * 60)
    else:
        if args.epochs is None:
            args.epochs = 60
        if args.imgsz is None:
            args.imgsz = 640
        if args.cos_lr:
            extra_train_args["cos_lr"] = True
        if args.mixup > 0:
            extra_train_args["mixup"] = args.mixup

    # Step 2: Download both datasets
    logger.info("Step 1: Downloading / locating datasets from Roboflow...")
    ds_seatbelt_loc = download_single_dataset(
        api_key=args.api_key,
        workspace=args.workspace,
        project_name=args.sb_project,
        version_num=args.sb_version,
        download_format=args.format,
        download_dir="datasets",
    )

    ds_road_loc = download_single_dataset(
        api_key=args.api_key,
        workspace=args.workspace,
        project_name=args.rd_project,
        version_num=args.rd_version,
        download_format=args.format,
        download_dir="datasets",
    )

    # Step 3: Merge datasets into a single unified directory
    logger.info("Step 2: Merging datasets and synchronizing class labels...")
    unified_dir = Path.cwd() / "datasets" / "unified_road_seatbelt"
    unified_yaml = merge_datasets(
        ds1_dir=ds_road_loc,
        ds1_prefix="rd",
        ds2_dir=ds_seatbelt_loc,
        ds2_prefix="sb",
        output_dir=unified_dir,
        force_merge=args.force_merge,
    )

    # Step 4: Fine-tune the Unified YOLO26 model
    logger.info("Step 3: Fine-tuning Unified YOLO26 model...")
    model, results = train_unified_model(
        data_yaml_path=unified_yaml,
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=training_device,
        project=args.project_dir,
        name=args.run_name,
        patience=args.patience,
        workers=args.workers,
        resume=args.resume,
        extra_train_args=extra_train_args,
    )

    # Step 5: Evaluate on unified validation set
    logger.info("Step 4: Evaluating unified model on validation split...")
    evaluate_model(model, data_yaml_path=unified_yaml, imgsz=args.imgsz, device=training_device)

    output_save_dir = (
        Path(results.save_dir)
        if hasattr(results, "save_dir") and results.save_dir
        else (Path(args.project_dir) / args.run_name)
    )
    best_weights_path = output_save_dir / "weights" / "best.pt"

    # Step 6: Visual test predictions
    logger.info("Step 5: Generating visual predictions on test images...")
    run_sample_predictions(
        model=model,
        dataset_location=unified_dir,
        num_samples=8,
        save_dir=str(output_save_dir / "test_predictions"),
    )

    logger.info("=" * 60)
    logger.info("UNIFIED FINE-TUNING PIPELINE FINISHED SUCCESSFULLY!")
    if best_weights_path.exists():
        logger.info(f"Best model weights saved at: {best_weights_path.resolve()}")
    logger.info(f"Training charts and metrics : {output_save_dir.resolve()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
