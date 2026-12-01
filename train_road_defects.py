"""
Road Defect Detection - YOLO26 Fine-Tuning Script
================================================
Fine-tunes a native NMS-free YOLO26 model on the road defect detection dataset downloaded from Roboflow.
Inspired by and extending workflows from train_player_detector.ipynb.

Dataset:
    Workspace: karims-workspace-enmgc
    Project:   road_defect_detection_uni-kykql
    Version:   1

Usage:
    # 1. Quick run with default settings (YOLO26-S):
    python train_road_defects.py

    # 2. Custom training options (e.g. YOLO26-X, batch 8, 50 epochs, imgsz 1280):
    python train_road_defects.py --model yolo26x.pt --epochs 50 --batch 8 --imgsz 1280

    # 3. Skip re-downloading if already downloaded:
    python train_road_defects.py --skip-download --data-yaml ./datasets/road_defect_detection_uni-1/data.yaml

    # 4. Deploy trained YOLO26 model back to Roboflow after training:
    python train_road_defects.py --deploy
"""

import os
import sys
import glob
import logging
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("RoadDefectTrainer")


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
            try:
                cap = torch.cuda.get_device_capability(0)
                if cap[0] >= 12 and "cu128" not in torch.__version__:
                    logger.warning(
                        f"Detected {device_name} with compute capability sm_{cap[0]}{cap[1]} (Blackwell).\n"
                        "If PyTorch warns about sm_120 compatibility, update to PyTorch with CUDA 12.8:\n"
                        "    pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128"
                    )
            except Exception:
                pass
        else:
            logger.warning("CUDA is NOT available. Training will fall back to CPU (may be slow).")
            device = "cpu"
    except ImportError:
        logger.warning("PyTorch not imported yet. Defaulting device to '0' or 'cpu'.")
        device = "0"

    logger.info("=" * 60)
    return device


def safe_extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """
    Safely extracts a zip file. If the file is corrupt or incomplete,
    removes the invalid file and returns False so a clean re-download can occur.
    """
    import zipfile
    if not zip_path.exists():
        return False

    if not zipfile.is_zipfile(zip_path):
        logger.warning(
            f"Archive '{zip_path.name}' is incomplete or not a valid zip file. Removing it to trigger a clean re-download..."
        )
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
        logger.warning(f"Failed to extract '{zip_path.name}': {exc}. Removing corrupted file...")
        try:
            zip_path.unlink()
        except Exception:
            pass
        return False


def download_roboflow_dataset(
    api_key: str,
    workspace: str,
    project_name: str,
    version_num: int,
    download_format: str = "yolo26",
    download_dir: Optional[str] = None,
) -> Path:
    """
    Downloads the dataset from Roboflow Universe using the Roboflow Python SDK.
    Attempts the requested format (yolo26), and gracefully falls back to 'yolov8' if needed.
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.error(
            "The 'roboflow' package is not installed.\n"
            "Please install it using: pip install roboflow ultralytics"
        )
        sys.exit(1)

    if not api_key:
        logger.error("Missing Roboflow API key. Set ROBOFLOW_API_KEY or pass --api-key YOUR_KEY.")
        sys.exit(1)

    logger.info("Initializing Roboflow client...")
    rf = Roboflow(api_key=api_key)

    logger.info(f"Fetching project '{project_name}' from workspace '{workspace}' (v{version_num})...")
    project = rf.workspace(workspace).project(project_name)
    version = project.version(version_num)

    target_dir = Path(download_dir) if download_dir else Path.cwd() / "datasets"
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    # Check if a valid dataset with data.yaml already exists in target_dir
    candidate_folders = (
        list(target_dir.glob(f"*{project_name}*"))
        + list(target_dir.glob("*road_defect*"))
        + list(target_dir.glob("*UNI*"))
    )
    for candidate in candidate_folders:
        if candidate.is_dir():
            # Check for zip file that needs extraction
            zip_files = list(candidate.glob("*.zip"))
            if zip_files and not (candidate / "data.yaml").exists():
                for zf in zip_files:
                    safe_extract_zip(zf, candidate)

            # Look for data.yaml
            yaml_files = list(candidate.glob("data.yaml")) + list(candidate.rglob("data.yaml"))
            if yaml_files:
                logger.info(f"Found ready dataset on disk at: {yaml_files[0].parent.resolve()}")
                return yaml_files[0].parent.resolve()
            elif not list(candidate.iterdir()):
                # Delete empty directory so Roboflow doesn't skip download
                try:
                    candidate.rmdir()
                except Exception:
                    pass

    dest_dir = target_dir / f"{project_name}-{version_num}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # YOLO26 models train on YOLOv11/YOLOv8 dataset format
    requested_fmt = download_format.lower()
    if requested_fmt in ["yolo26", "yolo-26"]:
        logger.info(
            "YOLO26 models use the 'yolov11' dataset structure. Downloading from Roboflow in 'yolov11' format..."
        )
        formats_to_try = ["yolov11", "yolov8"]
    else:
        formats_to_try = [download_format, "yolov11", "yolov8"]

    seen = set()
    formats_to_try = [f for f in formats_to_try if f and not (f in seen or seen.add(f))]

    dataset_location = None
    for fmt in formats_to_try:
        try:
            logger.info(f"Downloading dataset in '{fmt}' format into: {dest_dir}...")
            dataset = version.download(
                model_format=fmt,
                location=str(dest_dir.resolve()),
                overwrite=True,
            )
            raw_loc = Path(dataset.location) if hasattr(dataset, "location") and dataset.location else dest_dir
            dataset_location = raw_loc.resolve()

            # Ensure any downloaded .zip files are extracted
            for zf in list(dataset_location.glob("*.zip")) + list(dest_dir.glob("*.zip")):
                safe_extract_zip(zf, dataset_location)

            # Verify that data.yaml exists inside dataset_location or dest_dir
            found_yamls = (
                list(dataset_location.glob("data.yaml"))
                + list(dataset_location.rglob("data.yaml"))
                + list(dest_dir.glob("data.yaml"))
                + list(dest_dir.rglob("data.yaml"))
            )
            if found_yamls:
                dataset_location = found_yamls[0].parent.resolve()
                logger.info(f"Dataset successfully verified in '{fmt}' format at: {dataset_location}")
                break
            else:
                logger.warning(
                    f"Format '{fmt}' did not produce data.yaml in {dataset_location}. Trying next format..."
                )
        except Exception as exc:
            logger.warning(f"Download with format '{fmt}' failed: {exc}")
            if fmt == formats_to_try[-1]:
                raise RuntimeError(f"Failed to download dataset from Roboflow with formats {formats_to_try}: {exc}")

    if not dataset_location:
        raise FileNotFoundError(f"Could not locate dataset after trying formats: {formats_to_try}")

    return dataset_location


def fix_data_yaml(dataset_location: Path) -> Path:
    """
    Validates and updates `data.yaml` in the downloaded dataset.
    Ensures absolute or correctly relative directory paths for train/val/test splits,
    preventing common Windows path resolution issues in Ultralytics YOLO.
    """
    data_yaml_path = dataset_location / "data.yaml"

    # Check if there is an unextracted zip archive (e.g. roboflow.zip)
    zip_files = list(dataset_location.glob("*.zip"))
    if not data_yaml_path.exists() and zip_files:
        for zf in zip_files:
            safe_extract_zip(zf, dataset_location)

    if not data_yaml_path.exists():
        # Look recursively for data.yaml or any .yaml file in the dataset directory
        yaml_candidates = (
            list(dataset_location.rglob("data.yaml"))
            + list(dataset_location.rglob("*.yaml"))
            + list(dataset_location.rglob("*.yml"))
        )
        if yaml_candidates:
            data_yaml_path = yaml_candidates[0]
            dataset_location = data_yaml_path.parent
            logger.info(f"Discovered data configuration at: {data_yaml_path}")
        else:
            raise FileNotFoundError(f"data.yaml not found inside {dataset_location}")

    logger.info(f"Verifying data configuration at: {data_yaml_path}")

    try:
        import yaml
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            data_config = yaml.safe_load(f)
    except ImportError:
        # Fallback manual line reader/writer if PyYAML is not present
        data_config = {}
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    key, val = line.split(":", 1)
                    data_config[key.strip()] = val.strip()

    # Standardize path fields using forward slashes for cross-platform compatibility
    dataset_root_str = str(dataset_location.resolve()).replace("\\", "/")
    data_config["path"] = dataset_root_str

    # Check common folder conventions created by Roboflow
    possible_splits = {
        "train": ["train/images", "../train/images", "images/train", "train"],
        "val": ["valid/images", "val/images", "../valid/images", "../val/images", "images/val", "valid"],
        "test": ["test/images", "../test/images", "images/test", "test"],
    }

    for split_key, candidate_rel_paths in possible_splits.items():
        # First check if the folder exists on disk
        matched_path = None
        for rel_path in candidate_rel_paths:
            full_check = dataset_location / rel_path
            if full_check.exists():
                matched_path = rel_path
                break

        if matched_path:
            data_config[split_key] = matched_path
        elif split_key in data_config and data_config[split_key]:
            # Keep existing value if folder wasn't directly found
            pass

    # Save updated data.yaml
    try:
        import yaml
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
    except ImportError:
        # Write basic YAML structure manually
        lines = [f"path: {data_config.get('path', dataset_root_str)}"]
        for k in ["train", "val", "test", "nc", "names"]:
            if k in data_config:
                lines.append(f"{k}: {data_config[k]}")
        with open(data_yaml_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    logger.info("Updated data.yaml structure:")
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        logger.info("\n" + f.read().strip())

    return data_yaml_path


def train_model(
    data_yaml_path: Path,
    model_name: str = "yolo26s.pt",
    epochs: int = 50,
    batch: int = 8,
    imgsz: int = 640,
    device: str = "0",
    project: str = "runs/detect",
    name: str = "road_defects",
    patience: int = 20,
    workers: int = 4,
    plots: bool = True,
    resume: bool = False,
    extra_train_args: Optional[Dict[str, Any]] = None,
):
    """
    Trains the YOLO model using the official Ultralytics Python API.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error(
            "The 'ultralytics' package is not installed.\n"
            "Please install it using: pip install ultralytics"
        )
        sys.exit(1)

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

    logger.info("Starting training with configuration:")
    for k, v in train_kwargs.items():
        logger.info(f"  - {k}: {v}")
    logger.info("=" * 60)

    results = model.train(**train_kwargs)
    logger.info("Training complete!")
    return model, results


def evaluate_model(model, data_yaml_path: Path, imgsz: int = 640, device: str = "0"):
    """
    Runs validation on the best weights and prints evaluation metrics.
    """
    logger.info("=" * 60)
    logger.info("Evaluating model on validation dataset...")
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
        logger.info(f"Metrics available: {metrics}")

    logger.info("=" * 60)
    return metrics


def run_sample_predictions(
    model,
    dataset_location: Path,
    num_samples: int = 5,
    save_dir: str = "runs/detect/predict_samples",
):
    """
    Runs prediction on a few test/validation images and saves the annotated outputs.
    """
    logger.info("Running sample inferences on test images...")
    # Find test or validation images
    test_img_dir = dataset_location / "test" / "images"
    if not test_img_dir.exists() or len(list(test_img_dir.glob("*.*"))) == 0:
        test_img_dir = dataset_location / "valid" / "images"

    if not test_img_dir.exists():
        logger.warning(f"No test or valid images folder found at {test_img_dir} for predictions.")
        return

    sample_images = list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png"))
    sample_images = sample_images[:num_samples]

    if not sample_images:
        logger.warning("No image files found in sample directory.")
        return

    logger.info(f"Predicting on {len(sample_images)} sample images...")
    results = model.predict(
        source=[str(p) for p in sample_images],
        save=True,
        project=str(Path(save_dir).parent),
        name=str(Path(save_dir).name),
        exist_ok=True,
    )
    logger.info(f"Inference samples saved to: {Path(save_dir).resolve()}")


def deploy_model_to_roboflow(
    api_key: str,
    workspace: str,
    project_name: str,
    version_num: int,
    weights_dir: str,
    model_type: str = "yolo26",
):
    """
    Optionally deploys trained weights back to Roboflow project version,
    matching the deployment cell in train_player_detector.ipynb.
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        logger.error("Roboflow package not installed.")
        return

    if not api_key:
        logger.error("Missing Roboflow API key for deployment. Set ROBOFLOW_API_KEY or pass --api-key YOUR_KEY.")
        return

    logger.info(f"Deploying model to Roboflow project '{project_name}' v{version_num}...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    version = project.version(version_num)

    try:
        version.deploy(model_type=model_type, model_path=weights_dir)
        logger.info(f"Deployment initiated successfully! View status in your Roboflow dashboard.")
    except Exception as e:
        logger.error(f"Failed to deploy model to Roboflow: {e}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO on Roboflow Road Defect Detection dataset."
    )

    # Roboflow arguments
    rf_group = parser.add_argument_group("Roboflow Settings")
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
        "--project",
        type=str,
        default="road_defect_detection_uni-kykql",
        help="Roboflow project name.",
    )
    rf_group.add_argument(
        "--version",
        type=int,
        default=1,
        help="Roboflow dataset version.",
    )
    rf_group.add_argument(
        "--format",
        type=str,
        default="yolo26",
        help="Download format (e.g. 'yolo26', 'yolov8', 'yolov11'). Defaults to 'yolo26' with auto-fallback.",
    )
    rf_group.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading dataset if already downloaded.",
    )
    rf_group.add_argument(
        "--data-yaml",
        type=str,
        default=None,
        help="Direct path to data.yaml (used if --skip-download is active).",
    )
    rf_group.add_argument(
        "--deploy",
        action="store_true",
        help="Deploy trained weights back to Roboflow upon completion.",
    )

    # Training arguments
    train_group = parser.add_argument_group("YOLO26 Training Settings")
    train_group.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Pretrained YOLO26 model checkpoint (e.g., yolo26n.pt, yolo26s.pt, yolo26m.pt, yolo26l.pt, yolo26x.pt).",
    )
    train_group.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (default: 50, or 120 with --accurate).",
    )
    train_group.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8; use -1 for autobatch).",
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
        help="CUDA device id ('0', '0,1') or 'cpu'. Auto-detected if not specified.",
    )
    train_group.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience in epochs (default: 20).",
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
        default="road_defects_v1",
        help="Name of the training run folder.",
    )
    train_group.add_argument(
        "--accurate",
        action="store_true",
        help="Enable high-accuracy mode for Nano models (1024px resolution, 120 epochs, Cosine LR, mixup, close_mosaic).",
    )
    train_group.add_argument(
        "--cos-lr",
        action="store_true",
        help="Use cosine learning rate scheduler for smoother convergence.",
    )
    train_group.add_argument(
        "--mixup",
        type=float,
        default=0.0,
        help="Mixup augmentation ratio (e.g. 0.1).",
    )
    train_group.add_argument(
        "--copy-paste",
        type=float,
        default=0.0,
        help="Copy-paste augmentation ratio (e.g. 0.1).",
    )
    train_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint in the run directory.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Step 1: Detect hardware acceleration
    detected_device = check_environment()
    training_device = args.device if args.device is not None else detected_device
    logger.info(f"Target execution device: {training_device}")

    # Prepare extra high-accuracy training hyperparameters
    extra_train_args = {}
    if args.accurate:
        logger.info("=" * 60)
        logger.info("MAXIMUM-ACCURACY PRESET ACTIVATED FOR NANO MODEL:")
        if args.epochs is None:
            args.epochs = 120
            logger.info(f"  - Epochs default expanded: {args.epochs} (with early-stopping patience={args.patience})")
        else:
            logger.info(f"  - Training Epochs: {args.epochs}")

        if args.imgsz is None:
            args.imgsz = 1024
            logger.info(f"  - Image resolution boosted: {args.imgsz}px (crucial for detecting fine cracks)")
        else:
            logger.info(f"  - Image resolution: {args.imgsz}px")

        extra_train_args.update({
            "cos_lr": True,
            "close_mosaic": 15,
            "mixup": 0.15,
            "copy_paste": 0.15,
            "label_smoothing": 0.05,
            "degrees": 10.0,
            "scale": 0.6,
            "warmup_epochs": 4.0,
        })
        logger.info("  - Cosine LR Schedule (cos_lr=True) for optimal convergence")
        logger.info("  - Close Mosaic for last 15 epochs (close_mosaic=15) for natural edge learning")
        logger.info("  - Regularization: mixup=0.15, copy_paste=0.15, degrees=10.0, scale=0.6, label_smoothing=0.05")
        logger.info("=" * 60)
    else:
        if args.epochs is None:
            args.epochs = 50
        if args.imgsz is None:
            args.imgsz = 640
        if args.cos_lr:
            extra_train_args["cos_lr"] = True
        if args.mixup > 0:
            extra_train_args["mixup"] = args.mixup
        if args.copy_paste > 0:
            extra_train_args["copy_paste"] = args.copy_paste

    # Step 2: Download or locate dataset
    if args.skip_download and args.data_yaml:
        data_yaml_path = Path(args.data_yaml).resolve()
        if not data_yaml_path.exists():
            logger.error(f"Specified data.yaml does not exist: {data_yaml_path}")
            sys.exit(1)
        dataset_location = data_yaml_path.parent
        logger.info(f"Using existing dataset from: {dataset_location}")
    else:
        logger.info("Step 1: Downloading dataset from Roboflow...")
        dataset_location = download_roboflow_dataset(
            api_key=args.api_key,
            workspace=args.workspace,
            project_name=args.project,
            version_num=args.version,
            download_format=args.format,
            download_dir="datasets",
        )

    # Step 3: Fix and validate data.yaml
    logger.info("Step 2: Validating and preparing data.yaml...")
    data_yaml_path = fix_data_yaml(dataset_location)

    # Step 4: Fine-tune YOLO model
    logger.info("Step 3: Fine-tuning YOLO model...")
    model, results = train_model(
        data_yaml_path=data_yaml_path,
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

    # Step 5: Evaluate on validation set
    logger.info("Step 4: Evaluating best model weights...")
    evaluate_model(model, data_yaml_path=data_yaml_path, imgsz=args.imgsz, device=training_device)

    output_save_dir = Path(results.save_dir) if hasattr(results, "save_dir") and results.save_dir else (Path(args.project_dir) / args.run_name)
    best_weights_path = output_save_dir / "weights" / "best.pt"

    # Step 6: Sample inference on test images
    logger.info("Step 5: Generating visual predictions on test images...")
    run_sample_predictions(
        model=model,
        dataset_location=dataset_location,
        num_samples=5,
        save_dir=str(output_save_dir / "test_predictions"),
    )

    # Step 7: Optional deployment to Roboflow
    if args.deploy:
        logger.info("Step 6: Deploying YOLO26 model to Roboflow...")
        deploy_model_to_roboflow(
            api_key=args.api_key,
            workspace=args.workspace,
            project_name=args.project,
            version_num=args.version,
            weights_dir=str(output_save_dir),
            model_type="yolo26",
        )

    logger.info("=" * 60)
    logger.info("FINE-TUNING PIPELINE FINISHED SUCCESSFULLY!")
    if best_weights_path.exists():
        logger.info(f"Best model weights saved at: {best_weights_path.resolve()}")
    logger.info(f"Training charts and metrics : {output_save_dir.resolve()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
