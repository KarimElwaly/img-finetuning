"""
Image Testing & Inference Pipeline for YOLO26 Models
====================================================
Runs object detection on single or multiple images (supporting .avif, .webp, .jpg,
.jpeg, .png, .bmp via Pillow), draws high-visibility bounding boxes and a top HUD,
and saves annotated outputs for visual review.

Usage:
    # Test multiple images with default champion Seat Belt Small model:
    python test_images.py --source "C:\\path\\img1.jpg" "C:\\path\\img2.avif"

    # Test with a specific model and custom confidence threshold:
    python test_images.py --source "img.png" --model "runs/detect/runs/detect/seatbelt_v5_yolo26m_640/weights/best.pt" --conf 0.25
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif", ".tif", ".tiff"}

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "DNo-SeatBelt": (30, 30, 235),
    "PNo-SeatBelt": (0, 69, 255),
    "DSeatBelt": (50, 205, 50),
    "PSeatBelt": (0, 220, 100),
    "pothole": (0, 215, 255),
    "Cracks": (235, 145, 30),
}
DEFAULT_COLOR = (200, 200, 200)

DEFAULT_MODEL_PATH = Path("runs/detect/runs/detect/seatbelt_v5_yolo26s_640/weights/best.pt")


def resolve_model_weights(user_model_path: Optional[str]) -> Path:
    """Finds and validates trained YOLO model weights."""
    if user_model_path:
        path = Path(user_model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model weights not found: {path}")
        return path.resolve()

    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH.resolve()

    candidates = list(Path("runs").rglob("best.pt"))
    if candidates:
        return candidates[0].resolve()

    raise FileNotFoundError("No trained model weights found. Pass --model path/to/best.pt.")


def collect_image_paths(sources: List[str]) -> List[Path]:
    """Expands file and directory paths into a flat list of supported image files."""
    resolved: List[Path] = []
    for raw in sources:
        p = Path(raw)
        if not p.exists():
            print(f"[WARNING] Source path not found, skipping: {p}")
            continue
        if p.is_dir():
            resolved.extend(
                sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
            )
        elif p.suffix.lower() in IMAGE_EXTENSIONS:
            resolved.append(p)
        else:
            print(f"[WARNING] Unsupported image extension, skipping: {p}")
    return resolved


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Loads any Pillow-readable image (including .avif and .webp) into BGR format."""
    with Image.open(image_path) as img:
        rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def get_model_tag(model_path: Path) -> str:
    """Extracts the run folder name when weights live inside .../weights/best.pt."""
    if len(model_path.parents) >= 2 and model_path.name in ("best.pt", "last.pt"):
        return model_path.parents[1].name
    return model_path.stem


def annotate_image(
    frame: np.ndarray,
    boxes: Optional[np.ndarray],
    classes: Optional[np.ndarray],
    confs: Optional[np.ndarray],
    model_names: Dict[int, str],
    model_tag: str,
    conf_thresh: float,
) -> Tuple[np.ndarray, List[Tuple[str, float, List[int]]]]:
    """Draws detections and a compact status bar onto a copy of the image."""
    annotated = frame.copy()
    detections: List[Tuple[str, float, List[int]]] = []

    if boxes is not None and classes is not None and confs is not None:
        for box, cls_idx, cscore in zip(boxes, classes, confs):
            cname = model_names.get(int(cls_idx), f"class_{int(cls_idx)}")
            score = float(cscore)
            x1, y1, x2, y2 = map(int, box)
            detections.append((cname, score, [x1, y1, x2, y2]))

            color = CLASS_COLORS.get(cname, DEFAULT_COLOR)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{cname} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            lbl_y1 = max(0, y1 - th - 8)
            cv2.rectangle(annotated, (x1, lbl_y1), (x1 + tw + 10, y1), color, -1)
            txt_color = (0, 0, 0) if (color[1] > 180 or color[2] > 180) else (255, 255, 255)
            cv2.putText(
                annotated, label, (x1 + 5, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_color, 1, cv2.LINE_AA
            )

    # Top status banner (sized proportionally so small images keep readable text)
    h, w = annotated.shape[:2]
    bar_h = 34
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)

    status = f"{model_tag} | dets(conf>={conf_thresh:.2f}): {len(detections)}"
    font_scale = 0.52 if w >= 600 else 0.42
    status_color = (80, 230, 120) if detections else (0, 180, 255)
    cv2.putText(annotated, status, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, font_scale, status_color, 1, cv2.LINE_AA)

    return annotated, detections


def run_image_inference(
    model_path: Path,
    image_paths: List[Path],
    output_dir: Path,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    imgsz: int = 640,
    show_window: bool = False,
) -> List[Path]:
    """Runs YOLO inference on all images and writes annotated outputs to disk."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' and 'torch' are required.")
        sys.exit(1)

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path))
    model_tag = get_model_tag(model_path)

    save_dir = output_dir / model_tag
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []

    print("=" * 65)
    print(f"[INFO] Model : {model_tag} ({model_path.name})")
    print(f"[INFO] Device: {torch.cuda.get_device_name(0) if device == '0' else 'CPU'} | conf={conf_thresh}")
    print("=" * 65)

    for img_path in image_paths:
        bgr = load_image_bgr(img_path)
        ih, iw = bgr.shape[:2]

        result = model.predict(
            source=bgr, conf=conf_thresh, iou=iou_thresh, imgsz=imgsz, device=device, verbose=False
        )[0]

        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None and len(result.boxes) else None
        classes = result.boxes.cls.cpu().numpy().astype(int) if boxes is not None else None
        confs = result.boxes.conf.cpu().numpy() if boxes is not None else None

        annotated, dets = annotate_image(bgr, boxes, classes, confs, model.names, model_tag, conf_thresh)

        # Save .avif / unusual formats as lossless .png so standard viewers open them cleanly
        out_ext = ".png" if img_path.suffix.lower() in {".avif", ".webp", ".png"} else img_path.suffix.lower()
        out_file = save_dir / f"{img_path.stem}_pred{out_ext}"
        cv2.imwrite(str(out_file), annotated)
        saved_files.append(out_file)

        det_summary = ", ".join(f"{name} ({score:.2f})" for name, score, _ in dets) if dets else "None"
        print(f"  - {img_path.name} ({iw}x{ih}): {det_summary} -> {out_file}")

        if show_window:
            cv2.imshow(f"YOLO26 - {img_path.name}", annotated)
            cv2.waitKey(0)

    if show_window:
        cv2.destroyAllWindows()

    return saved_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trained YOLO26 model on image files (supports AVIF/JPG/PNG).")
    parser.add_argument("--source", nargs="+", required=True, help="Image paths or directories to inspect.")
    parser.add_argument("--model", type=str, default=None, help="Path to trained weights (.pt).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution (default: 640).")
    parser.add_argument("--output-dir", type=str, default="runs/predict_seatbelt", help="Output folder.")
    parser.add_argument("--show", action="store_true", help="Show each annotated image in a preview window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = resolve_model_weights(args.model)
    image_paths = collect_image_paths(args.source)
    if not image_paths:
        print("[ERROR] No valid images found to process.")
        sys.exit(1)

    run_image_inference(
        model_path=model_path,
        image_paths=image_paths,
        output_dir=Path(args.output_dir),
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        show_window=args.show,
    )


if __name__ == "__main__":
    main()
