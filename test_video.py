"""
Video Testing & Inference Pipeline for Unified YOLO26 Model
============================================================
Runs real-time object detection on downloaded or local video files (or live webcam),
annotates each frame with custom high-visibility bounding boxes and a status HUD,
and saves the annotated output video.

Detects all 6 classes:
  - Road Defects: 'Cracks', 'pothole'
  - Seat Belt Compliance: 'DSeatBelt', 'PSeatBelt'
  - Safety Violations:    'DNo-SeatBelt', 'PNo-SeatBelt' (High-visibility Red Alert)

Usage:
    # 1. Test on a local video file (Road or In-Cabin footage):
    python test_video.py --source "path/to/my_video.mp4"

    # 2. Automatically download a sample dashcam video and run test:
    python test_video.py --download-sample

    # 3. Test with live video preview window on screen:
    python test_video.py --source "path/to/video.mp4" --show

    # 4. Test live webcam feed:
    python test_video.py --source 0 --show

    # 5. Test using the Unified Nano model instead of Small:
    python test_video.py --source "path/to/video.mp4" --model "runs/detect/runs/detect/unified_nano_300ep_640/weights/best.pt"
"""

import os
import sys
import time
import argparse
import urllib.request
from pathlib import Path
from typing import Dict, Tuple, Optional

import cv2
import numpy as np


# High-visibility BGR color palette for each class
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    # Violations (Bright Red / Orange-Red alert)
    "DNo-SeatBelt": (30, 30, 235),      # Red
    "PNo-SeatBelt": (0, 69, 255),       # Orange-Red
    # Compliant (Bright Emerald Green / Lime)
    "DSeatBelt":    (50, 205, 50),      # Lime Green
    "PSeatBelt":    (0, 220, 100),      # Emerald Green
    # Road Defects
    "pothole":      (0, 215, 255),      # Bright Amber / Gold
    "Cracks":       (235, 145, 30),     # Cyan / Sky Blue
}
DEFAULT_COLOR = (200, 200, 200)

# Default model path pointing to the top-performing Small model
DEFAULT_MODEL_PATH = (
    Path("runs/detect/runs/detect/unified_yolo26s_300ep_640/weights/best.pt")
)
FALLBACK_NANO_PATH = (
    Path("runs/detect/runs/detect/unified_nano_300ep_640/weights/best.pt")
)


def resolve_model_weights(user_model_path: Optional[str]) -> Path:
    """
    Finds the best available trained model weights.
    """
    if user_model_path and Path(user_model_path).exists():
        return Path(user_model_path).resolve()

    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH.resolve()

    if FALLBACK_NANO_PATH.exists():
        return FALLBACK_NANO_PATH.resolve()

    # Search for any best.pt in runs/
    candidates = list(Path("runs").rglob("best.pt"))
    if candidates:
        print(f"[INFO] Auto-selected available trained model: {candidates[0]}")
        return candidates[0].resolve()

    raise FileNotFoundError(
        "Could not find any trained model weights. Please pass --model path/to/best.pt."
    )


def download_sample_video(dest_dir: Path) -> Path:
    """
    Downloads a lightweight royalty-free sample dashcam/driving clip for testing.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    sample_file = dest_dir / "sample_traffic_drive.mp4"

    if sample_file.exists() and sample_file.stat().st_size > 500000:
        print(f"[INFO] Sample video already cached at: {sample_file}")
        return sample_file

    sample_url = (
        "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4"
    )
    print(f"[INFO] Downloading sample test video from:\n       {sample_url}")
    print("[INFO] Please wait...")

    try:
        def reporthook(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                sys.stdout.write(f"\r[INFO] Download Progress: {min(percent, 100)}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(sample_url, sample_file, reporthook)
        print("\n[INFO] Sample video downloaded successfully!")
        return sample_file
    except Exception as exc:
        raise RuntimeError(f"Failed to download sample video: {exc}")


def draw_hud(frame: np.ndarray, counts: Dict[str, int], current_fps: float) -> np.ndarray:
    """
    Draws a sleek translucent HUD bar at the top of the video frame.
    """
    h, w = frame.shape[:2]
    hud_height = 46

    # Create semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_height), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # HUD text items
    violations = counts.get("DNo-SeatBelt", 0) + counts.get("PNo-SeatBelt", 0)
    belted = counts.get("DSeatBelt", 0) + counts.get("PSeatBelt", 0)
    defects = counts.get("pothole", 0) + counts.get("Cracks", 0)

    # 1. System / FPS
    cv2.putText(
        frame,
        f"YOLO26 Unified | {current_fps:.1f} FPS",
        (15, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # 2. Violations alert badge
    viol_color = (0, 0, 255) if violations > 0 else (160, 160, 160)
    cv2.putText(
        frame,
        f"VIOLATIONS: {violations}",
        (w // 2 - 140, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        viol_color,
        2,
        cv2.LINE_AA,
    )

    # 3. Belted & Road defects count
    cv2.putText(
        frame,
        f"Belted: {belted}  |  Road Defects: {defects}",
        (w - 380, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return frame


def draw_detection(
    frame: np.ndarray,
    box: np.ndarray,
    cls_name: str,
    conf: float,
) -> None:
    """
    Draws a high-visibility bounding box and stylized label tag.
    """
    x1, y1, x2, y2 = map(int, box)
    color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

    # Box outline
    thickness = 2
    if "No-SeatBelt" in cls_name:
        thickness = 3  # Thicker border for violations
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label text & background pill
    label = f"{cls_name} {conf:.2f}"
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    )

    # Position label above or inside box
    lbl_y1 = max(0, y1 - text_h - 8)
    lbl_y2 = y1
    lbl_x2 = x1 + text_w + 10

    cv2.rectangle(frame, (x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 5, lbl_y2 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0) if (color[1] > 180 or color[2] > 180) else (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def process_video(
    model_path: Path,
    source: str,
    output_dir: Path,
    conf_thresh: float = 0.45,
    iou_thresh: float = 0.45,
    imgsz: int = 640,
    show_window: bool = False,
    max_frames: Optional[int] = None,
) -> Path:
    """
    Processes video stream, runs YOLO26 inference, writes annotated frames to disk.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' is not installed. Run: pip install ultralytics")
        sys.exit(1)

    print("=" * 65)
    print(f"[INFO] Loading YOLO model: {model_path}")
    model = YOLO(str(model_path))

    # Detect device
    try:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
        dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[INFO] Execution Device : {dev_name} (cuda:{device})")
    except Exception:
        device = "0"

    # Open video capture
    is_webcam = source.isdigit() or source == "0"
    cap_source = int(source) if is_webcam else source
    cap = cv2.VideoCapture(cap_source)

    if not cap.isOpened():
        raise IOError(f"Could not open video source: {source}")

    # Video properties
    src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    output_dir.mkdir(parents=True, exist_ok=True)
    src_stem = "webcam" if is_webcam else Path(source).stem
    out_path = output_dir / f"{src_stem}_annotated.mp4"

    # OpenCV VideoWriter with MP4 codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (src_width, src_height))

    print(f"[INFO] Input Resolution : {src_width}x{src_height} @ {fps:.1f} FPS")
    if total_frames > 0:
        print(f"[INFO] Total Video Frames: {total_frames}")
    print(f"[INFO] Output Destination: {out_path}")
    print("=" * 65)
    print("[INFO] Processing video frames... Press 'Q' in preview window to stop early.")

    frame_idx = 0
    t_start = time.time()
    total_detections_summary: Dict[str, int] = {}
    fps_smooth = fps

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            t_frame_start = time.time()

            # Run YOLO inference
            results = model.predict(
                source=frame,
                conf=conf_thresh,
                iou=iou_thresh,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )[0]

            # Count and draw detections
            frame_counts: Dict[str, int] = {}
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                confs = results.boxes.conf.cpu().numpy()

                for box, cls_idx, cscore in zip(boxes, classes, confs):
                    cname = model.names.get(cls_idx, f"class_{cls_idx}")
                    frame_counts[cname] = frame_counts.get(cname, 0) + 1
                    total_detections_summary[cname] = (
                        total_detections_summary.get(cname, 0) + 1
                    )
                    draw_detection(frame, box, cname, cscore)

            # Compute smoothed FPS
            t_frame_end = time.time()
            instant_fps = 1.0 / max(t_frame_end - t_frame_start, 1e-4)
            fps_smooth = 0.9 * fps_smooth + 0.1 * instant_fps

            # Render HUD overlay
            frame = draw_hud(frame, frame_counts, fps_smooth)

            # Save annotated frame
            writer.write(frame)

            # Optional live window preview
            if show_window:
                cv2.imshow("YOLO26 Unified Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\n[INFO] Stopped early by user.")
                    break

            # Progress log every 30 frames
            if frame_idx % 30 == 0 or frame_idx == total_frames:
                pct = (
                    f" ({frame_idx*100//total_frames}%)"
                    if total_frames > 0
                    else ""
                )
                print(
                    f"  - Frame {frame_idx}/{total_frames if total_frames > 0 else '?'}{pct} | "
                    f"Speed: {fps_smooth:.1f} FPS"
                )

    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    total_time = time.time() - t_start
    avg_fps = frame_idx / max(total_time, 1e-4)

    print("=" * 65)
    print("[INFO] VIDEO PROCESSING FINISHED SUCCESSFULLY!")
    print(f"[INFO] Total Frames Processed: {frame_idx}")
    print(f"[INFO] Total Processing Time : {total_time:.2f} seconds ({avg_fps:.1f} avg FPS)")
    print("[INFO] Total Objects Detected:")
    if total_detections_summary:
        for cname, count in sorted(total_detections_summary.items()):
            alert = " [VIOLATION!]" if "No-SeatBelt" in cname else ""
            print(f"  - {cname:15s}: {count:5d}{alert}")
    else:
        print("  - No objects detected above confidence threshold.")
    print(f"[INFO] Annotated Video Saved at: {out_path.resolve()}")
    print("=" * 65)

    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run unified YOLO26 model on video and save annotated output."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to video file (.mp4, .avi, .mkv), video URL, or '0' for webcam.",
    )
    parser.add_argument(
        "--download-sample",
        action="store_true",
        help="Automatically download a sample dashcam video and run detection on it.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to trained model weights (defaults to unified YOLO26-Small best.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Confidence detection threshold (default: 0.45).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IOU overlap threshold (default: 0.45).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (default: 640).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/predict_videos",
        help="Directory to save the annotated video (default: runs/predict_videos).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live preview window while processing.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Limit number of frames to process (useful for quick testing).",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Determine input video source
    if args.download_sample:
        video_source = str(download_sample_video(Path("test_videos")))
    elif args.source:
        video_source = args.source
    else:
        # Check if any videos exist in test_videos or datasets
        existing_vids = list(Path("test_videos").glob("*.mp4")) if Path("test_videos").exists() else []
        if existing_vids:
            video_source = str(existing_vids[0])
            print(f"[INFO] Using existing test video: {video_source}")
        else:
            print("[INFO] No video source specified. Downloading sample test video...")
            video_source = str(download_sample_video(Path("test_videos")))

    # Resolve model weights
    weights_path = resolve_model_weights(args.model)

    # Process and save video
    process_video(
        model_path=weights_path,
        source=video_source,
        output_dir=Path(args.output_dir),
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        show_window=args.show,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
