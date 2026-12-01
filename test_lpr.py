"""
Egyptian License Plate Recognition (LPR) - Arabic Character Mapping & Video Testing
====================================================================================
Runs the trained LPR model (lpr.pt) on traffic video (plates.MP4),
groups detected characters per vehicle, maps Latin/English labels to Arabic characters
and Eastern Arabic numerals, and renders a stylized cyan badge overlay above the plate
matching official Egyptian license plate styling:

    Example overlay:  [  ٢٤٧٦   ك ح ص  ]
    (Numbers on left, Arabic letters on right, enclosed in a dark cyan-bordered badge)

Defaults:
    Model : C:\\Users\\gpuUser\\Documents\\defectsfinetune\\lpr.pt
    Video : C:\\Users\\gpuUser\\Documents\\defectsfinetune\\plates.MP4
    Output: runs/predict_lpr/plates_arabic_annotated.mp4

Usage:
    # 1. Run with live preview on screen:
    python test_lpr.py --show

    # 2. Save cropped license plate images for review:
    python test_lpr.py --show --save-crops

    # 3. High-resolution mode for distant plates:
    python test_lpr.py --imgsz 1024 --conf 0.35 --show
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# =====================================================================
# 1. Comprehensive Character Mapping (Latin / Class Name -> Arabic)
# =====================================================================

# Digits: 0-9 to Eastern Arabic Numerals (٠, ١, ٢, ٣, ٤, ٥, ٦, ٧, ٨, ٩)
ARABIC_DIGITS_MAP: Dict[str, str] = {
    "0": "٠", "1": "١", "2": "٢", "3": "٣", "4": "٤",
    "5": "٥", "6": "٦", "7": "٧", "8": "٨", "9": "٩",
    # Pass-through if already Eastern Arabic
    "٠": "٠", "١": "١", "٢": "٢", "٣": "٣", "٤": "٤",
    "٥": "٥", "٦": "٦", "٧": "٧", "٨": "٨", "٩": "٩",
}

# Letters: Standard Egyptian License Plate Alphabet & Roboflow Dataset Classes
ARABIC_LETTERS_MAP: Dict[str, str] = {
    # Direct class names from nn-lx8xc-grkok dataset
    "7aah": "ح",
    "beh": "ب",
    "een": "ع",
    "heeh": "هـ",
    "kaaf": "ك",
    "laam": "ل",
    "meem": "م",
    "noon": "ن",
    "saad": "ص",
    "seen": "س",
    "taa": "ط",
    "wow": "و",
    "yeeh": "ي",
    "alef": "أ",
    "daal": "د",
    "geem": "ج",
    # Kaaf (ك)
    "k": "ك", "K": "ك", "kaf": "ك", "kaaf": "ك", "Kaf": "ك",
    # Haa (ح) or (هـ)
    "h": "ح", "H": "ح", "hah": "ح", "haa": "ح", "Haa": "ح", "7": "ح",
    "heh": "هـ", "he": "هـ", "h2": "هـ",
    # Saad (ص)
    "c": "ص", "C": "ص", "sad": "ص", "saad": "ص", "Sad": "ص", "s2": "ص",
    # Baa (ب)
    "b": "ب", "B": "ب", "baa": "ب", "beh": "ب", "Baa": "ب",
    # Jeem / Geem (ج)
    "g": "ج", "G": "ج", "j": "ج", "J": "ج", "jeem": "ج", "geem": "ج",
    # Daal (د)
    "d": "د", "D": "د", "daal": "د", "dal": "د",
    # Raa (ر)
    "r": "ر", "R": "ر", "raa": "ر", "reh": "ر",
    # Seen (س)
    "s": "س", "S": "س", "seen": "س", "sin": "س",
    # Taa / Tah (ط)
    "t": "ط", "T": "ط", "tah": "ط", "taa": "ط", "teh": "ط",
    # Ain (ع)
    "e": "ع", "E": "ع", "ain": "ع", "ayn": "ع", "3": "ع",
    # Faa (ف)
    "f": "ف", "F": "ف", "faa": "ف", "feh": "ف",
    # Qaaf (ق)
    "q": "ق", "Q": "ق", "qaaf": "ق", "qaf": "ق",
    # Laam (ل)
    "l": "ل", "L": "ل", "laam": "ل", "lam": "ل",
    # Meem (م)
    "m": "م", "M": "م", "meem": "م", "mim": "م",
    # Noon (ن)
    "n": "ن", "N": "ن", "noon": "ن", "nun": "ن",
    # Waaw (و)
    "w": "و", "W": "و", "waaw": "و", "waw": "و",
    # Yaa (ي)
    "y": "ي", "Y": "ي", "yaa": "ي", "yeh": "ي",
    # Alef (أ)
    "a": "أ", "A": "أ", "alef": "أ", "Alef": "أ",
    # Additional Arabic Letters
    "z": "ز", "Z": "ز", "zay": "ز",
    "sh": "ش", "SH": "ش", "sheen": "ش",
    "dad": "ض", "Dad": "ض", "d2": "ض",
    "zah": "ظ", "z2": "ظ",
    "gh": "غ", "ghain": "غ",
    "kh": "خ", "khaa": "خ",
    "th": "ث", "thaa": "ث",
}

# Plate container class names (indicating whole plate boundary)
PLATE_CLASS_NAMES = {
    "plate", "license-plate", "license_plate", "car_plate",
    "License Plate", "License_Plate", "License-Plate", "licence_plate",
    "egypt_plate", "plate_box", "plaque",
}

# Vehicle classes (to exclude from character clustering)
VEHICLE_CLASS_NAMES = {
    "car", "vehicle", "truck", "bus", "auto", "automobile", "motorcycle",
}

# Cyan theme colors matching the user's reference image
CYAN_BGR = (255, 225, 0)      # High-visibility Aqua/Cyan in BGR (OpenCV)
CYAN_RGB = (0, 225, 255)      # Bright Cyan in RGB (PIL)
DARK_BG_BGR = (18, 18, 22)    # Dark background for the text badge


# =====================================================================
# 2. Arabic Font Loader
# =====================================================================

def get_arabic_font(size: int = 24) -> ImageFont.FreeTypeFont:
    """
    Loads a clean Arabic-compatible font from the Windows font directory.
    """
    windows_fonts = [
        r"C:\Windows\Fonts\arialbd.ttf",   # Arial Bold
        r"C:\Windows\Fonts\arial.ttf",     # Arial Regular
        r"C:\Windows\Fonts\tahomabd.ttf",  # Tahoma Bold
        r"C:\Windows\Fonts\tahoma.ttf",    # Tahoma Regular
        r"C:\Windows\Fonts\segoeuib.ttf",  # Segoe UI Bold
        r"C:\Windows\Fonts\segoeui.ttf",   # Segoe UI Regular
    ]
    for font_path in windows_fonts:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue

    # Fallback to default
    try:
        return ImageFont.load_default()
    except Exception:
        return None


# =====================================================================
# 3. Helper: Map Class Name to Arabic Character & Type
# =====================================================================

def map_character(raw_name: str) -> Tuple[str, str]:
    """
    Maps a raw model class name to an Arabic character.
    Returns: (mapped_char, char_type) where char_type in ['digit', 'letter', 'plate', 'vehicle', 'unknown']
    """
    clean = str(raw_name).strip()

    # Check if vehicle (car, truck, etc.)
    if clean.lower() in VEHICLE_CLASS_NAMES:
        return clean, "vehicle"

    # Check if whole plate container
    if clean.lower() in {p.lower() for p in PLATE_CLASS_NAMES}:
        return clean, "plate"

    # 1. Check Digits
    if clean in ARABIC_DIGITS_MAP:
        return ARABIC_DIGITS_MAP[clean], "digit"
    if clean.isdigit():
        return "".join(ARABIC_DIGITS_MAP.get(d, d) for d in clean), "digit"

    # 2. Check Letters
    if clean in ARABIC_LETTERS_MAP:
        return ARABIC_LETTERS_MAP[clean], "letter"
    if clean.lower() in ARABIC_LETTERS_MAP:
        return ARABIC_LETTERS_MAP[clean.lower()], "letter"

    # Check if already Arabic Unicode
    if any("\u0600" <= c <= "\u06FF" for c in clean):
        return clean, "letter"

    return clean, "unknown"


# =====================================================================
# 4. Grouping & Plate Text Assembly
# =====================================================================

def assemble_egyptian_plate_text(chars: List[Dict[str, Any]]) -> str:
    """
    Takes a list of character detections on a single plate and formats
    the official Egyptian plate string:
        Digits on Left, Arabic Letters on Right (e.g. "٢٤٧٦  ك ح ص")
    """
    digits = [c for c in chars if c["type"] == "digit"]
    letters = [c for c in chars if c["type"] == "letter"]

    # Sort digits left-to-right by horizontal X center
    digits.sort(key=lambda c: c["box"][0])
    digits_str = "".join(c["char"] for c in digits)

    # Sort letters left-to-right by horizontal X center
    letters.sort(key=lambda c: c["box"][0])
    letters_str = " ".join(c["char"] for c in letters)

    if digits_str and letters_str:
        return f"{digits_str}  {letters_str}"
    elif letters_str:
        return letters_str
    elif digits_str:
        return digits_str
    else:
        # Fallback to horizontal sorted characters
        chars.sort(key=lambda c: c["box"][0])
        return " ".join(c["char"] for c in chars)


def filter_overlapping_chars(chars: List[Dict[str, Any]], iou_thresh: float = 0.35) -> List[Dict[str, Any]]:
    """Removes lower-confidence characters overlapping heavily on the plate."""
    if not chars:
        return []
    sorted_chars = sorted(chars, key=lambda c: -c["conf"])
    keep = []
    for c in sorted_chars:
        box_c = c["box"]
        overlap = False
        for k in keep:
            box_k = k["box"]
            x1 = max(box_c[0], box_k[0])
            x2 = min(box_c[2], box_k[2])
            w_c = box_c[2] - box_c[0]
            w_k = box_k[2] - box_k[0]
            if x2 > x1:
                inter_w = x2 - x1
                if inter_w / max(min(w_c, w_k), 1.0) > iou_thresh:
                    overlap = True
                    break
        if not overlap:
            keep.append(c)
    return keep


def group_detections_by_plate(
    boxes: np.ndarray,
    classes: np.ndarray,
    confs: np.ndarray,
    model_names: Dict[int, str],
    frame: Optional[np.ndarray] = None,
    model: Optional[Any] = None,
    device: str = "0",
) -> List[Dict[str, Any]]:
    """
    Groups character detections into unified license plates.
    Handles:
      Case A: Model detects a plate box + character boxes.
      Case B: Two-Stage Zoom: When plate is distant/small and full frame missed
              character details, crops the high-res plate from the native frame
              and runs a localized high-resolution inference pass.
      Case C: Model only detects character boxes (computes bounding envelope).
    """
    detections: List[Dict[str, Any]] = []

    for box, cls_idx, conf in zip(boxes, classes, confs):
        raw_name = model_names.get(int(cls_idx), str(cls_idx))
        mapped_char, char_type = map_character(raw_name)

        detections.append({
            "box": box,
            "raw_name": raw_name,
            "char": mapped_char,
            "type": char_type,
            "conf": float(conf),
            "center": ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0),
        })

    plates_list: List[Dict[str, Any]] = []

    # 1. Identify explicit plate boxes if present
    plate_containers = [d for d in detections if d["type"] == "plate"]
    char_items = [d for d in detections if d["type"] in ("digit", "letter")]

    if plate_containers:
        for p in plate_containers:
            px1, py1, px2, py2 = p["box"]
            p_w, p_h = px2 - px1, py2 - py1
            # Characters inside or near plate box from full-frame
            matched = []
            for c in char_items:
                cx, cy = c["center"]
                if (px1 - p_w * 0.15 <= cx <= px2 + p_w * 0.15) and (py1 - p_h * 0.25 <= cy <= py2 + p_h * 0.25):
                    matched.append(c)

            # --- TWO-STAGE HIERARCHICAL PLATE ZOOM ---
            # If full-frame didn't capture characters (distant/small plate in video),
            # crop plate from native high-res frame and run character-level inference!
            if (len(matched) < 2) and frame is not None and model is not None:
                fh, fw = frame.shape[:2]
                cx1 = max(0, int(px1 - p_w * 0.08))
                cy1 = max(0, int(py1 - p_h * 0.15))
                cx2 = min(fw, int(px2 + p_w * 0.08))
                cy2 = min(fh, int(py2 + p_h * 0.15))
                plate_crop = frame[cy1:cy2, cx1:cx2]
                if plate_crop.size > 0 and (cx2 - cx1) >= 15 and (cy2 - cy1) >= 8:
                    try:
                        crop_res = model.predict(
                            plate_crop,
                            imgsz=416,
                            conf=0.18,
                            device=device,
                            verbose=False,
                        )[0]
                        if crop_res.boxes is not None and len(crop_res.boxes) > 0:
                            crop_chars = []
                            for c_box, c_cls, c_conf in zip(
                                crop_res.boxes.xyxy, crop_res.boxes.cls, crop_res.boxes.conf
                            ):
                                raw_cname = model_names.get(int(c_cls), str(c_cls))
                                if raw_cname in ("License Plate", "car"):
                                    continue
                                m_char, m_type = map_character(raw_cname)
                                if m_type in ("digit", "letter"):
                                    cb = c_box.cpu().numpy()
                                    crop_chars.append({
                                        "box": np.array([cb[0] + cx1, cb[1] + cy1, cb[2] + cx1, cb[3] + cy1]),
                                        "raw_name": raw_cname,
                                        "char": m_char,
                                        "type": m_type,
                                        "conf": float(c_conf),
                                        "center": ((cb[0] + cb[2]) / 2.0 + cx1, (cb[1] + cb[3]) / 2.0 + cy1),
                                    })
                            if len(crop_chars) > len(matched):
                                matched = filter_overlapping_chars(crop_chars)
                    except Exception:
                        pass

            plate_text = assemble_egyptian_plate_text(matched) if matched else "EGY PLATE"
            plates_list.append({
                "box": p["box"],
                "text": plate_text,
                "chars": matched,
                "conf": p["conf"],
            })
    else:
        # 2. Cluster character boxes based on spatial proximity
        if not char_items:
            return []

        # Simple clustering: characters on the same plate share similar Y coords and nearby X coords
        char_items.sort(key=lambda c: c["box"][0])
        clusters: List[List[Dict[str, Any]]] = []

        for c in char_items:
            placed = False
            for cluster in clusters:
                # Compare with cluster bounding box
                cl_x1 = min(item["box"][0] for item in cluster)
                cl_x2 = max(item["box"][2] for item in cluster)
                cl_y1 = min(item["box"][1] for item in cluster)
                cl_y2 = max(item["box"][3] for item in cluster)
                cl_h = max(item["box"][3] - item["box"][1] for item in cluster)

                # If vertically aligned and horizontally reasonably close
                cx, cy = c["center"]
                if (cl_y1 - cl_h * 1.2 <= cy <= cl_y2 + cl_h * 1.2) and (cl_x1 - cl_h * 4.0 <= cx <= cl_x2 + cl_h * 4.0):
                    cluster.append(c)
                    placed = True
                    break

            if not placed:
                clusters.append([c])

        for cluster in clusters:
            # Envelope box with comfortable margin
            bx1 = max(0, min(c["box"][0] for c in cluster) - 6)
            by1 = max(0, min(c["box"][1] for c in cluster) - 6)
            bx2 = max(c["box"][2] for c in cluster) + 6
            by2 = max(c["box"][3] for c in cluster) + 6

            plate_text = assemble_egyptian_plate_text(cluster)
            avg_conf = sum(c["conf"] for c in cluster) / len(cluster)

            plates_list.append({
                "box": np.array([bx1, by1, bx2, by2]),
                "text": plate_text,
                "chars": cluster,
                "conf": avg_conf,
            })

    return plates_list


# =====================================================================
# 5. Drawing: Stylized Egyptian Badge Overlay
# =====================================================================

def draw_egyptian_plate_overlay(
    frame: np.ndarray,
    plate_box: np.ndarray,
    plate_text: str,
    font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """
    Renders the exact badge design from the reference image:
      1. Cyan bounding box around the physical plate.
      2. Dark rectangular badge directly on top of the plate with a solid cyan border.
      3. Crisp cyan Arabic text (numbers on left, letters on right).
    """
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2 = map(int, plate_box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_frame, x2), min(h_frame, y2)

    plate_w = x2 - x1
    plate_h = y2 - y1

    if plate_w <= 0 or plate_h <= 0:
        return frame

    # 1. Draw Cyan Bounding Box around plate
    cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN_BGR, 2)

    # 2. Calculate badge dimensions
    # Measure text size using PIL
    dummy_img = Image.new("RGB", (10, 10))
    dummy_draw = ImageDraw.Draw(dummy_img)

    try:
        bbox = dummy_draw.textbbox((0, 0), plate_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        text_w = len(plate_text) * 16
        text_h = 24

    pad_x = 16
    pad_y = 6
    badge_w = max(plate_w + 16, text_w + pad_x * 2)
    badge_h = text_h + pad_y * 2 + 6

    # Position badge directly above the plate (or inside top if near frame boundary)
    badge_x1 = int((x1 + x2) / 2.0 - badge_w / 2.0)
    badge_x2 = badge_x1 + badge_w

    # Clamp horizontal bounds
    if badge_x1 < 4:
        badge_x2 += (4 - badge_x1)
        badge_x1 = 4
    if badge_x2 > w_frame - 4:
        badge_x1 -= (badge_x2 - (w_frame - 4))
        badge_x2 = w_frame - 4

    badge_y2 = y1 - 2
    badge_y1 = badge_y2 - badge_h

    if badge_y1 < 4:  # Near top edge of video -> flip inside plate
        badge_y1 = y1 + 2
        badge_y2 = badge_y1 + badge_h

    badge_x1, badge_y1 = max(0, badge_x1), max(0, badge_y1)
    badge_x2, badge_y2 = min(w_frame, badge_x2), min(h_frame, badge_y2)

    # 3. Draw Dark Badge Background with Cyan Border
    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), DARK_BG_BGR, -1)
    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), CYAN_BGR, 2)

    # 4. Render Arabic Text inside Badge using PIL
    badge_crop = frame[badge_y1:badge_y2, badge_x1:badge_x2]
    if badge_crop.size > 0:
        crop_rgb = cv2.cvtColor(badge_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(crop_rgb)
        draw = ImageDraw.Draw(pil_img)

        # Center text inside badge
        pos_x = max(pad_x // 2, (badge_w - text_w) // 2)
        pos_y = max(pad_y // 2, (badge_h - text_h) // 2 - 2)

        draw.text((pos_x, pos_y), plate_text, font=font, fill=CYAN_RGB)

        # Write back to OpenCV frame
        annotated_crop = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        frame[badge_y1:badge_y2, badge_x1:badge_x2] = annotated_crop

    return frame


def get_model_tag(model_path: Path) -> str:
    """Extracts a descriptive short name from model path."""
    if len(model_path.parents) >= 2 and model_path.name in ("best.pt", "last.pt"):
        return model_path.parents[1].name
    return model_path.stem


def draw_top_hud(
    frame: np.ndarray,
    active_plates: int,
    total_detections: int,
    fps: float,
    model_tag: str = "Egyptian LPR",
) -> np.ndarray:
    """
    Renders top status banner.
    """
    w = frame.shape[1]
    hud_h = 42

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (12, 12, 16), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(
        frame,
        f"LPR [{model_tag}] | {fps:.1f} FPS",
        (15, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Plates in View: {active_plates}",
        (w // 2 - 90, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        CYAN_BGR if active_plates > 0 else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Total Detected: {total_detections}",
        (w - 240, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    return frame


# =====================================================================
# 6. Main Video Processing Loop
# =====================================================================

def process_video_with_arabic_lpr(
    model_path: Path,
    video_path: Path,
    output_dir: Path,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    imgsz: int = 640,
    show_window: bool = False,
    save_crops: bool = False,
    font_size: int = 24,
    output_name: Optional[str] = None,
) -> Path:
    """
    Processes video stream, recognizes license plates, maps characters to Arabic,
    and exports the annotated video.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' is not installed. Run: pip install ultralytics")
        sys.exit(1)

    print("=" * 65)
    print(f"[INFO] Loading LPR Model : {model_path.resolve()}")
    model = YOLO(str(model_path.resolve()))
    model_tag = get_model_tag(model_path)

    # Print classes recognized by model
    model_names = model.names if hasattr(model, "names") else {}
    print(f"[INFO] Raw Model Classes : {model_names}")
    print("[INFO] Sample Arabic Mappings:")
    sample_mappings = []
    for idx, cname in list(model_names.items())[:12]:
        mapped, ctype = map_character(cname)
        sample_mappings.append(f"{cname} -> {mapped}")
    print("       " + ", ".join(sample_mappings))

    # Detect accelerator
    try:
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[INFO] Device            : {device_name} (cuda:{device})")
    except Exception:
        device = "0"

    # Load Arabic font
    arabic_font = get_arabic_font(font_size)
    print(f"[INFO] Arabic Font Loaded: {arabic_font.getname() if hasattr(arabic_font, 'getname') else 'TrueType Font'}")

    # Open video
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path.resolve()))
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_name:
        out_video_path = output_dir / output_name
    else:
        out_video_path = output_dir / f"{video_path.stem}_{model_tag}.mp4"

    crops_dir = output_dir / f"crops_{model_tag}"
    if save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Cropped Plates Dir: {crops_dir}")

    # OpenCV VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (src_w, src_h))

    print(f"[INFO] Video Resolution  : {src_w}x{src_h} @ {fps:.1f} FPS")
    print(f"[INFO] Total Video Frames: {total_frames}")
    print(f"[INFO] Output Video Path : {out_video_path}")
    print("=" * 65)
    print("[INFO] Processing frames with Arabic plate labels... Press 'Q' to quit preview.")

    frame_idx = 0
    t_start = time.time()
    total_detections_count = 0
    all_seen_plates: Dict[str, int] = {}
    fps_smooth = fps

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            t_frame_start = time.time()

            # YOLO inference
            results = model.predict(
                source=frame,
                conf=conf_thresh,
                iou=iou_thresh,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )[0]

            plates_in_frame = 0

            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                classes = results.boxes.cls.cpu().numpy().astype(int)
                confs = results.boxes.conf.cpu().numpy()

                # Group individual character/plate detections into assembled Egyptian plates
                grouped_plates = group_detections_by_plate(
                    boxes=boxes,
                    classes=classes,
                    confs=confs,
                    model_names=model_names,
                    frame=frame,
                    model=model,
                    device=device,
                )

                plates_in_frame = len(grouped_plates)

                for p_idx, plate_info in enumerate(grouped_plates):
                    total_detections_count += 1
                    p_box = plate_info["box"]
                    p_text = plate_info["text"]

                    all_seen_plates[p_text] = all_seen_plates.get(p_text, 0) + 1

                    # Save high-res crop if requested
                    if save_crops:
                        px1, py1, px2, py2 = map(int, p_box)
                        px1, py1 = max(0, px1), max(0, py1)
                        px2, py2 = min(src_w, px2), min(src_h, py2)
                        crop = frame[py1:py2, px1:px2]
                        if crop.size > 0:
                            clean_text = "".join(c for c in p_text if c.isalnum() or c in "٠١٢٣٤٥٦٧٨٩")
                            crop_filename = crops_dir / f"plate_f{frame_idx:05d}_{p_idx}_{clean_text}.jpg"
                            cv2.imwrite(str(crop_filename), crop)

                    # Draw Cyan Box & Egyptian Arabic Label Badge
                    frame = draw_egyptian_plate_overlay(
                        frame=frame,
                        plate_box=p_box,
                        plate_text=p_text,
                        font=arabic_font,
                    )

            # Smooth FPS
            t_frame_end = time.time()
            instant_fps = 1.0 / max(t_frame_end - t_frame_start, 1e-4)
            fps_smooth = 0.9 * fps_smooth + 0.1 * instant_fps

            # Render top HUD banner
            frame = draw_top_hud(frame, plates_in_frame, total_detections_count, fps_smooth, model_tag=model_tag)

            # Save annotated frame
            writer.write(frame)

            # Optional live preview (auto-fit tall/4K video to screen without altering saved output)
            if show_window:
                disp = frame
                if frame.shape[0] > 900:
                    scale = 900.0 / frame.shape[0]
                    disp = cv2.resize(frame, (int(frame.shape[1] * scale), 900))
                cv2.imshow("Egyptian LPR - Arabic Plate Tracker", disp)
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
                    f"  - Frame {frame_idx}/{total_frames}{pct} | "
                    f"Plates in view: {plates_in_frame} | Speed: {fps_smooth:.1f} FPS"
                )

    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    total_time = time.time() - t_start
    avg_fps = frame_idx / max(total_time, 1e-4)

    print("=" * 65)
    print("[INFO] LPR VIDEO PROCESSING FINISHED SUCCESSFULLY!")
    print(f"[INFO] Total Frames Processed: {frame_idx}")
    print(f"[INFO] Total Processing Time : {total_time:.2f} seconds ({avg_fps:.1f} avg FPS)")
    print(f"[INFO] Total Plate Detections: {total_detections_count}")
    print("[INFO] Unique Plates Spotted Throughout Video:")
    for plate_str, count in sorted(all_seen_plates.items(), key=lambda x: -x[1])[:10]:
        print(f"       [{plate_str}]  (seen in {count} frames)")
    print(f"[INFO] Output Annotated Video: {out_video_path.resolve()}")
    if save_crops:
        print(f"[INFO] Cropped Plate Images  : {crops_dir.resolve()}")
    print("=" * 65)

    return out_video_path


# =====================================================================
# 7. CLI Entrypoint
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Egyptian LPR with Arabic character mapping and stylized overlay."
    )
    # Check for newly trained best weights first
    default_model = "lpr.pt"
    trained_best = Path("runs/detect/runs/detect/lpr_yolo26m/weights/best.pt")
    if trained_best.exists():
        default_model = str(trained_best)

    parser.add_argument(
        "--model",
        type=str,
        default=default_model,
        help=f"Path to trained LPR model weights (default: {default_model}).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="plates.MP4",
        help="Path to input video file (default: plates.MP4).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence detection threshold (default: 0.35).",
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
        help="Inference image resolution (default: 640; use 1024 for small/distant plates).",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=26,
        help="Font size for Arabic plate text badge (default: 26).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs/predict_lpr",
        help="Directory to save output annotated video (default: runs/predict_lpr).",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default=None,
        help="Custom output filename (e.g. carplates_lpr_yolo26n.mp4).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live preview window during processing.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Save high-resolution cropped image files of every detected license plate.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model)
    video_path = Path(args.source)
    output_directory = Path(args.output_dir)

    process_video_with_arabic_lpr(
        model_path=model_path,
        video_path=video_path,
        output_dir=output_directory,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        show_window=args.show,
        save_crops=args.save_crops,
        font_size=args.font_size,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    main()
