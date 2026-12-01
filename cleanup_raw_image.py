import csv
from pathlib import Path
import cv2
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_DIR = Path("folder_all")
OUTPUT_DIR = Path("datasets")
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_CSV = OUTPUT_DIR / "labels.csv"

# True  = white stroke (255) on black background (0)
# False = black stroke (0) on white background (255)
WHITE_TEXT_ON_BLACK = True

# Normalization settings
NORMALIZE_SIZE = True      # Center-crop the character and resize to a uniform canvas
TARGET_SIZE = 64           # Output width & height in pixels
PADDING_RATIO = 0.15       # 15% border padding around the centered character

# Quality filter thresholds (to drop empty, almost-black, or broken images)
MIN_STROKE_RATIO = 0.008   # Drop if white stroke covers < 0.8% of the original canvas
MAX_STROKE_RATIO = 0.85    # Drop if white stroke covers > 85% of the original canvas
MIN_BBOX_RATIO = 0.15      # Drop if the character's width AND height are both < 15% of image size


def read_image_unicode(img_path: Path) -> np.ndarray | None:
    """Reads an image from a Unicode/Khmer path while preserving any alpha channel."""
    try:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception as e:
        print(f"[Error] Could not read {img_path}: {e}")
        return None


def save_image_unicode(img_path: Path, image: np.ndarray) -> bool:
    """Saves an image to disk using NumPy to avoid Windows Unicode path issues."""
    ext = img_path.suffix or ".png"
    success, encoded_img = cv2.imencode(ext, image)
    if success:
        encoded_img.tofile(str(img_path))
    return success


def extract_clean_mask(img: np.ndarray) -> np.ndarray:
    """
    Extracts a binary stroke mask (255 = stroke, 0 = background) using a sensitive
    threshold so faint/anti-aliased strokes are preserved intact.
    """
    mask: np.ndarray | None = None

    # 1. Transparent RGBA PNGs (e.g., lyly_*, Netra_*)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        if alpha.min() < 250 and alpha.max() > 5:
            # Lowered threshold from 30 -> 8 so faint/semi-transparent brush strokes aren't lost
            _, mask = cv2.threshold(alpha, 8, 255, cv2.THRESH_BINARY)
        else:
            img = img[:, :, :3]

    # 2. Opaque RGB / BGR / Grayscale PNGs
    if mask is None:
        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            bgr = img

        h, w = bgr.shape[:2]
        pad = max(1, min(5, h // 4, w // 4))
        corners = np.concatenate(
            [
                bgr[0:pad, 0:pad].reshape(-1, 3),
                bgr[0:pad, w - pad : w].reshape(-1, 3),
                bgr[h - pad : h, 0:pad].reshape(-1, 3),
                bgr[h - pad : h, w - pad : w].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_color = np.median(corners, axis=0).astype(np.float32)

        dist = np.linalg.norm(bgr.astype(np.float32) - bg_color, axis=2)
        bg_brightness = float(np.mean(bg_color))
        # Lowered thresholds (12 for dark bg, 22 for light bg) to capture light/faint strokes
        thresh_val = 12 if bg_brightness < 80 else 22
        _, mask = cv2.threshold(dist.astype(np.uint8), thresh_val, 255, cv2.THRESH_BINARY)

    # 3. Remove only 1-2px isolated sensor/compression dots (preserve thin stroke segments)
    if np.count_nonzero(mask) > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= 3:
                cleaned[labels == label_id] = 255
        mask = cleaned

    return mask


def is_valid_sample(mask: np.ndarray) -> tuple[bool, str]:
    """
    Filters out almost-black images, tiny stray marks, or solid blocks.
    """
    img_h, img_w = mask.shape[:2]
    total_pixels = mask.size
    stroke_pixels = int(np.count_nonzero(mask == 255))
    ratio = stroke_pixels / total_pixels

    if ratio < MIN_STROKE_RATIO:
        return False, f"almost black ({ratio:.3%} stroke)"
    if ratio > MAX_STROKE_RATIO:
        return False, f"over-filled ({ratio:.1%} stroke)"

    coords = cv2.findNonZero(mask)
    if coords is None:
        return False, "empty mask"

    _, _, bw, bh = cv2.boundingRect(coords)
    if (bw / img_w) < MIN_BBOX_RATIO and (bh / img_h) < MIN_BBOX_RATIO:
        return False, f"tiny stray dot ({bw}x{bh}px)"

    return True, "ok"


def normalize_character(mask: np.ndarray, target_size: int = 64, pad_ratio: float = 0.15) -> np.ndarray:
    """
    Crops around the character bounding box, preserves aspect ratio,
    centers it on a square black canvas, and keeps crisp binary values.
    """
    coords = cv2.findNonZero(mask)
    if coords is None:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    crop = mask[y : y + h, x : x + w]

    inner_size = max(1, int(round(target_size * (1.0 - 2.0 * pad_ratio))))
    scale = inner_size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized

    # Lower binarization cutoff (40 instead of 64) so thin strokes don't break when downscaled
    _, canvas = cv2.threshold(canvas, 40, 255, cv2.THRESH_BINARY)
    return canvas


def main() -> None:
    if not INPUT_DIR.exists():
        print(f"Input directory '{INPUT_DIR}' not found.")
        return

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    png_files = sorted(
        f for f in INPUT_DIR.rglob("*.png") if f.parent != INPUT_DIR
    )
    print(f"Found {len(png_files)} images in '{INPUT_DIR}'. Starting cleanup & normalization...")

    records: list[tuple[str, str]] = []
    removed_bad = 0
    read_errors = 0
    valid_idx = 1

    for file_path in png_files:
        label = file_path.parent.name
        raw_img = read_image_unicode(file_path)

        if raw_img is None:
            read_errors += 1
            continue

        mask = extract_clean_mask(raw_img)

        is_valid, reason = is_valid_sample(mask)
        if not is_valid:
            removed_bad += 1
            print(f"[Removed] {file_path.parent.name}/{file_path.name} -> {reason}")
            continue

        if NORMALIZE_SIZE:
            final_img = normalize_character(mask, TARGET_SIZE, PADDING_RATIO)
        else:
            final_img = mask

        if not WHITE_TEXT_ON_BLACK:
            final_img = cv2.bitwise_not(final_img)

        out_filename = f"line_{valid_idx:05d}.png"
        out_path = IMAGES_DIR / out_filename

        if save_image_unicode(out_path, final_img):
            records.append((out_filename, label))
            valid_idx += 1
        else:
            print(f"[Error] Failed to save {out_path}")
            read_errors += 1

    with open(LABELS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "text"])
        writer.writerows(records)

    print("\n--- Summary ---")
    print(f"Saved valid images : {len(records)}")
    print(f"Removed bad/empty  : {removed_bad}")
    print(f"Read/write errors  : {read_errors}")
    print(f"Images directory   : {IMAGES_DIR}")
    print(f"Labels CSV         : {LABELS_CSV}")


if __name__ == "__main__":
    main()