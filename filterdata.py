from collections import defaultdict
import csv
from pathlib import Path
import random
import shutil

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_DIR = Path("datasets_raw")
INPUT_IMAGES_DIR = INPUT_DIR / "images"
INPUT_LABELS_CSV = INPUT_DIR / "labels.csv"

OUTPUT_DIR = Path("datasets")
OUTPUT_IMAGES_DIR = OUTPUT_DIR / "images"
OUTPUT_LABELS_CSV = OUTPUT_DIR / "labels.csv"

MAX_SAMPLES_PER_CLASS = 400  # Keep at most 200 images per class (keeps all if <= 200)
SHUFFLE_BEFORE_CAP = True    # True = random 200 samples; False = first 200 samples
RANDOM_SEED = 42             # Ensures reproducible random sampling


def main() -> None:
    if not INPUT_LABELS_CSV.exists() or not INPUT_IMAGES_DIR.exists():
        print(f"Could not find '{INPUT_LABELS_CSV}' or '{INPUT_IMAGES_DIR}'.")
        return

    # 1. Read existing labels.csv and group image paths by class
    samples_by_class: dict[str, list[Path]] = defaultdict(list)
    missing_files = 0

    with open(INPUT_LABELS_CSV, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row["filename"].strip()
            label = row["text"].strip()
            img_path = INPUT_IMAGES_DIR / filename

            if img_path.exists():
                samples_by_class[label].append(img_path)
            else:
                missing_files += 1

    print(f"Loaded {len(samples_by_class)} total classes from '{INPUT_DIR}'.")

    # 2. Cap each class to at most MAX_SAMPLES_PER_CLASS images
    rng = random.Random(RANDOM_SEED)
    selected_classes: dict[str, list[Path]] = {}
    trimmed_images_count = 0

    for label in sorted(samples_by_class.keys()):
        paths = list(samples_by_class[label])
        original_count = len(paths)

        if original_count > MAX_SAMPLES_PER_CLASS:
            if SHUFFLE_BEFORE_CAP:
                rng.shuffle(paths)
            selected = paths[:MAX_SAMPLES_PER_CLASS]
            trimmed_images_count += original_count - MAX_SAMPLES_PER_CLASS
            print(f"[Capped Class] '{label}': {original_count} -> {len(selected)} images")
        else:
            selected = paths
            print(f"[Kept All]     '{label}': {original_count} images (<= {MAX_SAMPLES_PER_CLASS})")

        selected_classes[label] = selected

    # 3. Clear old output folder if it exists so leftover files don't stay behind
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Copy selected images and write new labels.csv
    records: list[tuple[str, str]] = []
    new_idx = 1

    for label, paths in selected_classes.items():
        for src_path in paths:
            out_filename = f"line_{new_idx:05d}.png"
            dst_path = OUTPUT_IMAGES_DIR / out_filename

            shutil.copy2(src_path, dst_path)
            records.append((out_filename, label))
            new_idx += 1

    with open(OUTPUT_LABELS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "text"])
        writer.writerows(records)

    print("\n--- Summary ---")
    print(f"Total classes              : {len(selected_classes)}")
    print(f"Max images per class       : {MAX_SAMPLES_PER_CLASS}")
    print(f"Saved images               : {len(records)}")
    print(f"Excess images excluded     : {trimmed_images_count}")
    if missing_files:
        print(f"Missing files in CSV       : {missing_files}")
    print(f"Output images directory    : {OUTPUT_IMAGES_DIR}")
    print(f"Output labels CSV          : {OUTPUT_LABELS_CSV}")


if __name__ == "__main__":
    main()