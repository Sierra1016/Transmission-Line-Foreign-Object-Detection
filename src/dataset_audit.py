from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import hashlib
import json
import csv


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "dataset_pole_foreign_objects"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "week1"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# Utility functions
# ============================================================

def calculate_md5(file_path: Path) -> str:
    """Calculate the MD5 hash of a file."""
    md5 = hashlib.md5()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)

    return md5.hexdigest()


def get_image_files():
    """Collect all image files from class folders."""
    image_files = []

    for file_path in DATASET_DIR.rglob("*"):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            image_files.append(file_path)

    return sorted(image_files)


def inspect_images(image_files):
    """Inspect image dimensions, format, corruption and duplicates."""

    class_counts = Counter()
    format_counts = Counter()
    resolution_counts = Counter()

    corrupted_images = []
    image_records = []

    hash_groups = defaultdict(list)

    for image_path in image_files:

        relative_path = image_path.relative_to(DATASET_DIR)

        # First folder is treated as the class name
        class_name = relative_path.parts[0]

        class_counts[class_name] += 1

        try:
            with Image.open(image_path) as img:
                width, height = img.size
                image_format = img.format

                # verify() checks file integrity
                img.verify()

            format_counts[image_format] += 1
            resolution_counts[f"{width}x{height}"] += 1

            file_hash = calculate_md5(image_path)

            hash_groups[file_hash].append(str(relative_path))

            image_records.append(
                {
                    "file": str(relative_path),
                    "class": class_name,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "md5": file_hash,
                }
            )

        except Exception as exc:
            corrupted_images.append(
                {
                    "file": str(relative_path),
                    "error": str(exc),
                }
            )

    duplicate_groups = [
        files
        for files in hash_groups.values()
        if len(files) > 1
    ]

    return {
        "class_counts": dict(class_counts),
        "format_counts": dict(format_counts),
        "resolution_counts": dict(resolution_counts),
        "corrupted_images": corrupted_images,
        "duplicate_groups": duplicate_groups,
        "image_records": image_records,
    }


def inspect_yolo_labels(image_files):
    """Check whether YOLO .txt labels exist."""

    txt_files = list(DATASET_DIR.rglob("*.txt"))

    matched_labels = 0
    missing_labels = []

    txt_stems = {
        txt_file.stem
        for txt_file in txt_files
    }

    for image_path in image_files:

        if image_path.stem in txt_stems:
            matched_labels += 1
        else:
            missing_labels.append(
                str(image_path.relative_to(DATASET_DIR))
            )

    return {
        "txt_label_count": len(txt_files),
        "matched_image_label_pairs": matched_labels,
        "missing_label_count": len(missing_labels),
        "missing_labels": missing_labels,
    }


def inspect_generation_log():
    """Inspect generation_log.jsonl if present."""

    log_path = DATASET_DIR / "generation_log.jsonl"

    if not log_path.exists():
        return {
            "log_exists": False,
            "total_records": 0,
            "status_counts": {},
        }

    status_counts = Counter()
    category_counts = Counter()

    total_records = 0
    invalid_records = []

    with open(
        log_path,
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

                total_records += 1

                status = record.get(
                    "status",
                    "unknown",
                )

                category = record.get(
                    "category",
                    "unknown",
                )

                status_counts[status] += 1
                category_counts[category] += 1

            except json.JSONDecodeError as exc:
                invalid_records.append(
                    {
                        "line": line_number,
                        "error": str(exc),
                    }
                )

    return {
        "log_exists": True,
        "total_records": total_records,
        "status_counts": dict(status_counts),
        "category_counts": dict(category_counts),
        "invalid_records": invalid_records,
    }


def save_image_csv(image_records):
    """Save image metadata to CSV."""

    csv_path = OUTPUT_DIR / "image_inventory.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "class",
                "width",
                "height",
                "format",
                "md5",
            ],
        )

        writer.writeheader()
        writer.writerows(image_records)

    return csv_path


def main():

    print("=" * 60)
    print("Transmission Line Foreign Object Dataset Audit")
    print("=" * 60)

    print(f"\nProject root:\n{PROJECT_ROOT}")
    print(f"\nDataset directory:\n{DATASET_DIR}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"\nDataset directory does not exist:\n{DATASET_DIR}"
        )

    # --------------------------------------------------------
    # Image audit
    # --------------------------------------------------------

    image_files = get_image_files()

    print(f"\nTotal images: {len(image_files)}")

    image_result = inspect_images(image_files)

    print("\nClass distribution:")

    for class_name, count in sorted(
        image_result["class_counts"].items()
    ):
        print(f"  {class_name}: {count}")

    print("\nImage formats:")

    for fmt, count in image_result[
        "format_counts"
    ].items():
        print(f"  {fmt}: {count}")

    print("\nImage resolutions:")

    for resolution, count in image_result[
        "resolution_counts"
    ].items():
        print(f"  {resolution}: {count}")

    print(
        "\nCorrupted images:",
        len(image_result["corrupted_images"]),
    )

    print(
        "Duplicate groups:",
        len(image_result["duplicate_groups"]),
    )

    # --------------------------------------------------------
    # Label audit
    # --------------------------------------------------------

    label_result = inspect_yolo_labels(image_files)

    print("\nYOLO label audit:")

    print(
        "  TXT label files:",
        label_result["txt_label_count"],
    )

    print(
        "  Matched image-label pairs:",
        label_result["matched_image_label_pairs"],
    )

    print(
        "  Images without labels:",
        label_result["missing_label_count"],
    )

    # --------------------------------------------------------
    # Generation log audit
    # --------------------------------------------------------

    generation_result = inspect_generation_log()

    print("\nGeneration log:")

    print(
        "  Exists:",
        generation_result["log_exists"],
    )

    print(
        "  Total records:",
        generation_result["total_records"],
    )

    print(
        "  Status counts:",
        generation_result["status_counts"],
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    report = {
        "dataset_directory": str(DATASET_DIR),
        "total_images": len(image_files),
        "image_audit": {
            "class_counts":
                image_result["class_counts"],

            "format_counts":
                image_result["format_counts"],

            "resolution_counts":
                image_result["resolution_counts"],

            "corrupted_images":
                image_result["corrupted_images"],

            "duplicate_groups":
                image_result["duplicate_groups"],
        },

        "label_audit": label_result,

        "generation_log":
            generation_result,
    }

    json_path = (
        OUTPUT_DIR
        / "dataset_audit.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_path = save_image_csv(
        image_result["image_records"]
    )

    print("\n" + "=" * 60)
    print("Audit completed")
    print("=" * 60)

    print(f"\nJSON report:\n{json_path}")
    print(f"\nImage inventory:\n{csv_path}")


if __name__ == "__main__":
    main()