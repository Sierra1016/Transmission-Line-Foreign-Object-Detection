from pathlib import Path
import csv
import shutil


# ============================================================
# Week 2 - Annotation Preparation
# Copy raw images into a unified annotation workspace
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "dataset_pole_foreign_objects"
)
ANNOTATION_DIR = PROJECT_ROOT / "data" / "interim" / "annotation"
IMAGE_DIR = ANNOTATION_DIR / "images"
LABEL_DIR = ANNOTATION_DIR / "labels"
MANIFEST_PATH = ANNOTATION_DIR / "annotation_manifest.csv"


# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# Original class names -> standardized English class names
CLASS_MAPPING = {
    "鸟巢": "bird_nest",
    "鸟窝": "bird_nest",
    "bird_nest": "bird_nest",

    "气球": "balloon",
    "balloon": "balloon",

    "塑料袋": "plastic_bag",
    "塑料": "plastic_bag",
    "plastic_bag": "plastic_bag",

    "其他异物": "other_object",
    "其他": "other_object",
    "other_object": "other_object",
}


EXPECTED_COUNTS = {
    "bird_nest": 32,
    "balloon": 38,
    "plastic_bag": 33,
    "other_object": 30,
}


def normalize_class_name(name: str):
    """Map an original directory name to the standardized class name."""
    name = name.strip()
    return CLASS_MAPPING.get(name)


def collect_images(class_dir: Path):
    """Recursively collect supported image files from a class directory."""
    images = []

    for path in class_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)

    return sorted(images)


def main():
    print("=" * 60)
    print("Week 2 - Annotation Dataset Preparation")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Check raw dataset directory
    # --------------------------------------------------------
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found:\n{RAW_DIR}"
        )

    print(f"\nRaw dataset directory:")
    print(f"  {RAW_DIR}")

    # --------------------------------------------------------
    # 2. Create annotation directories
    # --------------------------------------------------------
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 3. Prevent accidental overwrite
    # --------------------------------------------------------
    existing_images = list(IMAGE_DIR.iterdir())
    existing_labels = list(LABEL_DIR.iterdir())

    if existing_images or existing_labels or MANIFEST_PATH.exists():
        raise RuntimeError(
            "\nAnnotation workspace is not empty.\n"
            "The script will not overwrite existing files.\n\n"
            f"Images: {IMAGE_DIR}\n"
            f"Labels: {LABEL_DIR}\n\n"
            "If you are sure the workspace can be regenerated, "
            "manually clear the annotation directory and run again."
        )

    # --------------------------------------------------------
    # 4. Discover class directories
    # --------------------------------------------------------
    class_dirs = {}

    for path in sorted(RAW_DIR.iterdir()):
        if not path.is_dir():
            continue

        standardized_name = normalize_class_name(path.name)

        if standardized_name is not None:
            class_dirs[standardized_name] = path

    print("\nDetected class directories:")

    for class_name in [
        "bird_nest",
        "balloon",
        "plastic_bag",
        "other_object",
    ]:
        if class_name in class_dirs:
            print(f"  {class_name:<15} <- {class_dirs[class_name].name}")
        else:
            print(f"  {class_name:<15} <- NOT FOUND")

    # --------------------------------------------------------
    # 5. Check all four classes exist
    # --------------------------------------------------------
    required_classes = {
        "bird_nest",
        "balloon",
        "plastic_bag",
        "other_object",
    }

    missing_classes = required_classes - set(class_dirs.keys())

    if missing_classes:
        raise RuntimeError(
            "\nMissing required class directories:\n"
            + "\n".join(f"  - {name}" for name in sorted(missing_classes))
        )

    # --------------------------------------------------------
    # 6. Copy images and build manifest
    # --------------------------------------------------------
    manifest_rows = []
    total_count = 0
    class_counts = {}

    for class_name in [
        "bird_nest",
        "balloon",
        "plastic_bag",
        "other_object",
    ]:
        source_dir = class_dirs[class_name]
        source_images = collect_images(source_dir)

        class_counts[class_name] = len(source_images)

        print(f"\n{class_name}: {len(source_images)} images")

        for index, source_path in enumerate(source_images, start=1):
            new_filename = (
                f"{class_name}_{index:03d}{source_path.suffix.lower()}"
            )

            destination_path = IMAGE_DIR / new_filename

            shutil.copy2(source_path, destination_path)

            manifest_rows.append(
                {
                    "new_filename": new_filename,
                    "original_filename": source_path.name,
                    "class": class_name,
                    "original_path": str(
                        source_path.relative_to(PROJECT_ROOT)
                    ),
                }
            )

            total_count += 1

    # --------------------------------------------------------
    # 7. Save annotation manifest
    # --------------------------------------------------------
    with MANIFEST_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "new_filename",
                "original_filename",
                "class",
                "original_path",
            ],
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # --------------------------------------------------------
    # 8. Validate expected dataset statistics
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("Validation")
    print("=" * 60)

    validation_passed = True

    for class_name, expected_count in EXPECTED_COUNTS.items():
        actual_count = class_counts.get(class_name, 0)

        print(
            f"{class_name:<15} "
            f"expected={expected_count:<3} "
            f"actual={actual_count:<3}"
        )

        if actual_count != expected_count:
            validation_passed = False

    expected_total = sum(EXPECTED_COUNTS.values())

    print(
        f"\nTotal images: "
        f"expected={expected_total}, actual={total_count}"
    )

    if total_count != expected_total:
        validation_passed = False

    # --------------------------------------------------------
    # 9. Final result
    # --------------------------------------------------------
    print("\n" + "=" * 60)

    if validation_passed:
        print("Annotation preparation completed successfully.")
        print("=" * 60)

        print("\nGenerated:")
        print(f"  Images : {IMAGE_DIR}")
        print(f"  Labels : {LABEL_DIR}")
        print(f"  Manifest: {MANIFEST_PATH}")

        print("\nDataset summary:")
        for class_name, count in class_counts.items():
            print(f"  {class_name:<15}: {count}")

        print(f"\n  Total: {total_count}")

    else:
        print("WARNING: Dataset statistics do not match expectations.")
        print("Please inspect the raw dataset before continuing.")
        print("=" * 60)

        raise RuntimeError(
            "Annotation preparation validation failed."
        )


if __name__ == "__main__":
    main()