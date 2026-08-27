from pathlib import Path
import random
import shutil
import yaml


# ============================================================
# Basic configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "annotation"
)

SOURCE_IMAGE_DIR = ANNOTATION_DIR / "images"
SOURCE_LABEL_DIR = ANNOTATION_DIR / "labels"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "yolo_dataset"
)

CONFIG_DIR = PROJECT_ROOT / "configs"
DATASET_YAML_PATH = CONFIG_DIR / "dataset.yaml"

RANDOM_SEED = 42

TRAIN_RATIO = 0.7
VAL_RATIO = 0.2

CLASS_MAPPING = {
    "bird_nest": 0,
    "balloon": 1,
    "plastic_bag": 2,
    "other_object": 3,
}

CLASS_PREFIXES = {
    "bird_nest": "bird_nest_",
    "balloon": "balloon_",
    "plastic_bag": "plastic_bag_",
    "other_object": "other_object_",
}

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

def collect_class_images(prefix):
    images = []

    for path in SOURCE_IMAGE_DIR.iterdir():
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and path.stem.startswith(prefix)
        ):
            images.append(path)

    return sorted(images)


def validate_source_data():
    print("\nChecking source dataset...")

    if not SOURCE_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found:\n{SOURCE_IMAGE_DIR}"
        )

    if not SOURCE_LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Label directory not found:\n{SOURCE_LABEL_DIR}"
        )

    all_images = [
        path
        for path in SOURCE_IMAGE_DIR.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    ]

    missing_labels = []

    for image_path in all_images:
        label_path = (
            SOURCE_LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            missing_labels.append(image_path.name)

    if missing_labels:
        print("\nMissing label files:")

        for filename in missing_labels:
            print(f"  - {filename}")

        raise RuntimeError(
            f"{len(missing_labels)} images have no label file."
        )

    print(f"Source images: {len(all_images)}")
    print("All images have corresponding labels.")

    if len(all_images) != 133:
        print(
            f"WARNING: Expected 133 images, "
            f"but found {len(all_images)}."
        )


def prepare_output_directories():
    if OUTPUT_ROOT.exists():
        print(
            "\nExisting processed YOLO dataset found."
        )
        print(
            "Removing old processed dataset before rebuilding..."
        )

        shutil.rmtree(OUTPUT_ROOT)

    for split in ["train", "val", "test"]:
        (
            OUTPUT_ROOT
            / "images"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            OUTPUT_ROOT
            / "labels"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def calculate_split_counts(total):
    train_count = round(
        total * TRAIN_RATIO
    )

    val_count = round(
        total * VAL_RATIO
    )

    test_count = (
        total
        - train_count
        - val_count
    )

    return (
        train_count,
        val_count,
        test_count,
    )


def split_class_images(
    class_name,
    prefix,
):
    images = collect_class_images(
        prefix
    )

    rng = random.Random(
        RANDOM_SEED
    )

    rng.shuffle(images)

    total = len(images)

    train_count, val_count, test_count = (
        calculate_split_counts(total)
    )

    train_images = images[
        :train_count
    ]

    val_images = images[
        train_count:
        train_count + val_count
    ]

    test_images = images[
        train_count + val_count:
    ]

    return {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }


def validate_label_class_id(
    label_path,
    expected_class_id,
):
    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        raise ValueError(
            f"Empty label file: {label_path.name}"
        )

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name}, "
                f"line {line_number}: "
                f"expected 5 values."
            )

        class_id = int(parts[0])

        if class_id != expected_class_id:
            raise ValueError(
                f"{label_path.name}, "
                f"line {line_number}: "
                f"class_id={class_id}, "
                f"expected={expected_class_id}"
            )


def copy_sample(
    image_path,
    split,
    expected_class_id,
):
    label_path = (
        SOURCE_LABEL_DIR
        / f"{image_path.stem}.txt"
    )

    validate_label_class_id(
        label_path,
        expected_class_id,
    )

    destination_image = (
        OUTPUT_ROOT
        / "images"
        / split
        / image_path.name
    )

    destination_label = (
        OUTPUT_ROOT
        / "labels"
        / split
        / label_path.name
    )

    shutil.copy2(
        image_path,
        destination_image,
    )

    shutil.copy2(
        label_path,
        destination_label,
    )


def create_dataset_yaml():
    dataset_config = {
        "path": OUTPUT_ROOT.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "bird_nest",
            1: "balloon",
            2: "plastic_bag",
            3: "other_object",
        },
    }

    with DATASET_YAML_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            dataset_config,
            f,
            allow_unicode=True,
            sort_keys=False,
        )


def count_files(directory):
    return len(
        [
            path
            for path in directory.iterdir()
            if path.is_file()
        ]
    )


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("YOLO Dataset Stratified Split")
    print("=" * 65)

    print("\nConfiguration:")
    print(f"  Random seed: {RANDOM_SEED}")
    print(
        "  Split ratio: "
        "Train 70% / Val 20% / Test 10%"
    )

    print("\nFixed class mapping:")
    print("  0 = bird_nest")
    print("  1 = balloon")
    print("  2 = plastic_bag")
    print("  3 = other_object")

    validate_source_data()

    prepare_output_directories()

    summary = {}

    for class_name, prefix in CLASS_PREFIXES.items():

        expected_class_id = (
            CLASS_MAPPING[class_name]
        )

        split_result = split_class_images(
            class_name,
            prefix,
        )

        summary[class_name] = {
            split: len(images)
            for split, images
            in split_result.items()
        }

        for split, images in split_result.items():

            for image_path in images:
                copy_sample(
                    image_path,
                    split,
                    expected_class_id,
                )

    create_dataset_yaml()

    print("\n" + "=" * 65)
    print("Per-class split summary")
    print("=" * 65)

    print(
        f"{'Class':<18}"
        f"{'Train':>8}"
        f"{'Val':>8}"
        f"{'Test':>8}"
        f"{'Total':>8}"
    )

    print("-" * 50)

    total_train = 0
    total_val = 0
    total_test = 0

    for class_name, counts in summary.items():

        class_total = (
            counts["train"]
            + counts["val"]
            + counts["test"]
        )

        total_train += counts["train"]
        total_val += counts["val"]
        total_test += counts["test"]

        print(
            f"{class_name:<18}"
            f"{counts['train']:>8}"
            f"{counts['val']:>8}"
            f"{counts['test']:>8}"
            f"{class_total:>8}"
        )

    grand_total = (
        total_train
        + total_val
        + total_test
    )

    print("-" * 50)

    print(
        f"{'TOTAL':<18}"
        f"{total_train:>8}"
        f"{total_val:>8}"
        f"{total_test:>8}"
        f"{grand_total:>8}"
    )

    print("\n" + "=" * 65)
    print("Final dataset verification")
    print("=" * 65)

    for split in [
        "train",
        "val",
        "test",
    ]:
        image_count = count_files(
            OUTPUT_ROOT
            / "images"
            / split
        )

        label_count = count_files(
            OUTPUT_ROOT
            / "labels"
            / split
        )

        print(
            f"{split:<6}: "
            f"{image_count} images, "
            f"{label_count} labels"
        )

        if image_count != label_count:
            raise RuntimeError(
                f"{split}: image/label count mismatch."
            )

    if grand_total != 133:
        print(
            f"\nWARNING: Final dataset contains "
            f"{grand_total} samples instead of 133."
        )

    print(
        "\ndataset.yaml created at:"
    )

    print(
        DATASET_YAML_PATH
    )

    print(
        "\nProcessed YOLO dataset created at:"
    )

    print(
        OUTPUT_ROOT
    )

    print("\n" + "=" * 65)
    print(
        "PASS: Dataset split completed successfully."
    )
    print("=" * 65)


if __name__ == "__main__":
    main()