from pathlib import Path
import json
import random
import shutil

import albumentations as A
import cv2
import numpy as np
import yaml


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "yolo_dataset"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "yolo_dataset_aug_other_x1"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "dataset_aug_other_x1.yaml"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "week3"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "augmentation_other_object_summary.json"
)

RANDOM_SEED = 42

AUGMENTATIONS_PER_IMAGE = 1

TARGET_CLASS_NAME = "other_object"
TARGET_CLASS_ID = 3
TARGET_PREFIX = "other_object_"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# YOLO label utilities
# ============================================================

def read_yolo_labels(label_path):
    boxes = []
    class_labels = []

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        return boxes, class_labels

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        parts = line.strip().split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path.name}, line {line_number}: "
                f"expected 5 values, got {len(parts)}"
            )

        class_id = int(parts[0])

        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        boxes.append(
            [
                x_center,
                y_center,
                width,
                height,
            ]
        )

        class_labels.append(
            class_id
        )

    return boxes, class_labels


def write_yolo_labels(
    label_path,
    boxes,
    class_labels,
):
    lines = []

    for class_id, box in zip(
        class_labels,
        boxes,
    ):
        x_center, y_center, width, height = box

        x_center = min(
            max(float(x_center), 0.0),
            1.0,
        )

        y_center = min(
            max(float(y_center), 0.0),
            1.0,
        )

        width = min(
            max(float(width), 0.0),
            1.0,
        )

        height = min(
            max(float(height), 0.0),
            1.0,
        )

        if width <= 0 or height <= 0:
            continue

        lines.append(
            f"{int(class_id)} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{width:.6f} "
            f"{height:.6f}"
        )

    if not lines:
        raise RuntimeError(
            f"No valid boxes remained for {label_path.name}"
        )

    label_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# ============================================================
# Dataset preparation
# ============================================================

def copy_original_dataset():
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Source dataset not found:\n{SOURCE_ROOT}"
        )

    if OUTPUT_ROOT.exists():
        print(
            "\nRemoving existing augmented dataset..."
        )

        shutil.rmtree(
            OUTPUT_ROOT
        )

    for split in [
        "train",
        "val",
        "test",
    ]:
        source_images = (
            SOURCE_ROOT
            / "images"
            / split
        )

        source_labels = (
            SOURCE_ROOT
            / "labels"
            / split
        )

        output_images = (
            OUTPUT_ROOT
            / "images"
            / split
        )

        output_labels = (
            OUTPUT_ROOT
            / "labels"
            / split
        )

        output_images.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_labels.mkdir(
            parents=True,
            exist_ok=True,
        )

        for image_path in source_images.iterdir():
            if (
                image_path.is_file()
                and image_path.suffix.lower()
                in IMAGE_EXTENSIONS
            ):
                shutil.copy2(
                    image_path,
                    output_images / image_path.name,
                )

        for label_path in source_labels.glob(
            "*.txt"
        ):
            shutil.copy2(
                label_path,
                output_labels / label_path.name,
            )


# ============================================================
# Albumentations pipeline
# ============================================================

def create_transform():
    return A.Compose(
        [
            A.HorizontalFlip(
                p=0.5
            ),

            A.Affine(
                scale=(
                    0.90,
                    1.10,
                ),
                translate_percent={
                    "x": (
                        -0.04,
                        0.04,
                    ),
                    "y": (
                        -0.04,
                        0.04,
                    ),
                },
                rotate=(
                    -8,
                    8,
                ),
                shear=(
                    -3,
                    3,
                ),
                border_mode=cv2.BORDER_CONSTANT,
                fill=114,
                p=0.75,
            ),

            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.20,
                        contrast_limit=0.20,
                        p=1.0,
                    ),

                    A.HueSaturationValue(
                        hue_shift_limit=10,
                        sat_shift_limit=20,
                        val_shift_limit=15,
                        p=1.0,
                    ),

                    A.RandomGamma(
                        gamma_limit=(
                            85,
                            115,
                        ),
                        p=1.0,
                    ),
                ],
                p=0.75,
            ),

            A.OneOf(
                [
                    A.GaussianBlur(
                        blur_limit=(
                            3,
                            5,
                        ),
                        p=1.0,
                    ),

                    A.MotionBlur(
                        blur_limit=5,
                        p=1.0,
                    ),
                ],
                p=0.20,
            ),
        ],

        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=[
                "class_labels"
            ],
            min_visibility=0.25,
            clip=True,
        ),

        seed=RANDOM_SEED,
    )


# ============================================================
# Targeted augmentation
# ============================================================

def augment_other_object():
    image_dir = (
        OUTPUT_ROOT
        / "images"
        / "train"
    )

    label_dir = (
        OUTPUT_ROOT
        / "labels"
        / "train"
    )

    target_images = sorted(
        path
        for path in image_dir.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
            and path.stem.startswith(
                TARGET_PREFIX
            )
            and "_aug" not in path.stem
        )
    )

    print(
        f"\nOriginal {TARGET_CLASS_NAME} "
        f"training images: {len(target_images)}"
    )

    transform = create_transform()

    generated_count = 0
    failed_count = 0

    generated_files = []

    for image_path in target_images:
        label_path = (
            label_dir
            / f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label:\n{label_path}"
            )

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            raise RuntimeError(
                f"Failed to read image:\n{image_path}"
            )

        boxes, class_labels = read_yolo_labels(
            label_path
        )

        if not boxes:
            raise RuntimeError(
                f"No boxes found in:\n{label_path}"
            )

        for class_id in class_labels:
            if class_id != TARGET_CLASS_ID:
                raise ValueError(
                    f"{label_path.name}: "
                    f"expected class "
                    f"{TARGET_CLASS_ID}, "
                    f"found {class_id}"
                )

        for aug_index in range(
            1,
            AUGMENTATIONS_PER_IMAGE + 1,
        ):
            success = False

            for attempt in range(
                1,
                11,
            ):
                transformed = transform(
                    image=image,
                    bboxes=boxes,
                    class_labels=class_labels,
                )

                augmented_image = transformed[
                    "image"
                ]

                augmented_boxes = transformed[
                    "bboxes"
                ]

                augmented_classes = transformed[
                    "class_labels"
                ]

                if len(
                    augmented_boxes
                ) > 0:
                    success = True
                    break

            if not success:
                print(
                    f"WARNING: "
                    f"augmentation failed for "
                    f"{image_path.name}"
                )

                failed_count += 1
                continue

            new_stem = (
                f"{image_path.stem}"
                f"_aug{aug_index}"
            )

            new_image_path = (
                image_dir
                / (
                    new_stem
                    + image_path.suffix.lower()
                )
            )

            new_label_path = (
                label_dir
                / f"{new_stem}.txt"
            )

            if not cv2.imwrite(
                str(new_image_path),
                augmented_image,
            ):
                raise RuntimeError(
                    f"Failed to save:\n"
                    f"{new_image_path}"
                )

            write_yolo_labels(
                new_label_path,
                augmented_boxes,
                augmented_classes,
            )

            generated_files.append(
                new_image_path.name
            )

            generated_count += 1

    return {
        "original_target_images":
            len(target_images),
        "generated_images":
            generated_count,
        "failed_augmentations":
            failed_count,
        "generated_files":
            generated_files,
    }


# ============================================================
# Verification
# ============================================================

def count_images(split):
    image_dir = (
        OUTPUT_ROOT
        / "images"
        / split
    )

    return len(
        [
            path
            for path in image_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


def count_labels(split):
    label_dir = (
        OUTPUT_ROOT
        / "labels"
        / split
    )

    return len(
        list(
            label_dir.glob(
                "*.txt"
            )
        )
    )


def count_target_images():
    image_dir = (
        OUTPUT_ROOT
        / "images"
        / "train"
    )

    return len(
        [
            path
            for path in image_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
                and path.stem.startswith(
                    TARGET_PREFIX
                )
            )
        ]
    )


# ============================================================
# YAML
# ============================================================

def create_dataset_yaml():
    CONFIG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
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

    with CONFIG_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            config,
            f,
            allow_unicode=True,
            sort_keys=False,
        )


# ============================================================
# Main
# ============================================================

def main():
    random.seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )

    print("=" * 65)
    print(
        "Targeted Augmentation for other_object"
    )
    print("=" * 65)

    print(
        f"\nRandom seed: "
        f"{RANDOM_SEED}"
    )

    print(
        f"Augmentations per image: "
        f"{AUGMENTATIONS_PER_IMAGE}"
    )

    print(
        "\nCopying original YOLO dataset..."
    )

    copy_original_dataset()

    print(
        "Original dataset copied."
    )

    augmentation_summary = (
        augment_other_object()
    )

    create_dataset_yaml()

    print("\n" + "=" * 65)
    print("Dataset verification")
    print("=" * 65)

    split_summary = {}

    for split in [
        "train",
        "val",
        "test",
    ]:
        images = count_images(
            split
        )

        labels = count_labels(
            split
        )

        split_summary[
            split
        ] = {
            "images": images,
            "labels": labels,
        }

        print(
            f"{split:<6}: "
            f"{images} images, "
            f"{labels} labels"
        )

        if images != labels:
            raise RuntimeError(
                f"{split}: "
                f"image/label count mismatch."
            )

    target_count = (
        count_target_images()
    )

    print(
        f"\nTraining {TARGET_CLASS_NAME} "
        f"images: {target_count}"
    )

    print(
        f"Generated augmented images: "
        f"{augmentation_summary['generated_images']}"
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_summary = {
        "random_seed":
            RANDOM_SEED,
        "target_class":
            TARGET_CLASS_NAME,
        "target_class_id":
            TARGET_CLASS_ID,
        "augmentations_per_image":
            AUGMENTATIONS_PER_IMAGE,
        "augmentation":
            augmentation_summary,
        "splits":
            split_summary,
        "final_target_train_count":
            target_count,
        "dataset_yaml":
            str(CONFIG_PATH),
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            final_summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"\nDataset YAML:\n"
        f"{CONFIG_PATH}"
    )

    print(
        f"\nSummary:\n"
        f"{SUMMARY_PATH}"
    )

    print("\n" + "=" * 65)

    print(
        "PASS: Targeted augmentation "
        "completed successfully."
    )

    print("=" * 65)


if __name__ == "__main__":
    main()