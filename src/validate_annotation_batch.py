from pathlib import Path
import argparse
import json


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "annotation"
)

IMAGE_DIR = ANNOTATION_DIR / "images"
LABEL_DIR = ANNOTATION_DIR / "labels"

RESULT_DIR = PROJECT_ROOT / "results" / "week2"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

CLASS_MAPPING = {
    "bird_nest": 0,
    "balloon": 1,
    "plastic_bag": 2,
    "other_object": 3,
}


def collect_images(prefix):
    images = []

    for path in IMAGE_DIR.iterdir():
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and path.stem.startswith(prefix)
        ):
            images.append(path)

    return sorted(images)


def validate_label_file(
    label_path,
    expected_class_id,
):
    issues = []

    if not label_path.exists():
        return {
            "total_boxes": 0,
            "issues": ["Missing label file"],
        }

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        return {
            "total_boxes": 0,
            "issues": ["Empty label file"],
        }

    lines = text.splitlines()

    for line_number, line in enumerate(
        lines,
        start=1,
    ):
        parts = line.strip().split()

        if len(parts) != 5:
            issues.append(
                f"Line {line_number}: "
                f"expected 5 values, got {len(parts)}"
            )
            continue

        try:
            class_id = int(parts[0])

            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

        except ValueError:
            issues.append(
                f"Line {line_number}: "
                "contains non-numeric values"
            )
            continue

        if class_id != expected_class_id:
            issues.append(
                f"Line {line_number}: "
                f"class_id={class_id}, "
                f"expected={expected_class_id}"
            )

        if not 0 <= x_center <= 1:
            issues.append(
                f"Line {line_number}: "
                f"x_center out of range: {x_center}"
            )

        if not 0 <= y_center <= 1:
            issues.append(
                f"Line {line_number}: "
                f"y_center out of range: {y_center}"
            )

        if not 0 < width <= 1:
            issues.append(
                f"Line {line_number}: "
                f"width out of range: {width}"
            )

        if not 0 < height <= 1:
            issues.append(
                f"Line {line_number}: "
                f"height out of range: {height}"
            )

    return {
        "total_boxes": len(lines),
        "issues": issues,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate one YOLO annotation batch."
    )

    parser.add_argument(
        "--prefix",
        required=True,
        help="Filename prefix, e.g. balloon_",
    )

    parser.add_argument(
        "--class-name",
        required=True,
        choices=CLASS_MAPPING.keys(),
        help="Expected class name",
    )

    parser.add_argument(
        "--expected-count",
        required=True,
        type=int,
        help="Expected number of images",
    )

    args = parser.parse_args()

    expected_class_id = CLASS_MAPPING[
        args.class_name
    ]

    print("=" * 60)
    print("YOLO Annotation Batch Validation")
    print("=" * 60)

    print("\nFixed project class mapping:")
    print("  0: bird_nest")
    print("  1: balloon")
    print("  2: plastic_bag")
    print("  3: other_object")

    print(
        f"\nExpected class: "
        f"{args.class_name}"
    )

    print(
        f"Expected class ID: "
        f"{expected_class_id}"
    )

    images = collect_images(
        args.prefix
    )

    print(
        f"\nImages found: "
        f"{len(images)}"
    )

    print(
        f"Expected images: "
        f"{args.expected_count}"
    )

    missing_labels = []
    invalid_files = []
    box_counts = {}

    total_boxes = 0

    for image_path in images:
        label_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        result = validate_label_file(
            label_path,
            expected_class_id,
        )

        if not label_path.exists():
            missing_labels.append(
                image_path.name
            )

        if result["issues"]:
            invalid_files.append(
                {
                    "image": image_path.name,
                    "label": label_path.name,
                    "issues": result["issues"],
                }
            )

        box_count = result[
            "total_boxes"
        ]

        box_counts[
            image_path.name
        ] = box_count

        total_boxes += box_count

    multi_object_images = {
        image: count
        for image, count in box_counts.items()
        if count > 1
    }

    passed = (
        len(images) == args.expected_count
        and len(missing_labels) == 0
        and len(invalid_files) == 0
    )

    print("\n" + "=" * 60)
    print("Validation Result")
    print("=" * 60)

    print(
        f"\nLabel files missing: "
        f"{len(missing_labels)}"
    )

    print(
        f"Invalid label files: "
        f"{len(invalid_files)}"
    )

    print(
        f"Total bounding boxes: "
        f"{total_boxes}"
    )

    print(
        f"Images with multiple boxes: "
        f"{len(multi_object_images)}"
    )

    if missing_labels:
        print("\nMissing labels:")

        for filename in missing_labels:
            print(
                f"  - {filename}"
            )

    if invalid_files:
        print("\nInvalid labels:")

        for item in invalid_files:
            print(
                f"\n  {item['image']}"
            )

            for issue in item[
                "issues"
            ]:
                print(
                    f"    - {issue}"
                )

    if multi_object_images:
        print(
            "\nImages containing "
            "multiple objects:"
        )

        for image, count in (
            multi_object_images.items()
        ):
            print(
                f"  {image}: "
                f"{count} boxes"
            )

    report = {
        "prefix": args.prefix,
        "class_name": args.class_name,
        "class_id": expected_class_id,
        "expected_images":
            args.expected_count,
        "actual_images":
            len(images),
        "total_bounding_boxes":
            total_boxes,
        "missing_labels":
            missing_labels,
        "invalid_files":
            invalid_files,
        "multi_object_images":
            multi_object_images,
        "passed": passed,
    }

    report_path = (
        RESULT_DIR
        / (
            "annotation_validation_"
            f"{args.class_name}.json"
        )
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"\nReport saved to:\n"
        f"{report_path}"
    )

    print("\n" + "=" * 60)

    if passed:
        print(
            "PASS: Annotation batch "
            "validation completed successfully."
        )
    else:
        print(
            "FAIL: Annotation issues "
            "were detected."
        )

    print("=" * 60)


if __name__ == "__main__":
    main()