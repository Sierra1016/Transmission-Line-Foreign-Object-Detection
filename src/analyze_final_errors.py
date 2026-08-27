from pathlib import Path
import csv
import json


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GT_LABEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "yolo_dataset_aug_other_x1"
    / "labels"
    / "test"
)

PRED_LABEL_DIR = (
    PROJECT_ROOT
    / "results"
    / "week3"
    / "final_predictions"
    / "labels"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "week4"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CSV_PATH = (
    OUTPUT_DIR
    / "final_error_analysis.csv"
)

JSON_PATH = (
    OUTPUT_DIR
    / "final_error_analysis_summary.json"
)

IOU_THRESHOLD = 0.5

CLASS_NAMES = {
    0: "bird_nest",
    1: "balloon",
    2: "plastic_bag",
    3: "other_object",
}


# ============================================================
# Utilities
# ============================================================

def yolo_to_xyxy(box):
    x_center, y_center, width, height = box

    x1 = x_center - width / 2
    y1 = y_center - height / 2

    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return x1, y1, x2, y2


def calculate_iou(box1, box2):
    x1_a, y1_a, x2_a, y2_a = (
        yolo_to_xyxy(box1)
    )

    x1_b, y1_b, x2_b, y2_b = (
        yolo_to_xyxy(box2)
    )

    intersection_x1 = max(
        x1_a,
        x1_b,
    )

    intersection_y1 = max(
        y1_a,
        y1_b,
    )

    intersection_x2 = min(
        x2_a,
        x2_b,
    )

    intersection_y2 = min(
        y2_a,
        y2_b,
    )

    intersection_width = max(
        0.0,
        intersection_x2
        - intersection_x1,
    )

    intersection_height = max(
        0.0,
        intersection_y2
        - intersection_y1,
    )

    intersection_area = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(
            0.0,
            x2_a - x1_a,
        )
        * max(
            0.0,
            y2_a - y1_a,
        )
    )

    area_b = (
        max(
            0.0,
            x2_b - x1_b,
        )
        * max(
            0.0,
            y2_b - y1_b,
        )
    )

    union_area = (
        area_a
        + area_b
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return (
        intersection_area
        / union_area
    )


def read_ground_truth(label_path):
    objects = []

    if not label_path.exists():
        return objects

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        return objects

    for line in text.splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(
            parts[0]
        )

        box = [
            float(value)
            for value in parts[1:5]
        ]

        objects.append(
            {
                "class_id": class_id,
                "box": box,
            }
        )

    return objects


def read_predictions(label_path):
    predictions = []

    if not label_path.exists():
        return predictions

    text = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not text:
        return predictions

    for line in text.splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        class_id = int(
            parts[0]
        )

        box = [
            float(value)
            for value in parts[1:5]
        ]

        confidence = (
            float(parts[5])
            if len(parts) >= 6
            else 1.0
        )

        predictions.append(
            {
                "class_id":
                    class_id,
                "box":
                    box,
                "confidence":
                    confidence,
            }
        )

    predictions.sort(
        key=lambda item:
        item["confidence"],
        reverse=True,
    )

    return predictions


# ============================================================
# Matching
# ============================================================

def match_predictions(
    ground_truths,
    predictions,
):
    matched_gt = set()

    true_positive = 0
    false_positive = 0

    class_errors = 0

    matches = []

    for prediction in predictions:

        best_iou = 0.0
        best_gt_index = None

        for gt_index, ground_truth in enumerate(
            ground_truths
        ):
            if gt_index in matched_gt:
                continue

            iou = calculate_iou(
                prediction["box"],
                ground_truth["box"],
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= IOU_THRESHOLD
        ):
            ground_truth = ground_truths[
                best_gt_index
            ]

            if (
                prediction["class_id"]
                == ground_truth["class_id"]
            ):
                true_positive += 1

                matched_gt.add(
                    best_gt_index
                )

                matches.append(
                    {
                        "status": "TP",
                        "iou": best_iou,
                        "pred_class":
                            prediction[
                                "class_id"
                            ],
                        "gt_class":
                            ground_truth[
                                "class_id"
                            ],
                        "confidence":
                            prediction[
                                "confidence"
                            ],
                    }
                )

            else:
                class_errors += 1
                false_positive += 1

                matched_gt.add(
                    best_gt_index
                )

                matches.append(
                    {
                        "status":
                            "CLASS_ERROR",
                        "iou":
                            best_iou,
                        "pred_class":
                            prediction[
                                "class_id"
                            ],
                        "gt_class":
                            ground_truth[
                                "class_id"
                            ],
                        "confidence":
                            prediction[
                                "confidence"
                            ],
                    }
                )

        else:
            false_positive += 1

            matches.append(
                {
                    "status": "FP",
                    "iou": best_iou,
                    "pred_class":
                        prediction[
                            "class_id"
                        ],
                    "gt_class": None,
                    "confidence":
                        prediction[
                            "confidence"
                        ],
                }
            )

    false_negative = (
            len(ground_truths)
            - true_positive
    )

    return {
        "tp":
            true_positive,
        "fp":
            false_positive,
        "fn":
            false_negative,
        "class_errors":
            class_errors,
        "matches":
            matches,
    }


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print(
        "Final Test Error Analysis"
    )
    print("=" * 65)

    print(
        f"\nIoU threshold: "
        f"{IOU_THRESHOLD}"
    )

    print(
        f"\nGround truth labels:\n"
        f"{GT_LABEL_DIR}"
    )

    print(
        f"\nPrediction labels:\n"
        f"{PRED_LABEL_DIR}"
    )

    if not GT_LABEL_DIR.exists():
        raise FileNotFoundError(
            GT_LABEL_DIR
        )

    if not PRED_LABEL_DIR.exists():
        raise FileNotFoundError(
            PRED_LABEL_DIR
        )

    gt_files = sorted(
        GT_LABEL_DIR.glob(
            "*.txt"
        )
    )

    rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_class_errors = 0

    error_images = []

    class_stats = {
        class_id: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for class_id
        in CLASS_NAMES
    }

    for gt_path in gt_files:

        pred_path = (
            PRED_LABEL_DIR
            / gt_path.name
        )

        ground_truths = (
            read_ground_truth(
                gt_path
            )
        )

        predictions = (
            read_predictions(
                pred_path
            )
        )

        result = match_predictions(
            ground_truths,
            predictions,
        )

        total_tp += result["tp"]
        total_fp += result["fp"]
        total_fn += result["fn"]

        total_class_errors += (
            result["class_errors"]
        )

        for match in result["matches"]:

            if match["status"] == "TP":
                class_stats[
                    match["gt_class"]
                ]["tp"] += 1

            elif (
                match["status"]
                == "CLASS_ERROR"
            ):
                class_stats[
                    match["pred_class"]
                ]["fp"] += 1

                class_stats[
                    match["gt_class"]
                ]["fn"] += 1

            elif match["status"] == "FP":
                class_stats[
                    match["pred_class"]
                ]["fp"] += 1

        matched_gt_classes = [
            match["gt_class"]
            for match in result["matches"]
            if (
                match["status"]
                in {
                    "TP",
                    "CLASS_ERROR",
                }
            )
        ]

        for gt in ground_truths:
            if (
                gt["class_id"]
                not in matched_gt_classes
            ):
                class_stats[
                    gt["class_id"]
                ]["fn"] += 1

        has_error = (
            result["fp"] > 0
            or result["fn"] > 0
            or result["class_errors"] > 0
        )

        if has_error:
            error_images.append(
                gt_path.stem
            )

        rows.append(
            {
                "image":
                    gt_path.stem,
                "gt_objects":
                    len(
                        ground_truths
                    ),
                "predictions":
                    len(
                        predictions
                    ),
                "true_positive":
                    result["tp"],
                "false_positive":
                    result["fp"],
                "false_negative":
                    result["fn"],
                "class_errors":
                    result[
                        "class_errors"
                    ],
                "has_error":
                    has_error,
            }
        )

    precision = (
        total_tp
        / (
            total_tp
            + total_fp
        )
        if (
            total_tp
            + total_fp
        ) > 0
        else 0.0
    )

    recall = (
        total_tp
        / (
            total_tp
            + total_fn
        )
        if (
            total_tp
            + total_fn
        ) > 0
        else 0.0
    )

    with CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "gt_objects",
                "predictions",
                "true_positive",
                "false_positive",
                "false_negative",
                "class_errors",
                "has_error",
            ],
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    class_summary = {}

    for class_id, stats in (
        class_stats.items()
    ):
        class_precision = (
            stats["tp"]
            / (
                stats["tp"]
                + stats["fp"]
            )
            if (
                stats["tp"]
                + stats["fp"]
            ) > 0
            else 0.0
        )

        class_recall = (
            stats["tp"]
            / (
                stats["tp"]
                + stats["fn"]
            )
            if (
                stats["tp"]
                + stats["fn"]
            ) > 0
            else 0.0
        )

        class_summary[
            CLASS_NAMES[class_id]
        ] = {
            "tp":
                stats["tp"],
            "fp":
                stats["fp"],
            "fn":
                stats["fn"],
            "precision":
                class_precision,
            "recall":
                class_recall,
        }

    summary = {
        "iou_threshold":
            IOU_THRESHOLD,
        "images":
            len(gt_files),
        "true_positive":
            total_tp,
        "false_positive":
            total_fp,
        "false_negative":
            total_fn,
        "class_errors":
            total_class_errors,
        "precision_at_conf_0_25":
            precision,
        "recall_at_conf_0_25":
            recall,
        "error_images":
            error_images,
        "per_class":
            class_summary,
    }

    with JSON_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 65)
    print("Overall error statistics")
    print("=" * 65)

    print(
        f"\nTest images: "
        f"{len(gt_files)}"
    )

    print(
        f"True positives: "
        f"{total_tp}"
    )

    print(
        f"False positives: "
        f"{total_fp}"
    )

    print(
        f"False negatives: "
        f"{total_fn}"
    )

    print(
        f"Class errors: "
        f"{total_class_errors}"
    )

    print(
        f"\nPrecision @ conf=0.25: "
        f"{precision:.3f}"
    )

    print(
        f"Recall @ conf=0.25: "
        f"{recall:.3f}"
    )

    print(
        f"\nImages containing errors: "
        f"{len(error_images)}"
    )

    for image in error_images:
        print(
            f"  - {image}"
        )

    print("\nPer-class statistics:")

    for class_name, stats in (
        class_summary.items()
    ):
        print(
            f"\n  {class_name}"
        )

        print(
            f"    TP: "
            f"{stats['tp']}"
        )

        print(
            f"    FP: "
            f"{stats['fp']}"
        )

        print(
            f"    FN: "
            f"{stats['fn']}"
        )

        print(
            f"    Precision: "
            f"{stats['precision']:.3f}"
        )

        print(
            f"    Recall: "
            f"{stats['recall']:.3f}"
        )

    print(
        f"\nCSV saved to:\n"
        f"{CSV_PATH}"
    )

    print(
        f"\nJSON saved to:\n"
        f"{JSON_PATH}"
    )

    print("\n" + "=" * 65)
    print(
        "PASS: Error analysis completed."
    )
    print("=" * 65)


if __name__ == "__main__":
    main()