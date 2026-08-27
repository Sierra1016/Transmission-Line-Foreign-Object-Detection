from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LABEL_DIR = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "annotation"
    / "labels"
)

CLASS_MAPPING = {
    "bird_nest_": 0,
    "balloon_": 1,
    "plastic_bag_": 2,
    "other_object_": 3,
}


def get_expected_class_id(filename: str):
    for prefix, class_id in CLASS_MAPPING.items():
        if filename.startswith(prefix):
            return class_id

    return None


def main():
    print("=" * 60)
    print("Normalize YOLO Class IDs")
    print("=" * 60)

    if not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Label directory not found:\n{LABEL_DIR}"
        )

    label_files = sorted(
        path
        for path in LABEL_DIR.glob("*.txt")
        if path.name != "classes.txt"
    )

    print(f"\nLabel files found: {len(label_files)}")

    modified_files = 0
    total_boxes = 0
    skipped_files = []

    for label_path in label_files:

        expected_class_id = get_expected_class_id(
            label_path.stem
        )

        if expected_class_id is None:
            skipped_files.append(label_path.name)
            continue

        text = label_path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            continue

        new_lines = []
        file_modified = False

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

            old_class_id = parts[0]

            parts[0] = str(expected_class_id)

            if old_class_id != parts[0]:
                file_modified = True

            new_lines.append(" ".join(parts))
            total_boxes += 1

        label_path.write_text(
            "\n".join(new_lines) + "\n",
            encoding="utf-8",
        )

        if file_modified:
            modified_files += 1

    print("\nFixed class mapping:")

    print("  0 = bird_nest")
    print("  1 = balloon")
    print("  2 = plastic_bag")
    print("  3 = other_object")

    print(f"\nFiles modified: {modified_files}")
    print(f"Total boxes checked: {total_boxes}")

    if skipped_files:
        print("\nSkipped files:")

        for filename in skipped_files:
            print(f"  - {filename}")

    print("\n" + "=" * 60)
    print("Class ID normalization completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()