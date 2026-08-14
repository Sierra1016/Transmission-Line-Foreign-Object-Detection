from pathlib import Path
import json
import random

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image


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

AUDIT_JSON = (
    PROJECT_ROOT
    / "results"
    / "week1"
    / "dataset_audit.json"
)

IMAGE_INVENTORY = (
    PROJECT_ROOT
    / "results"
    / "week1"
    / "image_inventory.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "week1"
    / "eda"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Plot settings
# ============================================================

sns.set_theme(style="whitegrid")

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# ============================================================
# Load data
# ============================================================

def load_data():

    if not IMAGE_INVENTORY.exists():
        raise FileNotFoundError(
            f"Image inventory not found:\n{IMAGE_INVENTORY}\n"
            "Please run dataset_audit.py first."
        )

    if not AUDIT_JSON.exists():
        raise FileNotFoundError(
            f"Dataset audit report not found:\n{AUDIT_JSON}\n"
            "Please run dataset_audit.py first."
        )

    df = pd.read_csv(IMAGE_INVENTORY)

    with open(
        AUDIT_JSON,
        "r",
        encoding="utf-8",
    ) as f:
        audit = json.load(f)

    return df, audit


# ============================================================
# Basic statistics
# ============================================================

def print_basic_statistics(df, audit):

    print("=" * 60)
    print("Dataset Exploratory Data Analysis")
    print("=" * 60)

    print(f"\nTotal images: {len(df)}")
    print(f"Number of classes: {df['class'].nunique()}")

    print("\nClass distribution:")
    print(
        df["class"]
        .value_counts()
        .sort_index()
    )

    print("\nImage width statistics:")
    print(df["width"].describe())

    print("\nImage height statistics:")
    print(df["height"].describe())

    df["aspect_ratio"] = (
        df["width"] / df["height"]
    )

    print("\nAspect ratio statistics:")
    print(df["aspect_ratio"].describe())

    class_counts = df["class"].value_counts()

    largest_class = class_counts.max()
    smallest_class = class_counts.min()

    imbalance_ratio = largest_class / smallest_class

    print(
        f"\nClass imbalance ratio: "
        f"{imbalance_ratio:.3f}"
    )

    print(
        "\nCorrupted images:",
        len(
            audit["image_audit"]
            ["corrupted_images"]
        ),
    )

    print(
        "Duplicate image groups:",
        len(
            audit["image_audit"]
            ["duplicate_groups"]
        ),
    )

    print(
        "YOLO label files:",
        audit["label_audit"]
        ["txt_label_count"],
    )


# ============================================================
# Figure 1: class distribution
# ============================================================

def plot_class_distribution(df):

    class_counts = (
        df["class"]
        .value_counts()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.barplot(
        x=class_counts.index,
        y=class_counts.values,
        ax=ax,
    )

    ax.set_title(
        "Class Distribution of Foreign Object Images"
    )

    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Images")

    for index, value in enumerate(
        class_counts.values
    ):
        ax.text(
            index,
            value + 0.5,
            str(value),
            ha="center",
        )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "class_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# Figure 2: class percentage
# ============================================================

def plot_class_percentage(df):

    class_counts = (
        df["class"]
        .value_counts()
        .sort_values(ascending=False)
    )

    percentages = (
        class_counts
        / class_counts.sum()
        * 100
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.barplot(
        x=percentages.index,
        y=percentages.values,
        ax=ax,
    )

    ax.set_title(
        "Class Percentage Distribution"
    )

    ax.set_xlabel("Class")
    ax.set_ylabel("Percentage (%)")

    for index, value in enumerate(
        percentages.values
    ):
        ax.text(
            index,
            value + 0.3,
            f"{value:.1f}%",
            ha="center",
        )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "class_percentage.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# Figure 3: image resolution
# ============================================================

def plot_resolution_distribution(df):

    resolution_series = (
        df["width"].astype(str)
        + " × "
        + df["height"].astype(str)
    )

    resolution_counts = (
        resolution_series
        .value_counts()
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.barplot(
        x=resolution_counts.index,
        y=resolution_counts.values,
        ax=ax,
    )

    ax.set_title(
        "Image Resolution Distribution"
    )

    ax.set_xlabel("Resolution")
    ax.set_ylabel("Number of Images")

    for index, value in enumerate(
        resolution_counts.values
    ):
        ax.text(
            index,
            value + 1,
            str(value),
            ha="center",
        )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "resolution_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# Figure 4: sample visualization
# ============================================================

def plot_sample_grid(df):

    classes = sorted(
        df["class"].unique()
    )

    samples_per_class = 3

    fig, axes = plt.subplots(
        len(classes),
        samples_per_class,
        figsize=(12, 10),
    )

    for row, class_name in enumerate(classes):

        class_df = df[
            df["class"] == class_name
        ]

        sample_size = min(
            samples_per_class,
            len(class_df),
        )

        sampled_rows = class_df.sample(
            n=sample_size,
            random_state=RANDOM_SEED,
        )

        for col in range(samples_per_class):

            ax = axes[row, col]

            if col >= sample_size:
                ax.axis("off")
                continue

            record = sampled_rows.iloc[col]

            image_path = (
                DATASET_DIR
                / record["file"]
            )

            with Image.open(
                image_path
            ) as img:

                ax.imshow(
                    img.convert("RGB")
                )

            ax.set_title(
                f"{class_name}"
            )

            ax.axis("off")

    fig.suptitle(
        "Random Samples from Each Class",
        fontsize=16,
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "sample_grid.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return output_path


# ============================================================
# Save summary table
# ============================================================

def save_class_summary(df):

    summary = (
        df.groupby("class")
        .agg(
            image_count=("file", "count"),
            mean_width=("width", "mean"),
            mean_height=("height", "mean"),
        )
        .reset_index()
    )

    summary["percentage"] = (
        summary["image_count"]
        / len(df)
        * 100
    )

    output_path = (
        OUTPUT_DIR
        / "class_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


# ============================================================
# Save EDA summary
# ============================================================

def save_eda_summary(df, audit):

    class_counts = (
        df["class"]
        .value_counts()
    )

    imbalance_ratio = (
        class_counts.max()
        / class_counts.min()
    )

    summary = {
        "total_images": int(len(df)),
        "number_of_classes":
            int(df["class"].nunique()),

        "class_counts": {
            str(k): int(v)
            for k, v
            in class_counts.items()
        },

        "class_imbalance_ratio":
            round(
                float(imbalance_ratio),
                4,
            ),

        "unique_resolutions":
            int(
                df[
                    ["width", "height"]
                ]
                .drop_duplicates()
                .shape[0]
            ),

        "corrupted_images":
            len(
                audit["image_audit"]
                ["corrupted_images"]
            ),

        "duplicate_groups":
            len(
                audit["image_audit"]
                ["duplicate_groups"]
            ),

        "yolo_label_files":
            audit["label_audit"]
            ["txt_label_count"],

        "images_without_labels":
            audit["label_audit"]
            ["missing_label_count"],
    }

    output_path = (
        OUTPUT_DIR
        / "eda_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


# ============================================================
# Main
# ============================================================

def main():

    df, audit = load_data()

    print_basic_statistics(
        df,
        audit,
    )

    output_files = []

    output_files.append(
        plot_class_distribution(df)
    )

    output_files.append(
        plot_class_percentage(df)
    )

    output_files.append(
        plot_resolution_distribution(df)
    )

    output_files.append(
        plot_sample_grid(df)
    )

    output_files.append(
        save_class_summary(df)
    )

    output_files.append(
        save_eda_summary(
            df,
            audit,
        )
    )

    print("\n" + "=" * 60)
    print("EDA completed")
    print("=" * 60)

    print("\nGenerated files:")

    for file_path in output_files:
        print(f"  {file_path}")


if __name__ == "__main__":
    main()