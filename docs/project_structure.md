# Project Structure

The project follows a modular directory structure to separate raw data, processed datasets, source code, model weights, experimental outputs, and documentation.

## 1. Directory Structure

```
Transmission-Line-Foreign-Object-Detection/
│
├── configs/
│   └── Model and dataset configuration files
│
├── data/
│   ├── raw/
│   │   └── Original dataset without modification
│   │
│   ├── interim/
│   │   └── Intermediate data generated during cleaning,
│   │       relabeling, class review, and annotation preparation
│   │
│   └── processed/
│       └── Final YOLO-format dataset used for training
│
├── docs/
│   ├── environment_setup.md
│   ├── evaluation_metrics.md
│   ├── model_selection.md
│   ├── project_structure.md
│   └── week1_dataset_analysis.md
│
├── models/
│   └── Trained model weights
│
├── notebooks/
│   └── Exploratory or experimental notebooks
│
├── results/
│   ├── week1/
│   │   ├── dataset_audit.json
│   │   ├── image_inventory.csv
│   │   └── eda/
│   │       ├── class_distribution.png
│   │       ├── class_percentage.png
│   │       ├── resolution_distribution.png
│   │       ├── sample_grid.png
│   │       ├── class_summary.csv
│   │       └── eda_summary.json
│   │
│   ├── week2/
│   ├── week3/
│   └── week4/
│
├── src/
│   ├── dataset_audit.py
│   └── eda_analysis.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 2. Directory Design

### `configs/`

Stores configuration files used by the project.

During the YOLO dataset preparation stage, this directory will contain configuration files such as the dataset YAML file defining image paths and class names.

### `data/raw/`

Stores the original dataset.

Files in this directory should not be manually modified so that the original dataset remains recoverable throughout the project.

The current raw dataset contains four image categories:

* Bird Nest
* Balloon
* Plastic Bag
* Other Foreign Object

### `data/interim/`

Stores temporary or intermediate data generated during:

* Data cleaning
* Category review
* Annotation preparation
* File renaming
* Format conversion
* Dataset organization

Intermediate files are separated from the original dataset to prevent accidental modification of raw data.

### `data/processed/`

Stores the final YOLO-format dataset used for model training, validation, and testing.

After annotation and dataset splitting, the expected structure is:

```
processed/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each image used for YOLO training will have a corresponding TXT annotation file in the matching labels directory.

### `docs/`

Stores project documentation and technical records.

Current Week 1 documentation includes:

* `environment_setup.md`: development environment and Intel XPU configuration
* `evaluation_metrics.md`: evaluation metric definitions
* `model_selection.md`: YOLOv8 model selection and Baseline design
* `project_structure.md`: project directory organization
* `week1_dataset_analysis.md`: Week 1 dataset audit and EDA conclusions

Additional experiment and summary documents may be added during later stages.

### `models/`

Stores trained model weights generated during experiments.

Typical model files may include:

* `best.pt`
* `last.pt`
* Exported deployment models

Large model-weight files are excluded from Git version control.

### `notebooks/`

Stores Jupyter notebooks used for exploratory analysis or temporary experiments.

Reusable project logic should ultimately be moved into Python scripts under `src/`.

### `results/`

Stores analysis and experimental outputs.

Results are organized by internship week to make the project development process easier to trace.

#### `results/week1/`

Currently contains:

* Dataset audit results
* Image metadata inventory
* EDA summary
* Class-distribution figures
* Resolution-distribution figures
* Random sample visualization

#### `results/week2/`

Will mainly contain:

* Annotation validation results
* Dataset split statistics
* Baseline training outputs
* Baseline evaluation results

#### `results/week3/`

Will mainly contain:

* Model comparison experiments
* Input-resolution experiments
* Data-augmentation experiments
* Error-analysis results
* Model optimization results

#### `results/week4/`

Will mainly contain:

* Final model evaluation
* Inference-speed results
* Detection visualizations
* Demo outputs
* Final project results

### `src/`

Contains reusable Python scripts used throughout the project.

Current scripts include:

* `dataset_audit.py`: performs dataset quality inspection
* `eda_analysis.py`: performs exploratory data analysis and visualization

Later stages will add scripts for:

* Dataset preparation
* Annotation validation
* Train/validation/test splitting
* YOLO training
* Model evaluation
* Error analysis
* Detection visualization
* Inference Demo

## 3. Data Management Principle

The project separates data into three levels:

**Raw Data → Interim Data → Processed Data**

The raw dataset is treated as read-only.

All cleaning, annotation, restructuring, and dataset splitting operations should be performed using copies stored under `data/interim/` or `data/processed/`.

This design reduces the risk of accidental loss or modification of the original dataset.

## 4. Version Control Principle

Git is used to track:

* Source code
* Configuration files
* Documentation
* Lightweight analysis results
* Project progress

The following files are excluded from Git version control:

* Raw image datasets
* Intermediate datasets
* Processed training datasets
* Large model-weight files
* YOLO training caches
* PyCharm local settings
* Python cache files
* Temporary files

These rules are defined in the project-level `.gitignore` file.

## 5. Current Project Stage

At the end of Week 1, the project has completed:

* Development environment configuration
* Intel XPU verification
* YOLOv8 inference verification
* Dataset quality audit
* Exploratory Data Analysis
* Class review
* Baseline model selection
* Evaluation metric definition
* Project structure design

The next stage will focus on Bounding Box annotation, YOLO dataset preparation, dataset splitting, and YOLOv8n Baseline training.
