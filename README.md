# Smart PPE Detection and Safety Monitoring System

A Python application for detecting workers, helmets, and safety vests; assessing PPE compliance; tracking workers in video; and reviewing potential violations through a Streamlit dashboard.

## What the first version does

- Analyze uploaded images and show YOLO detections with confidence scores.
- Process uploaded videos with ByteTrack worker IDs and write an annotated MP4.
- Use a browser camera for live monitoring through WebRTC.
- Associate helmet and vest detections to person boxes using simple spatial regions.
- Mark low-visibility cases as Uncertain instead of logging a missing-PPE event.
- Store observations and deduplicated potential violations in SQLite.
- Show analytics and export violation history as CSV or PDF.
- Prepare SH17 data and train YOLOv8n or YOLO11n experiments.

Tracking IDs are temporary per stream and do not identify real people. This system is a monitoring aid, not a replacement for a human safety inspection.

## Requirements

Use Python 3.10 through 3.12. Model training is best run in Google Colab or another CUDA environment. The dashboard can run on CPU, although inference will be slower.

Install the Python dependencies from the project root:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

If PyTorch does not install with a suitable GPU build in your environment, install the PyTorch build recommended for that machine before the remaining requirements.

## Dataset setup

1. Download SH17 from the Kaggle dataset page: https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection/data
2. Place image files under dataset/raw/images and YOLO labels under dataset/raw/labels. Retain matching relative subfolders in both directories; flat directories also work.
3. Inspect the provided data.yaml. Confirm class names and IDs; update dataset/data.yaml and CLASS_ALIASES in config.py if they differ.
4. Open notebooks/01_EDA.ipynb and notebooks/02_Preprocessing.ipynb to inspect annotations, validate labels, group near-duplicate images, and create 70/20/10 train/validation/test splits.
5. The full dataset and trained weights are intentionally excluded from version control.

The supplied dataset/data.yaml is a template based on the classes listed in the project brief. Replace its class mapping if the downloaded dataset configuration differs.

## Train a model

From the project root, after preparing dataset/data.yaml:

    python train.py --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16 --patience 10

To compare the two requested model families, run the same command with --model yolov8n.pt, and compare the actual validation and test metrics in notebooks/03_Training.ipynb and notebooks/04_Evaluation.ipynb. Training saves the selected checkpoint to models/best.pt. The app will not invent detections when trained weights are absent.

Training needs access to the pretrained YOLO checkpoint and the dataset. For Colab, upload or mount the project and dataset in Google Drive, select a GPU runtime, and run the notebooks in order. Metrics should be reported only after evaluating the held-out test split.

## Run the dashboard

    streamlit run app.py

The app starts with the Overview page even before model weights are available. Image, video, and live detection pages require models/best.pt or a custom path set with PPE_MODEL_PATH.

Browser webcam access requires camera permission. Localhost is usually the simplest environment. When hosting remotely, HTTPS and WebRTC connectivity settings may be required. Video is processed on the server running Streamlit.

## Configuration

Environment variables can override the main local settings:

- PPE_MODEL_PATH: trained YOLO checkpoint path
- PPE_DATABASE_PATH: SQLite database path
- PPE_OUTPUT_DIR: output directory
- PPE_CONFIDENCE: base detection confidence (default 0.35)
- PPE_HELMET_CONFIDENCE: helmet threshold (default 0.35)
- PPE_VEST_CONFIDENCE: vest threshold (default 0.35)
- PPE_MIN_PERSON_HEIGHT: minimum person box height for missing-PPE decisions
- PPE_VIOLATION_COOLDOWN: seconds between duplicate events for the same worker and violation type

Class names used for semantic matching are configured in config.py. Keep those aliases aligned with the model's data.yaml.

## Folder map

- app.py: Streamlit dashboard and page routing
- config.py: paths, model thresholds, and class aliases
- detection.py: YOLO prediction and ByteTrack wrapper
- compliance.py: PPE association and visibility-aware decisions
- tracking.py: image/video processing, annotations, and evidence
- database.py: SQLite schema, sessions, observations, and violations
- analytics.py: dashboard dataframes and summaries
- reports.py: CSV and PDF exports
- utils.py: image decoding, uploads, and file helpers
- dataset_tools.py: validation and duplicate-aware data splitting
- train.py: command-line YOLO training
- notebooks/: EDA, preprocessing, training comparison, and test evaluation
- models/: trained checkpoint location (not committed)
- database/: local SQLite file (not committed)
- outputs/: annotated media and violation evidence (not committed)

## Model results

This project contains no trained checkpoint or evaluation results yet. Precision, recall, F1, mAP, per-class AP, confusion matrix, and inference speed must be generated by training and evaluating on the actual dataset. Do not present example values as measured performance.
