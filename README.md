# PPE Detection & Monitoring System

PPE (Personal Protective Equipment) detection system uses computer vision and AI video analytics to automatically check whether workers are wearing required safety gear in real time. It typically connects to existing cameras or smart sensors in high-risk areas and flags violations without needing constant manual monitoring.---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [System Features](#-system-features)
- [System Architecture](#-system-architecture)
- [System Workflow](#-system-workflow)
- [Technologies & Tools](#-technologies--tools)
- [Dataset](#-dataset)
- [Model Development](#-model-development)
- [PPE Compliance Logic](#-ppe-compliance-logic)
- [Project Structure](#-project-structure)
- [Project Modules](#-project-modules)
- [Database Design](#-database-design)
- [Dashboard Pages](#-dashboard-pages)
- [Team Members & Responsibilities](#-team-members--responsibilities)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Running the Application](#-running-the-application)
- [Model Evaluation](#-model-evaluation)
- [Testing](#-testing)
- [Project Timeline](#-project-timeline)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Contributors](#-contributors)

---

## 📖 Project Overview

### Project Description

The **PPE Detection & Monitoring System** is a Computer Vision application that uses Deep Learning and Object Detection to monitor workers and identify whether they are wearing the required Personal Protective Equipment (PPE).

The system uses YOLO models to detect workers, safety helmets, and safety vests in images, videos, and live webcam streams.

It combines object detection, worker tracking, PPE association, and compliance checking to identify potential safety violations.

The application also provides a Streamlit dashboard where users can monitor detection results, review violation history, analyze safety statistics, and generate reports.

### Main Goal

To develop a simple, effective, and AI-powered workplace safety monitoring system that helps identify potential PPE violations automatically and supports better safety management.

---

## 🎯 Project Objectives

The main objectives are:

1. Detect workers and PPE equipment using Deep Learning.
2. Identify safety helmets and safety vests.
3. Determine whether workers are wearing the required protective equipment.
4. Track workers across video frames using ByteTrack.
5. Associate detected PPE with the corresponding workers.
6. Identify and record potential safety violations.
7. Handle uncertain detection cases caused by occlusion or poor visibility.
8. Provide an interactive monitoring dashboard.
9. Store violation records in a local database.
10. Analyze safety statistics and generate reports.

---

## 🚀 System Features

### 1. Object Detection

The system uses YOLO to detect:

- Workers (Person).
- Safety Helmets.
- Safety Vests.
- Other supported classes available in the SH17 dataset.

Each detected object includes a bounding box, class label, and confidence score.

### 2. Image Detection

Users can upload an image to:

- Detect workers and PPE.
- Display bounding boxes and class labels.
- Show confidence scores.
- Analyze PPE compliance.
- Identify potential safety violations.

### 3. Video Monitoring

Users can upload a video to:

- Process video frames using OpenCV.
- Detect workers and PPE.
- Track workers using ByteTrack.
- Assign temporary tracking IDs.
- Analyze PPE compliance.
- Display processed video results.
- Save potential violation evidence.

### 4. Live Webcam Monitoring

The system supports webcam-based monitoring.

Features include:

- Real-time worker detection.
- PPE detection.
- Worker tracking.
- Compliance status monitoring.
- Potential violation alerts.

Webcam functionality depends on camera availability and the application execution environment.

### 5. Worker Tracking

The system uses **ByteTrack** through Ultralytics YOLO tracking.

Each tracked worker receives a temporary tracking ID, allowing the system to follow the same worker across video frames.

These IDs are temporary and do not represent real-world identities.

### 6. PPE Compliance Checking

The system checks whether workers have the required protective equipment:

- Safety Helmet.
- Safety Vest.

Detected PPE objects are associated with workers using bounding-box positions and spatial overlap calculations.

### 7. Violation Alerts & History

When sufficient visual evidence indicates a potential violation, the system:

- Displays an alert.
- Records the violation type.
- Saves the date and time.
- Stores the worker tracking ID when available.
- Saves the evidence image path.
- Stores the record in SQLite.

### 8. Analytics & Reports

The system provides:

- Total detected workers.
- Total potential violations.
- Compliance rate.
- Violations by type.
- Violations over time.
- Most frequently missing PPE.
- CSV exports.
- PDF reports.

---

## 🏗️ System Architecture

The project follows a modular, layered architecture to separate responsibilities and make development, testing, and integration easier.

### Architecture Overview

```text
                 INPUT LAYER
                       |
          +------------+------------+
          |            |            |
        Image        Video        Webcam
          |            |            |
          +------------+------------+
                       |
                       v
                DETECTION LAYER
                       |
                  YOLO MODEL
                       |
          +------------+------------+
          |            |            |
        Person       Helmet       Safety Vest
          |            |            |
          +------------+------------+
                       |
                       v
                 TRACKING LAYER
                       |
                    ByteTrack
                       |
              Temporary Worker IDs
                       |
                       v
                COMPLIANCE LAYER
                       |
                PPE Association
                       |
                  Safety Rules
                       |
                Compliance Status
                       |
                       v
                  OUTPUT LAYER
                       |
          +------------+------------+
          |            |            |
       Compliant   Violations    Uncertain
          |            |            |
          +------------+------------+
                       |
                       v
               APPLICATION LAYER
                       |
               Streamlit Dashboard
                       |
          +------------+------------+
          |            |            |
       Analytics   History       Reports
          |            |            |
          +------------+------------+
                       |
                       v
                  STORAGE LAYER
                       |
                 SQLite Database
                       |
          +------------+------------+
          |            |            |
        Images       Videos     Evidence
```

### Architecture Layers

| Layer | Responsibility |
|---|---|
| Input Layer | Receives images, videos, and webcam streams. |
| Detection Layer | Detects workers and PPE using YOLO. |
| Tracking Layer | Tracks workers using ByteTrack. |
| Compliance Layer | Associates PPE with workers and applies safety rules. |
| Output Layer | Produces compliance statuses and potential violation alerts. |
| Application Layer | Displays results through Streamlit, analytics, history, and reports. |
| Storage Layer | Stores violation records, processed media, and evidence. |

---

## 🔄 System Workflow

The complete system follows these steps:

1. The user opens the Streamlit application.
2. The user selects an input type: Image, Video, or Webcam.
3. The system receives the input.
4. YOLO detects workers and PPE objects.
5. ByteTrack tracks workers in video streams.
6. The compliance module associates helmets and vests with workers.
7. The system determines the compliance status.
8. Potential violations are identified based on sufficient visual evidence.
9. Violation information and evidence are saved.
10. The dashboard displays detection results, statistics, and historical records.
11. Users can export CSV and PDF reports.

---

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning framework |
| Ultralytics YOLO | Object detection and tracking |
| YOLOv8 | Object detection model |
| YOLO11 | Object detection model |
| OpenCV | Image and video processing |
| ByteTrack | Multi-object tracking |
| NumPy | Numerical operations |
| Pandas | Data processing and analysis |
| Streamlit | Interactive dashboard |
| SQLite | Local database |
| Plotly | Interactive charts |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Evaluation metrics |
| ReportLab | PDF report generation |
| Google Colab | Model training with GPU acceleration |
| Git & GitHub | Version control and collaboration |

---

## 📂 Dataset

### CHV Dataset for PPE Detection

The project uses the CHV dataset for training and evaluating object detection models.

**Dataset Source:**

[Drive – CHV Dataset for PPE Detection](https://drive.google.com/file/d/1fdGn67W0B7ShpBDbbQpUF0ScPQa4DR0a/view)

**GitHub Repository:**

[CHV Dataset – GitHub](https://github.com/ZijianWang-ZW/PPE_detection)


### Main Classes Used

Although SH17 contains 17 classes, the first version focuses mainly on:

| Class | Description |
|---|---|
| Person | Worker detection |
| Head | Worker head region |
| Helmet | Safety helmet |
| Safety Vest | Safety vest |

The exact class names and IDs must be obtained from the dataset's `data.yaml` file.

### Dataset Preparation

The dataset preparation process includes:

1. Downloading the CHV dataset.
2. Understanding the dataset structure.
3. Checking missing or corrupted images.
4. Validating annotation files.
5. Visualizing bounding boxes.
6. Performing Exploratory Data Analysis (EDA).
7. Analyzing class distribution.
8. Applying suitable data augmentation.
9. Preparing the YOLO dataset configuration.

### Dataset Splitting

The planned dataset split is:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 20% |
| Testing | 10% |

The split should avoid duplicate or near-duplicate images across different sets.

---

## 🧠 Model Development

### Model Selection

The project experiments with two lightweight object detection models:

- YOLOv8m
- YOLO11m

Both models are trained using pretrained weights and comparable training configurations.

The final model is selected based on detection quality and inference speed.

### Training Environment

- Google Colab.
- GPU acceleration.
- Python.
- PyTorch.
- Ultralytics YOLO.

### Initial Training Configuration

| Parameter | Initial Value |
|---|---|
| Image Size | 640 |
| Epochs | 100 |
| Batch Size | 16 (depending on GPU memory) |
| Pretrained Weights | Yes |
| Models | YOLOv8m / YOLO11m |

These are initial configuration values and may be adjusted according to GPU memory and training performance.

### Model Evaluation

Models are evaluated using:

- Precision.
- Recall.
- F1-Score.
- mAP@50.
- mAP@50-95.
- Per-class Average Precision.
- Confusion Matrix.
- Inference Time.
- FPS.

All reported metrics must come from actual evaluation results on the test set.

### Model Weights

The selected trained model will be saved as:

```text
models/best.pt
```

---

## 🦺 PPE Compliance Logic

The compliance module checks whether each detected worker has the required PPE.

### PPE Association

The system associates detected helmets and safety vests with workers using:

- Bounding-box positions.
- Spatial relationships.
- Bounding-box overlap calculations.
- Detection confidence.
- Visibility checks.

### Compliance Statuses

| Status | Meaning |
|---|---|
| Compliant | Required PPE was detected and associated with the worker. |
| Missing Helmet | Sufficient evidence indicates that the worker is missing a helmet. |
| Missing Safety Vest | Sufficient evidence indicates that the worker is missing a safety vest. |
| Potential Critical Violation | Sufficient evidence indicates that both required PPE items are missing. |
| Uncertain | The worker or required body region is not sufficiently visible. |

**Important Safety Rule:**

Failure to detect a helmet or safety vest does not automatically prove that the worker is violating safety requirements.

The system must consider confidence thresholds, visibility, occlusion, and spatial association before recording a potential violation.

Insufficient visual evidence must result in an `Uncertain` status rather than an automatic violation.

---

## 📁 Project Structure

The project follows the documented modular folder structure:

```text
PPE-Detection-System/
│
├── app.py
├── config.py
├── detection.py
├── compliance.py
├── tracking.py
├── database.py
├── analytics.py
├── reports.py
├── utils.py
│
├── dataset/
│   └── data.yaml
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Training.ipynb
│   └── 04_Evaluation.ipynb
│
├── models/
│   └── best.pt
│
├── database/
│   └── ppe.db
│
├── outputs/
│   ├── images/
│   ├── videos/
│   └── violations/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Project Modules

### 1. app.py – Main Application

Responsible for:

- Running the Streamlit application.
- Displaying dashboard pages.
- Receiving user inputs.
- Calling other project modules.
- Displaying detection results and alerts.
- Integrating analytics and reports.

### 2. config.py – Project Configuration

Responsible for:

- Defining model paths.
- Defining confidence thresholds.
- Storing PPE class names.
- Storing required PPE settings.
- Maintaining shared project configurations.

### 3. detection.py – Object Detection

Responsible for:

- Loading the trained YOLO model.
- Running predictions on images.
- Detecting workers and PPE.
- Returning detected objects and bounding boxes.
- Providing detection confidence scores.

### 4. compliance.py – PPE Compliance

Responsible for:

- Matching helmets and vests to workers.
- Checking required PPE availability.
- Applying compliance rules.
- Handling uncertain detection cases.
- Returning compliance statuses.

### 5. tracking.py – Worker Tracking

Responsible for:

- Processing video tracking.
- Using ByteTrack through Ultralytics.
- Maintaining temporary tracking IDs.
- Following workers across video frames.

### 6. database.py – Database Management

Responsible for:

- Creating the SQLite database.
- Initializing database tables.
- Inserting violation records.
- Retrieving historical records.
- Managing database connections.

### 7. analytics.py – Safety Analytics

Responsible for:

- Calculating compliance statistics.
- Counting potential violations.
- Analyzing violations by type.
- Analyzing violations over time.
- Preparing data for dashboard charts.

### 8. reports.py – Report Generation

Responsible for:

- Exporting violation records to CSV.
- Generating PDF reports.
- Preparing report summaries.
- Providing downloadable reports.

### 9. utils.py – Helper Functions

Responsible for:

- Image processing helpers.
- Video processing helpers.
- Common utility operations.
- Shared processing functions.

---

## 🗄️ Database Design

The system uses SQLite as its local database.

**Database Name:**

```text
ppe.db
```

### Main Table: Violations

| Column | Data Type | Description |
|---|---|---|
| id | INTEGER | Unique record ID |
| worker_id | INTEGER | Temporary worker tracking ID |
| violation_type | TEXT | Type of potential violation |
| status | TEXT | Compliance status |
| confidence | REAL | Detection confidence |
| timestamp | TEXT | Date and time |
| source_type | TEXT | Image, Video, or Webcam |
| evidence_path | TEXT | Saved evidence location |

### Example Record

```text
Worker ID: 12
Violation Type: Missing Helmet
Status: Potential Violation
Confidence: 0.91
Source Type: Video
Timestamp: Detection Timestamp
Evidence: outputs/violations/evidence.jpg
```

The above is an illustrative example, not an actual detection result.

### Duplicate Violation Prevention

The system should avoid creating a new violation record for every video frame.

Tracking IDs and time-based rules should be used to reduce duplicate records.

---

## 📊 Dashboard Pages

The Streamlit dashboard consists of seven main pages.

### 1. Overview

Displays general system statistics:

- Total Workers Detected.
- Total Potential Violations.
- Compliance Rate.
- Number of Monitoring Sessions.

### 2. Image Detection

Allows users to:

- Upload an image.
- Run object detection.
- Display annotated images.
- View detected classes.
- View compliance statuses.

### 3. Video Monitoring

Allows users to:

- Upload videos.
- Process video frames.
- Display worker tracking IDs.
- View PPE compliance results.
- Save violation evidence.

### 4. Live Monitoring

Provides:

- Webcam-based monitoring.
- Live object detection.
- Worker tracking.
- Potential violation alerts.
- Start and stop monitoring controls.

### 5. Analytics

Displays:

- Violations by Type.
- Compliant vs. Potential Violation.
- Violations Over Time.
- Most Frequently Missing PPE.

### 6. Violation History

Displays historical violation information:

- Worker ID.
- Violation Type.
- Compliance Status.
- Date and Time.
- Source Type.
- Evidence.

### 7. Reports

Allows users to:

- Export violation history as CSV.
- Generate PDF reports.
- Review summary statistics.

---

## 👥 Team Members & Responsibilities

The project is developed by a team of five members. Each member is responsible for a specific module, with all members participating in integration, testing, documentation, and the final presentation.

### Member 1 – Khaled Abdelmajeed

<kbd>Dataset Preparation</kbd>

**Main Responsibility:** Dataset Analysis and Preparation.

Tasks:

- Download the CHV dataset from Drive.
- Understand the dataset structure and annotation formats.
- Review all 6 object classes.
- Perform Exploratory Data Analysis (EDA).
- Analyze object class distributions.
- Check missing, corrupted, or invalid images and annotations.
- Visualize images with bounding-box annotations.
- Apply suitable data augmentation techniques.
- Prepare the YOLO dataset configuration file (`data.yaml`).
- Ensure the dataset is ready for model training.

**Deliverables:**

- `01_EDA.ipynb`
- `02_Preprocessing.ipynb`
- `data.yaml`
- Dataset Preparation Report.

**Handover:** Provide the prepared dataset, configuration file, and dataset analysis to Member 2.

---

### Member 2 – Moamen Zahra

<kbd>Model Training & Evaluation</kbd>

**Main Responsibility:** Developing, Training, and Evaluating Object Detection Models.

Tasks:

- Prepare the Google Colab training environment.
- Load the prepared SH17 dataset.
- Configure YOLO training.
- Train YOLOv8n using pretrained weights.
- Train YOLO11n using pretrained weights.
- Experiment with training parameters.
- Compare both models' performance.
- Evaluate models using Precision, Recall, F1-Score, mAP@50, and mAP@50-95.
- Generate confusion matrices and per-class evaluation results.
- Measure inference speed.
- Select the most suitable model.
- Save the best model weights.

**Deliverables:**

- `03_Training.ipynb`
- `04_Evaluation.ipynb`
- `best.pt`
- Model Comparison Report.
- Actual Evaluation Results and Visualizations.

**Handover:** Provide Member 3 with the trained model, class names and IDs, configuration details, confidence threshold recommendations, and evaluation results.

---

### Member 3 – Ahmed Tamer

<kbd>Detection, Tracking & Compliance</kbd>

**Main Responsibility:** Implementing Computer Vision Processing and PPE Compliance Logic.

Tasks:

- Load the trained YOLO model.
- Implement image object detection.
- Implement video detection using OpenCV.
- Implement worker tracking using ByteTrack.
- Assign temporary tracking IDs to workers.
- Associate helmets with corresponding workers.
- Associate safety vests with corresponding workers.
- Implement PPE compliance checking rules.
- Determine worker compliance statuses.
- Identify potential safety violations.
- Handle uncertain cases caused by occlusion or poor visibility.
- Save processed images and violation evidence.
- Prepare detection results for dashboard and database integration.

**Deliverables:**

- `detection.py`
- `tracking.py`
- `compliance.py`
- Processed Image and Video Examples.
- Detection and Compliance Testing Results.

**Handover:**

- Provide Member 5 with detection and tracking functions that can be called by the dashboard.
- Provide Member 4 with structured violation data, including worker ID, violation type, compliance status, confidence score, timestamp, source type, and evidence image path.

---

### Member 4 – Farouk Naser

<kbd>Database, Analytics & Reports</kbd>

**Main Responsibility:** Data Storage, Statistical Analysis, and Report Generation.

Tasks:

- Design and create the SQLite database.
- Create the required database tables.
- Implement functions to insert violation records.
- Implement functions to retrieve historical records.
- Store worker tracking IDs and violation details.
- Store timestamps and evidence paths.
- Calculate total detected workers.
- Calculate total potential violations.
- Calculate compliance rates.
- Analyze violations by type and time.
- Create statistical charts and visualizations.
- Export violation records to CSV.
- Generate PDF reports.

**Deliverables:**

- `database.py`
- `analytics.py`
- `reports.py`
- SQLite Database (`ppe.db`).
- Sample CSV and PDF Reports.
- Analytics Functions and Visualizations.

**Handover:** Provide Member 5 with database initialization and connection functions, record insertion and retrieval functions, analytics functions, and CSV/PDF export functions.

---

### Member 5 – Gamal Ashraf

<kbd>Dashboard Development & Integration</kbd>

**Main Responsibility:** Developing the User Interface and Integrating All Project Modules.

Tasks:

- Create the main Streamlit application.
- Design the dashboard layout.
- Develop the Overview page.
- Develop the Image Detection page.
- Develop the Video Monitoring page.
- Develop the Live Monitoring page.
- Develop the Analytics page.
- Develop the Violation History page.
- Develop the Reports page.
- Integrate the trained YOLO model.
- Connect detection and compliance modules.
- Connect the SQLite database.
- Display potential violation alerts.
- Display analytics charts and statistics.
- Integrate CSV and PDF report exports.
- Test the complete application.
- Coordinate the integration process and ensure all modules work together correctly.

**Deliverables:**

- `app.py`
- `requirements.txt`
- `README.md`
- Integrated Streamlit Application.
- Final Application Testing Results.

**Additional Responsibility:** Coordinate the integration process while ensuring that every member independently tests and maintains their assigned module.

---

## 🤝 Team Collaboration

All five members participate in:

- GitHub collaboration.
- Code reviews.
- Module integration.
- Integration testing.
- Documentation.
- Final project presentation.

### File Ownership

| File / Component | Responsible Member |
|---|---|
| `01_EDA.ipynb` | Khaled Abdelmajeed |
| `02_Preprocessing.ipynb` | Khaled Abdelmajeed |
| `data.yaml` | Khaled Abdelmajeed |
| `03_Training.ipynb` | Moamen Zahra |
| `04_Evaluation.ipynb` | Moamen Zahra |
| `best.pt` | Moamen Zahra |
| `detection.py` | Ahmed Tamer |
| `tracking.py` | Ahmed Tamer |
| `compliance.py` | Ahmed Tamer |
| `database.py` | Farouk Naser |
| `analytics.py` | Farouk Naser |
| `reports.py` | Farouk Naser |
| `app.py` | Gamal Ashraf |
| `requirements.txt` | Gamal Ashraf |
| `README.md` | Gamal Ashraf, with contributions from all members |
| `config.py` | Shared Responsibility |
| `utils.py` | Shared / Integration Responsibility |

---

## 💻 Installation

### Prerequisites

Make sure you have installed:

- Python 3.10 or later.
- Git.
- pip.
- A webcam (for live monitoring).
- GPU support (recommended for faster inference).

### Step 1: Clone the Repository

```bash
git clone https://github.com/gamal-ai/PPE-Detection-System.git

cd PPE-Detection-System
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

For GPU-enabled PyTorch, install the appropriate version compatible with your CUDA environment using the official PyTorch installation instructions.

### Step 4: Prepare the Dataset

Download the SH17 dataset from Kaggle and organize it according to the YOLO dataset structure.

Place the dataset configuration file here:

```text
dataset/data.yaml
```

Update the dataset paths inside `data.yaml` according to your local environment.

### Step 5: Add the Trained Model

Place the trained model weights inside:

```text
models/best.pt
```

Update the model path in `config.py` if necessary.

---

## ⚙️ Configuration

The `config.py` file contains shared project settings.

It should define:

- YOLO model path.
- Detection confidence thresholds.
- PPE class names and IDs.
- Required PPE classes.
- Tracking configuration.
- Output directories.
- Database path.

Example configuration:

```python
MODEL_PATH = "models/best.pt"

CONFIDENCE_THRESHOLD = 0.25

DATABASE_PATH = "database/ppe.db"

OUTPUT_DIR = "outputs"

REQUIRED_PPE = [
    "Helmet",
    "Safety Vest"
]
```

**Note:** Class names and IDs must match the actual dataset configuration and trained model. The example values should be verified before execution.

---

## ▶️ Running the Application

After completing installation, dataset preparation, model configuration, and dependency installation, run:

```bash
streamlit run app.py
```

The application will start, and Streamlit will provide a local URL in the terminal.

Open the provided URL in your browser to access the dashboard.

---

## 📈 Model Evaluation

The project evaluates model performance using standard object detection metrics.

| Metric | Purpose |
|---|---|
| Precision | Measures the accuracy of positive detections. |
| Recall | Measures how many actual objects are detected. |
| F1-Score | Balances Precision and Recall. |
| mAP@50 | Measures mean Average Precision at IoU 0.50. |
| mAP@50-95 | Measures mean Average Precision across multiple IoU thresholds. |
| Confusion Matrix | Analyzes classification performance. |
| Inference Time | Measures processing time per image. |
| FPS | Measures processing speed in frames per second. |

The actual performance of YOLOv8n and YOLO11n will be reported after training and testing.

No evaluation results should be considered final unless obtained from actual experiments on the test dataset.

---

## 🧪 Testing

The system will be tested using different scenarios.

### Functional Testing

- Upload an image and verify object detection.
- Upload a video and verify worker tracking.
- Test webcam functionality.
- Check helmet detection.
- Check safety vest detection.
- Verify compliance results.
- Verify that violation records are saved.
- Verify that analytics display correct statistics.
- Test CSV export.
- Test PDF report generation.

### Model Testing

The trained model will be evaluated using images that were not used during training.

Evaluation metrics include Precision, Recall, F1-Score, mAP, and Inference Speed.

---

## 📅 Project Timeline

The proposed development timeline is six weeks.

| Week | Activities | Responsible Members |
|---|---|---|
| Week 1 | Dataset download, structure analysis, and EDA | Khaled, Moamen |
| Week 2 | Data cleaning, preparation, and augmentation | Khaled, Moamen |
| Week 3 | YOLOv8m training and initial evaluation | Moamen |
| Week 4 | YOLO11m training, model comparison, and detection implementation | Moamen, Ahmed |
| Week 5 | Tracking, compliance, database, and analytics | Ahmed, Farouk |
| Week 6 | Dashboard integration, testing, reports, and presentation | Farouk, Gamal, All Members |

Some tasks can be completed in parallel to reduce development time.


## 🔮 Future Improvements

Possible future improvements include:

- Adding safety gloves detection.
- Adding safety shoes detection.
- Improving PPE association with workers.
- Implementing more advanced tracking methods.
- Supporting multiple cameras.
- Improving real-time processing performance.
- Adding user authentication.
- Supporting additional workplace safety rules.
- Adding notifications through external services.

These improvements are optional and are not required for the first version.

---

## 👨‍💻 Contributors

This project was developed by a team of five members:

| # | Team Member | Responsibility |
|---|---|---|
| 1 | Khaled Abdelmajeed | Dataset Preparation |
| 2 | Moamen Zahra | Model Training & Evaluation |
| 3 | Ahmed Tamer | Detection, Tracking & Compliance |
| 4 | Farouk Naser | Database, Analytics & Reports |
| 5 | Gamal Ashraf | Dashboard Development & Integration |

All team members contributed to the overall development process through collaboration, testing, integration, and the final project presentation.

---

## 🏁 Conclusion

The **PPE Detection & Monitoring System** provides an AI-powered approach to workplace safety monitoring.

By combining YOLO object detection, ByteTrack tracking, PPE compliance checking, SQLite database management, and a Streamlit dashboard, the system aims to identify potential safety violations and provide useful safety statistics.

The project demonstrates practical applications of:

- Computer Vision.
- Deep Learning.
- Object Detection.
- Multi-Object Tracking.
- Data Analysis.
- Python Application Development.
- Database Management.
- Software Integration.

Our ultimate goal is to build a functional, modular, and user-friendly workplace safety monitoring solution.

---

**Project:** PPE Detection & Monitoring System

**Domain:** Artificial Intelligence / Computer Vision

**Language:** Python

**Framework:** PyTorch & Ultralytics YOLO

**Dashboard:** Streamlit

**Database:** SQLite

**Dataset:** CHV

**Team Size:** 5 Members

**Academic Project – 2026**
