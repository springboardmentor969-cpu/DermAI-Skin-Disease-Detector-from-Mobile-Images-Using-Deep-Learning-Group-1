# DermAI: Skin Disease Detector from Mobile Images Using Deep Learning
<<<<<<< HEAD

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.2+-61dafb.svg)](https://react.dev/)
[![License: Academic Research](https://img.shields.io/badge/License-Academic_Research-lightgrey.svg)](LICENSE)

---

## 1. Project Objective

**DermAI** is an AI-powered skin lesion image classification research prototype built using deep learning and computer vision. The system is designed to accept clinical or dermoscopic skin lesion images (uploaded from mobile devices or desktop computers), assess basic image quality heuristics, preprocess the input, classify the lesion into dataset-defined diagnostic categories using a convolutional neural network (MobileNetV3 / EfficientNet-B0), provide model interpretability via Grad-CAM (Gradient-weighted Class Activation Mapping), track local analysis history, and present the results in a modern clinical research dashboard.

> **Important Academic & Clinical Notice:**  
> DermAI is an educational research prototype developed strictly for academic investigation and preliminary screening assistance. It is **not** a certified medical device and **does not provide a confirmed clinical diagnosis**. It must **never** replace an in-person examination by a certified dermatologist or healthcare professional.

---

## 2. Key Features

- **Multi-Class Lesion Classification:** Deep transfer learning baseline utilizing MobileNetV3-Large (and optional EfficientNet-B0) across the 7 HAM10000 diagnostic categories.
- **Top-3 Class Probability Distribution:** Transparent softmax probability breakdowns for differential decision support.
- **Explainable AI (Grad-CAM):** Visual activation heatmaps highlighting the spatial feature regions influencing the model's classification.
- **Automated Image Quality Assessment:** Pre-inference heuristic checks for image resolution, blur (Laplacian variance), under/over-exposure, and file corruption.
- **Leakage-Safe Dataset Splitting:** Lesion-aware grouping preventing data leakage between training (70%), validation (15%), and test (15%) splits.
- **Persistent Local History:** Local SQLite database maintaining previous analysis records, inference durations, and quality metrics without storing private patient identifiers.
- **Modern Clinical Web UI:** Responsive React + TypeScript + Vite + Tailwind CSS dashboard with desktop drag-and-drop and mobile camera support.
- **Comprehensive API & Verification:** RESTful FastAPI backend with automated pytest test suites and OpenAPI interactive documentation.

---

## 3. System Architecture

```mermaid
flowchart TD
    User([User Mobile / Desktop]) -->|Upload Image| WebUI[React 18 + Vite + Tailwind CSS]
    WebUI -->|POST /api/analyze| FastAPIServer[FastAPI REST Backend]
    
    subgraph Backend Pipeline
        FastAPIServer --> Val[Format & Dimension Validation]
        Val --> Quality[Quality Assessment: Blur, Brightness, Res]
        Quality --> Preproc[Deterministic RGB Preprocessing & Normalization]
        Preproc --> ModelEngine[MobileNetV3 PyTorch Inference Engine]
        ModelEngine --> GradCAM[Grad-CAM Heatmap Generator]
        ModelEngine --> Softmax[Top-3 Softmax Distribution]
    end
    
    ModelEngine --> DB[(SQLite Local History DB)]
    GradCAM --> FastAPIServer
    Softmax --> FastAPIServer
    FastAPIServer -->|JSON + GradCAM Base64| WebUI
```

---

## 4. Technology Stack

- **Deep Learning & Computer Vision:** PyTorch, torchvision (MobileNetV3-Large, EfficientNet-B0), Pillow, OpenCV (`opencv-python-headless`), scikit-image, NumPy.
- **Data Science & Evaluation:** pandas, scikit-learn, SciPy, Matplotlib, Seaborn.
- **Backend Service:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (SQLite), python-multipart, aiofiles.
- **Frontend Dashboard:** React 18, TypeScript, Vite, Tailwind CSS, Lucide React icons, Recharts.
- **Testing & Quality Assurance:** pytest, pytest-asyncio, HTTPX, ESLint, TypeScript compiler (`tsc`).
- **Containerization (Optional):** Docker, Docker Compose.

---

## 5. Prerequisites

Before running the application, ensure your environment has:
- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python:** Python 3.11 (recommended) or 3.10+.
- **Node.js & npm:** Node.js v18.x or v20.x, npm v9+.
- **Git:** Git version control.
- **Compute:** CPU inference supported by default. CUDA 11.8/12.1+ supported automatically if a compatible NVIDIA GPU is available.
- **Disk Space:** At least 6 GB of free disk space for raw dataset images and checkpoints.

---

## 6. Installation Instructions

### Windows (PowerShell)

1. **Clone the repository:**
   ```powershell
   git clone <repository-url>
   cd DermAI
   ```

2. **Create and activate a Python virtual environment:**
   ```powershell
   py -3.11 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install Python dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Frontend dependencies:**
   ```powershell
   cd frontend
   npm install
   cd ..
   ```

5. **Create environment configuration file:**
   ```powershell
   Copy-Item .env.example .env
   ```

---

### macOS / Linux (Bash)

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd DermAI
   ```

2. **Create and activate a Python virtual environment:**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Frontend dependencies:**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

5. **Create environment configuration file:**
   ```bash
   cp .env.example .env
   ```

---

## 7. Dataset Sources and Preparation

DermAI utilizes the **HAM10000 ("Human Against Machine with 10000 training images")** dataset.

### Diagnostic Categories
The 7 diagnostic classes represented in HAM10000:
1. `akiec` - Actinic keratoses and intraepithelial carcinoma / Bowen's disease (Precancerous)
2. `bcc` - Basal cell carcinoma (Malignant)
3. `bkl` - Benign keratosis-like lesions (solar lentigines / seborrheic keratoses)
4. `df` - Dermatofibroma (Benign)
5. `mel` - Melanoma (Malignant)
6. `nv` - Melanocytic nevi (Common moles - Benign)
7. `vasc` - Vascular lesions (angiomas, pyogenic granulomas - Benign)

### Official Dataset Sources
- **ISIC Challenge Archive:** [https://challenge.isic-archive.com/data/](https://challenge.isic-archive.com/data/)
- **ISIC Archive HAM10000:** [https://www.isic-archive.com/](https://www.isic-archive.com/)
- **Zenodo Record:** [https://zenodo.org/records/17702692](https://zenodo.org/records/17702692)
- **Harvard Dataverse:** [https://doi.org/10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)

---

### Dataset Setup (Manual Download)

1. Download the HAM10000 image archives:
   - `HAM10000_images_part_1.zip`
   - `HAM10000_images_part_2.zip`
2. Download the metadata CSV:
   - `HAM10000_metadata.csv`
3. Extract all images into:
   ```
   data/raw/images/
   ```
4. Place the metadata file into:
   ```
   data/raw/metadata/HAM10000_metadata.csv
   ```
5. Run the validation script to verify dataset integrity:
   ```bash
   python scripts/validate_dataset.py
   ```

---

## 8. Expected Directory Layout

```
DermAI/
│
├── .env.example               # Template environment configuration
├── .gitignore                  # Git exclusions for models, datasets, caches
├── Dockerfile                  # Container definition for backend
├── docker-compose.yml          # Multi-container orchestration
├── README.md                   # Complete system documentation
├── requirements.txt            # Root dependencies (ML + Backend)
│
├── data/
│   ├── raw/
│   │   ├── images/            # Raw HAM10000 .jpg images (ISIC_*.jpg)
│   │   └── metadata/          # HAM10000_metadata.csv
│   ├── processed/             # Preprocessed cache if required
│   └── splits/                # Leakage-safe train/val/test CSV splits
│
├── models/
│   └── checkpoints/           # Trained PyTorch .pth model weights
│
├── reports/
│   ├── figures/               # Confusion matrix, loss curves, PR curves
│   └── metrics/               # Evaluation metrics JSON, dataset summary
│
├── ml/
│   ├── data/                  # Dataset loader and splitting modules
│   ├── preprocessing/         # Deterministic transforms and augmentations
│   ├── quality/               # Heuristic image quality assessment
│   ├── training/              # Training loop, early stopping, loss functions
│   ├── evaluation/            # Confusion matrix, classification report, ROC
│   ├── inference/             # Reusable PyTorch inference service
│   └── explainability/        # PyTorch Grad-CAM implementation
│
├── backend/
│   ├── requirements.txt       # Production backend requirements
│   ├── app/
│   │   ├── main.py            # FastAPI entry point & CORS
│   │   ├── config.py          # App settings via Pydantic
│   │   ├── api/routes.py      # REST endpoints (/analyze, /history, /status)
│   │   ├── schemas/           # Pydantic request/response schemas
│   │   ├── services/          # Business logic and inference bridge
│   │   ├── database/          # SQLite models, engine, and repository
│   │   └── utils/             # Upload validation & temporary file handling
│   └── tests/                 # Automated pytest test suites
│
└── frontend/
    ├── package.json           # React dependencies and build scripts
    ├── vite.config.ts         # Vite bundler configuration
    ├── index.html             # Single-page application entry HTML
    └── src/
        ├── App.tsx            # Main application layout and routing
        ├── components/        # Reusable UI components (Card, Alert, Modal)
        ├── pages/             # Dashboard, Analyze, Results, History, About
        └── services/          # Axios / Fetch API client
```

---

## 9. Model Training and Evaluation Commands

### 1. Validate Dataset
Verifies that metadata IDs match actual files on disk without missing or unreadable records:
```bash
python scripts/validate_dataset.py
```

### 2. Generate Leakage-Safe Splits
Groups lesions by `lesion_id` to guarantee zero patient overlap between splits:
```bash
python scripts/prepare_dataset.py --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
```

### 3. Train MobileNetV3 Baseline
```bash
python -m ml.training.train --arch mobilenet_v3_large --epochs 25 --batch-size 32 --lr 0.0003
```

### 4. Evaluate Held-Out Test Set
Generates accuracy, balanced accuracy, per-class F1, confusion matrix, and ROC-AUC:
```bash
python -m ml.evaluation.evaluate --checkpoint models/checkpoints/mobilenet_v3_best.pth
```

---

## 10. Running the Application

### Start the Backend Server (Terminal 1)
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Swagger API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Alternative Redoc Documentation: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Start the Frontend Web UI (Terminal 2)
```bash
cd frontend
npm run dev
```
- Open your browser at: [http://localhost:5173](http://localhost:5173)

---

## 11. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health status check |
| `GET` | `/api/model/status` | Loaded model architecture, weights status, and version |
| `GET` | `/api/classes` | Dataset diagnostic class labels and human descriptions |
| `POST` | `/api/analyze` | Accepts multipart/form-data image; returns prediction + Grad-CAM |
| `GET` | `/api/history` | Returns paginated list of previous analyses |
| `GET` | `/api/history/{id}` | Retrieves detailed analysis record by UUID |
| `DELETE` | `/api/history/{id}` | Deletes an analysis record from local history |
| `GET` | `/api/reports/evaluation` | Returns verified model evaluation metrics on held-out test data |
| `GET` | `/api/reports/confusion-matrix`| Returns confusion matrix matrix and class mappings |

---

## 12. Automated Testing

Run the comprehensive automated test suite with pytest:
```bash
pytest backend/tests/ -v
```

Execute frontend type-checking and production build validation:
```bash
cd frontend
npm run build
```

---

## 13. Docker Deployment (Optional)

Run the entire application stack in isolated containers:
```bash
docker compose up --build
```
Access the application at `http://localhost:3000` with the backend routed at `http://localhost:8000`.

---

## 14. Known Limitations & Research Boundaries

1. **Dermoscopic vs. Mobile Clinical Photography:** The model is trained on dermoscopic imagery (captured using specialized dermatoscopes with polarized light and immersion fluids). Performance on ordinary smartphone camera images will differ due to variations in focal distance, ambient lighting, skin glare, and perspective distortion.
2. **Class Imbalance:** HAM10000 has significant representation skew (over 65% of samples are melanocytic nevi, `nv`). Macro F1 and balanced accuracy are the primary optimization metrics; raw accuracy can be misleading.
3. **Ethnic and Skin-Tone Representation:** Like many publicly available dermatological datasets, HAM10000 exhibits demographic limitations, predominantly representing lighter skin phototypes (Fitzpatrick skin types I-III).

---

## 15. Privacy & Data Handling

- No patient-identifiable data (PII) is captured or retained.
- Uploaded images for prediction are processed in-memory or in safe temporary buffers and discarded immediately unless transiently required for Grad-CAM display.
- Prediction history records only numerical class indices, quality scores, and timestamps in a local SQLite file.

---

## 16. Dataset Attribution

The HAM10000 dataset is made available under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license.
- *Tschandl, P., Rosendahl, C. & Kittler, H.* The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* 5, 180161 (2018). [https://doi.org/10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

---

## 17. Medical Disclaimer

> **DermAI is an educational research prototype for skin-lesion image classification. Its predictions are based on dataset classes and statistical correlations; they may be inaccurate or unrepresentative. DermAI is NOT a diagnostic tool and must NEVER replace assessment, biopsy, or staging by a certified physician or dermatologist. Always seek immediate professional medical attention for suspicious, changing, bleeding, or concerning skin lesions.**
#   D e r m A I  
 
=======
## Milestone 1 (Weeks 1 & 2) — Project Initialization, Dataset & Core Setup

> **Clinical Decision-Support Disclaimer:** DermAI is designed strictly as an AI-assisted dermatological screening, research, and clinical decision-support system. It is **not** an autonomous medical diagnostic system.

---

### Milestone 1 Completed Deliverables
1. **Project Objectives & End-to-End Workflow (`docs/PROJECT_SPEC.md`)**: Complete definition of screening workflow (`Mobile Camera -> Image Capture -> Quality Check -> User Confirmation -> Upload -> Preprocessing -> AI Ready`).
2. **Target Skin Conditions & Public/De-Identified Datasets (`ml_pipeline/dataset_config.py`)**:
   - **HAM10000** (10,015 dermoscopic images across 7 classes: `nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, `df`)
   - **PAD-UFES-20** (2,298 smartphone-captured clinical images across 6 classes: `BCC`, `SCC`, `ACK`, `SEK`, `MEL`, `NEV`)
3. **Exploratory Data Analysis & Class Distribution (`ml_pipeline/eda_analysis.py`)**: Computes class frequencies, imbalance ratios, inverse-frequency class weights for Focal/Weighted Cross-Entropy Loss, anatomical site breakdown, and patient age/sex distributions.
4. **System Architecture & PostgreSQL Database Schema (`backend/schema.sql`, `backend/app/models.py`)**:
   - 5-Layer Microservices Architecture (Client Layer, API Gateway/Auth Layer, Application Services Layer, Data Layer, Infrastructure Layer).
   - Relational schema for `users`, `patients` (de-identified), `cases`, `case_images`, `preprocessing_logs`, and `audit_logs`.
5. **Authentication & Role-Based Access Control (`backend/app/auth.py`)**:
   - JWT Bearer authentication, OAuth2 password flow, BCrypt password hashing, session management, and RBAC across all 5 required roles:
     - `Patient / General User`
     - `Dermatologist / Clinician`
     - `Medical Researcher`
     - `Data Scientist / ML Engineer`
     - `Administrator`
6. **Patient & Case Management (`backend/app/routers/cases.py`)**:
   - Create de-identified patient records and skin-lesion cases, attach clinical notes, track body location, image source, model version, and analysis status.
7. **Mobile Image Capture, Validation & Quality Check (`backend/app/services/preprocessing.py`)**:
   - Validates format (`JPEG/PNG/WEBP`), resolution (`>=224x224`), file size, blur level (Laplacian variance), brightness, contrast, exposure, and lesion visibility (`Good Quality`, `Acceptable Quality`, `Poor Quality`).
8. **Initial Image Preprocessing Engine (`backend/app/services/preprocessing.py` & `ml_pipeline/preprocessing_pipeline.py`)**:
   - **Step 1:** ROI Cropping & Orientation Correction
   - **Step 2:** Standardized Resizing (`224x224`)
   - **Step 3:** Hair & Artifact Removal (Morphological Black-Hat DullRazor algorithm + Telea Inpainting)
   - **Step 4:** Contrast Enhancement (LAB-space CLAHE)
   - **Step 5:** Color Normalization (Shades-of-Gray / Gray-World illumination constancy)
   - **Step 6:** Pixel Normalization (`[0, 1]` scaling & ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

---

### Quick Start (Local Development)

#### Option A: Run with Docker Compose (Recommended for Hosting)
```bash
docker compose up --build
```
- **Frontend Web App:** `http://localhost:5173`
- **FastAPI Backend & Swagger UI:** `http://localhost:8000/docs`
- **PostgreSQL Database:** `localhost:5432`

#### Option B: Run Manually (Python + Node.js)

1. **Start the FastAPI Backend (defaults to local SQLite if `DATABASE_URL` is unset):**
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

2. **Run Exploratory Data Analysis & Preprocessing CLI:**
```bash
cd ml_pipeline
python3 eda_analysis.py --dataset ham10000 --output eda_report.json
python3 preprocessing_pipeline.py --input ../sample_data/images/sample_02_melanoma_hair_artifact.png --output ../sample_data/processed_sample.png
```

3. **Start the React + Tailwind Frontend:**
```bash
cd frontend
npm install
npm run dev
```
>>>>>>> origin/sivaranjani-M
