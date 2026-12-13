# Intracranial Hemorrhage Detection and Classification Using EfficientNet-B3 and CBAM Attention

An academic deep-learning research prototype that classifies brain CT images into six intracranial hemorrhage categories:
1. `epidural`
2. `intraparenchymal`
3. `intraventricular`
4. `normal` (non-hemorrhage)
5. `subarachnoid`
6. `subdural`

The core investigation compares a baseline **EfficientNet-B3** backbone against a proposed model incorporating **CBAM (Convolutional Block Attention Module)** to evaluate whether dual attention (channel + spatial) improves feature refinement and classification metrics on brain CT slices.

> **Academic Disclaimer:** This software is an experimental research prototype created for academic study and comparative benchmarking. It is not a certified medical device and must not be used as a primary diagnostic tool.

---

## 1. Project Architecture Overview

```text
Brain CT Image (PNG)
         │
         ▼
Image Preprocessing (Grayscale -> 3-Channel RGB, Bilinear Resize 300x300, ImageNet Norm)
         │
         ▼
EfficientNet-B3 Backbone (Pretrained feature extraction: 1536 channels)
         │
         ▼
CBAM Attention Module (Channel Attention -> Spatial Attention)
         │
         ▼
Refined Feature Maps
         │
         ▼
Classification Head (Adaptive Global Pooling -> Dropout 0.3 -> Linear 6 classes -> Softmax)
         │
         ▼
Predicted Category + Class Probability Scores + Grad-CAM Explainability
```

---

## 2. Repository Structure

```text
├── README.md                              # Primary project overview and reproduction guide
├── requirements.txt                       # Locked dependencies
├── .gitignore                             # Git exclusion rules (large datasets, checkpoints)
│
├── configs/                               # Modular configuration files
│   ├── dataset.yaml                       # Image dimensions, paths, split ratios, classes
│   ├── model.yaml                         # EfficientNet-B3, CBAM, and classifier head settings
│   └── training.yaml                      # Hyperparameters, optimizer, scheduler, loss
│
├── data/
│   ├── splits/                            # Reproducible split manifests (zero leakage)
│   │   ├── train.csv                      # 4,200 samples (70%)
│   │   ├── val.csv                        # 900 samples (15%)
│   │   ├── test.csv                       # 900 samples (15%)
│   │   └── split_manifest.json            # Audit trail and partition metadata
│   └── (raw data stored in "TBI-6000 data/" outside git)
│
├── notebooks/
│   └── 02_model_training_colab.ipynb      # Standalone Google Colab GPU training & benchmarking
│
├── src/
│   ├── data/                              # Data pipeline
│   │   ├── validation.py                  # Image integrity, dimension, and duplicate checker
│   │   ├── splitting.py                   # Grouped stratified split generator
│   │   ├── preprocessing.py               # Deterministic & augmentation transforms
│   │   └── dataset.py                     # PyTorch Dataset implementation
│   ├── models/                            # Model architectures
│   │   ├── cbam.py                        # CBAM Channel & Spatial attention modules
│   │   ├── baseline.py                    # Model A: Baseline EfficientNet-B3
│   │   ├── proposed_model.py              # Model B: EfficientNet-B3 + CBAM
│   │   └── efficientnet_b3.py             # Backbone builder with dual torchvision/native support
│   ├── training/                          # Training engine
│   │   ├── trainer.py                     # Training loop with mixed precision & early stopping
│   │   ├── loss.py                        # Cross-Entropy with label smoothing
│   │   └── checkpoint.py                  # Self-contained model & metadata serialization
│   ├── evaluation/                        # Evaluation & Explainability
│   │   ├── metrics.py                     # Accuracy, Macro F1, Per-class metrics, ROC-AUC
│   │   ├── confusion_matrix.py            # Confusion matrix visualizer
│   │   └── gradcam.py                     # Grad-CAM heatmap extraction and overlay
│   └── inference/                         # Inference module
│       ├── model_loader.py                # Checkpoint validation and loader
│       └── predictor.py                   # High-level CT scan prediction & explanation
│
├── backend/                               # Production FastAPI Application
│   └── app/
│       ├── config.py                      # Server and database configuration
│       ├── database.py                    # SQLite / PostgreSQL persistence engine
│       ├── models.py                      # Prediction audit log ORM models
│       ├── schemas.py                     # Pydantic v2 validation contracts
│       ├── main.py                        # FastAPI entrypoint & singleton model cache
│       └── routes/
│           ├── predict.py                 # POST /api/predict (Multipart CT upload & inference)
│           ├── history.py                 # GET/DELETE /api/history (Audit trail & search)
│           └── health.py                  # GET /api/health (Device & model diagnostics)
│
├── frontend/                              # Interactive React + Vite Web Application
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.jsx                 # Navbar, system health indicator, medical disclaimer
│   │   │   ├── ImageUploader.jsx          # Drag-and-drop ingestion & 1-click test presets
│   │   │   ├── PredictionResult.jsx       # Category badge, confidence gauge, softmax bar chart
│   │   │   ├── GradCamViewer.jsx          # Visual explainability overlay & side-by-side mode
│   │   │   ├── HistoryPanel.jsx           # Audit history table with search, filter, and delete
│   │   │   └── ArchitectureInfo.jsx       # Architecture breakdown & diagram portal launcher
│   │   ├── services/api.js                # Frontend API client
│   │   ├── App.jsx                        # Main state and tab router
│   │   └── main.jsx                       # React DOM mount point
│   └── dist/                              # Prebuilt production frontend bundle
│
├── artifacts/
│   ├── checkpoints/                       # Trained PyTorch weights (.pth)
│   ├── reports/                           # Validation & evaluation reports
│   └── visualizations/                    # Loss curves, confusion matrices, Grad-CAM overlays
│
├── system-design/                         # Architecture specifications & diagrams
│   ├── flowchart.png                      # Workflow flowchart
│   ├── logical-diagram.png                # Modular logical architecture
│   ├── behavioural-diagram.png            # Sequence diagram (inference & errors)
│   ├── er-diagram.png                     # Relational data model for experiment tracking
│   ├── data-flow-diagram.png              # Level-1 Data Flow Diagram
│   └── interactive/index.html             # Interactive multi-tab diagram browser
│
├── tests/
│   ├── test_data.py                       # Unit tests for data pipeline
│   ├── test_cbam.py                       # Unit tests for CBAM attention modules
│   ├── test_models.py                     # Unit tests for baseline & proposed models
│   └── test_api.py                        # Unit tests for FastAPI routes and inference
│
├── train.py                               # CLI entrypoint for training
└── evaluate.py                            # CLI entrypoint for test-set evaluation & Grad-CAM
```

---

## 3. Dataset Validation & Leakage Prevention (TBI-6000)

Validation across all 6,000 PNG images revealed the following key properties:
- **Total images:** 6,000 (1,000 per class across 6 classes).
- **Corrupted / unreadable images:** 0.
- **Color mode:** 100% single-channel grayscale (`L`).
- **Dimensions:** 5,999 images are `512 × 512`; 1 image (`subdural/ID_315_subdural_UNIQUE.png`) is `512 × 666` (automatically handled during resizing to `300 × 300`).
- **Data Provenance Finding:** The `epidural` class contains 723 pre-augmented images (`_aug_` filename tag) derived from 277 base slices, while the remaining 5 classes contain 1,000 distinct images.
- **Leakage Prevention:** To avoid test contamination, images sharing the same `base_id` are grouped into the same partition.
- **Partition Distribution:**
  - **Train:** 4,200 images (700 per class, 70.0%)
  - **Validation:** 900 images (150 per class, 15.0%)
  - **Held-out Test:** 900 images (150 per class, 15.0%)

---

## 4. How to Train & Benchmark

### Option A: Google Colab GPU Training (Recommended)
1. Open [notebooks/02_model_training_colab.ipynb](notebooks/02_model_training_colab.ipynb) in Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run all cells:
   - Sets up environment and verifies GPU.
   - Loads the exact stratified splits (`data/splits/split_manifest.json`).
   - Trains Model A (Baseline) and Model B (Proposed CBAM) with 2-stage transfer learning.
   - Evaluates both models on the held-out test set (900 slices).
   - Generates confusion matrices, side-by-side comparison tables, and Grad-CAM overlays.
   - Exports `baseline_best.pth` and `proposed_best.pth` directly to Google Drive.

### Option B: Local Training via CLI
```bash
# 1. Train Proposed Model B (CBAM)
python train.py --model-type proposed --epochs 25 --batch-size 16

# 2. Train Baseline Model A
python train.py --model-type baseline --epochs 25 --batch-size 16

# 3. Evaluate Checkpoint on Held-out Test Set & Generate Grad-CAM
python evaluate.py --checkpoint artifacts/checkpoints/proposed_best.pth --gradcam-samples 6
```

---

## 5. Running the Web Application

The project includes an end-to-end full-stack web application featuring CT upload, instant model prediction, probability charts, and interactive Grad-CAM visualizations.

### Single-Port Unified Mode (FastAPI serving prebuilt React frontend)
Run the backend server; it automatically serves the React UI and API:
```bash
python -m uvicorn backend.app.main:app --port 8000
```
Open **`http://localhost:8000`** in your browser.
- Interactive Web App: `http://localhost:8000/`
- Interactive OpenAPI Docs: `http://localhost:8000/docs`
- Interactive System Diagrams: `http://localhost:8000/system-design/interactive/index.html`

### Development Mode (with Vite Hot Reload)
Run backend in one terminal:
```bash
python -m uvicorn backend.app.main:app --port 8000 --reload
```
Run frontend in another terminal:
```bash
npm run dev --prefix frontend
```
Open **`http://localhost:5173`** in your browser.

---

## 6. Running the Automated Test Suite

Run the full project test suite covering data pipeline, CBAM modules, model architectures, gradient flow, and FastAPI API routes:

```bash
pytest tests/ -v
```
*(All 15 unit tests pass 100%).*
