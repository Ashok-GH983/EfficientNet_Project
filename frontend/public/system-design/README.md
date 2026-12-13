# TBI-6000 Brain CT Hemorrhage Classification — System Design Documentation

**Project Title:** Intracranial Hemorrhage Detection and Classification Using EfficientNet-B3 and CBAM Attention  
**Target Domain:** Academic Clinical Decision-Support Prototype (Non-Diagnostic)  
**Dataset:** TBI-6000 candidate dataset (Reported 6,000 PNG images across 6 classes, 1,000 per class)  
**Target Classes (6):** `epidural`, `intraparenchymal`, `intraventricular`, `normal`, `subarachnoid`, `subdural`  

---

## 1. Directory Structure and Deliverables

```text
system-design/
├── README.md                     <- This comprehensive guide & technical documentation
├── flowchart.mmd                 <- Diagram 1 editable Mermaid source
├── flowchart.png                 <- Diagram 1 high-resolution export (3496 × 7291 px)
├── logical-diagram.mmd           <- Diagram 2 editable Mermaid source
├── logical-diagram.png           <- Diagram 2 high-resolution export (7989 × 4645 px)
├── behavioural-diagram.mmd       <- Diagram 3 editable Mermaid source
├── behavioural-diagram.png       <- Diagram 3 high-resolution export (6252 × 4836 px)
├── er-diagram.mmd                <- Diagram 4 editable Mermaid source
├── er-diagram.png                <- Diagram 4 high-resolution export (1991 × 1968 px)
├── data-flow-diagram.mmd         <- Diagram 5 editable Mermaid source
├── data-flow-diagram.png         <- Diagram 5 high-resolution export (8655 × 3349 px)
├── interactive/                  <- Interactive web-based portal & standalone viewers
│   ├── index.html                <- Master multi-tab portal with pan, zoom, fit, & export
│   ├── flowchart.html            <- Standalone interactive viewer for Diagram 1
│   ├── logical-diagram.html      <- Standalone interactive viewer for Diagram 2
│   ├── behavioural-diagram.html  <- Standalone interactive viewer for Diagram 3
│   ├── er-diagram.html           <- Standalone interactive viewer for Diagram 4
│   └── data-flow-diagram.html    <- Standalone interactive viewer for Diagram 5
└── render/                       <- Automation scripts & vector assets
    ├── render_diagrams.js        <- Headless Chrome export engine (SVG & 2x PNG)
    ├── generate_individual_html.js <- Individual viewer generator
    └── *.svg                     <- Native scalable vector format exports
```

---

## 2. Diagram Descriptions & Technical Highlights

### Diagram 1: End-to-End Workflow Flowchart (`flowchart.mmd` / `flowchart.png`)
* **Purpose:** Documents the full machine learning engineering lifecycle from raw data ingestion to artifact release.
* **Key Architecture & Decision Points:**
  * **Data Integrity Verification:** Validates PNG file readability, resolution consistency, and class directory structure. Corrupted files trigger a logged exception rather than silent failure.
  * **Leakage Prevention Check:** Evaluates whether anonymized Patient or Examination identifiers exist in source metadata. If IDs are present, performs a patient-grouped stratified split; if unavailable, records this limitation in documentation and falls back to a stratified image-level 70% Train (4,200), 15% Validation (900), and 15% Test (900) split.
  * **Isolated Augmentation:** Training augmentations (random horizontal flip, affine rotation ±15°, slight brightness jitter) are strictly isolated to the training split; validation and held-out test splits remain unaugmented.
  * **Stopping Criterion:** Monitors validation loss / macro F1 per epoch to select the best checkpoint before held-out evaluation.
  * **Held-Out Test Set:** Evaluated once on 900 unseen test slices to report unbiased metrics and Grad-CAM interpretability visualizations.

### Diagram 2: Logical Architecture (`logical-diagram.mmd` / `logical-diagram.png`)
* **Purpose:** Modular decomposition showing separation of concerns independent of UI or deployment infrastructure.
* **Layers:**
  * **A. Dataset Layer:** Folder scanner, label mapper (folder name to index 0..5), file validator, split manager, and DataLoader batch queues.
  * **B. Preprocessing Layer:** PNG decoding, 1-channel grayscale to 3-channel RGB expansion, bilinear resize to 300 × 300 px, and Z-score backbone normalization.
  * **C. Model Layer:** ImageNet-pretrained EfficientNet-B3 backbone (MBConv blocks), CBAM Channel Attention Module (CAM), CBAM Spatial Attention Module (SAM), Global Average Pooling, and a 6-class linear projection head with Softmax.
  * **D. Training & Optimization:** Multi-class Cross-Entropy loss calculation, autograd backpropagation, Adam/AdamW optimizer with weight decay, validation monitor, and checkpoint manager.
  * **E. Evaluation & Explainability:** Inference runner, quantitative metric calculator (Accuracy, Precision, Recall, Macro/Weighted F1, OvR ROC-AUC), confusion matrix generator, and Grad-CAM explainer.
  * **F. Persistent Artifacts:** Saved weights (`best_model.pth`), run settings (`config.json`), and evaluation plots.

### Diagram 3: Behavioural Sequence Diagram (`behavioural-diagram.mmd` / `behavioural-diagram.png`)
* **Purpose:** Models user/researcher interaction during proposed inference, including both success and failure handling.
* **Interactions & Exception Branches:**
  * **Primary Success Path (Path A):** Validates input PNG, standardizes tensor to `[1, 3, 300, 300]`, executes forward pass through EfficientNet-B3 + CBAM, formats Softmax class probabilities, generates Grad-CAM heatmap overlay, and renders diagnostic card.
  * **Invalid Input (Path B):** Corrupted raster or non-PNG file returns a 400 Validation Error; inference pipeline halts immediately without expending GPU/CPU compute.
  * **Missing Checkpoint (Path C):** Uninitialized or missing weights file returns a 500 Model Unavailable exception.
  * **Grad-CAM Soft Fallback (Path D):** If explainability hooks fail or memory limits occur, classification results are safely returned with an advisory warning ("Heatmap unavailable").

### Diagram 4: Entity-Relationship Model (`er-diagram.mmd` / `er-diagram.png`)
* **Purpose:** Proposed relational data model for experiment tracking, reproducible benchmarking, and metadata provenance.
* **Entities:**
  * `DATASET`: Tracks dataset name, version, source, license note, and image count.
  * `IMAGE_RECORD`: Stores relative image path, class label (0..5), assigned split (`train`/`val`/`test`), dimensions, checksum, and nullable `patient_or_exam_id`.
  * `EXPERIMENT`: Captures model name, backbone descriptor, attention module configuration, hyperparameters JSON, and notes.
  * `MODEL_ARTIFACT`: Checkpoint storage location, best validation loss, epoch, and timestamp.
  * `EVALUATION_RUN`: Benchmark session metrics (Accuracy, Macro F1, Weighted F1, metrics file path).
  * `PREDICTION`: Inference logs including predicted class, full 6-class probability distribution, and optional Grad-CAM output path.

### Diagram 5: Level-1 Data Flow Diagram (`data-flow-diagram.mmd` / `data-flow-diagram.png`)
* **Purpose:** Rigorous DFD showing external entities, numbered processes, data stores, and labeled data flows.
* **Elements:**
  * **External Entities:** `[E1] TBI-6000 Dataset Source` (origin files) and `[E2] Researcher / Clinician User` (interactive queries).
  * **Processes:** `[P1] 1.0 Validate & Register Dataset`, `[P2] 2.0 Split Data & Partitions`, `[P3] 3.0 Preprocess Image Batches`, `[P4] 4.0 Train EffNet-B3 + CBAM`, `[P5] 5.0 Evaluate Selected Model`, and `[P6] 6.0 Execute Inference & Grad-CAM`.
  * **Data Stores:** `(D1) Dataset Image Storage`, `(D2) Dataset Manifest & Splits Store`, `(D3) Model Checkpoints & Config Store`, and `(D4) Evaluation & Artifact Store`.
  * **Semantics:** Every data flow arrow is explicitly labeled with the transferred data payload; external entities never interface directly with data stores without process mediation.

---

## 3. Consistent Design System & Color Palette

All diagrams adhere to a unified, high-contrast, scientific medical-AI color palette:

| Element Category | Fill Color | Border Color | Text Color | Usage Description |
| :--- | :---: | :---: | :---: | :--- |
| **Dataset & Input** | `#DCEBFA` | `#2563A6` | `#0F172A` | TBI-6000 folder loader, raw PNG ingestion, data splits |
| **Preprocessing & Validation** | `#DFF3E2` | `#2F855A` | `#0F172A` | Image decoding, channel standardization, normalization, resize |
| **Model & Training** | `#FCE0DE` | `#C53030` | `#0F172A` | EfficientNet-B3 backbone, training loop, loss, backprop |
| **Attention & Explainability**| `#EDE2FA` | `#6B46C1` | `#0F172A` | CBAM channel/spatial modules, Grad-CAM heatmap extraction |
| **Decisions & Classification**| `#FFF0C2` | `#B7791F` | `#0F172A` | Validation diamonds, stopping checks, 6-class Softmax head |
| **Data Stores & Artifacts** | `#E2E8F0` | `#475569` | `#0F172A` | Checkpoints (`best_model.pth`), manifests, metrics CSV |
| **External Entities / Actors**| `#F1F5F9` | `#64748B` | `#0F172A` | Clinician, researcher, raw dataset origin |
| **Errors & Exceptions** | `#FEE2E2` | `#DC2626` | `#991B1B` | Validation failure, corrupted image, missing checkpoint |

---

## 4. How to View and Edit the Diagrams

### Option A: Interactive Web Viewer (Recommended)
1. Navigate to `system-design/interactive/` and open `index.html` in any modern web browser (Edge, Chrome, Firefox).
2. Use the top navigation bar to seamlessly switch between all 5 diagrams.
3. Canvas controls include:
   * **Pan:** Click and drag the canvas.
   * **Zoom:** Mouse wheel scroll, or use the floating toolbar buttons (`+`, `−`, `↺ 100%`, `⛶ Fit Screen`).
   * **Fullscreen:** Press `Full` on the toolbar.
   * **Exports:** Download SVG vector file or full-resolution PNG directly from the viewer.
   * **Source Inspector:** Click `Source <>` to view and copy the raw Mermaid code.

### Option B: Online Live Editing
1. Open [Mermaid Live Editor](https://mermaid.live).
2. Copy the text contents of any `.mmd` file in `system-design/` and paste into the editor.

### Option C: Re-Rendering High-Resolution Exports Locally
To re-render SVGs and PNGs after editing any `.mmd` file:
```bash
cd system-design/render
node render_diagrams.js
```
*Prerequisites:* Node.js (v18+) and Google Chrome / Microsoft Edge. The script leverages `puppeteer-core` to capture unscaled 2x high-DPI screenshots with zero external binary downloads.

---

## 5. Technical Assumptions & Boundary Disclaimers

1. **Classification Convention:** The architecture implements **single-label 6-class classification** with a Softmax output head based on the reported 6 mutually exclusive folder classes. If clinical re-labeling reveals co-occurring hemorrhages, a multi-label sigmoid head can be substituted.
2. **Patient Metadata:** Patient-level grouping is implemented as a conditional check. If the TBI-6000 release lacks patient identifiers, the stratified image-level split is retained with explicit documentation of potential slice-level correlation.
3. **PNG Data Preprocessing:** Images are processed directly as 8-bit/16-bit PNG rasters. Standard DICOM Hounsfield Unit (HU) windowing is treated as optional/pre-applied at dataset export time.
4. **Academic Research Scope:** This project is an academic decision-support prototype; all outputs and Grad-CAM activations are exploratory verification aids and do not constitute certified clinical diagnostics.
