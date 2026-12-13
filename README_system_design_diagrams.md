# TBI-6000 Brain CT Hemorrhage Classification --- Diagram Generation Specification

## 1. Purpose

Create five polished, technically correct system-design diagrams for an
academic project titled:

**Intracranial Hemorrhage Detection and Classification Using
EfficientNet-B3 and CBAM Attention**

The project uses the **TBI-6000 dataset candidate**: 6,000 PNG images
arranged in six folders, reportedly 1,000 images per class:

-   `epidural`
-   `intraparenchymal`
-   `intraventricular`
-   `normal`
-   `subarachnoid`
-   `subdural`

The proposed model pipeline is:

**PNG image → preprocessing → EfficientNet-B3 feature extraction → CBAM
attention → six-class classification → evaluation → Grad-CAM
explainability**

The diagrams are for a university project review. They should look
professional enough for a faculty panel: clear hierarchy, accurate
connections, restrained colors, consistent terminology, readable labels,
and no unnecessary infrastructure.

## 2. Deliverables and file structure

Create the following output directory:

``` text
system-design/
├── README.md
├── flowchart.mmd
├── flowchart.png
├── logical-diagram.mmd
├── logical-diagram.png
├── behavioural-diagram.mmd
├── behavioural-diagram.png
├── er-diagram.mmd
├── er-diagram.png
├── data-flow-diagram.mmd
├── data-flow-diagram.png
├── interactive/
│   ├── index.html
│   ├── flowchart.html
│   ├── logical-diagram.html
│   ├── behavioural-diagram.html
│   ├── er-diagram.html
│   └── data-flow-diagram.html
└── render/
    └── (optional temporary files; do not leave unnecessary assets)
```

The five `.mmd` files are the canonical editable Mermaid sources. The
five `.png` files are presentation-ready exports. The HTML files are
optional but strongly recommended if practical, because **a PNG is
static and cannot itself be interactive**.

If the user expects one HTML page instead of separate pages, create
`interactive/index.html` with five tabs or a sidebar, a large diagram
canvas, zoom controls, fit-to-screen, reset, and a short legend.
Individual HTML files can still be included if straightforward.

Do not create fake "interactive PNGs." PNGs are static; interactivity
belongs in the HTML viewer or a Mermaid editor.

## 3. Visual design requirements

### Overall style

-   Professional scientific / medical-AI visual style.
-   White or near-white background.
-   Use a consistent palette across all five diagrams.
-   Use rounded rectangles for processes/modules, cylinders for data
    stores, and clearly distinguished external entities.
-   Use high-contrast text. Avoid pale text on pale fills.
-   Use consistent font sizes, line thicknesses, arrowheads, spacing,
    and border radius.
-   Avoid crossing lines wherever possible. Prefer top-to-bottom or
    left-to-right layouts with grouped subgraphs.
-   Use short labels inside nodes and explanatory details in subtitles
    or notes where supported.
-   No decorative icons that reduce readability. Simple icons are
    optional, not required.
-   No gradients that harm contrast; subtle pastel fills are acceptable.
-   Make the diagrams fit a 16:9 PowerPoint slide where practical. Use
    `flowchart TD` for vertical processes only when the diagram remains
    readable; use `flowchart LR` or subgraphs where that produces a
    cleaner layout.
-   Make each PNG crisp at presentation size. Prefer SVG-to-PNG
    rendering at 2x or 3x scale, or another reliable high-resolution
    Mermaid rendering route.
-   Use a transparent or white background consistently. For PPT, white
    background is preferred.
-   All labels must be legible at normal slide zoom. If a diagram is too
    dense, split it into logically grouped sections rather than
    shrinking text excessively.

### Suggested palette (keep consistent)

-   Dataset / input: blue (`#DCEBFA`, border `#2563A6`)
-   Preprocessing: green (`#DFF3E2`, border `#2F855A`)
-   Model / feature extraction: coral (`#FCE0DE`, border `#C53030`)
-   Attention / explainability: purple (`#EDE2FA`, border `#6B46C1`)
-   Classification / decision: amber (`#FFF0C2`, border `#B7791F`)
-   Data stores: slate/blue-gray (`#E2E8F0`, border `#475569`)
-   External actors: neutral gray (`#F1F5F9`, border `#64748B`)
-   Success / valid path: green
-   Error / invalid path: red
-   Primary arrows: dark slate (`#334155`)

Colors must communicate meaning consistently, not merely decorate the
page.

### Accessibility and polish

-   Ensure contrast and avoid color-only semantics; labels must identify
    each component.
-   Add a compact title and optional subtitle to each diagram.
-   Include a tiny legend if colors are not self-evident.
-   Keep spelling and capitalization consistent: `TBI-6000`,
    `EfficientNet-B3`, `CBAM`, `Grad-CAM`, `PNG`, `Train`, `Validation`,
    `Test`.
-   Do not claim measured accuracy or performance. No metrics are known
    yet.
-   Do not represent this as a clinically validated medical device. It
    is an academic prototype / decision-support research project.

## 4. Technical constraints and assumptions

1.  The dataset is currently described as six class folders with 1,000
    PNG images each. Treat this as **reported dataset structure**, not
    proof of clinical label correctness.
2.  The six classes are `epidural`, `intraparenchymal`,
    `intraventricular`, `normal`, `subarachnoid`, and `subdural`.
3.  The intended task is **six-class single-label classification**,
    provided dataset provenance and labeling rules confirm that each
    image is intended to belong to one class. Do not call this a
    multi-label classifier in these diagrams.
4.  Use a six-class output head. A softmax output is appropriate if the
    labels are mutually exclusive. Add a note in the diagram
    documentation that the label convention must be confirmed before
    implementation.
5.  The image files are PNG, not necessarily DICOM. Do **not** show
    DICOM reading or Hounsfield Unit conversion as mandatory steps. If
    mentioning CT windowing, mark it as conditional because PNG exports
    may already have been windowed or transformed. The required
    preprocessing path should be: PNG reading → image/label validation →
    grayscale/channel handling → resize → normalization → training-only
    augmentation.
6.  Do not claim patient-level splitting is available unless the dataset
    includes patient/examination identifiers. The flowchart should
    include a decision/check: inspect whether patient/examination IDs
    exist; if available, split by patient/examination to avoid leakage;
    if not available, use the best documented split method and
    explicitly record this limitation.
7.  Use a reproducible stratified train/validation/test split if
    compatible with the dataset metadata. A provisional 70/15/15 split
    may be shown as a plan, not as a completed fact: 4,200 train, 900
    validation, 900 test. Keep all augmentation confined to training.
8.  The model proposal is EfficientNet-B3 + CBAM. Do not invent exact
    tensor shapes or where CBAM is inserted into the backbone unless
    separately specified. Label it "EfficientNet-B3 feature extractor →
    CBAM attention → pooling/classification head."
9.  Evaluation should include accuracy, per-class precision, recall,
    F1-score, confusion matrix, and one-vs-rest ROC-AUC where
    appropriate. Do not invent actual results. Include Grad-CAM as a
    planned explainability visualization, not proof that the model's
    reasoning is clinically valid.
10. An external PhysioNet evaluation dataset is **not part of the
    current committed plan**. Do not include PhysioNet in the updated
    diagrams unless the project team later confirms compatibility and
    intends to use it. The architecture was updated from RSNA to
    TBI-6000 and should not retain stale RSNA labels.
11. Keep training workflow distinct from inference workflow. Training
    includes loss/backpropagation/optimizer/model checkpointing;
    inference uses a saved model and produces predicted class and class
    scores.
12. No cloud deployment, database server, user authentication, queues,
    Kubernetes, or microservices are confirmed requirements. Do not add
    these as if they already exist. The behavioural diagram may describe
    a proposed simple local/web interface if clearly marked as proposed.

## 5. Diagram 1 --- Flowchart (`flowchart.mmd`)

### Goal

Show the end-to-end model-development workflow, including data
validation, split strategy, training, evaluation, and saving the best
model.

### Recommended flow

1.  Start.
2.  Load TBI-6000 folder structure.
3.  Enumerate PNG files and infer folder labels.
4.  Validate file readability, dimensions, duplicates, and class counts.
5.  Decision: are the expected six classes present and images readable?
    -   No → report problems / inspect dataset, then return to
        validation.
    -   Yes → continue.
6.  Inspect available metadata for patient/examination grouping.
7.  Split into train, validation, and test, preserving class proportions
    when feasible. If patient/examination IDs exist, split at that
    level. Never mix images from the same identified patient/exam across
    splits.
8.  Build preprocessing pipeline:
    -   PNG loading
    -   grayscale/RGB channel handling
    -   resize to selected model input size
    -   normalization consistent with pretrained weights
    -   training-only augmentation
9.  Load pretrained EfficientNet-B3 backbone.
10. Add CBAM attention module and six-class classification head.
11. Train using training batches and validation monitoring.
12. Save checkpoints and training configuration.
13. Decision: validation performance improving / stopping criterion met?

-   Continue/tune if needed.
-   Select best checkpoint when training ends.

14. Evaluate once on the held-out test set.
15. Generate per-class metrics, confusion matrix, and Grad-CAM examples.
16. Save model, configuration, metrics, plots, and final report.
17. End.

### Visual guidance

-   Use blue for dataset, green for validation/preprocessing, coral for
    model/training, amber for decisions/classification, purple for
    evaluation/explainability.
-   Use proper decision diamonds for validation and stopping decisions.
-   Make error paths visible but not dominant.
-   Do not imply the model already achieved any target performance.

## 6. Diagram 2 --- Logical diagram (`logical-diagram.mmd`)

### Goal

Show the logical modules and their responsibilities, independent of the
user interface or physical deployment.

### Required modules

Group into clearly named subgraphs:

**A. Dataset layer** - Dataset Folder Reader - Label Mapper (folder name
→ class index) - Image/Label Validator - Split Manager - DataLoader /
Batch Generator

**B. Preprocessing layer** - PNG Decoder - Grayscale / channel
conversion - Resize - Normalization - Training-only augmentation

**C. Model layer** - EfficientNet-B3 Backbone - CBAM Channel Attention -
CBAM Spatial Attention - Global pooling (if used by chosen
implementation) - Six-class classification head

**D. Training layer** - Loss computation (cross-entropy for confirmed
single-label classification) - Backpropagation - Optimizer - Validation
monitor / early stopping (if implemented) - Checkpoint manager

**E. Evaluation / explainability layer** - Prediction runner - Metric
calculator - Confusion matrix - Per-class report - Grad-CAM
visualization

**F. Artifacts** - Model weights/checkpoint - Configuration and
preprocessing settings - Metrics and plots

### Connections

-   Dataset reader → label mapper / validator → split manager → data
    loaders.
-   Data loaders → preprocessing → model.
-   Model outputs → loss during training; model outputs →
    prediction/evaluation during validation/test.
-   Loss → backpropagation → optimizer updates the model.
-   Checkpoint manager stores the selected model and its configuration.
-   Evaluation consumes the held-out test data and the selected
    checkpoint.
-   Grad-CAM uses the selected model and an input image to produce a
    visualization.

### Important

-   Label this as a logical module diagram, not a deployment
    architecture.
-   Do not imply all modules are separate processes/services.
-   Keep the training and inference paths visually distinguishable.
-   Do not include database components unless a database is actually
    chosen.

## 7. Diagram 3 --- Behavioural diagram (`behavioural-diagram.mmd`)

### Goal

Show how a user or researcher interacts with a proposed inference
application, and how the system handles valid and invalid input. Use a
Mermaid `sequenceDiagram`.

### Participants

-   User / Researcher
-   UI or CLI (mark UI as proposed if no UI exists)
-   Input Validator
-   Preprocessor
-   Trained Model (EfficientNet-B3 + CBAM)
-   Prediction Formatter
-   Optional Grad-CAM Generator

### Main success path

1.  User selects a PNG image.
2.  UI/CLI submits the image to the prediction workflow.
3.  Input Validator checks file type, readability, dimensions, and basic
    constraints.
4.  If valid, Preprocessor converts channels, resizes, and normalizes.
5.  Trained Model runs inference.
6.  Prediction Formatter selects the highest-probability class and
    returns the six class scores.
7.  Optional Grad-CAM Generator creates a heatmap when requested.
8.  UI/CLI displays predicted class, class scores, and optional
    visualization.

### Alternative/error paths

-   Unsupported file / corrupt image → clear validation error; do not
    run inference.
-   Missing model checkpoint → show a model-not-loaded error.
-   Preprocessing/inference exception → return a safe error message and
    log technical details.
-   Grad-CAM requested but unavailable → return prediction normally and
    indicate visualization failure.

### Diagram requirements

-   Use `alt`/`else` blocks for valid and invalid input.
-   Make it clear that this is a proposed application behaviour; actual
    API/UI is not yet implemented.
-   Do not include patient accounts, clinical workflow, diagnosis
    approval, or automatic treatment recommendations.
-   Include a note that the output is for academic research and not a
    clinical diagnosis.

## 8. Diagram 4 --- ER diagram (`er-diagram.mmd`)

### Goal

Provide a small, coherent data model for dataset metadata and experiment
tracking. This is optional supporting infrastructure; the core ML
project can operate without a relational database.

### Entities and suggested attributes

**DATASET** - `dataset_id` (PK) - `name` - `version` - `source` -
`license_note`

**IMAGE_RECORD** - `image_id` (PK) - `dataset_id` (FK) -
`relative_path` - `class_label` - `split` (train/validation/test) -
`width` - `height` - `checksum` (optional) - `patient_or_exam_id`
(nullable; only if supplied by dataset)

**EXPERIMENT** - `experiment_id` (PK) - `model_name` - `backbone` -
`attention_module` - `hyperparameters` - `created_at` - `notes`

**MODEL_ARTIFACT** - `model_id` (PK) - `experiment_id` (FK) -
`checkpoint_path` - `config_path` - `best_epoch` (optional) -
`created_at`

**EVALUATION_RUN** - `evaluation_id` (PK) - `model_id` (FK) -
`split_name` - `accuracy` - `macro_f1` - `weighted_f1` -
`metrics_path` - `created_at`

**PREDICTION** (include only if prediction history is to be stored) -
`prediction_id` (PK) - `model_id` (FK) - `image_id` (nullable FK;
test-set image or uploaded image metadata) - `predicted_class` -
`class_scores_json` - `created_at`

### Relationships

-   DATASET 1 → many IMAGE_RECORD.
-   EXPERIMENT 1 → many MODEL_ARTIFACT.
-   MODEL_ARTIFACT 1 → many EVALUATION_RUN.
-   MODEL_ARTIFACT 1 → many PREDICTION, if prediction history is stored.
-   IMAGE_RECORD 1 → many PREDICTION, only where predictions are tied to
    known dataset images.

### ER correctness rules

-   Use PK/FK markers and correct cardinality.
-   Avoid ambiguous or circular relationships.
-   Do not model each class as a separate table; use `class_label` or a
    label lookup table if needed.
-   If a database is not part of the implementation, title the diagram
    "Proposed ER Model --- Optional Experiment Tracking" so reviewers do
    not assume it is already implemented.
-   Do not claim a patient/exam identifier exists in TBI-6000; keep it
    nullable and only populated if provided by the source.

## 9. Diagram 5 --- Data Flow Diagram (`data-flow-diagram.mmd`)

### Goal

Show external entities, processing steps, data stores, and the movement
of data. This should look like a DFD, not simply another flowchart.

### Use a Level-1 DFD with these elements

**External entities (rectangles)** - E1: TBI-6000 Dataset Source - E2:
Researcher / User

**Processes (numbered processes)** - P1: Validate and Register Dataset -
P2: Prepare and Split Data - P3: Preprocess Image Batches - P4: Train
EfficientNet-B3 + CBAM - P5: Evaluate Selected Model - P6: Run
Prediction (proposed inference workflow)

**Data stores (cylinders or explicitly styled stores)** - D1: Dataset
Files (PNG folders) - D2: Dataset Manifest / Split Metadata - D3: Model
Checkpoints + Config - D4: Metrics / Plots / Grad-CAM Outputs

### Main data flows

-   E1 → P1: six-class PNG dataset.
-   P1 → D1: validated image files remain in dataset storage; do not
    imply files are duplicated unless designed.
-   P1 → D2: file paths, inferred labels, validation results.
-   D1 + D2 → P2: images and label manifest.
-   P2 → D2: train/validation/test assignments.
-   D1 + D2 → P3: image batches and labels.
-   P3 → P4: normalized tensors and target labels.
-   P4 → D3: trained checkpoint and configuration.
-   D3 + held-out test batches → P5: selected model and test data.
-   P5 → D4: evaluation metrics, confusion matrix, per-class report,
    Grad-CAM examples.
-   E2 → P6: image selected for prediction.
-   P6 reads D3: selected trained model.
-   P6 → E2: predicted class, six class scores, optional Grad-CAM
    visualization.

### DFD rules

-   Label every arrow with the data being transferred.
-   Keep data flow directions unambiguous.
-   Do not connect an external entity directly to a data store without a
    process.
-   Do not connect data stores directly to each other without a process.
-   Clearly separate offline training/evaluation from online or
    interactive inference.
-   Do not include PhysioNet or RSNA; the current dataset is TBI-6000.
-   If Mermaid's native shape limitations make a formal DFD less clear,
    use `flowchart LR` with explicit entity/process/store styling and a
    legend. Correct semantics matter more than decorative shapes.

## 10. Interactivity requirements

A `.mmd` file is source text; a PNG is static. To meet the request for
interactivity:

### Required minimum

-   Deliver editable `.mmd` source and presentation-ready PNG for each
    diagram.
-   Make diagrams easy to edit in Mermaid Live Editor.
-   Add a small `interactive/index.html` viewer if feasible.

### HTML viewer features

-   Five tabs or a sidebar to switch between diagrams.
-   Zoom in / zoom out.
-   Fit-to-screen.
-   Reset zoom.
-   Pan/drag where feasible.
-   Full-screen view.
-   Download current diagram as SVG or PNG if feasible.
-   Legend and one-sentence purpose for each diagram.
-   Responsive layout suitable for laptop screens and project review.
-   Keep all labels readable; do not add unnecessary animations.

### Safety/reliability

-   Use a pinned Mermaid version from a trusted CDN or bundle a local
    dependency if appropriate.
-   If using CDN assets, explain that internet access is required.
-   Do not use `eval` or inject arbitrary user-provided diagram text as
    HTML.
-   Do not add a backend or collect user data; this is a local diagram
    viewer.

## 11. Rendering and validation workflow

1.  Write each `.mmd` source.
2.  Validate Mermaid syntax for all five sources.
3.  Render each diagram to SVG.
4.  Convert SVG to PNG at high resolution (prefer 2x or 3x scale).
5.  Open and visually inspect each PNG.
6.  Check that no labels are clipped, arrows overlap text, nodes are
    missing, or fonts are too small.
7.  Correct layout and rerender as necessary.
8.  Test the HTML viewer and its controls.
9.  Ensure all PNGs and source files are present in the expected folder.
10. Provide a short `README.md` listing each file and how to edit/render
    it.

Possible tools include Mermaid CLI (`mmdc`) with Chromium/Playwright or
a compatible rendering tool. Use tools available in the environment; do
not assume a particular tool is installed. If rendering fails, report
the dependency clearly and provide valid `.mmd` source rather than
pretending PNGs were generated.

## 12. Acceptance checklist

Do not consider the task complete until all of the following are true:

-   [ ] Exactly five `.mmd` files exist.
-   [ ] Exactly five corresponding `.png` exports exist.
-   [ ] All five diagrams use the TBI-6000 dataset name; no stale RSNA
    label remains.
-   [ ] The diagrams consistently use six classes: epidural,
    intraparenchymal, intraventricular, normal, subarachnoid, subdural.
-   [ ] The model is consistently described as EfficientNet-B3 + CBAM +
    six-class head.
-   [ ] No invented accuracy or results appear.
-   [ ] PNG inputs are not incorrectly described as DICOM by default.
-   [ ] Patient/exam-level splitting is conditional on the metadata
    actually providing IDs.
-   [ ] Training-only augmentation is shown as training-only.
-   [ ] Training, validation, and held-out testing are distinguishable.
-   [ ] ER diagram is clearly marked as proposed/optional if no database
    is implemented.
-   [ ] DFD uses entities, processes, data stores, and labeled data
    flows correctly.
-   [ ] Behavioural diagram includes valid and invalid input paths.
-   [ ] Grad-CAM is described as an explanation aid, not clinical proof.
-   [ ] PNGs are high-resolution and visually inspected.
-   [ ] The HTML viewer works if included.
-   [ ] The source files are editable and all paths are documented.

## 13. Final output summary

At completion, report: - The exact output directory. - Links or paths to
the five PNG files. - Links or paths to the five `.mmd` files. -
Link/path to the interactive HTML viewer, if created. - Any dependencies
needed to render or view the diagrams. - Any assumptions that remain
unverified.

**Priority order:** technical correctness → readability → consistent
visual style → interactivity → decorative polish.
