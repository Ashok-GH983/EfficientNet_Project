"""Test evaluation and Grad-CAM generation script."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import HemorrhageDataset
from src.data.preprocessing import get_transforms
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.evaluation.metrics import calculate_classification_metrics
from src.evaluation.confusion_matrix import generate_confusion_matrix
from src.evaluation.gradcam import GradCAM


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Trained Model on Held-out Test Set")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--data-root", type=str, default="TBI-6000 data", help="Root directory of raw images")
    parser.add_argument("--test-csv", type=str, default="data/splits/test.csv", help="Held-out test CSV")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--device", type=str, default="", help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--gradcam-samples", type=int, default=6, help="Number of Grad-CAM samples to generate")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )

    print(f"\n{'='*70}")
    print(f"[*] Starting Evaluation on Held-out Test Set")
    print(f"    - Checkpoint: {args.checkpoint}")
    print(f"    - Device: {device}")
    print(f"{'='*70}\n")

    checkpoint = load_checkpoint(args.checkpoint, device=device)
    model_type = checkpoint.get("model_type", "proposed")
    class_to_idx = checkpoint["class_to_idx"]
    idx_to_class = checkpoint["idx_to_class"]
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    # Build model and load weights
    model = build_model(model_type=model_type, num_classes=len(class_to_idx), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load test dataset
    test_ds = HemorrhageDataset(
        manifest_csv_path=args.test_csv,
        data_root_dir=args.data_root,
        transform=get_transforms("test"),
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"[*] Running inference on {len(test_ds)} test CT slices...")

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    # Compute metrics
    metrics = calculate_classification_metrics(
        y_true=all_targets,
        y_pred=all_preds,
        y_prob=np.array(all_probs),
        class_names=class_names,
    )

    print(f"\n{'-'*50}")
    print(f"Test Accuracy:       {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score:      {metrics['macro_f1']:.4f}")
    print(f"Weighted F1-Score:   {metrics['weighted_f1']:.4f}")
    if metrics['ovr_roc_auc'] is not None:
        print(f"One-vs-Rest ROC-AUC: {metrics['ovr_roc_auc']:.4f}")
    print(f"{'-'*50}\n")
    print("Classification Report:\n", metrics["classification_report_text"])

    # Export Reports
    reports_dir = Path("artifacts/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json_path = reports_dir / f"{model_type}_test_evaluation_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[+] Evaluation metrics saved to: {report_json_path}")

    # Generate Confusion Matrix
    cm_path = f"artifacts/visualizations/{model_type}_test_confusion_matrix.png"
    generate_confusion_matrix(
        y_true=all_targets,
        y_pred=all_preds,
        class_names=class_names,
        output_path=cm_path,
        title=f"Confusion Matrix: {model_type.upper()} on Test Set",
    )

    # Grad-CAM Heatmap Generation
    if args.gradcam_samples > 0:
        print(f"\n[*] Generating Grad-CAM interpretability visualizations for {args.gradcam_samples} test slices...")
        target_layer = model.get_last_conv_layer()
        cam = GradCAM(model=model, target_layer=target_layer)

        gradcam_dir = Path("artifacts/visualizations/gradcam")
        gradcam_dir.mkdir(parents=True, exist_ok=True)

        samples_generated = 0
        for i in range(len(test_ds)):
            tensor, true_label_idx, meta = test_ds[i]
            img_rel_path = meta["filename"]
            full_img_path = Path(args.data_root) / meta["class_name"] / img_rel_path

            inp = tensor.unsqueeze(0).to(device)
            heatmap = cam.generate_heatmap(inp)

            with torch.no_grad():
                probs = torch.softmax(model(inp), dim=1).squeeze().cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_class = class_names[pred_idx]
            conf = float(probs[pred_idx])

            out_img = gradcam_dir / f"{model_type}_sample_{samples_generated + 1}_{pred_class}.png"
            cam.overlay_and_save(
                original_image_path=str(full_img_path),
                heatmap=heatmap,
                output_path=str(out_img),
                predicted_class=pred_class,
                confidence=conf,
            )
            samples_generated += 1
            if samples_generated >= args.gradcam_samples:
                break


if __name__ == "__main__":
    main()
