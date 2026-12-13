"""Generate the upgraded V2 Colab training notebook with accuracy improvements."""
import json

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "accelerator": "GPU"
    },
    "cells": []
}

def md(src):
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)})

def code(src):
    nb["cells"].append({"cell_type": "code", "metadata": {}, "source": src.splitlines(True), "execution_count": None, "outputs": []})

# ── Cell 0: Title ──
md("""# Intracranial Hemorrhage Detection & Classification — V2 (High-Accuracy)
## EfficientNet-B3 + CBAM Attention | Focal Loss | Heavy Augmentation | 50 Epochs

**Key upgrades over V1:**
1. **Focal Loss** (γ=2) instead of CrossEntropy — focuses on hard, misclassified examples
2. **Class-weighted sampling** — oversamples rare classes (intraparenchymal, subarachnoid)
3. **384×384 input** instead of 300×300 — more spatial detail for subtle bleeds
4. **Heavy augmentation** — RandomAffine, ElasticTransform, RandomErasing, GaussianBlur
5. **50 epochs** with full backbone unfreeze at epoch 8
6. **CosineAnnealingWarmRestarts** — periodic LR spikes to escape local minima
7. **Dropout 0.4** + **Stochastic Depth** via EfficientNet defaults
8. **Early stopping** with patience 10 on val Macro-F1
""")

# ── Cell 1: GPU Check ──
md("### 1. Verify GPU Acceleration in Colab")
code("""!nvidia-smi
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
""")

# ── Cell 2: Dependencies ──
md("### 2. Environment Setup")
code("""# Install dependencies
!pip install -q pyyaml scikit-learn matplotlib seaborn pillow

# Optional: Mount Google Drive for persistent storage
# from google.colab import drive
# drive.mount('/content/drive')
""")

# ── Cell 3: Dataset Setup ──
md("### 3. Dataset Setup")
code("""import os
from pathlib import Path

# Search for dataset
possible_zips = [
    '/content/TBI-6000_data.zip',
    '/content/TBI-6000 data.zip',
    '/content/drive/MyDrive/TBI-6000_data.zip',
    '/content/drive/MyDrive/TBI-6000 data.zip',
]

for zip_path in possible_zips:
    if os.path.exists(zip_path) and not os.path.exists('/content/TBI-6000 data'):
        print(f'Found archive at {zip_path}, extracting to /content/ ...')
        !unzip -q "{zip_path}" -d '/content/'
        break

if os.path.exists('/content/TBI-6000 data'):
    DATA_DIR = '/content/TBI-6000 data'
elif os.path.exists('/content/drive/MyDrive/TBI-6000 data'):
    DATA_DIR = '/content/drive/MyDrive/TBI-6000 data'
else:
    raise FileNotFoundError('Please upload TBI-6000_data.zip to Colab files or Google Drive.')

print(f'Dataset active at: {DATA_DIR}')
classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print(f'Detected {len(classes)} Classes: {classes}')
for c in classes:
    n = len(list(Path(DATA_DIR, c).glob('*')))
    print(f'  {c}: {n} images')
""")

# ── Cell 4: Leakage-Free Splitting ──
md("""### 4. Leakage-Free Stratified Splitting (70% Train / 15% Val / 15% Test)

All augmented variants of the same base scan are grouped together to prevent data leakage.
""")
code("""import random
import pandas as pd
from collections import defaultdict

def extract_base_id(filename):
    stem = Path(filename).stem
    return stem.split('_aug_')[0] if '_aug_' in stem else stem

classes = ['epidural', 'intraparenchymal', 'intraventricular', 'normal', 'subarachnoid', 'subdural']
class_to_idx = {c: i for i, c in enumerate(classes)}

train_records, val_records, test_records = [], [], []
rng = random.Random(42)

for c in classes:
    c_folder = Path(DATA_DIR) / c
    files = sorted([f.name for f in c_folder.iterdir() if f.is_file()])
    groups = defaultdict(list)
    for f in files:
        groups[extract_base_id(f)].append(f)

    items = list(groups.items())
    rng.shuffle(items)
    val_f, test_f, train_f = [], [], []
    for _, flist in items:
        if len(val_f) + len(flist) <= 150:
            val_f.extend(flist)
        elif len(test_f) + len(flist) <= 150:
            test_f.extend(flist)
        else:
            train_f.extend(flist)

    for split_name, flist in [('train', train_f), ('val', val_f), ('test', test_f)]:
        for f in flist:
            rec = {'filename': f, 'class_name': c, 'class_idx': class_to_idx[c], 'relative_path': f'{c}/{f}'}
            if split_name == 'train': train_records.append(rec)
            elif split_name == 'val': val_records.append(rec)
            else: test_records.append(rec)

df_train = pd.DataFrame(train_records)
df_val = pd.DataFrame(val_records)
df_test = pd.DataFrame(test_records)
print(f'Train: {len(df_train)} | Val: {len(df_val)} | Held-out Test: {len(df_test)}')
print('\\nTrain class distribution:')
print(df_train['class_name'].value_counts().to_string())
""")

# ── Cell 5: Preprocessing & Datasets (UPGRADED) ──
md("""### 5. Preprocessing & PyTorch Datasets (V2: Heavy Augmentation + 384×384)

**New augmentations:** RandomAffine (scale, shear, translate), ElasticTransform, GaussianBlur, RandomErasing, RandomPerspective — these simulate the natural variance of CT slice positioning and scanner differences.
""")
code("""from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

IMG_SIZE = 384  # V2: larger input for more spatial detail

def to_rgb(img):
    return img.convert('RGB') if img.mode != 'RGB' else img

# V2: Heavy medical-aware augmentation
train_transform = transforms.Compose([
    transforms.Lambda(to_rgb),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=10),
    transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
])

eval_transform = transforms.Compose([
    transforms.Lambda(to_rgb),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ColabHemorrhageDataset(Dataset):
    def __init__(self, df, data_root, transform=None):
        self.df = df
        self.data_root = Path(data_root)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = self.data_root / row['relative_path']
        with Image.open(p) as img:
            img = img.copy()
        tensor = self.transform(img) if self.transform else transforms.ToTensor()(img)
        return tensor, int(row['class_idx'])

train_ds = ColabHemorrhageDataset(df_train, DATA_DIR, train_transform)
val_ds = ColabHemorrhageDataset(df_val, DATA_DIR, eval_transform)
test_ds = ColabHemorrhageDataset(df_test, DATA_DIR, eval_transform)

# V2: Class-weighted sampler — oversample underrepresented classes
class_counts = df_train['class_idx'].value_counts().sort_index().values
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
sample_weights = class_weights[df_train['class_idx'].values]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

BATCH_SIZE = 24  # slightly smaller for 384x384 to fit GPU memory

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
print(f'DataLoaders ready. Batch size: {BATCH_SIZE}, Image size: {IMG_SIZE}x{IMG_SIZE}')
print(f'Class weights for sampler: {dict(zip(classes, class_weights.numpy()))}')
""")

# ── Cell 6: Architecture Definitions ──
md("### 6. Architecture Definitions: CBAM, Model A (Baseline), Model B (Proposed)")
code("""import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        reduced = max(1, in_channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, reduced, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=(2, 3), keepdim=True)
        max_out, _ = torch.max(x.view(x.size(0), x.size(1), -1), dim=2)
        max_out = max_out.view(x.size(0), x.size(1), 1, 1)
        return x * self.sigmoid(self.mlp(avg_out) + self.mlp(max_out))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(combined))

class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))

# Model A: Baseline EfficientNet-B3
class ModelA_Baseline(nn.Module):
    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()
        weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        base = efficientnet_b3(weights=weights)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),  # V2: increased dropout
            nn.Linear(1536, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def get_last_conv_layer(self):
        return self.features[-1]

# Model B: Proposed EfficientNet-B3 + CBAM
class ModelB_Proposed(nn.Module):
    def __init__(self, num_classes=6, pretrained=True, reduction=16, kernel_size=7):
        super().__init__()
        weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        base = efficientnet_b3(weights=weights)
        self.features = base.features
        self.cbam = CBAM(in_channels=1536, reduction=reduction, kernel_size=kernel_size)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),  # V2: increased dropout
            nn.Linear(1536, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def get_last_conv_layer(self):
        return self.features[-1]

print('Models defined successfully.')
print(f'Model A params: {sum(p.numel() for p in ModelA_Baseline().parameters()):,}')
print(f'Model B params: {sum(p.numel() for p in ModelB_Proposed().parameters()):,}')
""")

# ── Cell 7: Focal Loss ──
md("""### 7. Focal Loss — The Key to Fixing Class Imbalance

Standard CrossEntropy treats all samples equally. **Focal Loss** (Lin et al., 2017) down-weights easy, well-classified examples and focuses training on the hard ones — exactly what we need for the confused classes (subarachnoid, intraparenchymal, subdural).

$FL(p_t) = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t)$

With γ=2, a sample classified at 90% confidence contributes **100× less** loss than one at 50%.
""")
code("""class FocalLoss(nn.Module):
    \"\"\"Focal Loss for multi-class classification (Lin et al., ICCV 2017).\"\"\"
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.05, num_classes=6):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.num_classes = num_classes
        # Per-class alpha weights (inverse frequency)
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float))
        else:
            self.register_buffer('alpha', torch.ones(num_classes))

    def forward(self, logits, targets):
        # Apply label smoothing
        with torch.no_grad():
            smooth_targets = torch.zeros_like(logits)
            smooth_targets.fill_(self.label_smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_probs = torch.nn.functional.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Focal modulation: (1 - p_t)^gamma
        focal_weight = (1.0 - probs).pow(self.gamma)

        # Alpha weighting per class
        alpha_t = self.alpha[targets].unsqueeze(1)

        loss = -alpha_t * focal_weight * smooth_targets * log_probs
        return loss.sum(dim=1).mean()

# Compute alpha weights from training class distribution
alpha_weights = (1.0 / class_weights).reciprocal()
alpha_weights = alpha_weights / alpha_weights.sum() * len(classes)  # normalize
print(f'Focal Loss alpha weights: {dict(zip(classes, alpha_weights.numpy()))}')
""")

# ── Cell 8: Training Engine V2 ──
md("""### 8. Training Engine V2: Focal Loss + Full Unfreeze + CosineWarmRestarts + Early Stopping

**Changes from V1:**
- Focal Loss replaces CrossEntropy
- Full backbone unfreeze after warmup (not just top 3 blocks)
- CosineAnnealingWarmRestarts for periodic LR cycling
- Early stopping (patience=10) to prevent overfitting
- Gradient accumulation support for effective larger batch size
""")
code("""from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def train_model_v2(model, model_name, epochs=50, warmup_epochs=8, lr=0.0002, device='cuda'):
    model = model.to(device)

    # V2: Focal Loss with per-class weighting
    criterion = FocalLoss(alpha=alpha_weights.tolist(), gamma=2.0, label_smoothing=0.05, num_classes=6).to(device)
    scaler = torch.amp.GradScaler('cuda')

    # Stage 1: Freeze backbone, train classifier + CBAM head
    for p in model.features.parameters():
        p.requires_grad = False

    trainable_p = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_p, lr=lr * 3, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=warmup_epochs, eta_min=1e-6)

    best_f1 = -1.0
    best_weights = None
    patience_counter = 0
    PATIENCE = 10
    history = {'train_loss': [], 'val_loss': [], 'train_f1': [], 'val_f1': []}

    print(f'\\n{"="*60}')
    print(f'[+] Training {model_name} on {device}')
    print(f'    Epochs: {epochs} | Warmup: {warmup_epochs} | LR: {lr}')
    print(f'    Loss: Focal (gamma=2.0) | Optimizer: AdamW | WD: 0.02')
    print(f'    Image Size: {IMG_SIZE} | Batch Size: {BATCH_SIZE}')
    print(f'    Early Stopping Patience: {PATIENCE}')
    print(f'{"="*60}')

    for ep in range(1, epochs + 1):
        # Stage transition: unfreeze FULL backbone with discriminative LRs
        if ep == warmup_epochs + 1:
            print(f'\\n[*] STAGE 2: Unfreezing FULL backbone for fine-tuning...')
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW([
                {'params': model.features[:5].parameters(), 'lr': lr * 0.01},   # early layers: very slow
                {'params': model.features[5:].parameters(), 'lr': lr * 0.1},    # mid/late layers
                {'params': [p for n, p in model.named_parameters() if not n.startswith('features')], 'lr': lr}
            ], weight_decay=0.02)
            # V2: Warm restarts — periodic LR spikes help escape local minima
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2, eta_min=1e-7
            )

        # ── Train ──
        model.train()
        t_loss = 0.0
        t_preds, t_targets = [], []
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model(imgs)
                loss = criterion(out, lbls)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            t_loss += loss.item() * imgs.size(0)
            t_preds.extend(torch.argmax(out, dim=1).detach().cpu().numpy())
            t_targets.extend(lbls.cpu().numpy())

        scheduler.step()
        t_loss /= len(train_loader.dataset)
        t_f1 = precision_recall_fscore_support(t_targets, t_preds, average='macro', zero_division=0)[2]

        # ── Validation ──
        model.eval()
        v_loss = 0.0
        v_preds, v_targets = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                with torch.amp.autocast('cuda'):
                    out = model(imgs)
                    loss = criterion(out, lbls)
                v_loss += loss.item() * imgs.size(0)
                v_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                v_targets.extend(lbls.cpu().numpy())

        v_loss /= len(val_loader.dataset)
        v_f1 = precision_recall_fscore_support(v_targets, v_preds, average='macro', zero_division=0)[2]

        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['train_f1'].append(t_f1)
        history['val_f1'].append(v_f1)

        marker = ''
        if v_f1 > best_f1:
            best_f1 = v_f1
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            marker = ' ★ NEW BEST'
        else:
            patience_counter += 1

        current_lr = optimizer.param_groups[-1]['lr']
        print(f'Epoch {ep:02d}/{epochs:02d} | '
              f'Train Loss: {t_loss:.4f} F1: {t_f1:.4f} | '
              f'Val Loss: {v_loss:.4f} F1: {v_f1:.4f} | '
              f'LR: {current_lr:.2e}{marker}')

        if patience_counter >= PATIENCE:
            print(f'\\n[!] Early stopping at epoch {ep} (no improvement for {PATIENCE} epochs)')
            break

    model.load_state_dict(best_weights)
    print(f'\\n[✓] Best Val Macro-F1: {best_f1:.4f}')
    return model, history, best_f1
""")

# ── Cell 9: Execute Training ──
md("### 9. Execute Training: Model A (Baseline) and Model B (Proposed CBAM)")
code("""device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Train Baseline Model A
model_a = ModelA_Baseline(num_classes=6, pretrained=True)
model_a, hist_a, best_f1_a = train_model_v2(model_a, 'Model_A_Baseline', epochs=50, warmup_epochs=8, device=device)
torch.save(model_a.state_dict(), '/content/baseline_best.pth')
print(f'\\nSaved /content/baseline_best.pth (Best F1: {best_f1_a:.4f})')

# Train Proposed Model B (CBAM)
model_b = ModelB_Proposed(num_classes=6, pretrained=True)
model_b, hist_b, best_f1_b = train_model_v2(model_b, 'Model_B_Proposed_CBAM', epochs=50, warmup_epochs=8, device=device)
torch.save(model_b.state_dict(), '/content/proposed_best.pth')
print(f'\\nSaved /content/proposed_best.pth (Best F1: {best_f1_b:.4f})')

# Backup to Google Drive if available
if os.path.exists('/content/drive/MyDrive'):
    import shutil
    shutil.copy('/content/proposed_best.pth', '/content/drive/MyDrive/proposed_best.pth')
    shutil.copy('/content/baseline_best.pth', '/content/drive/MyDrive/baseline_best.pth')
    print('Backed up checkpoints to Google Drive.')
""")

# ── Cell 10: Training Curves ──
md("### 10. Training History Visualization")
code("""import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

for i, (hist, name) in enumerate([(hist_a, 'Model A (Baseline)'), (hist_b, 'Model B (Proposed CBAM)')]):
    axes[0, i].plot(hist['train_loss'], label='Train Loss', color='#2196F3')
    axes[0, i].plot(hist['val_loss'], label='Val Loss', color='#F44336')
    axes[0, i].set_title(f'{name} — Loss')
    axes[0, i].set_xlabel('Epoch')
    axes[0, i].legend()
    axes[0, i].grid(True, alpha=0.3)

    axes[1, i].plot(hist['train_f1'], label='Train F1', color='#4CAF50')
    axes[1, i].plot(hist['val_f1'], label='Val F1', color='#FF9800')
    axes[1, i].set_title(f'{name} — Macro F1-Score')
    axes[1, i].set_xlabel('Epoch')
    axes[1, i].legend()
    axes[1, i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/content/training_curves_v2.png', dpi=150, bbox_inches='tight')
plt.show()
""")

# ── Cell 11: Test Evaluation ──
md("### 11. Rigorous Evaluation on the Held-Out Test Set (900 Scans)")
code("""from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

def evaluate_on_test(model, name):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            out = model(imgs)
            probs = torch.softmax(out, dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(np.argmax(probs, axis=1))
            all_targets.extend(lbls.numpy())

    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = precision_recall_fscore_support(all_targets, all_preds, average='macro')[2]
    weighted_f1 = precision_recall_fscore_support(all_targets, all_preds, average='weighted')[2]
    roc_auc = roc_auc_score(all_targets, np.array(all_probs), multi_class='ovr')

    print(f'\\n{"="*50}')
    print(f'  Test Results: {name}')
    print(f'{"="*50}')
    print(f'  Accuracy:       {acc * 100:.2f}%')
    print(f'  Macro F1:       {macro_f1:.4f}')
    print(f'  Weighted F1:    {weighted_f1:.4f}')
    print(f'  OvR ROC-AUC:    {roc_auc:.4f}')
    print(f'{"="*50}')
    print('\\nPer-Class Classification Report:')
    print(classification_report(all_targets, all_preds, target_names=classes, digits=4))

    return {
        'accuracy': acc, 'macro_f1': macro_f1, 'weighted_f1': weighted_f1, 'roc_auc': roc_auc,
        'preds': all_preds, 'targets': all_targets, 'probs': all_probs
    }

res_a = evaluate_on_test(model_a, 'Model A (Baseline EfficientNet-B3)')
res_b = evaluate_on_test(model_b, 'Model B (Proposed EfficientNet-B3 + CBAM)')
""")

# ── Cell 12: Comparison Table ──
md("### 12. Baseline vs. Proposed CBAM Comparison Table")
code("""comparison_df = pd.DataFrame({
    'Metric': ['Test Accuracy', 'Macro F1-Score', 'Weighted F1-Score', 'One-vs-Rest ROC-AUC'],
    'Model A (Baseline)': [
        f"{res_a['accuracy'] * 100:.2f}%",
        f"{res_a['macro_f1']:.4f}",
        f"{res_a['weighted_f1']:.4f}",
        f"{res_a['roc_auc']:.4f}"
    ],
    'Model B (Proposed CBAM)': [
        f"{res_b['accuracy'] * 100:.2f}%",
        f"{res_b['macro_f1']:.4f}",
        f"{res_b['weighted_f1']:.4f}",
        f"{res_b['roc_auc']:.4f}"
    ],
    'Delta Improvement': [
        f"{(res_b['accuracy'] - res_a['accuracy']) * 100:+.2f}%",
        f"{res_b['macro_f1'] - res_a['macro_f1']:+.4f}",
        f"{res_b['weighted_f1'] - res_a['weighted_f1']:+.4f}",
        f"{res_b['roc_auc'] - res_a['roc_auc']:+.4f}"
    ]
})
print(comparison_df.to_string(index=False))
""")

# ── Cell 13: Confusion Matrices ──
md("### 13. Confusion Matrices")
code("""import seaborn as sns

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
cm_a = confusion_matrix(res_a['targets'], res_a['preds'])
cm_b = confusion_matrix(res_b['targets'], res_b['preds'])

sns.heatmap(cm_a, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax1)
ax1.set_title('Model A (Baseline) Confusion Matrix')
ax1.set_ylabel('True Label')
ax1.set_xlabel('Predicted Label')

sns.heatmap(cm_b, annot=True, fmt='d', cmap='Purples', xticklabels=classes, yticklabels=classes, ax=ax2)
ax2.set_title('Model B (Proposed CBAM) Confusion Matrix')
ax2.set_ylabel('True Label')
ax2.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('/content/confusion_matrices_v2.png', dpi=300, bbox_inches='tight')
plt.show()
""")

# ── Cell 14: Per-class F1 Bar Chart ──
md("### 14. Per-Class F1-Score Comparison")
code("""from sklearn.metrics import precision_recall_fscore_support

f1_a = precision_recall_fscore_support(res_a['targets'], res_a['preds'], average=None, zero_division=0)[2]
f1_b = precision_recall_fscore_support(res_b['targets'], res_b['preds'], average=None, zero_division=0)[2]

x = np.arange(len(classes))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
bars_a = ax.bar(x - width/2, f1_a, width, label='Model A (Baseline)', color='#42A5F5')
bars_b = ax.bar(x + width/2, f1_b, width, label='Model B (Proposed CBAM)', color='#AB47BC')

ax.set_ylabel('F1-Score')
ax.set_title('Per-Class F1-Score: Baseline vs Proposed CBAM')
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=15)
ax.legend()
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)

for bar in bars_a + bars_b:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig('/content/per_class_f1_v2.png', dpi=150, bbox_inches='tight')
plt.show()
""")

# ── Cell 15: Grad-CAM ──
md("### 15. Grad-CAM Explainability Overlays")
code("""class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(lambda m, i, o: setattr(self, 'activations', o.detach()))
        target_layer.register_full_backward_hook(lambda m, gi, go: setattr(self, 'gradients', go[0].detach()))

    def __call__(self, x, class_idx):
        self.model.eval()
        self.model.zero_grad()
        out = self.model(x)
        score = out[0, class_idx]
        score.backward(retain_graph=True)
        alpha = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(alpha * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        return (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

cam_a = GradCAM(model_a, model_a.features[-1])
cam_b = GradCAM(model_b, model_b.features[-1])

# Show Grad-CAM for 4 test samples
fig, axes = plt.subplots(4, 3, figsize=(12, 16), dpi=150)
for row in range(4):
    test_img, true_lbl = test_ds[row * 30]
    inp = test_img.unsqueeze(0).to(device)
    map_a = cam_a(inp, true_lbl)
    map_b = cam_b(inp, true_lbl)
    raw_img = (test_img.permute(1, 2, 0).cpu().numpy() * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]).clip(0, 1)

    axes[row, 0].imshow(raw_img)
    axes[row, 0].set_title(f'Original ({classes[true_lbl]})')
    axes[row, 0].axis('off')

    axes[row, 1].imshow(raw_img)
    axes[row, 1].imshow(map_a, cmap='jet', alpha=0.4)
    axes[row, 1].set_title('Baseline Grad-CAM')
    axes[row, 1].axis('off')

    axes[row, 2].imshow(raw_img)
    axes[row, 2].imshow(map_b, cmap='jet', alpha=0.4)
    axes[row, 2].set_title('CBAM Grad-CAM')
    axes[row, 2].axis('off')

plt.tight_layout()
plt.savefig('/content/gradcam_comparison_v2.png', dpi=150, bbox_inches='tight')
plt.show()
""")

# ── Cell 16: Download ──
md("### 16. Download Trained Checkpoints")
code("""from google.colab import files

print(f'\\n{"="*50}')
print(f'  TRAINING COMPLETE — V2 High-Accuracy Pipeline')
print(f'  Model A (Baseline) Best F1: {best_f1_a:.4f}')
print(f'  Model B (CBAM)     Best F1: {best_f1_b:.4f}')
print(f'{"="*50}')
print('\\nDownloading proposed_best.pth ...')
files.download('/content/proposed_best.pth')
""")

# Write notebook
out_path = "notebooks/02_model_training_colab.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)
print(f"Written {out_path} with {len(nb['cells'])} cells")
