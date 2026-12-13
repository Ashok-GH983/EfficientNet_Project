# TBI-6000 Dataset Validation Report

- **Dataset Path:** `TBI-6000 data`
- **Total Images Checked:** 6000
- **Unreadable / Corrupt Images:** 0

## 1. Class Distribution

| Class Name | Total Images | Pre-Augmented (`_aug_`) | Unique Base Slices |
| :--- | :---: | :---: | :---: |
| `epidural` | 1000 | 723 | 277 |
| `intraparenchymal` | 1000 | 0 | 1000 |
| `intraventricular` | 1000 | 0 | 1000 |
| `normal` | 1000 | 0 | 1000 |
| `subarachnoid` | 1000 | 0 | 1000 |
| `subdural` | 1000 | 0 | 1000 |
| **Total** | **6000** | **723** | **5277** |

## 2. Image Properties

- **Color Modes:** {'L': 6000} (All single-channel grayscale `L`)
- **Dimensions:** {'512x512': 5999, '512x666': 1}
- **Non-Standard Dimensions Detected (1):**
  - `subdural/ID_315_subdural_UNIQUE.png`: (512, 666)

## 3. Duplicate and Leakage Analysis

- **Exact MD5 Duplicate Sets:** 47
- **Data Provenance Finding:** Epidural contains 723 pre-augmented images (`_aug_` suffix) derived from 277 base slices, while other classes contain 1,000 distinct images.
- **Recommendation:** To prevent data leakage, splitting MUST group all slices sharing the same `base_id` into the same partition (Train/Val/Test).
