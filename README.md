# AOI_HT_MODEL
Python-based tool for Automated Optical Inspection (AOI) to detect potential hardware trojans or defects on Printed Circuit Boards (PCBs)
**Purpose.** This document explains how to prepare the environment and run the full AOI_HT_MODEL pipeline from raw images to training and evaluation. It assumes the repository contains the files and structure as shown:

Due to the size of the dataset it cannot be uploaded, therefore, you can download it from the following link:
https://drive.google.com/drive/folders/1FUaLgAYLlVmTn8m0oxxYkdJsSA7ZDCy9?usp=sharing

```
AOI_HT_MODEL/
├─ dataset/
│  ├─ Train/
│  │  ├─ GOLDEN_IMAGES/
│  │  ├─ CLEAN_IMAGES/
│  │  └─ TROJAN_IMAGES/
│  ├─ Test/
│  │  ├─ GOLDEN_IMAGES/
│  │  ├─ CLEAN_IMAGES/
│  │  └─ TROJAN_IMAGES/
│  └─ pairs/
│     ├─ train_pairs.csv
│     ├─ test_pairs.csv
│     └─ diffs/
├─ image_mask_generation.py
├─ pair_csv_generator.py
├─ main.py
├─ model.py
├─ requirements.txt
└─ README.md
```

---

## 1. System / software prerequisites

1. Python 3.8 — 3.11 (3.10 recommended).  
2. `git` (for repository management).  
3. If using GPU training: CUDA and a matching PyTorch build — consult the official PyTorch install page.  
4. Sufficient disk space for images, masks, and model checkpoints (the dataset in your example is several GB).  

## 2. Create Python environment and install dependencies

> The following commands show both POSIX (Linux/macOS / Git Bash) and Windows PowerShell variants.

1. Create a virtual environment:

POSIX:
```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:
```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```

2. Install dependencies from `requirements.txt` and ensure OpenCV contrib is available (ORB lives in contrib):

```bash
pip install -r requirements.txt
pip install opencv-contrib-python
```

## 3. Confirm repository paths and constants

Before running scripts, confirm the paths used by the scripts.
---

## 4. Expected CSV schema

All scripts expect CSV rows with (at minimum) these columns after Step 2:

```
golden_path,candidate_path,label,mask_path
/path/to/dataset/Train/GOLDEN_IMAGES/g1.png,
/path/to/dataset/Train/TROJAN_IMAGES/t1.png,
0,
/path/to/dataset/pairs/diffs/mask_t1.png
```

- `golden_path`: path to the golden/reference image.
- `candidate_path`: path to the candidate image (clean or trojan).
- `label`: integer or boolean indicating class. (Convention: `1 = clean`, `0 = trojan`. Confirm in your code.)
- `mask_path`: path to the difference mask produced by `image_mask_generation.py`. Use relative repo paths or absolute paths consistently.

---

## 5. Step-by-step pipeline

The pipeline is executed in discrete steps. Run them in order.

### Step 1 — Generate pairwise CSVs
**Purpose:** Create pair lists that map each golden image to candidate images and assign labels.

**Command (if the script exposes CLI arguments):**

run:
```bash
python pair_csv_generator.py
```

**Expected output:**
- `dataset/pairs/train_pairs.csv`
- `dataset/pairs/test_pairs.csv`

---

### Step 2 — Generate difference masks and update CSV
**Purpose:** For each (golden, candidate) pair, align images, compute the pixel-wise difference mask, save the mask image, and add the mask path to a new CSV.

Run:
```bash
python image_mask_generation.py
```

**Expected output:**
- `dataset/pairs/diffs/train/*` (mask images)
- `dataset/pairs/updated_dataset.csv` (CSV including `mask_path`)

---

### Step 3 — Train model
```bash
python main.py \
  --train-csv ./dataset/pairs/train_pairs_with_mask.csv \
  --val-csv   ./dataset/pairs/test_pairs_with_mask.csv \
  --epochs 10 --batch-size 16 --lr 1e-4 --img-size 224 \
  --out-dir ./runs/exp1
```

---

## 6. Troubleshooting — common issues

- Install `opencv-contrib-python` if ORB errors occur.  
- Increase image resolution if homography fails.  
- Add dataset to `.gitignore` to avoid huge Git pushes.  
- Reduce batch size if memory errors occur.

---
# AOI_HT_MODEL


This project trains a Siamese-style model for PCB Trojan detection.
Pipeline (end-to-end):

1) Generate pair CSVs → 2) Create diff masks & update CSV → 3) Build train/val datasets & train → 4) Evaluate.

1. System / software prerequisites

Python 3.8 — 3.11 (3.10 recommended).

git (for repository management).

If using GPU training: CUDA and a matching PyTorch build — consult the official PyTorch install page.

Sufficient disk space for images, masks, and model checkpoints (the dataset in your example is several GB).

2. Install dependencies from requirements.txt
    pip install -r requirements.txt
    pip install opencv-contrib-python
