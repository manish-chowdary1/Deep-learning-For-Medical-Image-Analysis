# Medical Image Registration using Deep Learning
### EEL 6935 — Advanced Topics in Medical Image Computing | Final Project

Deep learning-based deformable image registration for 3D medical images using the [Learn2Reg challenge](https://learn2reg.grand-challenge.org/) framework.

Two tasks are implemented:
- **Task 2:** CT lung inspiration-expiration registration using **LocalNet**
- **Task 3:** Brain MRI registration using **VoxelMorph**

---

## Results

| Task | Dataset | Model | Best Dice Score | Hausdorff Distance |
|---|---|---|---|---|
| Task 2 | CT Lung (20 cases) | LocalNet | **0.8011** | ~58.6 voxels |
| Task 3 | OASIS Brain MRI (414 scans) | VoxelMorph | — | — |

**Task 2 Per-Slice Performance:**
| Slice | Dice | Hausdorff |
|---|---|---|
| 30 | 0.8721 | 61.72 |
| 40 | 0.9285 | 58.18 |
| 50 | 0.9090 | 55.90 |
| 60 | 0.8973 | 51.86 |

---

## Project Structure

```
Manish_EEL6935/
├── Task2_Learn2Reg_Manish.ipynb          # CT lung registration (LocalNet)
├── Task3_Learn2Reg_Manish.ipynb          # Brain MRI registration (VoxelMorph)
├── Medical Image Registration for        # Project report (PDF)
│   Learn2Reg_Manish.pdf
├── Medical Image Registration for        # Project report (Word)
│   Learn2Reg_Manish.docx
└── README.md
```

---

## Task 2 — CT Lung Inspiration-Expiration Registration

### Objective
Register paired CT lung scans between **inspiration** (inhale) and **expiration** (exhale) phases. The model learns a dense displacement field (DDF) that warps the moving image to align with the fixed image.

### Dataset
- **Source:** [Zenodo — Paired CT Lung Dataset](https://zenodo.org/record/3835682)
- **Download:** `paired_ct_lung.zip` (~266 MB)
- 20 paired cases → 18 training, 2 validation
- Files: `case_###_exp.nii.gz` (fixed), `case_###_insp.nii.gz` (moving)

### Model — LocalNet
- 3D convolutional encoder-decoder
- Input: 2-channel (fixed + moving concatenated)
- Output: 3-channel dense displacement field
- Pretrained weights loaded from MONAI model zoo

### Loss Function
```
Loss = MSE + 100 × DiceLoss + 10 × BendingEnergyLoss
```
| Component | Purpose |
|---|---|
| MSELoss | Image intensity similarity |
| MultiScale DiceLoss | Anatomical label alignment (scales 0,1,2,4,8,16) |
| BendingEnergyLoss | Smooth, physically plausible deformations |

### Training
| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 1e-5 |
| Epochs | 5 |
| Batch Size | 1 |
| Input Size | 96 × 96 × 104 voxels |
| Intensity Range | [−285, 3770] → [0, 1] |

### Augmentation
- Random affine transforms: rotation ±π/15 rad, scale ±10%

---

## Task 3 — Brain MRI Registration (OASIS)

### Objective
Unsupervised deformable registration of 3D brain MRI scans using VoxelMorph with a flexible multi-target loss function.

### Dataset
- **Source:** [Neurite OASIS v1.0](https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/)
- **Download:** `neurite-oasis.v1.0.tar` (~6.53 GB)
- 414 brain MRI scans
- Labels: coarse (4-class) or fine (35-class) anatomical segmentations

### Model — VoxelMorph
- Fully unsupervised learning-based registration
- Input: fixed + moving brain MRI pair
- Output: dense displacement field (DDF)

### Loss Function
```
Loss = λ_sim × MSE + λ_smooth × BendingEnergy + λ_dice × DiceLoss
```
All three weights (λ) are configurable per experiment.

### Training
| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Max Epochs | 50 |
| Batch Size | 1 |
| Precision | Mixed (AMP) |
| Label Mode | Coarse (4) or Fine (35) |

---

## Setup & Installation

### Requirements
- Python 3.8+
- CUDA-compatible GPU (CUDA 12.1 tested, min ~12 GB VRAM)
- ~10 GB disk space for datasets

### Install Dependencies

```bash
pip install monai==1.3.0 torch torchvision nibabel scipy scikit-learn \
            matplotlib tensorboard tqdm einops pandas
```

Or with conda:
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install monai nibabel scipy scikit-learn tensorboard einops
```

---

## How to Run

### Task 2 — CT Lung

1. Download the dataset:
```bash
# Download from: https://zenodo.org/record/3835682
wget https://zenodo.org/record/3835682/files/paired_ct_lung.zip
unzip paired_ct_lung.zip
```

2. Open and run `Task2_Learn2Reg_Manish.ipynb` cell by cell.

3. Update the dataset path in the notebook to point to your extracted folder.

### Task 3 — Brain MRI

1. Download the dataset:
```bash
# Download from the Neurite project page
wget https://surfer.nmr.mgh.harvard.edu/ftp/data/neurite/data/neurite-oasis.v1.0.tar
tar -xf neurite-oasis.v1.0.tar
```

2. Open and run `Task3_Learn2Reg_Manish.ipynb` cell by cell.

3. Choose label mode (`coarse` for 4-class, `fine` for 35-class) in the config cell.

---

## Methods Overview

### Deformable Image Registration Pipeline

```
Fixed Image  ──┐
               ├──► Network ──► Displacement Field ──► Warp(Moving) ──► Warped Image
Moving Image ──┘
```

### Key Techniques
- **Spatial Transformer Networks** — differentiable image warping with trilinear interpolation
- **Multi-Scale Loss** — hierarchical Dice loss at multiple resolutions
- **Bending Energy Regularization** — enforces smooth deformation fields
- **Automatic Mixed Precision (AMP)** — faster GPU training (Task 3)
- **TensorBoard** — training metrics and visual logging

### Evaluation Metrics
- **Dice Coefficient** — measures voxel overlap between registered label maps (higher = better)
- **Hausdorff Distance** — measures boundary alignment error in voxels (lower = better)

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| MONAI | 1.3.0 | Medical imaging networks & transforms |
| PyTorch | 2.1.0+cu121 | Deep learning framework |
| Nibabel | 5.1.0 | NIfTI medical image I/O |
| NumPy | 1.26.x | Numerical computing |
| SciPy | 1.11.x | Scientific computing |
| scikit-learn | 0.22+ | Hausdorff distance metric |
| Matplotlib | 3.8.x | Visualization |
| TensorBoard | 2.15.x | Training monitoring |

---

## References

- [Learn2Reg Challenge](https://learn2reg.grand-challenge.org/)
- [MONAI — Medical Open Network for AI](https://monai.io/)
- [VoxelMorph: A Learning Framework for Deformable Medical Image Registration](https://arxiv.org/abs/1809.05231)
- [LocalNet in MONAI](https://docs.monai.io/en/stable/networks.html#localnet)
- [OASIS Brain Dataset](https://www.oasis-brains.org/)
- Paired CT Lung Dataset: [Zenodo 3835682](https://zenodo.org/record/3835682)

---

*EEL 6935 Final Project — Manish Chowdary*
