# Skin Cancer Classification via Custom CNN

A custom deep convolutional neural network for multi-class skin lesion classification, trained on the **HAM10000** dermoscopic image dataset. The pipeline includes a dedicated hair-artifact removal and ROI segmentation stage, class-imbalance correction, and a lightweight CNN architecture that outperforms several published transfer-learning benchmarks on this dataset while using significantly fewer parameters.

## Overview

Skin cancer diagnosis from dermoscopic images is challenging due to visual similarity between lesion classes, artifacts like hair occlusion, and severe class imbalance in available datasets. This project builds an end-to-end classification pipeline that:

1. Removes hair artifacts and segments the region of interest (ROI) from raw dermoscopic images.
2. Balances the dataset across all 7 lesion classes.
3. Trains a compact custom CNN from scratch to classify lesions into one of 7 diagnostic categories.

## Results

| Metric | Value |
|---|---|
| Training accuracy | **99.0%** |
| Test accuracy | **98.3%** |
| Epochs | 50 |
| Parameters | ~1.2M |
| Dataset size | 10,015 images |

Compared against published literature benchmarks on the same dataset:

| Model | Reported test accuracy |
|---|---|
| **Custom CNN (this project)** | **98.3%** |
| EfficientNet-B4 | ~85.8% |
| MobileNet | ~78–85% |
| ResNetXt101 / InceptionResNetV2 | ~92.8–93.2% |

## Dataset

[**HAM10000**](https://doi.org/10.1038/sdata.2018.161) ("Human Against Machine with 10,000 training images") — 10,015 dermoscopic images across 7 diagnostic categories, sourced from the ISIC archive.

| Class | Description | Image count |
|---|---|---|
| `nv` | Melanocytic nevi | 6,705 |
| `mel` | Melanoma | 1,113 |
| `bkl` | Benign keratosis | 1,099 |
| `bcc` | Basal cell carcinoma | 514 |
| `akiec` | Actinic keratoses | 327 |
| `vasc` | Vascular lesions | 142 |
| `df` | Dermatofibroma | 115 |

The raw class distribution has a **58:1 imbalance** between the majority (`nv`) and minority (`df`) classes, which is corrected via oversampling before training (see below).

## Pipeline

### 1. Preprocessing — hair removal & ROI segmentation (`ImageProcessing.py`, `file_manipulate.py`)

Each raw image is processed through:

- **CLAHE enhancement** on the LAB color space to improve local contrast.
- **Black Hat / Top Hat morphological filtering** on the enhanced R and B channels to detect hair strands against the skin background.
- **Adaptive thresholding**, using a histogram-based method to find a robust binarization threshold per image rather than a fixed global value.
- **Connected component filtering** to isolate significant hair-artifact regions and discard noise.
- **Inpainting (Telea algorithm)** to remove the detected hair from the original image.
- **Saturation-based Otsu thresholding + nested contour removal** to segment the lesion's region of interest (ROI) and mark its boundary.

This stage processes the full 10,015-image dataset in ~10 hours.

### 2. Data preparation

- Images resized to 135×102×3.
- Class imbalance corrected via `RandomOverSampler` (imbalanced-learn).
- Pixel values normalized via z-score standardization.
- 80/10/10 train/validation/test split.

### 3. Model architecture (`Final_TrainX.ipynb`)

A custom 4-block CNN built in TensorFlow/Keras:

- Stacked `Conv2D` → `MaxPooling2D` blocks (32 → 64 → 64 → 128 filters).
- `Dropout` (0.1–0.2) after convolutional and dense layers for regularization.
- Dense classification head with softmax output over 7 classes.
- Trained with the Adam optimizer for 50 epochs using a custom `Sequence`-based data generator.

### 4. Classification into folders (`classify_files.py`)

Utility script to organize raw HAM10000 images into per-class directories based on the official `HAM10000_metadata.csv`, used for building the labeled train/test folder structure.

## Repository structure

```
.
├── ImageProcessing.py       # Hair removal + ROI segmentation pipeline
├── file_manipulate.py       # Batch-runs preprocessing over the raw image directory
├── classify_files.py        # Sorts raw images into per-class folders from metadata
├── Final_TrainX.ipynb       # Data loading, oversampling, CNN training & evaluation
├── 7-Class_FinalX.h5        # Trained model weights
└── README.md
```

## Tech stack

`Python` · `TensorFlow` / `Keras` · `OpenCV` · `scikit-image` · `NumPy` · `pandas` · `scikit-learn` · `imbalanced-learn`

## Usage

```bash
# 1. Preprocess raw images (hair removal + ROI segmentation)
python file_manipulate.py

# 2. Sort processed images into per-class folders
python classify_files.py

# 3. Train the model — open and run Final_TrainX.ipynb
jupyter notebook Final_TrainX.ipynb
```

## Acknowledgements

- [HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161), Tschandl et al., via the ISIC Archive.
- Hair-removal and ROI segmentation pipeline developed in collaboration with a project teammate.

## License

Add a license (e.g., MIT) if you intend to make this repository public.
