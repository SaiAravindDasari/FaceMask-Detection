# Dataset Setup

This project uses the [Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) from Kaggle (~7,553 images).

## Option 1 — Kaggle CLI (recommended)

```bash
# Install Kaggle CLI if you don't have it
pip install kaggle

# Make sure your Kaggle API token is at ~/.kaggle/kaggle.json
# Download from: https://www.kaggle.com/settings → "Create New Token"

# Download and extract directly into this folder
kaggle datasets download -d omkargurav/face-mask-dataset -p dataset/ --unzip
```

## Option 2 — Manual download

1. Go to https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
2. Click **Download** (you'll need a free Kaggle account)
3. Extract the ZIP file into this `dataset/` folder

## Expected structure after setup

```
dataset/
├── README.md          ← this file
├── with_mask/         ← ~3,725 face images wearing masks
│   ├── 0-with-mask.jpg
│   ├── 1-with-mask.jpg
│   └── ...
└── without_mask/      ← ~3,828 face images without masks
    ├── 0.jpg
    ├── 1.jpg
    └── ...
```

## Alternative datasets

You can also use any dataset with the same two-folder structure (`with_mask/`, `without_mask/`). Other options:

- [Face Mask Detection ~12K Images](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset) — larger, pre-split into train/test/val
- [Real-World Masked Face Dataset (RMFD)](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset)

If using a different dataset, update the `DATASET_DIR` variable in `train_model.py`.
