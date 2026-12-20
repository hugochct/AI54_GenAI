## Dataset Preparation

The project uses the Icons-50 dataset.

Dataset: https://www.kaggle.com/datasets/danhendrycks/icons50

### Dataset exploration

```bash
python analyze_dataset.py
```

### Prepare the dataset

```bash
python prepare_dataset.py
```

The preparation script generates:
- 8,455 training images.
- 1,545 validation images.
- Image-caption pairs stored in metadata.jsonl files.

The dataset is saved in data/icons50_prepared/.

Dataset preparation only needs to be performed once,
unless the preprocessing or caption configuration changes.