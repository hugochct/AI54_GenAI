Run all commands from the repository root. Python scripts and tests live in src/.

## Dataset Preparation

The project uses the Icons-50 dataset.

Dataset: https://www.kaggle.com/datasets/danhendrycks/icons50

### Dataset exploration

```bash
python src/analyze_dataset.py
```

### Prepare the dataset

```bash
python src/prepare_dataset.py
```

The preparation script generates:
- 8,455 training images.
- 1,545 validation images.
- Image-caption pairs stored in metadata.jsonl files.

The dataset is saved in data/icons50_prepared/.

Dataset preparation only needs to be performed once,
unless the preprocessing or caption configuration changes.
## IconGen training

Use Python 3.11 in a virtual environment. The main requirements target NVIDIA CUDA 12.6.
For a CPU smoke test, use the CPU installation below instead.

```bash
python -m pip install -r requirements.txt
# CPU environment
python -m pip install torch==2.6.0 diffusers==0.35.2 transformers==4.55.4 peft==0.17.1 accelerate pillow numpy kagglehub safetensors tqdm wandb
```

Run `python -m unittest discover -s src -v` for an offline integration test with
random miniature models. It checks caption selection, split isolation, image
generation, a comparison sheet, and exact adapter weights after resuming.

Prepare the data once. Training reads RGB images and text from the prepared
splits. The loader rejects shared category/concept groups. Only the training
split contributes gradients. The VAE, text encoder and original U-Net weights
stay frozen. The script normalizes pixels and encodes each batch on demand.

### Smoke test

```bash
python src/lora_icons50.py train --steps 2 --checkpoint-every 1 --eval-every 1 --eval-size 1 --inference-steps 2 --eval-prompts "a centered icon of airplane, mainly red, white background"
```

For CPU execution, append `--device cpu --precision fp32`. Two denoising
steps are useful for checking the pipeline only. Check both CSV rows,
baseline and evaluation journals, validation losses and checkpoint files.

### Controlled experiments

The following example uses 2,000 optimizer updates for both runs. Choose
the same budget before starting each run because cosine decay uses this total.
To use `--wandb`, set `WANDB_API_KEY` or put your key in `.wandb_api_key`
at the repository root. Training stops immediately if both are missing or blank.
Omit `--wandb` to train locally without a key.

```bash
python src/lora_icons50.py train --captions simple --steps 2000 --seed 42
python src/lora_icons50.py train --captions enriched --steps 2000 --seed 42
python src/lora_icons50.py train --captions enriched --steps 2000 --seed 42 --resume results/train_EXAMPLE/checkpoint-000500
```

Replace example paths with the printed run directories. Keep the same
training settings, dataset and model when resuming. Each invocation creates a
new directory under `results/`. A resumed CSV starts after the saved step.
The checkpoint includes PEFT weights, AdamW, scheduler, gradient scaler,
PyTorch random states and the sample offset. Keep the original run for its
baseline. Metadata hashes detect caption changes. Image contents are not hashed.

Defaults use rank and alpha 64, learning rate 0.0001, FP16, gradient
checkpointing, one image per batch and four batches per optimizer update.
Validation uses the same seeded sample of 32 held-out images and enriched
captions for both runs. Use `--eval-size 1545` for the whole split.
Validation guides checkpoint selection and cannot serve as an independent test.

### Generation and comparison

```bash
python src/lora_icons50.py generate --base
python src/lora_icons50.py generate --adapter lora_icons50
python src/lora_icons50.py generate --adapter results/train_EXAMPLE/checkpoint-002000 --subject dolphin --style "facebook emoji style" --colors gray --background white --count 3
python src/evaluate.py results/train_EXAMPLE/baseline results/train_EXAMPLE/eval-000500 results/train_EXAMPLE/eval-002000
```

Each fresh training run generates the baseline before attaching LoRA.
Reference prompts are in `src/evaluate.py`. Each journal records the inference
settings, image path, safety flag and black-image check. The comparison tool
requires matching protocols. Review subject, color, style, diversity and
failures. Compare against training images to check for possible memorization.
The historical adapter is a preliminary reference because its split differs.

### Results notebook

Install optional analysis tools with `python -m pip install matplotlib ipython jupyterlab`.
Open `notebooks/IconGen_Results.ipynb` in Jupyter. The notebook reads local
run folders and shows training curves, validation curves and valid images.
Use a fresh process for each adapter when comparing models. The legacy
adapter was exported with PEFT 0.22.0. PEFT 0.17.1 warns about newer
configuration fields when loading it.
