# IconGen

IconGen is an AI54 project at UTBM. We fine-tune Stable Diffusion 1.5 with
LoRA to generate icons for web and mobile applications from text prompts.
Our main experiment asks whether richer captions improve control over the
subject, colors and graphic style.

**Current status.** We verified the prepared dataset and completed two
optimizer updates on CPU with Stable Diffusion 1.5. The offline test also
verified checkpoint recovery on a miniature model. These checks confirm
that the pipeline runs. The full GPU experiments and quality evaluation
are still pending. See the [remaining work](#remaining-work).

## Installation

Run commands from the repository root in an activated Python 3.11 virtual
environment. Choose one installation option.

For an NVIDIA GPU with the CUDA 12.6 build of PyTorch, run

```bash
python -m pip install -r requirements.txt
```

For CPU smoke tests, run

```bash
python -m pip install torch==2.6.0 diffusers==0.35.2 transformers==4.55.4 peft==0.17.1 accelerate pillow numpy kagglehub safetensors tqdm wandb
```

## Dataset Preparation

Both scripts use KaggleHub to download [Icons-50](https://www.kaggle.com/datasets/danhendrycks/icons50)
and reuse the local cache. Pass `--data PATH` to either script to use an
existing directory of extracted images.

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

The script writes 512 × 512 RGB images to `data/icons50_prepared/{train,validation}/images/`
and a `metadata.jsonl` file in each split. It groups images by category and
subject before splitting them with seed 42. Captions include the subject,
category, graphic source, estimated colors and a white background when detected.
Source names come from filenames and do not provide general style labels.

Prepare the dataset once per machine. If preprocessing, captions or the
split change, use a fresh directory with `--output` and pass that directory
to the training command with `--data`. Existing directories are protected.

## IconGen training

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

## Remaining work

### 1. Prepare the GPU experiments

- [ ] Review the training loop and verify the installation from a fresh clone.
- [ ] Run 5–10 updates on NVIDIA hardware. Check FP16, W&B logging, peak VRAM and time per update.
- [ ] Resume a real SD 1.5 checkpoint and compare it with an uninterrupted run using the same seed.
- [ ] Use the measured speed to choose a common training budget before starting cosine decay.

### 2. Compare models under the same conditions

- [ ] Select prompts for seen and unseen subjects, colors and graphic sources. Verify subject membership against the training metadata.
- [ ] Fix several seeds per prompt, inference settings and checkpoint selection criteria before reviewing outputs.
- [ ] Generate the full reference set with unmodified SD 1.5 (A). Keep the historical adapter as a separate reference.
- [ ] Train with enriched captions (C). Save checkpoints every 500 updates and validate every 250 updates.
- [ ] If GPU time allows, train with simple captions (B) using the same split, seed, update count and hyperparameters as C. Without B, report only the A/C comparison and explain why it cannot isolate the effect of captions.

### 3. Evaluate and select a checkpoint

- [ ] Plot training and validation losses and compare matching generations across checkpoints.
- [ ] Review icon quality, subject accuracy, colors, style, background, diversity and performance on unseen subjects.
- [ ] Check for memorization against training images. Report failed, filtered and fully black outputs separately, including overlaps.
- [ ] Document the selected checkpoint, its limitations and the evidence for the choice in the results notebook.

### 4. Complete the course deliverables

- [ ] Publish the final figures, example prompts, reproducible commands and a download link for the selected adapter. Keep datasets, credentials and large experiment files out of Git.
- [ ] Write the five-page technical report in clear English covering architecture, training, experiments, results and limitations.
- [ ] Prepare a ten-minute presentation, rehearse the demo with backup images and plan for ten minutes of questions.

### Optional improvements

- [ ] Benchmark a CPU or disk cache for latents and text embeddings. Invalidate it when images, captions, preprocessing or model versions change.
- [ ] Add CLIPScore alongside visual review.
- [ ] Build and test a Gradio interface in `src/app.py` with prompt controls, inference settings and image downloads. Consider deployment on Hugging Face Spaces.
