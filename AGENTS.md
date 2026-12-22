# Repository Guidelines

## Project Structure

Python scripts and tests live in `src/`. `src/analyze_dataset.py` explores Icons-50 and saves a sample grid. `src/prepare_dataset.py` builds captions and writes training and validation splits under `data/icons50_prepared/`. `src/lora_icons50.py` reads prepared images and captions for LoRA training and generates icons with the trained adapter.

The tracked `lora_icons50/` directory contains adapter weights, configuration, and class labels. `icones_rj_xrcub/` contains sample PNGs. Keep local datasets, caches, and experiment results in the ignored `data/`, `cache/`, and `results/` directories.

## Local Development

Run commands from the repository root in an activated Python virtual environment.

- `python -m pip install -r requirements.txt` installs dependencies, including PyTorch builds for CUDA 12.6.
- `python src/analyze_dataset.py` reports dataset statistics.
- `python src/prepare_dataset.py --output data/check_01` prepares a fresh dataset. Choose a new directory for each run because the script rejects existing paths.
- `python src/lora_icons50.py train --steps 500` trains the adapter.
- `python src/lora_icons50.py generate --count 1 --subject "apple"` generates one icon using an English subject.

Training and generation default to CUDA. For CPU runs, add `--device cpu --precision fp32`. Review changes to tracked weights and images before staging.

## Coding Style

Use four spaces for indentation, `snake_case` for functions and variables, and `UPPER_CASE` for constants. Use English for identifiers, comments, docstrings, command-line options, messages and documentation. Use `pathlib.Path` for filesystem arguments. No formatter or linter is configured.

## Testing

Run `python -m unittest discover -s src -v` for the offline integration test in `src/test_training.py`. After preprocessing changes, compare the full dataset against the README baseline of 8,455 training and 1,545 validation images. Inspect both `metadata.jsonl` files and confirm that sampled captions match their images. For generation changes, run the single-icon command and inspect the PNG.

## Commits and Pull Requests

Recent commits use short imperative subjects such as “Ignore locally generated results.” Keep each commit focused. In pull requests, describe the change, link relevant issues, and report commands run and results. Include before-and-after samples for visual changes and explain any changes to dataset counts or adapter weights.
