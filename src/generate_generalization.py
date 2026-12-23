import argparse
import gc
import json

from pathlib import Path
from types import SimpleNamespace

import torch

from diffusers import StableDiffusionPipeline
from peft import PeftModel

from lora_icons50 import MODEL_ID
from evaluate import generate_images, create_run_dir


ROOT = Path(__file__).resolve().parents[1]

PROMPTS = [
    "a centered icon of dolphin, facebook emoji style, mainly gray, white background",
    "a centered icon of palm tree, emoji-one emoji style, mainly green and brown, white background",
    "a centered icon of alarm clock, flat design, mainly red, white background",
    "a centered icon of shooting star, flat design, mainly yellow, white background",
    "a centered icon of dolphin, facebook emoji style, mainly purple, white background",
    "a centered icon of palm tree, emoji-one emoji style, mainly blue, white background"
]

SEEDS = [100, 101, 102]


def generate_panel(pipe, output):

    output.mkdir(parents=True, exist_ok=True)

    generation_args = SimpleNamespace(
        seed=SEEDS[0],
        inference_steps=30,
        guidance=7.5
    )

    records = []

    for i, prompt in enumerate(PROMPTS):

        folder = output / f"prompt-{i + 1:02d}"

        print(f"\nPrompt {i + 1}/{len(PROMPTS)}: {prompt}")

        generate_images(
            pipe,
            folder,
            [prompt] * len(SEEDS),
            generation_args
        )

        with (folder / "images.jsonl").open(
            encoding="utf-8"
        ) as stream:

            for line in stream:
                record = json.loads(line)

                record["file"] = (
                    f"{folder.name}/{record['file']}"
                )

                records.append(record)

    with (output / "images.jsonl").open(
        "w", encoding="utf-8"
    ) as stream:

        for record in records:
            stream.write(json.dumps(record) + "\n")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--simple", type=Path, required=True)
    parser.add_argument("--enriched", type=Path, required=True)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    models = {
        "base": None,
        "simple": args.simple.resolve(),
        "enriched": args.enriched.resolve()
    }

    for adapter in models.values():

        if adapter is not None:

            for filename in [
                "adapter_config.json",
                "adapter_model.safetensors"
            ]:
                if not (adapter / filename).is_file():
                    raise FileNotFoundError(adapter / filename)

    output = create_run_dir(
        ROOT / "results",
        "generalization"
    )

    config = {
        "model": MODEL_ID,
        "prompts": PROMPTS,
        "seeds": SEEDS,
        "inference_steps": 30,
        "guidance": 7.5,
        "resolution": 512,
        "precision": "fp16",
        "adapters": {
            name: str(path) if path else None
            for name, path in models.items()
        }
    }

    (output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    for name, adapter in models.items():

        print(f"\nGenerating images with: {name}")

        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16
        ).to("cuda")

        if adapter is not None:

            pipe.unet = PeftModel.from_pretrained(
                pipe.unet,
                str(adapter)
            ).eval()

        generate_panel(pipe, output / name)

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    print("\nGeneration completed.")
    print("Results:", output.resolve())


if __name__ == "__main__":
    main()