import argparse
import json
import random
import re

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from lora_icons50 import load_raw_dataset, prepare_image


SEED = 42
VALIDATION_RATIO = 0.1


def parse_filename(path):
    match = re.fullmatch(
        r"(.+?)_(\d+)_(.+)",
        path.stem
    )

    if match is None:
        raise ValueError(f"Invalid filename: {path.name}")

    provider, variant, subject = match.groups()

    # Remove numerical subtype identifiers
    concept = re.sub(
        r"_type(?:_\d+)+$",
        "",
        subject
    )

    return provider, variant, concept


def detect_colors(path):
    with Image.open(path) as source:
        image = source.convert("RGBA")

    rgba = np.asarray(image)

    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    # Exclude transparent pixels
    mask = alpha > 127

    # Exclude white backgrounds in opaque images
    if mask.all():
        nonwhite = np.any(rgb < 245, axis=2)

        if nonwhite.sum() > 0:
            mask &= nonwhite

    hsv = np.asarray(image.convert("RGB").convert("HSV"))

    pixels = hsv[mask]

    if len(pixels) == 0:
        return []

    counts = Counter()

    for h, s, v in pixels.astype(float):
        hue = h * 360 / 255
        saturation = s / 255
        value = v / 255

        if value < 0.22:
            color = "black"

        elif saturation < 0.18:
            color = "white" if value > 0.92 else "gray"

        elif 15 <= hue < 50 and value < 0.65:
            color = "brown"

        elif hue < 15 or hue >= 345:
            color = "red"

        elif hue < 45:
            color = "orange"

        elif hue < 70:
            color = "yellow"

        elif hue < 165:
            color = "green"

        elif hue < 200:
            color = "cyan"

        elif hue < 260:
            color = "blue"

        elif hue < 290:
            color = "purple"

        else:
            color = "pink"

        counts[color] += 1

    total = sum(counts.values())

    colors = [
        color
        for color, count in counts.most_common(3)
        if count / total >= 0.08
    ]

    return colors

def build_caption(category, provider, concept, colors, image):
    subject = concept.replace("_", " ")

    # Unicode names can contain color words that
    # do not match the actual image appearance.
    subject = re.sub(
        r"\b(black|white|red|blue|green|yellow|orange|"
        r"brown|purple|pink|gray|grey)\b",
        "",
        subject
    )

    subject = " ".join(subject.split())

    if not subject:
        subject = category

    caption = (
        f"a centered icon of {subject}, "
        f"{category} category, "
        f"{provider} emoji style"
    )

    if colors:
        caption += ", mainly " + " and ".join(colors)

    # Check whether the image borders are mostly white
    pixels = np.asarray(image.resize((64, 64)))

    borders = np.concatenate([
        pixels[0],
        pixels[-1],
        pixels[:, 0],
        pixels[:, -1]
    ])

    white_ratio = np.all(borders >= 245, axis=1).mean()

    if white_ratio >= 0.8:
        caption += ", white background"

    return caption

def split_dataset(images):
    groups = defaultdict(lambda: defaultdict(list))

    for path, category in sorted(images):
        provider, variant, concept = parse_filename(path)

        groups[category][concept].append(
            (path, category, provider, variant, concept)
        )

    rng = random.Random(SEED)

    train = []
    validation = []

    for category, concepts in sorted(groups.items()):
        keys = sorted(concepts)
        rng.shuffle(keys)

        if len(keys) < 2:
            train.extend(concepts[keys[0]])
            continue

        n_validation = max(
            1,
            min(
                len(keys) - 1,
                round(VALIDATION_RATIO * len(keys))
            )
        )

        for concept in keys[:n_validation]:
            validation.extend(concepts[concept])

        for concept in keys[n_validation:]:
            train.extend(concepts[concept])

    return train, validation

def prepare_split(records, output):
    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output / "metadata.jsonl"

    with metadata_path.open(
        "w", encoding="utf-8"
    ) as stream:

        for i, record in enumerate(records):

            path, category, provider, variant, concept = record

            image = prepare_image(path)
            colors = detect_colors(path)

            caption = build_caption(
                category, provider, concept, colors, image
            )

            filename = f"icon_{i:05d}.png"

            image.save(images_dir / filename)

            metadata = {
                "file_name": f"images/{filename}",
                "text": caption,
                "category": category,
                "provider": provider,
                "variant": variant,
                "concept": concept,
                "colors": colors,
                "source_filename": path.name
            }

            stream.write(
                json.dumps(metadata, ensure_ascii=False) + "\n"
            )

            if (i + 1) % 500 == 0 or i + 1 == len(records):
                print(
                    f"{output.name}: "
                    f"{i + 1}/{len(records)} prepared",
                    flush=True
                )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=Path, default=None)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/icons50_prepared")
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"{args.output} already exists. "
            "Choose a new output directory."
        )

    images = load_raw_dataset(args.data)

    train, validation = split_dataset(images)

    print("Total images:", len(images))
    print("Training images:", len(train))
    print("Validation images:", len(validation))

    prepare_split(train, args.output / "train")

    prepare_split(
        validation,
        args.output / "validation"
    )

    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()