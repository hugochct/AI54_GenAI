import argparse
import csv
import hashlib
import random

from pathlib import Path
from collections import Counter

from PIL import Image, ImageDraw

from lora_icons50 import load_raw_dataset, prepare_image


def analyze_dataset(data=None):
    images = sorted(load_raw_dataset(data))

    output = Path("results/dataset_analysis")
    output.mkdir(parents=True, exist_ok=True)

    class_counts = Counter()
    image_sizes = Counter()
    image_modes = Counter()

    records = []
    invalid_images = []
    seen_hashes = set()

    for path, label in images:
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                mode = image.mode

            image_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            duplicate = image_hash in seen_hashes
            seen_hashes.add(image_hash)

            records.append({
                "path": str(path),
                "category": label,
                "width": width,
                "height": height,
                "mode": mode,
                "sha256": image_hash,
                "duplicate": duplicate
            })

            class_counts[label] += 1
            image_sizes[(width, height)] += 1
            image_modes[mode] += 1

        except Exception as error:
            invalid_images.append((path, str(error)))

    if not records:
        raise ValueError("No valid images found.")

    duplicate_count = sum(r["duplicate"] for r in records)

    print("\n--- DATASET ANALYSIS ---")
    print("Total files:", len(images))
    print("Valid images:", len(records))
    print("Invalid images:", len(invalid_images))
    print("Exact duplicates:", duplicate_count)
    print("Number of classes:", len(class_counts))

    print("\n--- CLASS DISTRIBUTION ---")
    for label, count in sorted(class_counts.items()):
        print(f"{label}: {count}")

    print("\n--- IMAGE SIZES ---")
    for size, count in image_sizes.most_common(10):
        print(f"{size}: {count}")

    print("\n--- IMAGE MODES ---")
    for mode, count in image_modes.items():
        print(f"{mode}: {count}")

    with (output / "dataset_metadata.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

    with (output / "class_distribution.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["category", "count"])
        writer.writerows(sorted(class_counts.items()))

    rng = random.Random(42)

    unique_records = [
        record for record in records
        if not record["duplicate"]
    ]

    samples = rng.sample(
        unique_records,
        min(25, len(unique_records))
    )

    print("\n--- EXAMPLE IMAGE PATHS ---")

    for sample in samples[:15]:
        print(sample["category"], ":", sample["path"])

    save_sample_grid(samples, output / "dataset_samples.png")

    print("\nResults saved in:", output.resolve())


def save_sample_grid(samples, output_path):
    size = 160
    columns = 5
    rows = (len(samples) + columns - 1) // columns

    grid = Image.new(
        "RGB",
        (columns * size, rows * (size + 25)),
        "white"
    )

    draw = ImageDraw.Draw(grid)

    for index, sample in enumerate(samples):
        image = prepare_image(
            Path(sample["path"])
        ).resize((size, size))

        x = (index % columns) * size
        y = (index // columns) * (size + 25)

        grid.paste(image, (x, y))

        draw.text(
            (x + 5, y + size + 5),
            sample["category"],
            fill="black"
        )

    grid.save(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    analyze_dataset(args.data)