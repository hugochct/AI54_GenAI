"""Shared generation settings for the baseline and checkpoints."""
import json
from pathlib import Path
from tempfile import mkdtemp

PROMPTS = [
    "a centered icon of dolphin, facebook emoji style, mainly gray, white background",
    "a centered icon of airplane, mainly red, white background",
    "a centered icon of heart, mainly blue, white background",
    "a centered icon of bicycle, outline style, mainly green, white background",
]


def create_run_dir(root, action):
    root.mkdir(exist_ok=True, parents=True)
    directory = Path(mkdtemp(prefix=action + "_", dir=root))
    print(directory.resolve(), flush=True)
    return directory


def generate_images(pipe, directory, prompts, args):
    import torch
    directory.mkdir(parents=True)
    valid_paths = []
    with (directory / "images.jsonl").open("x", encoding="utf-8") as log:
        for index, text in enumerate(prompts):
            seed = args.seed + index
            result = pipe(text, num_inference_steps=args.inference_steps,
                            guidance_scale=args.guidance, height=512, width=512,
                            generator=torch.Generator(device=pipe.vae.device).manual_seed(seed))
            image = result.images[0]
            flags = result.nsfw_content_detected
            filtered = None if flags is None else bool(flags[0])
            black = image.convert("RGB").getbbox() is None
            status = "filtered" if filtered else "black" if black else "ok"
            path = directory / f"{index:03d}_{status}.png"
            image.save(path)
            if status == "ok":
                valid_paths.append(path)
            record = dict(prompt=text, seed=seed, steps=args.inference_steps,
                         guidance=args.guidance, scheduler=type(pipe.scheduler).__name__,
                         resolution=list(image.size), file=path.name, filtered=filtered,
                         black=black, status=status)
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
    return valid_paths


def compare_runs(directories, root):
    """Align images with matching inference settings and exclude invalid outputs."""
    from PIL import Image, ImageDraw

    def read_log(path):
        with (path / "images.jsonl").open(encoding="utf-8") as log:
            return [json.loads(line) for line in log]

    series = [read_log(path) for path in directories]
    fields = ("prompt", "seed", "steps", "guidance", "scheduler", "resolution")
    references = [[tuple(item[k] for k in fields) for item in rows] for rows in series]
    if not references[0] or any(keys != references[0] for keys in references):
        raise ValueError("Inference settings differ or the image log is empty")
    output_dir = create_run_dir(root, "comparison")
    summary = []
    for path, rows in zip(directories, series):
        summary.append(dict(path=str(path), total=len(rows),
                          valid=sum(r["status"] == "ok" for r in rows),
                          filtered=sum(r["filtered"] is True for r in rows),
                          black=sum(r["black"] for r in rows)))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for i, rows in enumerate(zip(*series)):
        grid = Image.new("RGB", (320 * len(rows), 365), "white")
        draw = ImageDraw.Draw(grid)
        for col, (path, row) in enumerate(zip(directories, rows)):
            x = col * 320
            draw.text((x + 5, 5), f"{col + 1}  {path.parent.name}/{path.name}", fill="black")
            if row["status"] == "ok":
                with Image.open(path / row["file"]) as image:
                    grid.paste(image.resize((320, 320)), (x, 24))
            else:
                draw.text((x + 100, 160), row["status"], fill="red")
        draw.text((5, 345), rows[0]["prompt"], fill="black")
        grid.save(output_dir / f"{i:03d}.png")
    return output_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    options = parser.parse_args()
    compare_runs(options.directories, options.output)
