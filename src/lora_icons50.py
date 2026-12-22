"""IconGen: PEFT fine-tuning and image generation with Stable Diffusion 1.5."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

from evaluate import PROMPTS, generate_images, create_run_dir

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA = Path("lora_icons50")
IMAGE_SIZE = 512


def load_raw_dataset(directory):
    if directory is None:
        import kagglehub
        directory = Path(kagglehub.dataset_download("danhendrycks/icons50"))
    images = []
    for path in directory.rglob("*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and path.is_file():
            if "__MACOSX" in path.parts or path.name.startswith("."):
                continue
            category = path.parent.name.replace("_", " ").replace("-", " ").lower()
            images.append((path, category))
    if not images:
        raise ValueError(f"No images found in {directory}")
    return images


def prepare_image(path):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        icon = ImageOps.contain(source.convert("RGBA"), (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    background = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
    position = ((IMAGE_SIZE - icon.width) // 2, (IMAGE_SIZE - icon.height) // 2)
    background.paste(icon, position, icon.getchannel("A"))
    return background


def prompt(subject):
    """Build a simple caption for the category-only baseline."""
    return f"a centered icon of {subject}, simple design, white background"


def load_split(root, split, simple=False):
    directory = (root / split).resolve()
    images = (directory / "images").resolve()
    if directory.parent != root.resolve() or directory.name != split or images.parent != directory:
        raise ValueError(f"Invalid split directory: {directory}")
    records = []
    with (directory / "metadata.jsonl").open(encoding="utf-8") as stream:
        for line_number, record in enumerate(stream, 1):
            item = json.loads(record)
            path = (directory / item["file_name"]).resolve()
            if path.parent != images or not path.is_file():
                raise ValueError(f"{split}:{line_number}: invalid path {path}")
            text = prompt(item["category"]) if simple else item["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{split}:{line_number}: empty caption")
            records.append((path, text, item["category"], item["concept"]))
    if not records:
        raise ValueError(f"Empty split: {split}")
    return records


def load_splits(root, simple):
    train = load_split(root, "train", simple)
    validation = load_split(root, "validation")
    groups = {row[2:] for row in train}
    if any(row[2:] in groups for row in validation):
        raise ValueError("Training and validation share a category/concept group")
    return train, validation


def get_batch(train, offset, batch_size, seed, order):
    examples = []
    for i in range(offset, offset + batch_size):
        epoch, pos = divmod(i, len(train))
        if pos == 0 or not order:
            order[:] = range(len(train))
            random.Random(seed + epoch).shuffle(order)
        examples.append(train[order[pos]])
    return examples


def compute_loss(pipe, noise_scheduler, examples, rng=None):
    import numpy as np
    import torch
    from PIL import Image

    pixels = []
    for path, *_ in examples:
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected a 512x512 RGB image: {path}")
            pixels.append(torch.from_numpy(np.array(image)))
    device = pipe.vae.device
    with torch.no_grad():
        x = torch.stack(pixels).permute(0, 3, 1, 2).to(device, pipe.vae.dtype)
        dist = pipe.vae.encode(x / 127.5 - 1).latent_dist
        z = (dist.mode() if rng is not None else dist.sample()) * pipe.vae.config.scaling_factor
        tokens = pipe.tokenizer([row[1] for row in examples], padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
        embeddings = pipe.text_encoder(tokens.input_ids.to(device))[0]
        noise = torch.randn(z.shape, generator=rng, device=device, dtype=z.dtype)
        t = torch.randint(noise_scheduler.config.num_train_timesteps, (len(examples),),
                          generator=rng, device=device)
        noisy_latents = noise_scheduler.add_noise(z, noise, t)
    with torch.autocast(device.type, enabled=z.dtype == torch.float16):
        prediction = pipe.unet(noisy_latents, t, encoder_hidden_states=embeddings).sample
    return torch.nn.functional.mse_loss(prediction.float(), noise.float())


def validate(pipe, noise_scheduler, validation, directory, args, step, run):
    import torch
    unet = pipe.unet
    unet.eval()
    try:
        with torch.no_grad():
            metrics = {}
            for name in ("base", "lora"):
                rng = torch.Generator(device=pipe.vae.device).manual_seed(5678)
                def mean_loss():
                    return torch.stack([compute_loss(pipe, noise_scheduler, [row], rng)
                                        for row in validation]).mean().item()
                if name == "base":
                    with unet.disable_adapter():
                        score = mean_loss()
                else:
                    score = mean_loss()
                metrics[f"eval/validation_loss_{name}"] = score
            files = generate_images(pipe, directory, args.eval_prompts, args)
        save_json(directory / "validation.json", metrics)
        print(step, metrics, flush=True)
        if run:
            import wandb
            run.log({"global_step": step, **metrics,
                     "eval/lora": [wandb.Image(str(p)) for p in files]})
    finally:
        unet.train()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def train_lora(pipe, train, validation, args, directory, config, run=None):
    import torch
    from diffusers import DDPMScheduler
    from peft import LoraConfig, PeftModel, get_peft_model

    for module in (pipe.vae, pipe.text_encoder, pipe.unet):
        module.requires_grad_(False).eval()
    device = pipe.vae.device
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    if noise_scheduler.config.prediction_type != "epsilon":
        raise ValueError("Expected SD 1.5 with epsilon prediction")
    if args.resume:
        unet = PeftModel.from_pretrained(pipe.unet, str(args.resume), is_trainable=True)
    else:
        generate_images(pipe, directory / "baseline", args.eval_prompts, args)
        torch.manual_seed(args.seed)
        adapter = LoraConfig(r=args.rank, lora_alpha=args.alpha,
                             target_modules=["to_q", "to_k", "to_v", "to_out.0"])
        unet = get_peft_model(pipe.unet, adapter)
    pipe.unet = unet.train()
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    params = []
    for name, param in unet.named_parameters():
        if param.requires_grad:
            if "lora_" not in name:
                raise RuntimeError(name)
            param.data = param.data.float()
            params.append(param)
    optim = torch.optim.AdamW(params, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    step = offset = 0
    if args.resume:
        state = torch.load(args.resume / "state.pt", map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Cannot resume because the configuration or metadata changed")
        optim.load_state_dict(state["optim"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, offset = state["step"], state["offset"]
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        del state
        if step >= args.steps:
            raise ValueError("Training is already complete")
    order = []
    with (directory / "loss.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "loss", "lr", "images_seen"])
        while step < args.steps:
            optim.zero_grad(set_to_none=True)
            total = 0.
            for _ in range(args.accumulation):
                batch = get_batch(train, offset, args.batch_size, args.seed, order)
                offset += len(batch)
                loss = compute_loss(pipe, noise_scheduler, batch) / args.accumulation
                scaler.scale(loss).backward()
                total += loss.detach()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=not scaler.is_enabled())
            scale = scaler.get_scale()
            lr = optim.param_groups[0]["lr"]
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() < scale:
                if scaler.get_scale() < 1e-6:
                    raise FloatingPointError("Non-finite FP16 gradients")
                continue
            scheduler.step()
            step += 1
            loss_value = total.item()
            writer.writerow([step, loss_value, lr, offset])
            stream.flush()
            if run:
                run.log({"global_step": step, "train/loss": loss_value, "train/lr": lr})
            if step <= 5 or step % 25 == 0 or step == args.steps:
                print(f"Step {step}/{args.steps} - loss {loss_value:.5f}", flush=True)
            if step % args.checkpoint_every == 0 or step == args.steps:
                checkpoint_dir = directory / f"checkpoint-{step:06d}"
                tmp = directory / f".tmp-{step}"
                unet.save_pretrained(tmp)
                save_json(tmp / "classes.json", sorted({row[2] for row in train}))
                torch.save(dict(step=step, offset=offset, config=config,
                                optim=optim.state_dict(), scheduler=scheduler.state_dict(),
                                scaler=scaler.state_dict(), cpu=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None),
                           tmp / "state.pt")
                tmp.rename(checkpoint_dir)
            if step % args.eval_every == 0 or step == args.steps:
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    validate(pipe, noise_scheduler, validation, directory / f"eval-{step:06d}", args, step, run)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, default=Path("data/icons50_prepared"))
    train.add_argument("--captions", choices=["simple", "enriched"], default="enriched")
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--eval-prompts", nargs="+", default=PROMPTS)
    train.add_argument("--resume", type=Path)
    train.add_argument("--wandb", action="store_true")
    train.add_argument("--wandb-project", default="ai54-genai-icons50")
    gen = commands.add_parser("generate")
    gen.add_argument("--adapter", type=Path, default=LORA)
    gen.add_argument("--base", action="store_true")
    gen.add_argument("--count", type=int, default=1)
    gen.add_argument("--subject")
    gen.add_argument("--style")
    gen.add_argument("--colors")
    gen.add_argument("--background", default="white")
    for option, default in [("steps", 500), ("rank", 64), ("alpha", 64), ("batch-size", 1),
                            ("accumulation", 4), ("checkpoint-every", 500),
                            ("eval-every", 250), ("eval-size", 32)]:
        train.add_argument("--" + option, type=int, default=default)
    for cmd in (train, gen):
        cmd.add_argument("--seed", type=int, default=42)
        cmd.add_argument("--inference-steps", type=int, default=30)
        cmd.add_argument("--guidance", type=float, default=7.5)
        cmd.add_argument("--eval-dir", type=Path, default=Path("results"))
        cmd.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.action == "train" and args.wandb:
        key = os.environ.get("WANDB_API_KEY", "").strip()
        key_file = Path(__file__).resolve().parents[1] / ".wandb_api_key"
        if not key and key_file.is_file():
            key = key_file.read_text(encoding="utf-8-sig").strip()
        if not key:
            parser.error("--wandb requires an API key in WANDB_API_KEY or .wandb_api_key at the project root.")
        os.environ["WANDB_API_KEY"] = key
    for key, value in vars(args).items():
        if type(value) in (float, int) and key != "seed" and not value > 0:
            parser.error(f"{key} must be positive")
    if args.device == "cpu" and args.precision == "fp16":
        parser.error("For CPU execution, use --precision fp32")
    return args


def main():
    args = arguments()
    training = args.action == "train"
    if training:
        train, validation = load_splits(args.data, args.captions == "simple")
        validation = random.Random(args.seed).sample(validation, min(args.eval_size, len(validation)))
        print(f"Train: {len(train)}, validation sample size: {len(validation)}", flush=True)
    import torch
    from diffusers import StableDiffusionPipeline
    from accelerate.utils import set_seed
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. For slower CPU execution, use --device cpu --precision fp32")
    set_seed(args.seed)
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype).to(args.device)
    directory = create_run_dir(args.eval_dir, args.action)
    if not training:
        if not args.base:
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, str(args.adapter)).eval()
        prompts = PROMPTS
        if args.subject:
            prompts = [", ".join(x for x in [f"a centered icon of {args.subject}", args.style,
                       args.colors, f"{args.background} background"] if x)]
        save_json(directory / "config.json", vars(args))
        generate_images(pipe, directory / "images", prompts * args.count, args)
        return

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in {"resume", "eval_dir", "wandb", "wandb_project"}}
    config.update(model=MODEL_ID, resolution=IMAGE_SIZE, optimizer="AdamW", scheduler="cosine",
                  effective_batch=args.batch_size * args.accumulation, train_size=len(train),
                  validation_size=len(validation))
    for split in ("train", "validation"):
        path = args.data / split / "metadata.jsonl"
        config[split + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(directory / "config.json", dict(config, resume=args.resume, wandb=args.wandb,
                                             wandb_project=args.wandb_project))
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=args.wandb_project, config=config, dir=str(directory.resolve()))
        run.define_metric("global_step")
        for group in ("train/*", "eval/*"):
            run.define_metric(group, step_metric="global_step")
    try:
        train_lora(pipe, train, validation, args, directory, config, run)
    finally:
        if run:
            run.finish()


if __name__ == "__main__":
    main()
