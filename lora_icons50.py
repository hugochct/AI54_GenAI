"""LoRA Icons-50 sur GPU CUDA. Commandes à lancer dans le même dossier :
python lora_icons50.py train --steps 500
python lora_icons50.py generate --nombre 25
python lora_icons50.py generate --nombre 10 --sujet "red airplane"
"""
import argparse
import json
import random
from pathlib import Path
from tempfile import mkdtemp

MODELE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA = Path("lora_icons50")
TAILLE = 512
ACCUMULATION = 4


# retourne le chemin + l'image, et sa catégorie
#[
#     (Path("Airplane/image1.png"), "airplane"),
#     (Path("Airplane/image2.png"), "airplane"),
#     (Path("Heart/image3.png"), "heart"),
#     (Path("Heart/image4.png"), "heart")
# ]
def lire_dataset(dossier): 
    if dossier is None:
        import kagglehub
        dossier = Path(kagglehub.dataset_download("danhendrycks/icons50"))
    images = []
    for chemin in dossier.rglob("*"):
        if chemin.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and chemin.is_file():
            if "__MACOSX" in chemin.parts or chemin.name.startswith("."):
                continue
            classe = chemin.parent.name.replace("_", " ").replace("-", " ").lower()
            images.append((chemin, classe))
    if not images:
        raise ValueError(f"Aucune image trouvée dans {dossier}")
    return images

# charge l'image, gère la transparence (ex: image png sans fond),redimensionne l'image
# centre l'icone sur un fond blanc
# image rgb de 512*512
def lire_image(chemin):
    from PIL import Image, ImageOps
    with Image.open(chemin) as source:
        icone = ImageOps.contain(source.convert("RGBA"), (TAILLE, TAILLE), Image.Resampling.LANCZOS)
    fond = Image.new("RGB", (TAILLE, TAILLE), "white")
    position = ((TAILLE - icone.width) // 2, (TAILLE - icone.height) // 2)
    fond.paste(icone, position, icone.getchannel("A"))
    return fond

# stable diffusion a besoin d'une description pour l'entrainement de chaque image
def prompt(sujet):
    return f"a centered icon of {sujet}, simple design, white background"


def entrainer(pipe, images, steps):
    import torch
    import torch.nn.functional as F
    from diffusers import DDPMScheduler
    from peft import LoraConfig, get_peft_model
    from torchvision.transforms.functional import to_tensor

    # Seuls les poids LoRA sont entraînés.

    # Composant	Rôle
    # VAE -> Encode et décode les images dans un espace latent.
    # Text Encoder -> Transforme le prompt en représentation numérique.
    # U-Net ->	Prédit le bruit présent dans une représentation latente.
    for module in (pipe.vae, pipe.text_encoder, pipe.unet):
        module.requires_grad_(False)
    #lora (low rank adaptation)
    config = LoraConfig(r=64, lora_alpha=64, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet = get_peft_model(pipe.unet, config).train()
    unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    optim = torch.optim.AdamW(params, lr=1e-4)
    bruitage = DDPMScheduler.from_config(pipe.scheduler.config)
    classes = sorted({classe for _, classe in images})
    print(f"{len(images)} images, {len(classes)} catégories", flush=True)

    # Encoder une seule fois les descriptions des catégories.
    with torch.no_grad():
        tokens = pipe.tokenizer([prompt(c) for c in classes], padding="max_length",
                                max_length=pipe.tokenizer.model_max_length,
                                truncation=True, return_tensors="pt")
        textes = dict(zip(classes, pipe.text_encoder(tokens.input_ids.cuda())[0]))

    for i in range(steps * ACCUMULATION):
        if i % len(images) == 0:
            random.shuffle(images)
        chemin, classe = images[i % len(images)]
        pixels = to_tensor(lire_image(chemin)).unsqueeze(0) * 2 - 1
        with torch.no_grad():
            z = pipe.vae.encode(pixels.cuda().half()).latent_dist.sample()
            z = z * pipe.vae.config.scaling_factor
        bruit = torch.randn_like(z)
        t = torch.randint(0, bruitage.config.num_train_timesteps, (1,), device="cuda")
        entree = bruitage.add_noise(z, bruit, t).requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = unet(entree, t, encoder_hidden_states=textes[classe][None]).sample
            perte = F.mse_loss(prediction.float(), bruit.float())
        (perte / ACCUMULATION).backward()
        if (i + 1) % ACCUMULATION == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            optim.zero_grad(set_to_none=True)
            step = (i + 1) // ACCUMULATION
            if step % 25 == 0 or step == steps:
                print(f"Étape {step}/{steps}", flush=True)

    unet.save_pretrained(LORA)
    (LORA / "classes.json").write_text(json.dumps(classes), encoding="utf-8")


def generer(pipe, nombre, sujet):
    classes = json.loads((LORA / "classes.json").read_text(encoding="utf-8"))
    sortie = Path(mkdtemp(prefix="icones_", dir="."))
    for i in range(nombre):
        if i % len(classes) == 0:
            random.shuffle(classes)
        texte = prompt(sujet or classes[i % len(classes)])
        image = pipe(texte, num_inference_steps=30, height=TAILLE, width=TAILLE).images[0]
        image.save(sortie / f"icone_{i+1:04d}.png")
    print(f"{nombre} images dans {sortie.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Entraîner ou utiliser le LoRA Icons-50")
    commandes = parser.add_subparsers(dest="action", required=True)
    train = commandes.add_parser("train")
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--data", type=Path, help="Dossier local décompressé, sinon téléchargement Kaggle")
    gen = commandes.add_parser("generate")
    gen.add_argument("--nombre", type=int, default=25)
    gen.add_argument("--sujet", help="Sujet en anglais, sinon catégories variées")
    args = parser.parse_args()
    if args.action == "train":
        if args.steps < 1:
            parser.error("--steps doit être positif")
    else:
        if args.nombre < 1:
            parser.error("--nombre doit être positif")
        if not (LORA / "classes.json").is_file():
            parser.error("Lance d'abord la commande train dans ce dossier.")

    import torch
    from diffusers import StableDiffusionPipeline
    if not torch.cuda.is_available():
        parser.error("Active un GPU NVIDIA avec CUDA.")
    if args.action == "train":
        images = lire_dataset(args.data)
    pipe = StableDiffusionPipeline.from_pretrained(MODELE, torch_dtype=torch.float16).to("cuda")
    if args.action == "train":
        entrainer(pipe, images, args.steps)
    else:
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(LORA)).merge_and_unload().eval()
        generer(pipe, args.nombre, args.sujet)


if __name__ == "__main__":
    main()
