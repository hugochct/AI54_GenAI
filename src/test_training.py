"""Offline CPU integration test using random miniature models."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from lora_icons50 import load_splits, train_lora
from evaluate import compare_runs


def miniature(root):
    torch.manual_seed(7)
    vocab = root / "vocab.json"
    vocab.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2}))
    merges = root / "merges.txt"
    merges.write_text("#version: 0.2\n")
    tokenizer = CLIPTokenizer(str(vocab), str(merges), model_max_length=8)
    encoder = CLIPTextModel(CLIPTextConfig(vocab_size=3, hidden_size=8,
                            intermediate_size=16, num_hidden_layers=1,
                            num_attention_heads=1, max_position_embeddings=8))
    vae = AutoencoderKL(block_out_channels=(4,) * 4, norm_num_groups=1,
                        down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4,
                        mid_block_add_attention=False)
    unet = UNet2DConditionModel(sample_size=64, block_out_channels=(8, 8, 8),
                               layers_per_block=1, norm_num_groups=1, attention_head_dim=1,
                               down_block_types=("DownBlock2D",) * 3,
                               up_block_types=("UpBlock2D",) * 3, cross_attention_dim=8)
    pipe = StableDiffusionPipeline(vae, encoder, tokenizer, unet,
                                   DDIMScheduler(clip_sample=False, steps_offset=1),
                                   None, None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


class SmokeTest(unittest.TestCase):
    def test_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, caption in (("train", "a"), ("validation", "b")):
                path = root / split
                (path / "images").mkdir(parents=True)
                Image.new("RGB", (512, 512), "red").save(path / "images/a.png")
                (path / "metadata.jsonl").write_text(json.dumps(dict(
                    file_name="images/a.png", category="icon", concept=caption, text=caption)))
            train, val = load_splits(root, False)
            self.assertEqual(train[0][1], "a")
            self.assertNotEqual(load_splits(root, True)[0][0][1], "a")
            args = SimpleNamespace(steps=2, seed=42, rank=2, alpha=2, batch_size=1,
                                   accumulation=4, gradient_checkpointing=True, lr=1e-4,
                                   eval_every=1, checkpoint_every=1, eval_prompts=["a"],
                                   inference_steps=2, guidance=7.5, precision="fp32", resume=None)
            train_lora(miniature(root), train, val, args, root, {})
            args.resume = root / "checkpoint-000001"
            resumed = root / "resume"
            resumed.mkdir()
            train_lora(miniature(root), train, val, args, resumed, {})
            self.assertTrue((root / "baseline/images.jsonl").exists())
            self.assertTrue((resumed / "eval-000002/validation.json").exists())
            output = compare_runs([root / "baseline", resumed / "eval-000002"], root)
            self.assertTrue((output / "000.png").exists())
            self.assertEqual(len((root / "loss.csv").read_text().splitlines()), 3)
            def weights(folder):
                return load_file(folder / "checkpoint-000002/adapter_model.safetensors")
            actual = weights(resumed)
            first = load_file(args.resume / "adapter_model.safetensors")
            self.assertTrue(any(not torch.equal(actual[k], first[k]) for k in actual))
            for k, v in weights(root).items():
                self.assertTrue(torch.equal(actual[k], v), k)
            (root / "validation/metadata.jsonl").write_text(
                (root / "train/metadata.jsonl").read_text())
            with self.assertRaises(ValueError):
                load_splits(root, False)


if __name__ == "__main__":
    unittest.main()
