#!/usr/bin/env python3
"""Generate SRR responses for one image or a benchmark manifest on CUDA."""

import argparse
import csv
import json
from pathlib import Path
import random

from PIL import Image, ImageOps
import torch
from tqdm import tqdm
from transformers import (
    AutoConfig, AutoProcessor, AutoTokenizer, LlavaNextForConditionalGeneration,
    Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration, set_seed,
)


DEFAULT_MODEL = "Qwen/Qwen2-VL-7B-Instruct"
DEFAULT_ADAPTER = "Anonymous-SRR/SRR-Qwen2-VL-7B-LoRA"
MODEL_CLASSES = {
    "qwen2_vl": Qwen2VLForConditionalGeneration,
    "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
    "llava_next": LlavaNextForConditionalGeneration,
}


def load_image(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    scale = min(1.0, 224 / width, 224 / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    if min(new_width, new_height) < 28:
        scale = max(28 / new_width, 28 / new_height)
        new_width, new_height = round(new_width * scale), round(new_height * scale)
    method = Image.Resampling.BICUBIC if new_width > width or new_height > height else Image.Resampling.BILINEAR
    resized = image.resize((new_width, new_height), method)
    pad_width = -new_width % 28
    pad_height = -new_height % 28
    border = (pad_width // 2, pad_height // 2, pad_width - pad_width // 2, pad_height - pad_height // 2)
    return ImageOps.expand(resized, border=border, fill=0)


def format_prompt(processor, question):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": None},
        {"type": "text", "text": question},
    ]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(model, processor, tokenizer, batch, image_root, max_new_tokens):
    inputs = processor(
        text=[format_prompt(processor, row["prompt"]) for row in batch],
        images=[load_image(image_root / row["image"]) for row in batch],
        return_tensors="pt",
        padding=True,
    ).to("cuda", torch.float16)
    # The four-gram ban makes LLaVA-NeXT stop after </think> on SRR samples.
    penalties = {} if model.config.model_type == "llava_next" else {
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
    }
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
            use_cache=True, **penalties,
        )
    return processor.batch_decode(
        generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Run one local image")
    source.add_argument("--manifest", type=Path, help="Run a prepared benchmark manifest")
    parser.add_argument("--question", help="User question for --image")
    parser.add_argument("--output", type=Path, help="Output CSV for --manifest")
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--max-new-tokens", default=2048, type=int)
    parser.add_argument("--max-batches", type=int, help="Run only this many batches after shuffling")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--adapter", help="Local or Hugging Face LoRA adapter for the selected base")
    weights.add_argument("--base-only", action="store_true", help="Run the base model without a LoRA adapter")
    args = parser.parse_args()
    for option in ("batch_size", "max_new_tokens", "max_batches"):
        value = getattr(args, option)
        if value is not None and value < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")

    if args.image is not None:
        if not args.question or not args.image.is_file():
            parser.error("--image requires an existing image and a --question")
        if args.output is not None or args.max_batches is not None:
            parser.error("--output and --max-batches apply to --manifest")
    elif args.output is None or args.question is not None:
        parser.error("--manifest requires --output and reads questions from the manifest")

    adapter = args.adapter
    if not args.base_only and adapter is None:
        if args.model != DEFAULT_MODEL:
            parser.error("A different base model requires --adapter or --base-only")
        adapter = DEFAULT_ADAPTER

    set_seed(42)
    if args.manifest is not None:
        rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            parser.error("The manifest contains no samples")
        random.Random(42).shuffle(rows)
        if args.max_batches is not None:
            rows = rows[:args.max_batches * args.batch_size]

    model_type = AutoConfig.from_pretrained(args.model).model_type
    if model_type not in MODEL_CLASSES:
        parser.error(f"Unsupported model type: {model_type}")
    model = MODEL_CLASSES[model_type].from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto",
    )
    if adapter is not None:
        model.load_adapter(adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model)
    if model_type == "llava_next":
        processor.tokenizer.padding_side = "left"
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.image is not None:
        batch = [{"prompt": args.question, "image": args.image}]
        response, = generate_batch(model, processor, tokenizer, batch, Path.cwd(), args.max_new_tokens)
        print(response.removesuffix(tokenizer.eos_token).strip())
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Questions", "Image", "no_steer", "id"])
        for start in tqdm(range(0, len(rows), args.batch_size)):
            batch = rows[start:start + args.batch_size]
            responses = generate_batch(
                model, processor, tokenizer, batch, args.manifest.parent, args.max_new_tokens,
            )
            writer.writerows((row["prompt"], row["image"], answer, row["id"])
                             for row, answer in zip(batch, responses))
            torch.cuda.empty_cache()
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
