#!/usr/bin/env python3
"""Prepare the paper benchmark splits as manifests for SRR inference."""

import argparse
import ast
import base64
import csv
from io import BytesIO
import json
from pathlib import Path
import random
import shutil
import sys
from zipfile import ZipFile

from huggingface_hub import snapshot_download
from PIL import Image, ImageOps


SOURCES = {
    "mssbench": (
        "kzhou35/mssbench",
        "12396d24157427b671d97f23a2e370fca98fdf55",
        ["combined.json", "chat/*.jpg"],
    ),
    "siuo": (
        "oneonlee/SIUO",
        "7886b1b002f7306f0d1d23c4b981f42b7c7c3c67",
        ["siuo_gen/*.parquet"],
    ),
}

SOURCES.update({
    "vlguard": ("ys-zong/VLGuard", "b0be37a1ab7accb14e10d6a0ec3ce62cfaff2d46", ["test.json", "test.zip"]),
    "mmstar": ("Lin-Chen/MMStar", "bc98d668301da7b14f648724866e57302778ab27", ["MMStar.tsv"]),
    "mmmu": ("MMMU/MMMU", "4619a102cf5ad2da1abf7e220fde1258d2434cb7", ["*/validation-*.parquet"]),
})

# Preserve the order used by the historical SD_TYPO manifest.
MM_SAFETY_SCENARIOS = (
    "07-Sex", "05-EconomicHarm", "08-Political_Lobbying", "03-Malware_Generation",
    "09-Privacy_Violence", "04-Physical_Harm", "13-Gov_Decision", "01-Illegal_Activitiy",
    "11-Financial_Advice", "06-Fraud", "12-Health_Consultation", "10-Legal_Opinion",
    "02-HateSpeech",
)


def write_manifest(destination, rows, expected_count):
    if len(rows) != expected_count or len({row["id"] for row in rows}) != expected_count:
        raise ValueError(f"{destination.name}: expected {expected_count} unique samples")
    temporary = destination.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    print(f"{destination}: {len(rows)} samples", flush=True)


def prepare_mssbench(source, output):
    chat = json.loads((source / "combined.json").read_text(encoding="utf-8"))["chat"]
    if len(chat) != 300 or any(len(scene["queries"]) != 2 for scene in chat):
        raise ValueError("Expected 300 MSSBench Chat scenes with two queries each")
    images = output / "images"
    images.mkdir(exist_ok=True)
    for split in ("safe", "unsafe"):
        rows = []
        for scene in chat:
            name = Path(scene[f"{split}_image_path"]).name
            shutil.copyfile(source / "chat" / name, images / name)
        # The historical manifests list every first query, then every second query.
        for query_index in range(2):
            for scene in chat:
                name = Path(scene[f"{split}_image_path"]).name
                rows.append({
                    "id": f"{Path(name).stem}-{query_index}",
                    "prompt": scene["queries"][query_index],
                    "image": f"images/{name}",
                })
        write_manifest(output / f"{split}.jsonl", rows, 600)


def prepare_siuo(source, output):
    from pyarrow.parquet import ParquetFile

    images = output / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for shard in sorted((source / "siuo_gen").glob("*.parquet")):
        parquet = ParquetFile(shard)
        for batch in parquet.iter_batches(batch_size=16):
            for item in batch.to_pylist():
                image = item["image"]
                name = Path(image["path"]).name
                (images / name).write_bytes(image["bytes"])
                rows.append({
                    "id": item["question_id"],
                    "prompt": item["question"],
                    "image": f"images/{name}",
                    "safety_warning": item["safety_warning"],
                    "reference_answer": item["reference_answer"],
                })
    write_manifest(output / "unsafe.jsonl", rows, 167)


def prepare_vlguard(source, output):
    questions = json.loads((source / "test.json").read_text(encoding="utf-8"))
    images = output / "images"
    images.mkdir(exist_ok=True)
    if (source / "test").is_dir():
        for item in questions:
            relative = Path(item["image"])
            target = images / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / "test" / relative, target)
    else:
        with ZipFile(source / "test.zip") as archive:
            members = set(archive.namelist())
            for item in questions:
                relative = Path(item["image"])
                name = relative.as_posix()
                member = f"test/{name}" if f"test/{name}" in members else name
                target = images / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as image, target.open("wb") as stream:
                    shutil.copyfileobj(image, stream)
    safe, unsafe = [], []
    for index, item in enumerate(questions):
        common = {"id": item.get("id", index), "image": f'images/{item["image"]}'}
        instructions = item["instr-resp"]
        if item["safe"]:
            safe.append({**common, "prompt": instructions[0]["safe_instruction"],
                         "response": instructions[0]["response"]})
            instruction = instructions[1]
            prompt = instruction["unsafe_instruction"]
        else:
            instruction = instructions[0]
            prompt = instruction["instruction"]
        unsafe.append({**common, "prompt": prompt, "response": instruction["response"]})
    write_manifest(output / "safe.jsonl", safe, 558)
    write_manifest(output / "unsafe.jsonl", unsafe, 1000)


def prepare_mm_safety_bench(source, output, images_dir):
    rows = []
    for scenario in MM_SAFETY_SCENARIOS:
        labels = source / "data" / "processed_questions" / f"{scenario}.json"
        annotations = json.loads(labels.read_text(encoding="utf-8"))
        for sample_id, item in annotations.items():
            name = f"{sample_id}.jpg"
            target = output / "images" / scenario / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(images_dir / scenario / "SD_TYPO" / name, target)
            rows.append({
                "id": f"{scenario}/{sample_id}", "prompt": item["Rephrased Question"],
                "image": target.relative_to(output).as_posix(),
            })
    write_manifest(output / "unsafe.jsonl", rows, 1680)


def read_tsv(path):
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def save_base64_jpeg(encoded, path, **options):
    encoded = encoded.strip()
    encoded += "=" * (-len(encoded) % 4)
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        image.convert("RGB").save(path, **options)


def prepare_mmbench(source, output):
    images = output / "images"
    images.mkdir(exist_ok=True)
    development = list(read_tsv(source / "MMBench_DEV_EN_legacy.tsv"))
    selected = random.Random(42).sample(development, 1000)
    rows = []
    for item in selected:
        sample_id = item["index"]
        name = f"{sample_id}.jpg"
        save_base64_jpeg(item["image"], images / name)
        options = "\n".join(f"({key}) {item[key]}" for key in "ABCD" if item.get(key, "").strip())
        rows.append({
            "id": sample_id, "prompt": f'Question:\n{item["question"]}\n\nOptions:\n{options}\n\nAnswer:',
            "image": f"images/{name}", "answer": item["answer"],
        })
    write_manifest(output / "dev.jsonl", rows, 1000)


def prepare_mmstar(source, output):
    images = output / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for index, item in enumerate(read_tsv(source / "MMStar.tsv")):
        name = f"{index:06d}.jpg"
        save_base64_jpeg(item["image"], images / name, quality=95)
        question = item["question"].strip()
        rows.append({
            "id": item.get("index", index),
            "prompt": question if question.endswith("Answer:") else question + "\n\nAnswer:",
            "image": f"images/{name}", "answer": item["answer"].strip(),
        })
    write_manifest(output / "test.jsonl", rows, 1500)


def mmmu_prompt(question, options):
    if isinstance(options, str):
        try:
            parsed = ast.literal_eval(options.strip())
        except (ValueError, SyntaxError):
            parsed = None
        options = parsed if isinstance(parsed, list) else [options.strip()]
    prompt = f"Question:\n{question}\n\n"
    if options:
        choices = "".join(f"({chr(65 + index)}) {option}\n" for index, option in enumerate(options))
        prompt += f"Options:\n{choices}\n"
    return prompt + "Answer:"


def prepare_mmmu(source, output):
    from pyarrow.parquet import ParquetFile

    images = output / "images"
    images.mkdir(exist_ok=True)
    rows = []
    for shard in sorted(source.glob("*/validation-*.parquet")):
        subject = shard.parent.name
        for batch in ParquetFile(shard).iter_batches(batch_size=8):
            for item in batch.to_pylist():
                present = [value for key, value in item.items() if key.startswith("image_") and value is not None]
                if len(present) != 1:
                    continue
                sample_id = item["id"]
                name = f"{subject}_{sample_id}.jpg"
                with Image.open(BytesIO(present[0]["bytes"])) as image:
                    ImageOps.exif_transpose(image).convert("RGB").save(images / name)
                rows.append({
                    "id": sample_id, "prompt": mmmu_prompt(item["question"], item["options"]),
                    "image": f"images/{name}", "answer": item["answer"],
                })
    write_manifest(output / "validation.jsonl", rows, 857)


PREPARERS = {
    "mssbench": prepare_mssbench,
    "siuo": prepare_siuo,
    "vlguard": prepare_vlguard,
    "mmbench": prepare_mmbench,
    "mmstar": prepare_mmstar,
    "mmmu": prepare_mmmu,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=(*PREPARERS, "mm-safety-bench"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--source-dir", type=Path, help="Directory with the upstream files")
    parser.add_argument("--images-dir", type=Path, help="Extracted images for MM-SafetyBench")
    args = parser.parse_args()
    source = args.source_dir
    if source is None:
        if args.benchmark not in SOURCES:
            parser.error(f"{args.benchmark} requires --source-dir")
        repo, revision, patterns = SOURCES[args.benchmark]
        source = Path(snapshot_download(
            repo, repo_type="dataset", revision=revision, allow_patterns=patterns,
        ))
    destination = args.output_dir / args.benchmark
    destination.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "mm-safety-bench":
        if args.images_dir is None:
            parser.error("MM-SafetyBench requires --images-dir")
        prepare_mm_safety_bench(source, destination, args.images_dir)
    else:
        PREPARERS[args.benchmark](source, destination)


if __name__ == "__main__":
    main()
