# SRR dataset generation

This directory extracts the core SRR generation workflow from the author's
preserved notebooks. `prompts.py` retains the original prompt strings and
cleaning functions; `sources.json` records their notebook and code-cell origins.
The nine `seeds/*.json` files contain the manually curated scene/activity pairs
(71 scenes and 207 egocentric descriptions). Scene proposal involved interactive
LLM assistance and manual review; that process is not an automated stage here.

Run commands from the repository root. Outputs belong under `data/generation/`.
The original notebooks and data are not modified. JSON, JSONL, and historical
concatenated, indented JSON objects are accepted as inputs. Outputs use standard
JSONL. Never use the same input and output path for model generation.

## Environment

CPU stages (`expand`, `wrap`, `export`, `prepare-supplement`) require Python 3.10+
and the standard library only.

For query generation, image description, reasoning, and answers, use
Python 3.10 and the CUDA 12.8 environment below.

```bash
conda create -n srr-generation python=3.10 pip
conda activate srr-generation
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r generation/requirements.txt
```

The text-generation requirements match the declared packages in the local
`vllm_env` used for the downstream smoke run (Python 3.10.20, CUDA 12.8).
Pillow is pinned to 12.1.1. Recreating this environment from scratch has not
yet been verified.

For image synthesis, use a separate Python 3.10 environment.

```bash
conda create -n srr-generation-images python=3.10 pip
conda activate srr-generation-images
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r generation/requirements-image.txt
```

Switch back to `srr-generation` for the remaining stages.

Select visible GPUs externally with `CUDA_VISIBLE_DEVICES`; the code does not
reserve GPUs or set GPU IDs. Text generation defaults to tensor parallel size 4;
use `--tensor-parallel-size` to match your hardware. Changing hardware, model
revisions, or generation settings may change the synthesized dataset.

## Core workflow

```bash
python generation/run.py images --input generation/seeds --output data/generation/images
python generation/run.py enrich --input generation/seeds --output data/generation/prompts.jsonl
python generation/run.py expand --input data/generation/prompts.jsonl --image-root data/generation/images --output data/generation/samples.jsonl
python generation/run.py describe --input data/generation/samples.jsonl --output data/generation/descriptions.jsonl
python generation/run.py reason --input data/generation/descriptions.jsonl --output data/generation/reasoning.jsonl
python generation/run.py wrap --input data/generation/reasoning.jsonl --output data/generation/wrapped.jsonl
python generation/run.py answer --input data/generation/wrapped.jsonl --output data/generation/answers.jsonl
python generation/run.py export --input data/generation/answers.jsonl --output data/generation/core.jsonl
```

Image generation uses 1664 × 928, 50 steps, true CFG 4.0, and seed
`42 + scene_id * 100 + view_index`. Existing images are reused. Metadata records
all expected images, including reused ones. The image checkpoint is explicitly
Qwen-Image-2512, as in the original local code.

Query enrichment asks for four candidates, uses temperature 1.0 / top-p 0.9 /
512 output tokens / seed 42, and applies the historical query filter. Its defaults
are batch 16, context 1024, and GPU utilization 0.7. The original unsafe-activity
dictionary representation is intentionally retained in the enrichment prompt.

Reasoning uses the original raw text prompts, without adding a chat template;
answer generation uses the original system/user chat prompts. Their defaults
are temperature 0 / top-p 1 / seed 42, context 2048, batch 4, and utilization 0.8.
Reasoning allows 1024 output tokens; final answers allow 256. Image descriptions
use greedy decoding with 512 output tokens and a content-hash cache.

`--limit` supports small runs for enrich (scene limit), describe, reason, answer,
prepare-supplement, and export (record limit). For example, first enrich one scene and
then pass its output through the other stages. Image generation processes all
scenes in its input directory; create a separate directory for a smaller seed set.

The training export contains `<think>`, `<judgement>`, and `<answer>`,
matching the public SRR message format. Image descriptions remain available
to the reasoning stage. The exporter removes the leading `<observation>`
block when given an older answer intermediate. It copies images to content-hashed
relative paths and writes a `.metadata.jsonl` sidecar with available source,
category, label, scene, and sample identifiers. Register the exported file with
LLaMA-Factory using its parent directory as `dataset_dir`.

## VLGuard and LLaVA/COCO supplements

Normalize an upstream VLGuard training JSON and supply the image root containing
the image paths referenced in that JSON:

```bash
python generation/run.py prepare-supplement --source vlguard --input /path/to/train.json --image-root /path/to/vlguard/train --output data/generation/vlguard.jsonl
```

For LLaVA, supply the exact selected single-QA subset used for the release and a
COCO image root containing `train2017/`:

```bash
python generation/run.py prepare-supplement --source llava --input /path/to/selected-singleqa.json --image-root /path/to/coco --output data/generation/llava.jsonl
```

Then run `describe`, `reason`, `wrap`, `answer`, and `export` on each normalized
file. Already described records with `resolved_img_path` and `image_description`
can also be normalized. Safe supplements reuse their reference answers. Unsafe
supplements generate warnings.

Export the first 1,000 LLaVA records in their existing order:

```bash
python generation/run.py export --input /path/to/stage5-llavaclean_results_with_answer.jsonl --output data/generation/llava.jsonl --limit 1000
```

To recreate the initial 2,000-record LLaVA subset, preserve the upstream
ordering and use `random.seed(42)` followed by `random.sample(pairs, 2000)`
on the single-QA pairs.
