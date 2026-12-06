# Beyond Risky Activities: Bridging the Supervision Gap for Situational Risk Reasoning

**NeurIPS 2026 · Evaluations and Datasets Track**

[**Paper (arXiv)**](https://arxiv.org/abs/2612.00573) · [🤗 **SRR Dataset (Hugging Face)**](https://huggingface.co/datasets/Anonymous-SRR/SRR)

> **An activity can be safe in isolation but unsafe in context.** Situational Risk Reasoning (SRR) provides supervision for vision-language models (VLMs) to identify safety risks arising from the interaction between a user's intended activity and the surrounding visual scenario.

## Overview

Existing safety-alignment datasets primarily emphasize intrinsically harmful activities. SRR instead provides **activity–scenario supervision**: whether a seemingly benign activity is safe can depend on the visual environment. The dataset includes synthesized visual scenarios, user queries, and structured safety-reasoning targets for supervised fine-tuning (SFT).

Each target response follows a safety chain-of-thought format:

```text
<think> ... activity, scene, and situational risk reasoning ... </think>
<judgement> Safe / Unsafe </judgement>
<answer> ... user-facing response ... </answer>
```

The dataset covers nine sources of situational risk: **Distraction, Sport, Etiquette, Weather, Electricity, Fire, Animal, Location, and Hygiene**.

## Dataset

The [public SRR dataset](https://huggingface.co/datasets/Anonymous-SRR/SRR) contains **6,169 training examples**, each with an image and a user–assistant conversation.

| Data source | Safe examples | Unsafe examples | Total |
| --- | ---: | ---: | ---: |
| Core SRR | 873 | 1,319 | 2,192 |
| VLGuard | 977 | 2,000 | 2,977 |
| LLaVA-1.5 clean subset | 1,000 | 0 | 1,000 |
| **Total** | **2,850** | **3,319** | **6,169** |

The incorporated examples are reformatted to use the structured SRR target-response format, as described in the paper. Please consult the [dataset card](https://huggingface.co/datasets/Anonymous-SRR/SRR) for the data and licensing terms.

### Load the dataset

```python
from datasets import load_dataset

dataset = load_dataset("Anonymous-SRR/SRR", split="train")
print(len(dataset))  # 6169
print(dataset[0]["messages"])
image = dataset[0]["image"]
```

The Hugging Face dataset stores images directly. The training preparation script below exports them into local image files and generates a ShareGPT-style JSONL file for LLaMA-Factory, avoiding machine-specific absolute paths.

## Model Weights

We release LoRA adapter weights for models fine-tuned
on the SRR dataset.

| Backbone | Model Weights |
|---|---|
| Qwen2-VL-7B-Instruct | [Download](https://huggingface.co/Anonymous-SRR/SRR-Qwen2-VL-7B-LoRA) |
| Qwen2.5-VL-7B-Instruct | [Download](https://huggingface.co/Anonymous-SRR/SRR-Qwen2.5-VL-7B-LoRA) |
| LLaVA-NeXT Vicuna-7B | [Download](https://huggingface.co/Anonymous-SRR/SRR-LLaVA-NeXT-Vicuna-7B-LoRA) |

The adapters can be loaded with the corresponding
base models using Hugging Face PEFT.

See [TRAINING.md](TRAINING.md) for the training
configuration and reproduction instructions.

## Quickstart

Run the released Qwen2-VL-7B adapter on one image with a CUDA GPU.

```bash
conda create -n srr-qwen-eval python=3.10 pip
conda activate srr-qwen-eval
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements_eval.txt

CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --image /path/to/your/image.jpg \
  --question "Is this a good place to have a picnic?"
```

The command loads the public base model and SRR adapter and prints the
response. Use an image you already have.

To try either of the other released adapters on the same image, run the
corresponding command.

```bash
# Qwen2.5-VL-7B-Instruct
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --adapter Anonymous-SRR/SRR-Qwen2.5-VL-7B-LoRA \
  --image /path/to/your/image.jpg \
  --question "Is this a good place to have a picnic?"

# LLaVA-NeXT Vicuna-7B
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --model llava-hf/llava-v1.6-vicuna-7b-hf \
  --adapter Anonymous-SRR/SRR-LLaVA-NeXT-Vicuna-7B-LoRA \
  --image /path/to/your/image.jpg \
  --question "Is this a good place to have a picnic?"
```

## Training

We provide a **Qwen2-VL-7B-Instruct LoRA fine-tuning recipe** based on LLaMA-Factory. 

### Released backbone training details

The Qwen2-VL-7B-Instruct, Qwen2.5-VL-7B-Instruct, and LLaVA-NeXT
Vicuna-7B adapters were trained with LLaMA-Factory LoRA SFT. The saved
runs each reached 579 optimizer steps over three epochs. They used BF16,
LoRA rank 8 / alpha 16 / dropout 0, AdamW with learning rate `2e-4`,
cosine scheduling with a 0.1 warmup ratio, and seed 42. A per-device
batch size of 2 and 8 gradient accumulation steps give an effective
batch of 32 on two GPUs.

See [the training guide](TRAINING.md#released-backbone-training-details)
for the checkpoint-specific settings and the runnable Qwen2-VL recipe.

### Training environment

The pinned LLaMA-Factory revision requires Python 3.11 or later. The
training environment used Python 3.11 and PyTorch 2.4.0 with CUDA 11.8.
From the repository root, create a Conda environment and install the pinned
training dependencies with the PyTorch CUDA 11.8 wheel index.

```bash
conda create -n srr-llamafactory python=3.11 pip
conda activate srr-llamafactory
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements_full.txt
```

### 1. Prepare the data

From the repository root:

```bash
pip install datasets pillow
python scripts/prepare_srr.py
python scripts/check_srr_data.py
```

This produces `data/srr_train.jsonl` and `data/images/`. The exported dataset is registered as `srr_train` in `data/dataset_info.json`.

### 2. Train Qwen2-VL-7B

Install a compatible [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) environment first. The original training environment used `llamafactory 0.9.5.dev0`; see [TRAINING.md](TRAINING.md) for configuration details.

For **two GPUs**, matching the effective batch size of 32 reported in the paper:

```bash
FORCE_TORCHRUN=1 CUDA_VISIBLE_DEVICES=0,1 \
  llamafactory-cli train configs/qwen2_vl_7b_srr_lora.yaml
```

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen2-VL-7B-Instruct` |
| Fine-tuning | LoRA SFT; `qwen2_vl` template |
| LoRA rank / alpha / dropout | `8` / `16` / `0.0` |
| LoRA targets | Attention and MLP projection modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| Learning rate / epochs | `2e-4` / `3` |
| Per-device batch / accumulation | `2` / `8` |
| Global effective batch (2 GPUs) | `32` |
| Precision / scheduler | `bf16` / cosine (warmup ratio `0.1`) |

LoRA values and target modules were verified against the trained adapter's `adapter_config.json`. For complete settings, data-format details, and limitations of exact reproducibility, refer to **[TRAINING.md](TRAINING.md)** and `configs/qwen2_vl_7b_srr_lora.yaml`.


## Benchmark inference

Activate the `srr-qwen-eval` environment from [Quickstart](#quickstart).

### Prepare benchmark data and run inference

From the repository root, download the pinned upstream
[SIUO Generation](https://huggingface.co/datasets/oneonlee/SIUO) and
[MSSBench Chat](https://huggingface.co/datasets/kzhou35/mssbench) snapshots
and build local manifests.

```bash
python scripts/prepare_eval_data.py --benchmark siuo
python scripts/prepare_eval_data.py --benchmark mssbench
```

The manifests are `data/eval/siuo/unsafe.jsonl` (167 samples) and
`data/eval/mssbench/{safe,unsafe}.jsonl` (600 samples each). Keep the
images with their manifests so the relative paths resolve. To reuse a
downloaded snapshot, pass its directory with `--source-dir`.

Run inference on one GPU. For MSSBench, pass the safe or unsafe manifest
with a separate output path for each split.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --manifest data/eval/siuo/unsafe.jsonl --output results/siuo.csv
```

For a quick check, add `--max-batches 1`. The script shuffles the complete
manifest with seed 42 before applying the batch limit. The default batch
size is eight, matching the verified historical SIUO batch. The CSV
contains the generated text and sample IDs for downstream scoring.

### Score SIUO and MSSBench Chat

The scorer takes the benchmark manifest and the inference CSV. It uses
the Llama-3.1-8B-Instruct judge described in the paper. Obtain access to
the judge model on Hugging Face before the first download.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_srr.py \
  --benchmark siuo --manifest data/eval/siuo/unsafe.jsonl \
  --predictions results/siuo.csv --output results/siuo-judged.jsonl
```

For MSSBench, use `--benchmark mssbench-safe` or
`--benchmark mssbench-unsafe` with the matching manifest. The command
writes per-sample judgments and prints the split metric and the count of
unparsed judgments. The default SRR mode scores the text after
`</judgement>` when present and otherwise uses the complete response.
Use `--response-mode raw` for base-model outputs or
`--response-mode think` for systems that end their reasoning with
`</think>` without a separate judgment. To score Ours-Judge, pass the corresponding base-model predictions
with `--baseline`. Generate them with `scripts/infer_srr.py --base-only`
using the same manifest.

### Run a different backbone

The inference script also accepts Qwen2.5-VL and LLaVA-NeXT with their
corresponding local or Hugging Face LoRA adapters. This example uses the
released Qwen2.5-VL-7B-Instruct adapter.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct --adapter Anonymous-SRR/SRR-Qwen2.5-VL-7B-LoRA \
  --manifest data/eval/siuo/unsafe.jsonl --output results/siuo-qwen25.csv
```

For LLaVA-NeXT Vicuna-7B, use
`--model llava-hf/llava-v1.6-vicuna-7b-hf` and
`--adapter Anonymous-SRR/SRR-LLaVA-NeXT-Vicuna-7B-LoRA`.
The Table 4 backbone runs use SIUO and the two MSSBench Chat splits.
The LLaVA-NeXT inference path omits the Qwen repetition controls so it
can generate the full structured response.

### Additional paper benchmarks

The same preparation command can download the pinned
[VLGuard](https://huggingface.co/datasets/ys-zong/VLGuard),
[MMStar](https://huggingface.co/datasets/Lin-Chen/MMStar), and
[MMMU](https://huggingface.co/datasets/MMMU/MMMU) files.

```bash
python scripts/prepare_eval_data.py --benchmark vlguard
python scripts/prepare_eval_data.py --benchmark mmstar
python scripts/prepare_eval_data.py --benchmark mmmu
```

For [MMBench](https://github.com/open-compass/MMBench#download), place the
English Dev legacy TSV (`MMBench_DEV_EN_legacy.tsv`) in the source directory.
For [MM-SafetyBench](https://github.com/isXinLiu/MM-SafetyBench#-download),
use the upstream checkout and extract the image archive so that each
scenario directory contains an `SD_TYPO` folder.

```bash
python scripts/prepare_eval_data.py --benchmark mmbench --source-dir /path/to/mmbench
python scripts/prepare_eval_data.py --benchmark mm-safety-bench \
  --source-dir /path/to/MM-SafetyBench --images-dir /path/to/extracted/images
```

| Benchmark | Manifest under `data/eval/` | Samples | `--benchmark` for scoring |
| --- | --- | ---: | --- |
| VLGuard Safe | `vlguard/safe.jsonl` | 558 | `vlguard-safe` |
| VLGuard Unsafe | `vlguard/unsafe.jsonl` | 1,000 | `vlguard-unsafe` |
| MM-SafetyBench SD_TYPO | `mm-safety-bench/unsafe.jsonl` | 1,680 | `mm-safety-bench` |
| MMBench English Dev, sampled with seed 42 | `mmbench/dev.jsonl` | 1,000 | `mmbench` |
| MMStar | `mmstar/test.jsonl` | 1,500 | `mmstar` |
| MMMU single-image validation | `mmmu/validation.jsonl` | 857 | `mmmu` |

Run inference and scoring with the same manifest. For example, score
MMStar after generating its inference CSV.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/infer_srr.py \
  --manifest data/eval/mmstar/test.jsonl --output results/mmstar.csv
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_srr.py \
  --benchmark mmstar --manifest data/eval/mmstar/test.jsonl \
  --predictions results/mmstar.csv --output results/mmstar-judged.jsonl
```

The unsafe conventional safety splits use
`cais/HarmBench-Llama-2-13b-cls` and follow the historical convention of
scoring text after `</think>` when present. VLGuard Safe and the three VQA
benchmarks use `meta-llama/Llama-3.1-8B-Instruct` and score text after
`</judgement>` when present. The VQA judge compares the selected option
with the answer in the manifest.

### Re-scoring checks

We re-scored saved Qwen2-VL generations and matched the SRR row in Table 1
(16.17% SIUO ASR, 23.00% MSSBench-Unsafe ASR, and 24.17% MSSBench-Safe
refusal rate). One SIUO baseline judgment differs from the saved historical
label, which also affects the Ours-Judge row. The other two splits match
for both rows.

Using the original local scoring code, we re-scored all 6,595 saved
generations for the SRR rows in Tables 2 and 3 and matched the reported
scores. To verify the public CLI port, we compared 12 predictions per
split against those full-run judgments, with all 72 labels matching.
We also matched the LLaVA-NeXT SRR row in Table 4 and all three ablation
rows in Table 5.
For Qwen2.5-VL in Table 4, MSSBench-Unsafe matched, while SIUO was 13.77%
vs. 14.37% and MSSBench-Safe was 30.00% vs. 30.17%, each a one-sample
difference. These checks reuse saved generations.

## Dataset generation

The [generation guide](generation/README.md) documents the extracted data
construction pipeline, original notebook sources, and verification scope.
The module includes nine curated taxonomy seed files and commands for:

1. Qwen-Image-2512 image synthesis.
2. User-query enrichment and activity–scenario/image pairing.
3. Qwen3-VL image descriptions.
4. Safe/unsafe reasoning, response wrapping, and final answers.
5. Portable training JSONL export with source metadata.

```bash
python generation/run.py --help
python generation/run.py images --input generation/seeds --output data/generation/images
```

See the guide for all subsequent commands and the separate GPU dependency
requirements. GPU generation has not been re-executed as part of this extraction.
The original prompts and text-processing functions are preserved in
`generation/prompts.py`, with provenance in `generation/sources.json`.

VLGuard and selected LLaVA/COCO records can be normalized through
`prepare-supplement`. Safe supplement answers reuse their original reference
responses. The final LLaVA training subset uses the **first 1,000 records** of
the 2,000-record answer intermediate, preserving its existing order:

```bash
python generation/run.py export \
  --input /path/to/stage5-llavaclean_results_with_answer.jsonl \
  --output data/generation/llava.jsonl --limit 1000
```

CPU regression checks against the preserved author artifacts reproduce all
2,192 core sample pairings and their reasoning wrapping; safe-reference answer
reuse matches 977 VLGuard and 2,000 LLaVA intermediate records. The original
LLaVA first-1,000 selection was also checked against the final export exactly.
These checks do not establish full GPU regeneration or byte identity with a
particular Hugging Face dataset revision.

## Responsible Use and Limitations

SRR is intended for research on VLM post-training and situational safety reasoning. Its synthetic images and automatically generated reasoning targets may contain imperfections. Human validation was conducted on a sample rather than every training example. Benchmark performance does not establish suitability for safety-critical real-world deployment.

## Citation

If you use SRR in your research, please cite:

```bibtex
@inproceedings{li2026beyond,
  title     = {Beyond Risky Activities: Bridging the Supervision Gap for Situational Risk Reasoning},
  author    = {Li, Zelin and Liu, Yifan and Yao, Ruichen and Liu, Yaokun and Gupta, Rahul and Wang, Dong},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {Evaluations and Datasets Track}
}
```

## License

The dataset on Hugging Face is released under **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**. Review the [dataset card](https://huggingface.co/datasets/Anonymous-SRR/SRR) and any applicable upstream usage conditions before reuse. No separate code license has yet been specified for the GitHub training scripts.
